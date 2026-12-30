//! Picks a value on the way into a block instead of inside it.
//!
//! A select, or another plain operation, whose answer every predecessor already knows becomes a
//! phi of those answers. The flag that carried the knowledge into the block is then unused.

use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, ValueFlags, ValueId};
use wz_target::OptLevel;

use super::cfg_simplify::const_along_pred_with_term;
use super::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with, unlink_inst_clean,
    value_use_counts,
};
use crate::analysis::CfgInfo;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const MAX_PREDECESSORS: usize = 16;

/// See the module documentation.
#[derive(Clone, Copy, Debug, Default)]
pub struct KnownSelectPass;

impl FunctionPass for KnownSelectPass {
    fn name(&self) -> &'static str {
        "known-select"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) || func.blocks.len() < 3 {
            return Ok(PreservedAnalyses::ALL);
        }
        Ok(if pick_on_the_way_in(func) {
            PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS)
        } else {
            PreservedAnalyses::ALL
        })
    }
}

#[derive(Clone, Copy)]
enum Answer {
    Value(ValueId),
    Constant(u128),
}

fn pick_on_the_way_in(func: &mut Function) -> bool {
    let cfg = CfgInfo::compute(func);
    let mut uses = None;
    let mut changed = false;
    for index in 1..func.blocks.len() {
        let block = BlockId::from_usize(index);
        let first = func.blocks[index].first_inst;
        let preds = cfg.preds(block);
        if first.is_invalid()
            || func.insts[first.index()].op != Opcode::Phi
            || preds.len() < 2
            || preds.len() > MAX_PREDECESSORS
            || preds.iter().any(|&pred| !cfg.is_reachable(pred) || !leaves_plainly(func, pred, block))
        {
            continue;
        }
        let candidates: Vec<InstId> =
            func.block_insts(block).filter(|id| can_move(func.insts[id.index()].op)).collect();
        for id in candidates {
            let uses = uses.get_or_insert_with(|| value_use_counts(func));
            let Some(answers) = known_answers(func, block, id, preds, uses) else { continue };
            replace(func, block, id, preds, &answers);
            *uses = value_use_counts(func);
            changed = true;
        }
    }
    changed
}

fn can_move(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Select | Opcode::ICmp | Opcode::Trunc | Opcode::ZExt | Opcode::SExt | Opcode::And
            | Opcode::Or | Opcode::Xor | Opcode::Not | Opcode::Add | Opcode::Sub
    )
}

fn leaves_plainly(func: &Function, pred: BlockId, block: BlockId) -> bool {
    let leaving = func.insts[func.blocks[pred.index()].last_inst.index()];
    let mut edges = 0;
    func.for_each_terminator_succ(&leaving, |to| edges += usize::from(to == block));
    edges == 1 && matches!(leaving.op, Opcode::Jump | Opcode::Branch | Opcode::Switch)
}

/// What `id` answers on each way into `block`, when that leaves a phi without readers.
fn known_answers(
    func: &Function,
    block: BlockId,
    id: InstId,
    preds: &[BlockId],
    uses: &[u32],
) -> Option<Vec<Answer>> {
    let inst = func.insts[id.index()];
    let decided_by = if inst.op == Opcode::Select {
        ValueId::new(*func.inst_raw_operands(&inst).first()?)
    } else {
        inst.result
    };
    if const_int_of(func, decided_by).is_some() || !frees_a_phi(func, block, id, decided_by, uses) {
        return None;
    }
    preds
        .iter()
        .map(|&pred| {
            let leaving = func.insts[func.blocks[pred.index()].last_inst.index()];
            let (answer, _) =
                const_along_pred_with_term(func, block, pred, Some(&leaving), decided_by, 0)?;
            if inst.op != Opcode::Select {
                return Some(Answer::Constant(answer));
            }
            let arm = func.inst_raw_operands(&inst)[if answer & 1 == 1 { 1 } else { 2 }];
            value_on_edge(func, block, pred, ValueId::new(arm))
        })
        .collect()
}

/// Whether the phi behind `value` has no other reader, so that it goes away along with `id`.
fn frees_a_phi(func: &Function, block: BlockId, id: InstId, value: ValueId, uses: &[u32]) -> bool {
    let mut value = value;
    let mut reader = id;
    for _ in 0..4 {
        let Some(definition) = definition(func, value).filter(|at| func.inst_links[at.index()].block == block)
        else {
            return false;
        };
        if definition != id {
            if !all_readers_are_like(func, block, value, reader, uses) {
                return false;
            }
            if func.insts[definition.index()].op == Opcode::Phi {
                return true;
            }
        }
        let mut next = None;
        for_each_inst_value_use(func, &func.insts[definition.index()], |read| {
            if const_int_of(func, read).is_none() {
                next = Some(if next.is_none() { read } else { ValueId::INVALID });
            }
        });
        match next {
            Some(read) if read.is_valid() => (value, reader) = (read, definition),
            _ => return false,
        }
    }
    false
}

/// Whether `value` is read only by `reader`, or only as the condition of selects in `block`.
fn all_readers_are_like(func: &Function, block: BlockId, value: ValueId, reader: InstId, uses: &[u32]) -> bool {
    let total = uses.get(value.index()).copied().unwrap_or(u32::MAX);
    if total == 1 {
        return true;
    }
    if func.insts[reader.index()].op != Opcode::Select {
        return false;
    }
    let selects = func.block_insts(block).filter(|id| {
        let inst = &func.insts[id.index()];
        let words = func.inst_raw_operands(inst);
        inst.op == Opcode::Select
            && words[0] == value.raw()
            && !words[1..].contains(&value.raw())
    });
    selects.count() as u32 == total
}

fn definition(func: &Function, value: ValueId) -> Option<InstId> {
    let meta = func.value_meta(value)?;
    (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| InstId::new(meta.def))
}

fn value_on_edge(func: &Function, block: BlockId, pred: BlockId, value: ValueId) -> Option<Answer> {
    let Some(at) = definition(func, value).filter(|at| func.inst_links[at.index()].block == block) else {
        return Some(Answer::Value(value));
    };
    if let Some((constant, _)) = const_int_of(func, value) {
        let is_int = func.value_type(value).is_some_and(|ty| ty.is_int());
        return (is_int || constant == 0).then_some(Answer::Constant(constant));
    }
    let mut found = None;
    if func.insts[at.index()].op == Opcode::Phi {
        func.for_each_phi_incoming(&func.insts[at.index()], |from, incoming| {
            if from == pred {
                found = Some(Answer::Value(incoming));
            }
        });
    }
    found
}

fn replace(func: &mut Function, block: BlockId, id: InstId, preds: &[BlockId], answers: &[Answer]) {
    let old = func.insts[id.index()].result;
    let ty = func.value_type(old).expect("a plain operation has a result");
    let mut words = Vec::with_capacity(preds.len() * 2);
    for (&pred, &answer) in preds.iter().zip(answers) {
        let value = match answer {
            Answer::Value(value) => value,
            Answer::Constant(constant) => {
                insert_const_int_before(func, func.blocks[pred.index()].last_inst, ty, constant)
            }
        };
        words.extend([pred.raw(), value.raw()]);
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let result = func.alloc_value(u32::MAX, ty, ValueFlags::NONE);
    let phi = Inst { op: Opcode::Phi, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0 };
    let at = func.insert_inst_before(func.blocks[block.index()].first_inst, phi);
    func.values[result.index()].def = at.raw();
    replace_all_uses_with(func, old, result);
    unlink_inst_clean(func, id);
}

#[cfg(test)]
mod tests {
    use wz_ir::{FuncId, InterpConfig, InterpValue, Interpreter, ValueRange, parse_module, verify_module};

    use super::*;

    /// The number of selects left in `source`, whose results have to stay the same.
    fn selects_left(source: &str) -> usize {
        let original = parse_module(source).unwrap();
        let mut module = original.clone();
        pick_on_the_way_in(module.defined_func_mut(FuncId::new(0)).unwrap());
        verify_module(&module).unwrap();
        for x in 0..12 {
            let result = |module: &Module| {
                let mut run = Interpreter::new(module, InterpConfig::default());
                run.run(FuncId::new(0), &[InterpValue::int(x, 64)]).unwrap().status
            };
            assert_eq!(result(&original), result(&module), "{x}\n{source}");
        }
        let func = module.defined_func(FuncId::new(0)).unwrap();
        (0..func.blocks.len())
            .flat_map(|at| func.block_insts(BlockId::from_usize(at)))
            .filter(|id| func.insts[id.index()].op == Opcode::Select)
            .count()
    }

    fn program(flags: (&str, &str), tail: &str) -> String {
        format!(
            "target = \"aarch64-apple-darwin\"
func @f(%x: i64) -> i64 {{
bb0:
  %zero: i64 = const.i64 0
  %five: i64 = const.i64 5
  %off: i1 = const.i1 0
  %on: i1 = const.i1 1
  %big: i1 = icmp.ugt %x, %five
  %even: i1 = icmp.eq %x, %zero
  br %big, bb1, bb2
bb1:
  %y: i64 = add.wrap %x, %five
  jmp bb3
bb2:
  jmp bb3
bb3:
  %flag: i1 = phi [bb1: {}], [bb2: {}]
  %z: i64 = phi [bb1: %y], [bb2: %five]
  %p: i64 = select %flag, %z, %x
{tail}
}}",
            flags.0, flags.1
        )
    }

    #[test]
    fn a_select_known_on_every_way_in_becomes_a_phi() {
        assert_eq!(selects_left(&program(("%on", "%off"), "  ret %p")), 0);
        let two = "  %q: i64 = select %flag, %five, %z\n  %r: i64 = xor %p, %q\n  ret %r";
        assert_eq!(selects_left(&program(("%off", "%on"), two)), 0);
    }

    #[test]
    fn a_replaced_select_takes_its_range_along() {
        let mut module = parse_module(&program(("%on", "%off"), "  ret %p")).unwrap();
        let func = module.defined_func_mut(FuncId::new(0)).unwrap();
        let select = func.block_insts(BlockId::new(3)).find(|id| func.insts[id.index()].op == Opcode::Select);
        let picked = func.insts[select.unwrap().index()].result;
        func.set_value_range(picked, ValueRange::new(0, 1 << 40));
        verify_module(&module).unwrap();
        assert!(pick_on_the_way_in(module.defined_func_mut(FuncId::new(0)).unwrap()));
        verify_module(&module).unwrap();
    }

    #[test]
    fn a_flag_with_other_readers_or_an_unknown_value_stays() {
        let read = "  %w: i64 = zext %flag\n  %r: i64 = xor %p, %w\n  ret %r";
        assert_eq!(selects_left(&program(("%on", "%off"), read)), 1);
        assert_eq!(selects_left(&program(("%on", "%even"), "  ret %p")), 1);
    }
}
