//! Sends control straight to where a merge block will branch anyway.
//!
//! When a predecessor of a small merge block already decides the block's branch, the test, the
//! constant it reads and the jump back out of the block are all wasted. Such predecessors get a
//! copy of what later code still needs from the block and jump to the known target from there.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, ValueFlags, ValueId};
use wz_target::OptLevel;

use super::cfg_simplify::{block_has_eh_pad, const_along_pred_with_term};
use super::disproved_hints::Hints;
use super::known_branch_values::Joiner;
use super::util::{
    batch_unlink_insts_clean, for_each_inst_value_use, remove_phi_incoming, replace_terminator_target,
    replace_use_in_inst,
};
use crate::analysis::{CfgInfo, DomTree};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const MAX_BODY: usize = 8;
const MAX_COPIES: usize = 2;
const MAX_PREDECESSORS: usize = 64;
const MAX_VISITED_BLOCKS: usize = 1 << 20;

/// See the module documentation.
#[derive(Clone, Copy, Debug, Default)]
pub struct KnownBranchPass;

impl FunctionPass for KnownBranchPass {
    fn name(&self) -> &'static str {
        "known-branch"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) || func.blocks.len() < 4 {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut hints = Hints::watch(func);
        Ok(if send_known_branches(func) {
            hints.settle(func);
            PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS)
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// A block whose branch some predecessors decide.
struct Merge {
    block: BlockId,
    phis: Vec<InstId>,
    body: Vec<InstId>,
    /// Each known target with the predecessors that lead there.
    routes: Vec<(BlockId, Vec<BlockId>)>,
    decides_all: bool,
}

fn send_known_branches(func: &mut Function) -> bool {
    let cfg = CfgInfo::compute(func);
    let has_dead_blocks = (0..func.blocks.len()).map(BlockId::from_usize).any(|block| {
        !cfg.is_reachable(block) && !cfg.succs(block).is_empty()
    });
    if has_dead_blocks {
        return false;
    }
    let mut dom = None;
    let mut joiner = Joiner::new(func, &cfg, MAX_VISITED_BLOCKS);
    let mut touched = vec![false; func.blocks.len()];
    let mut changed = false;
    for index in 1..touched.len() {
        let block = BlockId::from_usize(index);
        if touched[index] || !cfg.is_reachable(block) || !looks_decidable(func, block) {
            continue;
        }
        let preds = cfg.preds(block);
        if preds.len() < 2
            || preds.len() > MAX_PREDECESSORS
            || preds.iter().chain(cfg.succs(block)).any(|near| touched[near.index()])
        {
            continue;
        }
        let dom = dom.get_or_insert_with(|| DomTree::compute(func, &cfg));
        let Some(merge) = read_merge(func, block, preds, dom) else { continue };
        let Some(copied) = worth_copying(func, &merge, &joiner) else { continue };
        for near in preds.iter().chain(cfg.succs(block)).chain([&block]) {
            touched[near.index()] = true;
        }
        reroute(func, &merge, &copied, &mut joiner);
        changed = true;
        if joiner.is_exhausted() {
            break;
        }
    }
    changed
}

/// Whether `block` holds only phis, a few plain operations and a branch.
fn looks_decidable(func: &Function, block: BlockId) -> bool {
    let (first, last) = (func.blocks[block.index()].first_inst, func.blocks[block.index()].last_inst);
    if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
        return false;
    }
    if !matches!(func.insts[last.index()].op, Opcode::Branch | Opcode::Switch) {
        return false;
    }
    let mut size = 0;
    func.block_insts(block).take_while(|&id| id != last).all(|id| {
        let op = func.insts[id.index()].op;
        size += usize::from(op != Opcode::Phi && !is_constant(op));
        size <= MAX_BODY && (op == Opcode::Phi || is_plain(op))
    })
}

fn is_constant(op: Opcode) -> bool {
    matches!(op, Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero)
}

fn is_plain(op: Opcode) -> bool {
    is_constant(op)
        || matches!(
            op,
            Opcode::Add | Opcode::Sub | Opcode::Neg | Opcode::And | Opcode::Or | Opcode::Xor
                | Opcode::Not | Opcode::Shl | Opcode::LShr | Opcode::AShr | Opcode::ICmp
                | Opcode::Select | Opcode::Trunc | Opcode::ZExt | Opcode::SExt
        )
}

fn read_merge(func: &Function, block: BlockId, preds: &[BlockId], dom: &DomTree) -> Option<Merge> {
    let last = func.blocks[block.index()].last_inst;
    let insts: Vec<InstId> = func.block_insts(block).take_while(|&id| id != last).collect();
    let (phis, body): (Vec<_>, Vec<_>) =
        insts.into_iter().partition(|id| func.insts[id.index()].op == Opcode::Phi);
    let returns = |pred: BlockId| dom.dominates(block, pred);
    let is_loop = preds.iter().any(|&pred| returns(pred));
    let mut routes: Vec<(BlockId, Vec<BlockId>)> = Vec::new();
    let mut known = 0;
    for &pred in preds.iter().filter(|&&pred| !returns(pred)) {
        match known_target(func, block, &phis, pred) {
            Some(target) => {
                known += 1;
                match routes.iter_mut().find(|route| route.0 == target) {
                    Some(route) => route.1.push(pred),
                    None => routes.push((target, vec![pred])),
                }
            }
            None if is_loop => return None,
            None => {}
        }
    }
    if routes.is_empty() || (is_loop && routes.len() > 1) {
        return None;
    }
    Some(Merge { block, phis, body, routes, decides_all: known == preds.len() })
}

/// Where `block` goes when it is entered from `pred`.
fn known_target(func: &Function, block: BlockId, phis: &[InstId], pred: BlockId) -> Option<BlockId> {
    let leaving = func.insts[func.blocks[pred.index()].last_inst.index()];
    let mut edges = 0;
    func.for_each_terminator_succ(&leaving, |to| edges += usize::from(to == block));
    if edges != 1 || !matches!(leaving.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
        return None;
    }
    if phis.iter().any(|&phi| match incoming(func, phi, pred) {
        Some(value) => defining_block(func, value) == Some(block),
        None => true,
    }) {
        return None;
    }
    let branch = func.insts[func.blocks[block.index()].last_inst.index()];
    let words = func.inst_raw_operands(&branch);
    let tested = ValueId::new(*words.first()?);
    let (answer, _) = const_along_pred_with_term(func, block, pred, Some(&leaving), tested, 0)?;
    let target = if branch.op == Opcode::Branch {
        BlockId::new(*words.get(if answer & 1 == 1 { 1 } else { 2 })?)
    } else {
        let cases = &func.aux_switches.get(branch.aux as usize)?.cases;
        let case = cases.iter().find_map(|&(key, to)| (key == answer).then_some(to));
        case.unwrap_or(BlockId::new(*words.get(1)?))
    };
    (target != block && target.index() != 0 && !block_has_eh_pad(func, target)).then_some(target)
}

fn incoming(func: &Function, phi: InstId, pred: BlockId) -> Option<ValueId> {
    let mut found = None;
    func.for_each_phi_incoming(&func.insts[phi.index()], |from, value| {
        if from == pred {
            found = Some(value);
        }
    });
    found
}

fn defining_block(func: &Function, value: ValueId) -> Option<BlockId> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.inst_links.get(meta.def as usize).map(|link| link.block)
}

/// The operations later code still needs, in order, unless copying them costs too much.
fn worth_copying(func: &Function, merge: &Merge, joiner: &Joiner) -> Option<Vec<InstId>> {
    let mut needed = Vec::new();
    let mut cost = 0;
    for &id in merge.body.iter().rev() {
        let inst = func.insts[id.index()];
        let feeds_copy = needed.iter().any(|&user: &InstId| {
            let mut reads = false;
            for_each_inst_value_use(func, &func.insts[user.index()], |value| reads |= value == inst.result);
            reads
        });
        if feeds_copy || joiner.is_used_outside(func, inst.result, merge.block) {
            needed.push(id);
            cost += usize::from(!is_constant(inst.op));
        }
    }
    needed.reverse();
    let allowed = if !merge.decides_all {
        MAX_COPIES
    } else if merge.routes.len() == 1 {
        MAX_BODY
    } else {
        MAX_COPIES.max((merge.body.len() + 1) / merge.routes.len())
    };
    (cost <= allowed).then_some(needed)
}

fn reroute(func: &mut Function, merge: &Merge, copied: &[InstId], joiner: &mut Joiner) {
    let block = merge.block;
    let mut copies: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::new();
    for (target, preds) in &merge.routes {
        let detour = func.create_block();
        let mut renamed = FxHashMap::default();
        for &phi in &merge.phis {
            let result = func.insts[phi.index()].result;
            let edges: Vec<(BlockId, ValueId)> = preds
                .iter()
                .filter_map(|&pred| Some((pred, incoming(func, phi, pred)?)))
                .collect();
            let first = edges[0].1;
            let value = if edges.iter().all(|edge| edge.1 == first) {
                first
            } else {
                joiner.add_phi(func, detour, result, &edges)
            };
            renamed.insert(result, value);
        }
        for &id in copied {
            let mut inst = func.insts[id.index()];
            let original = inst.result;
            if !is_constant(inst.op) {
                let words = func.inst_raw_operands(&inst).to_vec();
                (inst.ops_start, inst.ops_len) = func.push_operands(&words);
            }
            let ty = func.value_type(original).expect("a plain operation has a result");
            inst.result = func.alloc_value(u32::MAX, ty, func.values[original.index()].flags);
            let copy = func.append_inst(detour, inst);
            func.values[inst.result.index()].def = copy.raw();
            let mut reads = Vec::new();
            for_each_inst_value_use(func, &inst, |value| reads.push(value));
            for read in reads {
                if let Some(&value) = renamed.get(&read) {
                    replace_use_in_inst(func, copy, read, value);
                }
            }
            joiner.note_uses(func, copy);
            renamed.insert(original, inst.result);
        }
        let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
        let result = ValueId::INVALID;
        func.append_inst(
            detour,
            Inst { op: Opcode::Jump, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0 },
        );
        for &pred in preds {
            replace_terminator_target(func, pred, block, detour);
            remove_phi_incoming(func, block, pred);
        }
        move_counts(func, preds, block, detour, *target);
        joiner.add_block(detour, preds, *target, block);
        extend_phis(func, *target, block, detour, &renamed, joiner);
        copies.push((detour, renamed));
    }
    let is_gone = joiner.preds(block).is_empty();
    let results: Vec<ValueId> =
        merge.phis.iter().chain(copied).map(|id| func.insts[id.index()].result).collect();
    if is_gone {
        remove_block(func, block, joiner);
    }
    for value in results {
        let mut sources: Vec<(BlockId, ValueId)> =
            copies.iter().filter_map(|(at, names)| Some((*at, *names.get(&value)?))).collect();
        if !is_gone {
            sources.push((block, value));
        }
        joiner.rejoin(func, value, block, &sources);
    }
}

/// Gives the phis of `target` a value for the edge from `detour`.
fn extend_phis(
    func: &mut Function,
    target: BlockId,
    block: BlockId,
    detour: BlockId,
    renamed: &FxHashMap<ValueId, ValueId>,
    joiner: &mut Joiner,
) {
    let phis: Vec<InstId> =
        func.block_insts(target).take_while(|id| func.insts[id.index()].op == Opcode::Phi).collect();
    for phi in phis {
        let value = incoming(func, phi, block).expect("a phi covers every edge");
        let value = renamed.get(&value).copied().unwrap_or(value);
        let mut words = func.inst_raw_operands(&func.insts[phi.index()]).to_vec();
        words.extend([detour.raw(), value.raw()]);
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi.index()].ops_start = ops_start;
        func.insts[phi.index()].ops_len = ops_len;
        joiner.note_uses(func, phi);
    }
}

fn remove_block(func: &mut Function, block: BlockId, joiner: &mut Joiner) {
    let leaving = func.insts[func.blocks[block.index()].last_inst.index()];
    for to in func.terminator_succs(&leaving) {
        remove_phi_incoming(func, to, block);
        joiner.remove_edge(block, to);
    }
    let insts: Vec<InstId> = func.block_insts(block).collect();
    batch_unlink_insts_clean(func, &insts);
    func.branch_weights.retain(|&(at, ..)| at != block);
    func.append_inst(
        block,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
}

/// Moves the profile's counts along with the edges.
fn move_counts(func: &mut Function, preds: &[BlockId], block: BlockId, detour: BlockId, target: BlockId) {
    if !func.has_pgo_profile() {
        return;
    }
    let mut moved = 0u64;
    for &pred in preds {
        let Some(count) = func.pgo_edge_count(pred, block) else { continue };
        func.pgo_edge_counts.retain(|&(from, to, _)| (from, to) != (pred, block));
        func.set_pgo_edge_count(pred, detour, count);
        moved = moved.saturating_add(count);
    }
    func.set_pgo_block_count(detour, moved);
    func.set_pgo_edge_count(detour, target, moved);
    if let Some(count) = func.pgo_block_count(block) {
        func.set_pgo_block_count(block, count.saturating_sub(moved));
    }
    if let Some(count) = func.pgo_edge_count(block, target) {
        func.set_pgo_edge_count(block, target, count.saturating_sub(moved));
    }
}

#[cfg(test)]
#[path = "known_branch_tests.rs"]
mod tests;
