//! Recognizes `x.cmp(&1)` after its first test, `x < 1`, became `x == 0`.

use wz_ir::{Function, ICmpPred, Inst, Opcode, ValueId};

use super::util::{const_int_of, mask_bits};

/// The `x` and the `1` of `ordering` when it is `x.cmp(&1)` of an unsigned `x`, as -1, 0 or 1.
pub(crate) fn order_against_one(func: &Function, ordering: ValueId) -> Option<(ValueId, ValueId)> {
    let choice = defining(func, ordering, Opcode::Select)?;
    let &[is_less, first, second] = func.inst_raw_operands(choice) else { return None };
    let (x, _, pred) = compare_with(func, ValueId::new(is_less), 0)?;
    let (less, rest) = match pred {
        ICmpPred::Eq => (first, second),
        ICmpPred::Ne => (second, first),
        _ => return None,
    };
    let (less, bits) = const_int_of(func, ValueId::new(less))?;
    if less != mask_bits(u128::MAX, bits) || bits < 2 {
        return None;
    }
    let widened = defining(func, ValueId::new(rest), Opcode::ZExt)?;
    let differs = ValueId::new(*func.inst_raw_operands(widened).first()?);
    let (same, one, pred) = compare_with(func, differs, 1)?;
    (same == x && matches!(pred, ICmpPred::Ne | ICmpPred::Ugt)).then_some((x, one))
}

/// What `compare` tests against the constant `wanted`, on its right side.
fn compare_with(func: &Function, compare: ValueId, wanted: u128) -> Option<(ValueId, ValueId, ICmpPred)> {
    let inst = defining(func, compare, Opcode::ICmp)?;
    let &[left, right] = func.inst_raw_operands(inst) else { return None };
    let (value, _) = const_int_of(func, ValueId::new(right))?;
    (value == wanted).then_some((ValueId::new(left), ValueId::new(right), ICmpPred::from_u16(inst.aux)?))
}

fn defining(func: &Function, value: ValueId, op: Opcode) -> Option<&Inst> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).filter(|inst| inst.op == op)
}

#[cfg(test)]
mod tests {
    use wz_ir::{FuncId, InterpConfig, InterpValue, Interpreter, Module, parse_module, verify_module};
    use wz_target::OptLevel;

    use super::*;
    use crate::passes::DseAdcePass;
    use crate::passes::instcombine::InstCombinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn an_ordering_against_one_is_tested_with_one_compare() {
        for (test, choice) in [("eq", "%m, %w"), ("ne", "%w, %m")] {
            for pred in ["eq", "ne", "slt", "sle", "sgt", "sge"] {
                let source = format!(
                    "target = \"aarch64-apple-darwin\"\nfunc @f(%x: i8) -> i1 {{\nbb0:
  %z: i8 = const.i8 0
  %o: i8 = const.i8 1
  %m: i8 = const.i8 255
  %l: i1 = icmp.{test} %x, %z
  %d: i1 = icmp.ne %x, %o
  %w: i8 = zext %d
  %s: i8 = select %l, {choice}
  %e: i64 = sext %s
  %n: i64 = const.i64 0
  %r: i1 = icmp.{pred} %e, %n
  ret %r
}}"
                );
                let original = parse_module(&source).unwrap();
                let mut module = original.clone();
                let mut pipe =
                    OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, module.target));
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(DseAdcePass);
                pipe.run_module(&mut module, None).unwrap();
                verify_module(&module).unwrap();
                let result = |module: &Module, x: u128| {
                    let mut run = Interpreter::new(module, InterpConfig::default());
                    run.run(FuncId::new(0), &[InterpValue::int(x, 8)]).unwrap().status
                };
                for x in 0..256 {
                    assert_eq!(result(&original, x), result(&module, x), "{x} {pred}\n{source}");
                }
                let func = module.defined_func(FuncId::new(0)).unwrap();
                let count = |op| {
                    let block = func.block_insts(wz_ir::BlockId::new(0));
                    block.filter(|at| func.insts[at.index()].op == op).count()
                };
                assert_eq!((count(Opcode::Select), count(Opcode::ICmp)), (0, 1), "{pred}");
            }
        }
    }
}
