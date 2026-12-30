//! Variants of an enum whose tag hides behind the capacity of a vector or a string.
//!
//! A capacity never has its sign bit set, so such an enum stores the number of a variant without
//! data as `sign bit + number`. Reading the variant gives `select(x <s 0, x - sign, other)`, and
//! asking which one it is needs no select: a capacity minus the sign bit is larger than any number.
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, ValueFlags, ValueId};

use super::util::{const_int_of, mask_bits};

/// How `select(x <s 0, number, other)` came about.
#[derive(Clone, Copy)]
struct Variant {
    /// The tag `x` itself.
    tag: ValueId,
    /// The comparison `x <s 0`, or its opposite when `is_other` is set.
    condition: ValueId,
    is_other: bool,
    /// `x - sign`, which wraps for the variant with data.
    number: ValueId,
    /// The variant with data.
    other: u128,
    bits: u8,
}

fn defining(func: &Function, value: ValueId) -> Option<&Inst> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize)
}

fn constant(func: &Function, value: ValueId, bits: u8) -> Option<u128> {
    const_int_of(func, value).map(|(value, _)| mask_bits(value, bits))
}

fn operands(func: &Function, inst: &Inst) -> [ValueId; 3] {
    let raw = func.inst_raw_operands(inst);
    [0, 1, 2].map(|at| raw.get(at).map_or(ValueId::INVALID, |&v| ValueId::new(v)))
}

fn variant(func: &Function, value: ValueId) -> Option<Variant> {
    let select = defining(func, value).filter(|inst| inst.op == Opcode::Select)?;
    let bits = func.value_type(value)?.int_bits().filter(|&bits| bits <= 64)?;
    let sign = 1u128 << (bits - 1);
    let [condition, on_true, on_false] = operands(func, select);
    let compare = defining(func, condition).filter(|inst| inst.op == Opcode::ICmp)?;
    let [tag, bound, _] = operands(func, compare);
    let bound = constant(func, bound, bits)?;
    let is_other = match (ICmpPred::from_u16(compare.aux)?, bound) {
        (ICmpPred::Slt, 0) => false,
        (ICmpPred::Uge, bound) if bound == sign => false,
        (ICmpPred::Ugt, bound) if bound == sign - 1 => false,
        (ICmpPred::Sge, 0) => true,
        (ICmpPred::Sgt, bound) if bound == mask_bits(u128::MAX, bits) => true,
        (ICmpPred::Ult, bound) if bound == sign => true,
        (ICmpPred::Ule, bound) if bound == sign - 1 => true,
        _ => return None,
    };
    let (number, other) = if is_other { (on_false, on_true) } else { (on_true, on_false) };
    let offset = defining(func, number)?;
    let [from, by, _] = operands(func, offset);
    let moves_sign = matches!(offset.op, Opcode::Add | Opcode::Sub | Opcode::Xor)
        && offset.flags == InstFlags::NONE
        && from == tag
        && constant(func, by, bits) == Some(sign);
    let other = constant(func, other, bits).filter(|&other| other < sign)?;
    (moves_sign && func.value_type(tag) == func.value_type(value))
        .then_some(Variant { tag, condition, is_other, number, other, bits })
}

/// The highest number of a variant without data, if the tag cannot hold another value.
fn highest_number(func: &Function, variant: &Variant) -> Option<u128> {
    func.value_range(variant.tag)?.hi.checked_sub(1 << (variant.bits - 1))
}

/// What a comparison of a variant with a constant amounts to.
#[derive(Debug, PartialEq)]
pub(super) enum Question {
    /// The same comparison of the plain number.
    Number(ValueId),
    /// A comparison that exists already.
    Is(ValueId),
    /// The opposite of a comparison that exists already.
    IsNot(ValueId),
}

/// Simplifies `variant <pred> to`; `holds` evaluates the comparison for two constants.
pub(super) fn compare(
    func: &Function,
    value: ValueId,
    to: u128,
    holds: impl Fn(u128, u128) -> bool,
    is_equality: bool,
) -> Option<Question> {
    let variant = variant(func, value)?;
    let sign = 1u128 << (variant.bits - 1);
    let to = mask_bits(to, variant.bits);
    if to >= sign {
        return None;
    }
    if holds(variant.other, to) == holds(sign, to) {
        return Some(Question::Number(variant.number));
    }
    if !is_equality || highest_number(func, &variant)? >= to {
        return None;
    }
    let asks_for_other = holds(variant.other, to);
    Some(if asks_for_other == variant.is_other {
        Question::Is(variant.condition)
    } else {
        Question::IsNot(variant.condition)
    })
}

/// Lets each `switch` over a variant look at the plain number, with the variant with data as the
/// default.
pub(super) fn switch_on_numbers(func: &mut Function) -> bool {
    let mut changed = false;
    for block in (0..func.blocks.len()).map(BlockId::from_usize) {
        let last = func.blocks[block.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::Switch {
            changed |= switch_on_number(func, last);
        }
    }
    changed
}

fn switch_on_number(func: &mut Function, switch: InstId) -> bool {
    let inst = func.insts[switch.index()];
    let raw = func.inst_raw_operands(&inst);
    let (value, default) = (ValueId::new(raw[0]), BlockId::new(raw[1]));
    let Some(variant) = variant(func, value) else {
        return false;
    };
    let cases = &func.aux_switches[inst.aux as usize].cases;
    let target = |number: u128| cases.iter().find(|&&(key, _)| key == number).map_or(default, |&(_, to)| to);
    let other = target(variant.other);
    if cases.iter().any(|&(key, _)| key >> (variant.bits - 1) != 0) {
        return false;
    }
    let numbers = if other == default || is_unreachable(func, default) {
        cases.iter().copied().filter(|&(key, _)| key != variant.other).collect::<Vec<_>>()
    } else if let Some(highest) = highest_number(func, &variant).filter(|&highest| {
        highest < 64 && cases.iter().all(|&(key, _)| key <= highest || key == variant.other)
    }) {
        (0..=highest).map(|number| (number, target(number))).collect()
    } else {
        return false;
    };
    let keeps_default = other == default || numbers.iter().any(|&(_, to)| to == default);
    if !keeps_default && starts_with_phi(func, default) {
        return false;
    }
    let numbers = numbers.into_iter().filter(|&(_, to)| to != other).collect();
    func.aux_switches[inst.aux as usize].cases = numbers;
    let (ops_start, ops_len) = func.push_operands(&[variant.number.raw(), other.raw()]);
    let inst = &mut func.insts[switch.index()];
    (inst.ops_start, inst.ops_len) = (ops_start, ops_len);
    true
}

fn is_unreachable(func: &Function, block: BlockId) -> bool {
    let first = func.blocks[block.index()].first_inst;
    first.is_valid() && func.insts[first.index()].op == Opcode::Unreachable
}

fn starts_with_phi(func: &Function, block: BlockId) -> bool {
    let first = func.blocks[block.index()].first_inst;
    first.is_valid() && func.insts[first.index()].op == Opcode::Phi
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        FuncId, InterpConfig, InterpValue, Interpreter, Module, ModuleBuilder, TypeId, ValueRange, parse_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use crate::passes::{CfgSimplifyPass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    use super::*;

    const SIGN: u128 = 1 << 63;
    const DATA: u128 = 5;

    /// Builds `body` with the variant of a tag in `0..=sign + 4`, optimises it and returns the
    /// kinds of instructions left.
    fn optimised(body: impl Fn(&mut wz_ir::FunctionBuilder<'_>, ValueId)) -> Vec<Opcode> {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("variant", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let tag = fb.param(0);
        fb.set_value_range(tag, ValueRange::new(0, SIGN + 4));
        let sign = fb.const_int(TypeId::I64, SIGN);
        let zero = fb.const_int(TypeId::I64, 0);
        let data = fb.const_int(TypeId::I64, DATA);
        let is_number = fb.icmp(ICmpPred::Slt, tag, zero);
        let number = fb.binop(Opcode::Sub, InstFlags::NONE, tag, sign);
        let variant = fb.select(is_number, number, data);
        body(&mut fb, variant);
        fb.finish();
        let mut module = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();
        let func = module.defined_func(id).unwrap();
        (0..func.blocks.len())
            .flat_map(|b| func.block_insts(BlockId::from_usize(b)))
            .map(|inst| func.insts[inst.index()].op)
            .collect()
    }

    #[test]
    fn a_number_that_must_not_wrap_is_only_read_as_a_number() {
        let compare = "  %three: i64 = const.i64 3
  %small: i1 = icmp.ult %v, %three
  %r: i64 = zext %small
  ret %r";
        let switch = "  switch %v, default bb3 [0 -> bb1, 1 -> bb2]
bb1:
  ret %zero
bb2:
  ret %five
bb3:
  ret %x";
        for offset in ["sub.nuw", "sub.nsw", "add.nsw"] {
            for tail in [compare, switch] {
                let source = format!(
                    "target = \"aarch64-apple-darwin\"
func @f(%x: i64) -> i64 {{
bb0:
  %sign: i64 = const.i64 0x8000000000000000
  %zero: i64 = const.i64 0
  %five: i64 = const.i64 5
  %is_number: i1 = icmp.slt %x, %zero
  %n: i64 = {offset} %x, %sign
  %v: i64 = select %is_number, %n, %five
{tail}
}}"
                );
                let original = parse_module(&source).unwrap();
                let mut module = original.clone();
                let config = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
                let mut pipe = OptPipeline::empty(config);
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(CfgSimplifyPass);
                pipe.run_module(&mut module, None).unwrap();
                for x in [0, 7, u128::from(u64::MAX >> 1)] {
                    let result = |module: &Module| {
                        let mut run = Interpreter::new(module, InterpConfig::default());
                        run.run(FuncId::new(0), &[InterpValue::int(x, 64)]).map(|end| end.status)
                    };
                    let (before, after) = (result(&original), result(&module));
                    assert_eq!(format!("{before:?}"), format!("{after:?}"), "{x} {source}");
                }
            }
        }
    }

    fn question(pred: ICmpPred, to: u128) -> Vec<Opcode> {
        optimised(|fb, variant| {
            let to = fb.const_int(TypeId::I64, to);
            let holds = fb.icmp(pred, variant, to);
            let holds = fb.cast(Opcode::ZExt, holds, TypeId::I64);
            fb.ret(&[holds]);
        })
    }

    #[test]
    fn asking_for_a_variant_needs_no_select() {
        for (pred, to) in [(ICmpPred::Eq, 3), (ICmpPred::Ne, 0), (ICmpPred::Ule, 2), (ICmpPred::Ugt, 1)] {
            let ops = question(pred, to);
            assert!(!ops.contains(&Opcode::Select) && ops.contains(&Opcode::Sub), "{pred:?} {to} {ops:?}");
        }
    }

    #[test]
    fn asking_for_the_variant_with_data_looks_at_the_sign() {
        for pred in [ICmpPred::Eq, ICmpPred::Ne] {
            let ops = question(pred, DATA);
            assert!(!ops.contains(&Opcode::Select) && !ops.contains(&Opcode::Sub), "{pred:?} {ops:?}");
        }
    }

    #[test]
    fn a_match_on_variants_needs_no_select() {
        let ops = optimised(|fb, variant| {
            let arms = [0, 1, 2, 3, DATA].map(|key| (key, fb.create_block()));
            let rest = fb.create_block();
            fb.switch(variant, rest, arms.to_vec());
            for (key, block) in arms.into_iter().chain([(9, rest)]) {
                fb.switch_to_block(block);
                let result = fb.const_int(TypeId::I64, key * key + 40);
                fb.ret(&[result]);
            }
        });
        assert!(ops.contains(&Opcode::Switch) && !ops.contains(&Opcode::Select), "{ops:?}");
    }
}
