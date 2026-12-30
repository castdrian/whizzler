//! Compares a value itself instead of its product with a constant.
//!
//! Freeing a buffer asks whether `capacity * size` stays below some limit. When the product can't
//! wrap, that is a question about the capacity alone, and the product and the limit need no
//! registers.

use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::OptLevel;

use super::util::const_int_of;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

pub(crate) struct CompareScaledPass;

impl FunctionPass for CompareScaledPass {
    fn name(&self) -> &'static str {
        "compare-scaled"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level == OptLevel::None {
            return Ok(PreservedAnalyses::ALL);
        }
        let compares: Vec<InstId> = (0..func.blocks.len())
            .flat_map(|block| func.block_insts(BlockId::from_usize(block)))
            .filter(|at| func.insts[at.index()].op == Opcode::ICmp)
            .collect();
        let mut changed = false;
        for at in compares {
            if let Some((value, ty, pred, limit)) = unscaled(func, at) {
                compare_with(func, at, value, ty, pred, limit);
                changed = true;
            }
        }
        Ok(if changed { PreservedAnalyses::CFG } else { PreservedAnalyses::ALL })
    }
}

/// The compare of an unscaled value that `at` comes down to.
fn unscaled(func: &Function, at: InstId) -> Option<(ValueId, TypeId, ICmpPred, u128)> {
    let inst = &func.insts[at.index()];
    let &[left, right] = func.inst_raw_operands(inst) else { return None };
    let (left, right) = (ValueId::new(left), ValueId::new(right));
    let pred = ICmpPred::from_u16(inst.aux)?;
    let (product, limit, pred) = match (const_int_of(func, left), const_int_of(func, right)) {
        (None, Some((limit, _))) => (left, limit, pred),
        (Some((limit, _)), None) => (right, limit, mirrored(pred)?),
        _ => return None,
    };
    let (value, scale) = scaled_value(func, product)?;
    let ty = func.value_type(value)?;
    let (pred, limit) = match pred {
        ICmpPred::Ult | ICmpPred::Uge => (pred, limit.div_ceil(scale)),
        ICmpPred::Ule | ICmpPred::Ugt => (pred, limit / scale),
        ICmpPred::Eq | ICmpPred::Ne if limit % scale == 0 => (pred, limit / scale),
        _ => return None,
    };
    Some((value, ty, pred, limit))
}

/// The value and the constant of a product that can't wrap.
fn scaled_value(func: &Function, product: ValueId) -> Option<(ValueId, u128)> {
    let meta = func.value_meta(product)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || !matches!(meta.ty, TypeId::I32 | TypeId::I64) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if !inst.flags.contains(InstFlags::NUW) {
        return None;
    }
    let &[left, right] = func.inst_raw_operands(inst) else { return None };
    let (left, right) = (ValueId::new(left), ValueId::new(right));
    let constant = |value| const_int_of(func, value);
    match inst.op {
        Opcode::Shl => {
            let (by, bits) = constant(right)?;
            (by < u128::from(bits) && constant(left).is_none()).then(|| (left, 1 << by))
        }
        Opcode::Mul => match (constant(left), constant(right)) {
            (None, Some((scale, _))) if scale > 0 => Some((left, scale)),
            (Some((scale, _)), None) if scale > 0 => Some((right, scale)),
            _ => None,
        },
        _ => None,
    }
}

fn mirrored(pred: ICmpPred) -> Option<ICmpPred> {
    Some(match pred {
        ICmpPred::Eq | ICmpPred::Ne => pred,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        _ => return None,
    })
}

fn compare_with(
    func: &mut Function,
    at: InstId,
    value: ValueId,
    ty: TypeId,
    pred: ICmpPred,
    limit: u128,
) {
    let constant = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(limit));
    let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::CONST);
    func.insert_inst_before(
        at,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: constant,
            ops_len: 0,
            result,
        },
    );
    let (ops_start, _) = func.push_operands(&[value.raw(), result.raw()]);
    let compare = &mut func.insts[at.index()];
    compare.ops_start = ops_start;
    compare.aux = pred as u16;
}

#[cfg(test)]
#[path = "compare_scaled_tests.rs"]
mod tests;
