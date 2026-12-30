//! The size up to which a function is worth copying into more than one caller.

use wz_ir::{Function, Inst, Linkage, Module, ValueId};

use super::{call_arg_operands, const_int_of, count_cost_insts};
use crate::analysis::{Tier, ptr_base_slot};
use crate::passes::const_specialize::fold_constant_params;
use crate::pipeline::OptPipelineConfig;

const MAX_INSTS: usize = 60;
const INST_COST: usize = 5;
const CALL_COST: usize = 25;
const COST_LIMIT: usize = 225;
const HOT_COST_LIMIT: usize = 340;
const INLINE_HINT_BONUS: usize = 100;
/// The loads and stores a stack slot saves once no call takes its address.
const LOCAL_SLOT_BONUS: usize = 40;

pub(super) struct Site<'a> {
    pub caller: &'a Function,
    pub call: &'a Inst,
    pub callee: &'a Function,
    pub callers: usize,
    pub tier: Tier,
}

/// Whether each of several callers would get its own copy of a large function. The blocks a call
/// rarely reaches count as well, as every copy carries them.
pub(super) fn is_too_large(site: &Site<'_>, module: &Module, cfg: &OptPipelineConfig) -> bool {
    let callee = site.callee;
    let moves = site.callers <= 1 && matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private);
    if moves || site.tier == Tier::Cold {
        return false;
    }
    let (insts, _, calls) = count_cost_insts(callee, false, None);
    if insts > MAX_INSTS {
        return true;
    }
    let limit = cost_limit(site);
    if cost(insts, calls) <= limit {
        return false;
    }
    let consts = constant_args(site);
    if consts.is_empty() {
        return true;
    }
    fold_constant_params(callee, &consts, module, cfg).is_ok_and(|folded| {
        let (insts, _, calls) = count_cost_insts(&folded, false, None);
        cost(insts, calls) > limit
    })
}

fn cost(insts: usize, calls: u32) -> usize {
    insts * INST_COST + calls as usize * CALL_COST
}

/// What the callee may cost, the call it replaces included.
fn cost_limit(site: &Site<'_>) -> usize {
    let args = call_arg_operands(site.caller, site.call);
    let slots = args.iter().filter(|&&arg| ptr_base_slot(site.caller, ValueId::new(arg)).is_some()).count();
    let limit = if site.tier == Tier::Hot { HOT_COST_LIMIT } else { COST_LIMIT };
    let hint = if site.callee.meta.inline_hint { INLINE_HINT_BONUS } else { 0 };
    limit + hint + cost(args.len(), 1) + slots * LOCAL_SLOT_BONUS
}

fn constant_args(site: &Site<'_>) -> Vec<(usize, u128)> {
    call_arg_operands(site.caller, site.call)
        .iter()
        .enumerate()
        .filter(|&(index, _)| site.callee.sig.params.get(index).is_some_and(|ty| ty.is_int()))
        .filter_map(|(index, &arg)| Some((index, const_int_of(site.caller, ValueId::new(arg))?.0)))
        .collect()
}

#[cfg(test)]
#[path = "shared_size_tests.rs"]
mod tests;
