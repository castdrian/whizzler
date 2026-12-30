//! The size up to which a function is worth copying into more than one caller.

use wz_ir::{Function, Linkage};

use crate::analysis::Tier;

const MAX_INSTS: usize = 60;

/// Whether each of several callers would get its own copy of a large function. The blocks a call
/// rarely reaches count as well, as every copy carries them.
pub(super) fn is_too_large(callee: &Function, callers: usize, insts: usize, site: Tier) -> bool {
    let stays = callers > 1 || !matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private);
    stays && insts > MAX_INSTS && site != Tier::Cold
}

#[cfg(test)]
#[path = "shared_size_tests.rs"]
mod tests;
