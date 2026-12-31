//! Forgets that code is unlikely once every run reaches it.
//!
//! `iter.skip(1)` hints that skipping is unlikely, as only the first step does it. When that first
//! step is moved in front of the loop, its branch is decided and the unlikely block is on the way
//! to everything after it. If the block kept its mark, all of that would count as cold, and the
//! inliner would hand the mark on to the callers.
//!
//! A block shows this by leading to cold code alone when it did not before.

use wz_ir::{BlockId, Function, Opcode};

use crate::analysis::CfgInfo;

/// Which blocks could only go on to cold code when the function was looked at last.
pub(super) struct Hints {
    bound: Vec<bool>,
}

impl Hints {
    pub(super) fn watch(func: &Function) -> Self {
        let has_hints = func.blocks.iter().any(|block| block.cold);
        Self { bound: if has_hints { bound_for_cold(func) } else { Vec::new() } }
    }

    /// Removes the marks that the changes since the last look disprove. The blocks must still have
    /// their numbers.
    pub(super) fn settle(&mut self, func: &mut Function) {
        if self.bound.is_empty() {
            return;
        }
        let bound = bound_for_cold(func);
        let decided: Vec<usize> = (0..self.bound.len())
            .filter(|&index| bound[index] && !self.bound[index] && !func.blocks[index].cold)
            .collect();
        if decided.is_empty() {
            self.bound = bound;
            return;
        }
        let cfg = CfgInfo::compute(func);
        let mut seen = vec![false; bound.len()];
        let mut open: Vec<BlockId> = decided
            .into_iter()
            .map(BlockId::from_usize)
            .filter(|&block| cfg.is_reachable(block))
            .flat_map(|block| cfg.succs(block).iter().copied())
            .collect();
        while let Some(block) = open.pop() {
            let index = block.index();
            if !bound[index] || std::mem::replace(&mut seen[index], true) || gives_up(func, block) {
                continue;
            }
            func.blocks[index].cold = false;
            open.extend(successors(func, block));
        }
        self.bound = bound_for_cold(func);
    }
}

fn terminator(func: &Function, block: BlockId) -> Option<Opcode> {
    func.insts.get(func.blocks[block.index()].last_inst.index()).map(|inst| inst.op)
}

/// Whether `block` ends the run or is entered by unwinding, which is cold without any hint.
fn gives_up(func: &Function, block: BlockId) -> bool {
    matches!(terminator(func, block), None | Some(Opcode::Unreachable | Opcode::Trap | Opcode::Resume))
        || func.block_insts(block).any(|inst| func.insts[inst.index()].op.is_eh_pad())
}

fn successors(func: &Function, block: BlockId) -> Vec<BlockId> {
    let last = func.blocks[block.index()].last_inst;
    func.insts.get(last.index()).map_or_else(Vec::new, |inst| func.terminator_succs(inst))
}

/// The blocks that are cold, end the run, or only lead to such blocks.
fn bound_for_cold(func: &Function) -> Vec<bool> {
    let count = func.blocks.len();
    let next: Vec<Vec<BlockId>> = (0..count).map(|index| successors(func, BlockId::from_usize(index))).collect();
    let mut previous = vec![Vec::new(); count];
    let mut open_ways: Vec<usize> = vec![0; count];
    for (index, targets) in next.iter().enumerate() {
        open_ways[index] = targets.len();
        for target in targets {
            previous[target.index()].push(index);
        }
    }
    let mut bound: Vec<bool> = (0..count)
        .map(|index| func.blocks[index].cold || gives_up(func, BlockId::from_usize(index)))
        .collect();
    let mut open: Vec<usize> = (0..count).filter(|&index| bound[index]).collect();
    while let Some(index) = open.pop() {
        for &before in &previous[index] {
            open_ways[before] -= 1;
            if open_ways[before] == 0 && !bound[before] {
                bound[before] = true;
                open.push(before);
            }
        }
    }
    bound
}

#[cfg(test)]
#[path = "disproved_hints_tests.rs"]
mod tests;
