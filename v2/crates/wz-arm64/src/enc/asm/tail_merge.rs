use std::collections::hash_map::Entry;
use std::hash::BuildHasher;

use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    Assembler, BranchKind, Item, Label, RET_WORD, drain_anchors_to, is_brk_word, is_udf_word,
    word_reads_nzcv, word_writes_nzcv,
};
use crate::enc::regs::Size;
use crate::enc::reloc::RelocKind;

const MAX_TAIL: usize = 32;
/// The kind of branch in [`Key::Branch`] that reads the flags.
const CONDITIONAL: u8 = 1;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Word(u32),
    Jump {
        position: usize,
    },
    Branch {
        test: (u8, bool, u8, u8),
        position: usize,
    },
    Reloc {
        word: u32,
        kind: RelocKind,
        symbol: u32,
        addend: i64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Heat {
    Loop,
    Straight,
    Cold,
    /// Runs with another frame than most blocks, so it shares nothing.
    Apart,
}

/// Labels that limit what blocks may share.
#[derive(Default)]
pub struct Limits {
    /// Bound around calls with an unwind entry, and the label of the code that the unwinder enters.
    /// Only equal ones are shared.
    pub unwinds: Vec<(Label, Label, u32)>,
    /// Where a block takes the frame down without returning: nothing after it is shared.
    pub frame_exits: Vec<Label>,
    /// Where epilogues with their own unwind entry start. They are only shared whole.
    pub epilogues: Vec<Label>,
    /// Bound after calls that never return and have no trap behind them.
    pub dead_ends: Vec<Label>,
    /// Entered by the unwinder.
    pub landing_pads: Vec<Label>,
}

/// Marks the first instruction of an epilogue that is only shared whole, and the ones after it.
const EPILOGUE: u32 = u32::MAX - 1;
const IN_EPILOGUE: u32 = u32::MAX;

struct Tail {
    heat: Heat,
    falls_through: bool,
    trailing_trap: Option<usize>,
    items: Vec<(usize, Key, u32)>,
}

impl Tail {
    fn emitted_len(&self, depth: usize) -> usize {
        depth - usize::from(self.falls_through) + usize::from(self.trailing_trap.is_some())
    }

    fn jumps_or_returns(&self) -> bool {
        matches!(self.items[0].1, Key::Jump { .. } | Key::Word(RET_WORD))
    }
}

#[derive(Default)]
struct Plan {
    dropped: Vec<usize>,
    jump_at: Vec<(usize, usize)>,
}

impl Assembler {
    /// Emits instruction sequences that several blocks end in once. Returns the epilogues in
    /// `limits` that went away.
    pub fn merge_tails<S: BuildHasher>(
        &mut self,
        blocks: &[(Label, Heat)],
        entry: Label,
        limits: &Limits,
        noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
    ) -> Vec<Label> {
        let tails = self.collect_tails(blocks, entry, limits, noreturn_syms);
        let mut plan = Plan::default();
        merge_group(&tails, (0..tails.len()).collect(), 0, &mut plan);
        if plan.dropped.is_empty() {
            return Vec::new();
        }
        let gone = self.unshared_epilogues(&plan, limits);
        self.apply(&plan);
        gone
    }

    /// Drops the labels in `labels` whose call was replaced with a jump to another one.
    pub fn retain_after_calls(&self, labels: &mut Vec<Label>) {
        if labels.is_empty() {
            return;
        }
        let mut after_calls: FxHashSet<Label> = FxHashSet::default();
        let mut follows_call = false;
        for item in &self.items {
            match item {
                Item::Bind(label) if follows_call => {
                    after_calls.insert(*label);
                }
                Item::Bind(_) => {}
                _ => follows_call = is_call(item),
            }
        }
        labels.retain(|label| after_calls.contains(label));
    }

    /// The epilogues that `plan` replaces with a jump to another one.
    fn unshared_epilogues(&self, plan: &Plan, limits: &Limits) -> Vec<Label> {
        let gone: FxHashSet<usize> = plan
            .dropped
            .iter()
            .copied()
            .chain(plan.jump_at.iter().map(|&(at, _)| at))
            .collect();
        let positions = self.label_positions();
        let is_gone = |label: &Label| positions[label.index() as usize].is_some_and(|at| gone.contains(&at));
        limits.epilogues.iter().copied().filter(is_gone).collect()
    }

    fn collect_tails<S: BuildHasher>(
        &self,
        blocks: &[(Label, Heat)],
        entry: Label,
        limits: &Limits,
        noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
    ) -> Vec<Tail> {
        let set = |labels: &[Label]| -> FxHashSet<Label> { labels.iter().copied().collect() };
        let mut unwinds: FxHashMap<Label, u32> = FxHashMap::default();
        for &(start, end, entry) in &limits.unwinds {
            unwinds.insert(start, entry + 1);
            unwinds.insert(end, 0);
        }
        let mut unwind = 0;
        let frame_exits = set(&limits.frame_exits);
        let dead_ends = set(&limits.dead_ends);
        let epilogues = set(&limits.epilogues);
        let positions = self.label_positions();
        let referenced = self.referenced_labels();
        let block_heat: FxHashMap<Label, Heat> = blocks.iter().copied().collect();
        let mut tails = Vec::new();
        let mut open: Vec<(usize, Key, u32)> = Vec::new();
        let mut heat = Heat::Loop;
        let mut in_entry = true;
        let n = self.items.len();
        for i in 0..n {
            let item = &self.items[i];
            if let Item::Bind(label) = item {
                if epilogues.contains(label) {
                    unwind = EPILOGUE;
                    continue;
                }
                if frame_exits.contains(label) {
                    heat = Heat::Apart;
                }
                if dead_ends.contains(label) && open.last().is_some_and(|&(at, ..)| is_call(&self.items[at])) {
                    tails.push(close(&mut open, Heat::Cold, false, None));
                    continue;
                }
                if let Some(&entry) = unwinds.get(label) {
                    unwind = entry;
                    continue;
                }
                if heat == Heat::Apart && !block_heat.contains_key(label) {
                    open.clear();
                    continue;
                }
                let starts_block = block_heat.get(label);
                if starts_block.is_some() || referenced[label.index() as usize] {
                    if !open.is_empty()
                        && starts_block != Some(&Heat::Apart)
                        && let Some(position) = positions[label.index() as usize]
                    {
                        open.push((i, Key::Jump { position }, unwind));
                        tails.push(close(&mut open, heat, true, None));
                    }
                    open.clear();
                }
                if let Some(&block_heat) = starts_block {
                    in_entry = *label == entry;
                    heat = block_heat;
                    unwind = 0;
                }
                continue;
            }
            let before_table = matches!(self.items.get(i + 1..i + 3), Some([Item::Bind(_), Item::JumpTable { .. }]));
            let Some(key) = item_key(item, &positions).filter(|_| !before_table) else {
                open.clear();
                continue;
            };
            if in_entry || heat == Heat::Apart {
                continue;
            }
            open.push((i, key, unwind));
            if unwind == EPILOGUE {
                unwind = IN_EPILOGUE;
            }
            let trap =
                |item: &Item| matches!(*item, Item::Word(w) if is_brk_word(w) || is_udf_word(w));
            if is_noreturn_call(item, noreturn_syms) {
                let trailing_trap = (i + 1 < n && trap(&self.items[i + 1])).then_some(i + 1);
                tails.push(close(&mut open, Heat::Cold, false, trailing_trap));
            } else if trap(item) && open.len() == 1 {
                open.clear();
            } else if ends_block(item) || trap(item) {
                tails.push(close(
                    &mut open,
                    if trap(item) { Heat::Cold } else { heat },
                    false,
                    None,
                ));
            }
        }
        tails
    }

    fn label_positions(&self) -> Vec<Option<usize>> {
        let mut positions = vec![None; self.labels as usize];
        let mut next = None;
        for (i, item) in self.items.iter().enumerate().rev() {
            match item {
                Item::Bind(label) => positions[label.index() as usize] = next,
                _ => next = Some(i),
            }
        }
        positions
    }

    pub(super) fn referenced_labels(&self) -> Vec<bool> {
        let mut referenced = vec![false; self.labels as usize];
        for item in &self.items {
            match item {
                Item::Branch { target, .. } | Item::PcRel { target, .. } => {
                    referenced[target.index() as usize] = true;
                }
                Item::JumpTable { base, targets, .. } => {
                    for label in targets.iter().chain([base]) {
                        referenced[label.index() as usize] = true;
                    }
                }
                _ => {}
            }
        }
        referenced
    }

    fn apply(&mut self, plan: &Plan) {
        let n = self.items.len();
        let mut labels: FxHashMap<usize, Label> = FxHashMap::default();
        let mut replacement = vec![None; n];
        for &(at, shared) in &plan.jump_at {
            let label = match labels.entry(shared) {
                Entry::Occupied(known) => *known.get(),
                Entry::Vacant(slot) => *slot.insert(self.new_label()),
            };
            replacement[at] = Some(label);
        }
        let mut dropped = vec![false; n];
        for &i in &plan.dropped {
            dropped[i] = true;
        }
        let mut kept = Vec::with_capacity(n);
        let (mut anchor_read, mut anchor_write) = (0, 0);
        let mut anchors = std::mem::take(&mut self.debug_anchors);
        for (i, item) in std::mem::take(&mut self.items).into_iter().enumerate() {
            if let Some(&label) = labels.get(&i) {
                self.bound[label.index() as usize] = true;
                kept.push(Item::Bind(label));
            }
            let new_index = kept.len() as u32;
            drain_anchors_to(
                &mut anchors,
                &mut anchor_read,
                &mut anchor_write,
                i as u32,
                new_index,
            );
            if let Some(target) = replacement[i] {
                kept.push(Item::Branch {
                    kind: BranchKind::B,
                    target,
                });
            } else if !dropped[i] {
                kept.push(item);
            }
        }
        let end = kept.len() as u32;
        drain_anchors_to(
            &mut anchors,
            &mut anchor_read,
            &mut anchor_write,
            u32::MAX,
            end,
        );
        anchors.truncate(anchor_write);
        self.debug_anchors = anchors;
        self.items = kept;
    }
}

fn close(
    open: &mut Vec<(usize, Key, u32)>,
    heat: Heat,
    falls_through: bool,
    trailing_trap: Option<usize>,
) -> Tail {
    let items = open.iter().rev().take(MAX_TAIL).copied().collect();
    open.clear();
    Tail {
        heat,
        falls_through,
        trailing_trap,
        items,
    }
}

fn merge_group(tails: &[Tail], group: Vec<usize>, depth: usize, plan: &mut Plan) -> Vec<usize> {
    let mut order: Vec<(Key, u32)> = Vec::new();
    let mut parts: FxHashMap<(Key, u32), Vec<usize>> = FxHashMap::default();
    let mut survivors = Vec::new();
    for t in group {
        let Some(&(_, key, unwind)) = tails[t].items.get(depth) else {
            survivors.push(t);
            continue;
        };
        let part = parts.entry((key, unwind)).or_default();
        if part.is_empty() {
            order.push((key, unwind));
        }
        part.push(t);
    }
    for key in order {
        let part = parts.remove(&key).unwrap_or_default();
        if part.len() < 2 {
            survivors.extend(part);
            continue;
        }
        let left = merge_group(tails, part, depth + 1, plan);
        survivors.extend(share_tail(tails, left, depth + 1, key.0, plan));
    }
    survivors
}

fn share_tail(
    tails: &[Tail],
    group: Vec<usize>,
    depth: usize,
    first: Key,
    plan: &mut Plan,
) -> Vec<usize> {
    let shared = group
        .iter()
        .copied()
        .min_by_key(|&t| (!tails[t].falls_through, tails[t].heat, t));
    let Some(shared) = shared.filter(|&t| can_start_tail(first) && tails[t].items[depth - 1].2 != IN_EPILOGUE && !needs_flags(&tails[t].items[..depth])) else {
        return group;
    };
    let shared_start = tails[shared].items[depth - 1].0;
    let mut survivors = vec![shared];
    for t in group {
        if t == shared {
            continue;
        }
        let tail = &tails[t];
        let is_worth_a_jump = match tail.heat {
            Heat::Cold | Heat::Straight => true,
            Heat::Loop => tail.jumps_or_returns(),
            Heat::Apart => false,
        };
        if !is_worth_a_jump || tail.emitted_len(depth) < 2 {
            survivors.push(t);
            continue;
        }
        let bound = usize::from(tail.falls_through);
        let gone = tail.items[bound..depth].iter().map(|&(i, ..)| i);
        plan.dropped.extend(gone.chain(tail.trailing_trap));
        plan.jump_at.push((tail.items[depth - 1].0, shared_start));
    }
    survivors
}

/// Whether a tail, given from its last instruction to its first, reads flags set before it.
fn needs_flags(items: &[(usize, Key, u32)]) -> bool {
    for &(_, key, _) in items.iter().rev() {
        match key {
            Key::Word(word) if word_reads_nzcv(word) => return true,
            Key::Word(word) if word_writes_nzcv(word) => return false,
            Key::Branch { test: (CONDITIONAL, ..), .. } => return true,
            _ => {}
        }
    }
    false
}

fn can_start_tail(key: Key) -> bool {
    match key {
        Key::Reloc { kind, .. } => matches!(
            kind,
            RelocKind::Branch26
                | RelocKind::Call26
                | RelocKind::Page21
                | RelocKind::GotLoadPage21
                | RelocKind::TlvpLoadPage21
                | RelocKind::TlsGdPage21
                | RelocKind::TlsIePage21
        ),
        _ => true,
    }
}

pub(super) fn is_call(item: &Item) -> bool {
    match *item {
        Item::Reloc { kind: RelocKind::Call26, .. }
        | Item::Branch { kind: BranchKind::Bl, .. } => true,
        Item::Word(w) => w & 0xFFFF_FC1F == 0xD63F_0000,
        _ => false,
    }
}

fn is_noreturn_call<S: BuildHasher>(
    item: &Item,
    noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
) -> bool {
    matches!(
        item,
        Item::Reloc { kind: RelocKind::Call26, sym, .. }
            if noreturn_syms.is_some_and(|set| set.contains(&sym.0))
    )
}

pub(super) fn ends_block(item: &Item) -> bool {
    match *item {
        Item::Word(w) => w == RET_WORD || is_register_jump(w),
        Item::Branch {
            kind: BranchKind::B,
            ..
        }
        | Item::Reloc {
            kind: RelocKind::Branch26,
            ..
        } => true,
        _ => false,
    }
}

fn is_register_jump(w: u32) -> bool {
    w & 0xFFFF_FC1F == 0xD61F_0000
}

pub(super) fn is_position_dependent(w: u32) -> bool {
    w & 0x1F00_0000 == 0x1000_0000
        || w & 0x3B00_0000 == 0x1800_0000
        || w & 0x7C00_0000 == 0x1400_0000
        || w & 0x7C00_0000 == 0x3400_0000
        || w & 0xFE00_0000 == 0x5400_0000
}

fn item_key(item: &Item, positions: &[Option<usize>]) -> Option<Key> {
    match *item {
        Item::Word(w) => (!is_position_dependent(w)).then_some(Key::Word(w)),
        Item::Reloc {
            word,
            kind,
            sym,
            addend,
        } => Some(Key::Reloc {
            word,
            kind,
            symbol: sym.0,
            addend,
        }),
        Item::Branch { kind, target } => {
            let position = positions[target.index() as usize]?;
            let test = match kind {
                BranchKind::B => return Some(Key::Jump { position }),
                BranchKind::Bl => (0, false, 0, 0),
                BranchKind::BCond(cond) => (CONDITIONAL, false, cond.enc() as u8, 0),
                BranchKind::Cbz { nonzero, size, rt } => {
                    (2, nonzero, rt.index() as u8, u8::from(size == Size::X))
                }
                BranchKind::Tbz { nonzero, rt, bit } => (3, nonzero, rt.index() as u8, bit),
            };
            Some(Key::Branch { test, position })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use super::*;
    use crate::enc::inst::{A64Inst, AddSubOp};
    use crate::enc::regs::Gpr;
    use crate::enc::reloc::SymRef;

    const PANIC: SymRef = SymRef(7);
    const NOP: u32 = 0xD503_201F;

    fn step(a: &mut Assembler, amount: u16) {
        let reg = Gpr::new(1);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, reg, reg, amount));
    }

    fn words(mut a: Assembler, blocks: &[(Label, Heat)]) -> Vec<u32> {
        let noreturn: FxHashSet<u32> = [PANIC.0].into_iter().collect();
        a.merge_tails(blocks, blocks[0].0, &Limits::default(), Some(&noreturn));
        let out = a.finish().expect("assemble");
        out.code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn four_blocks(arm_heat: Heat, fill: impl Fn(&mut Assembler, usize, Label)) -> Vec<u32> {
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..5).map(|_| a.new_label()).collect();
        a.bind(labels[0]);
        for &target in &labels[2..4] {
            a.b_cond(crate::enc::regs::Cond::Eq, target);
        }
        for arm in 1..4 {
            a.bind(labels[arm]);
            fill(&mut a, arm, labels[4]);
        }
        a.bind(labels[4]);
        a.emit(A64Inst::ret());
        let blocks: Vec<(Label, Heat)> = labels.iter().map(|&l| (l, arm_heat)).collect();
        words(a, &blocks)
    }

    fn different_head_same_tail(a: &mut Assembler, arm: usize, join: Label) {
        step(a, 100 + arm as u16);
        step(a, 1);
        step(a, 2);
        a.b(join);
    }

    #[test]
    fn cold_blocks_share_their_common_tail() {
        let code = four_blocks(Heat::Cold, different_head_same_tail);
        assert_eq!(code.len(), 2 + 4 + 2 + 2 + 1);
        assert_eq!(code[7], 0x17FF_FFFC);
        assert_eq!(code[9], 0x17FF_FFFA);
    }

    #[test]
    fn every_jump_table_keeps_its_own_dispatch() {
        const BR: u32 = 0xD61F_0200;
        for heat in [Heat::Cold, Heat::Straight, Heat::Loop] {
            let code = four_blocks(heat, |a, arm, join| {
                step(a, arm as u16);
                a.jump_table(Gpr::new(9), Gpr::new(16), Gpr::new(17), &vec![join; 4 * arm]);
            });
            assert_eq!(code.iter().filter(|&&word| word == BR).count(), 3, "{heat:?}");
        }
    }

    #[test]
    fn hot_blocks_share_a_tail_that_ends_in_a_jump() {
        for heat in [Heat::Straight, Heat::Loop] {
            let code = four_blocks(heat, different_head_same_tail);
            assert_eq!(code.len(), 2 + 4 + 2 + 2 + 1);
        }
    }

    #[test]
    fn the_copy_that_falls_through_is_kept() {
        let code = four_blocks(Heat::Cold, |a, arm, join| {
            step(a, 100 + arm as u16);
            step(a, 1);
            step(a, 2);
            if arm < 3 {
                a.b(join);
            }
        });
        assert_eq!(code.len(), 2 + 2 + 2 + 3 + 1);
        assert_eq!(code[3], 0x1400_0004);
        assert_eq!(code[5], 0x1400_0002);
    }

    #[test]
    fn calls_that_never_return_are_shared_with_their_traps() {
        let code = four_blocks(Heat::Cold, |a, arm, _| {
            step(a, 100 + arm as u16);
            step(a, 1);
            a.bl_sym(PANIC, 0);
            a.emit(A64Inst::Brk { imm: 1 });
        });
        assert_eq!(code.len(), 2 + 4 + 2 + 2 + 1);
    }

    #[test]
    fn a_branch_target_inside_a_tail_ends_it() {
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        let inner = a.new_label();
        a.bind(labels[0]);
        a.b_cond(crate::enc::regs::Cond::Eq, labels[2]);
        a.b_cond(crate::enc::regs::Cond::Ne, inner);
        for &block in &labels[1..] {
            a.bind(block);
            step(&mut a, 1);
            if block == labels[1] {
                a.bind(inner);
            }
            step(&mut a, 2);
            a.emit(A64Inst::ret());
        }
        let code = words(
            a,
            &labels.iter().map(|&l| (l, Heat::Cold)).collect::<Vec<_>>(),
        );
        assert_eq!(code.len(), 2 + 3 + 2);
        assert!(!code.contains(&NOP));
    }

    #[test]
    fn a_tail_never_starts_between_a_compare_and_its_use() {
        const CMP: [u32; 2] = [0xEB02_003F, 0xEB03_003F];
        const CSEL_LO: u32 = 0x9A84_3020;
        let code = four_blocks(Heat::Cold, |a, arm, join| {
            a.items.push(Item::Word(CMP[arm % 2]));
            a.items.push(Item::Word(CSEL_LO));
            step(a, 1);
            step(a, 2);
            a.b(join);
        });
        let selects = code.iter().filter(|&&word| word == CSEL_LO).count();
        assert_eq!(selects, 2);
    }

    #[test]
    fn a_tail_never_starts_at_a_branch_on_earlier_flags() {
        const CMP: [u32; 2] = [0xEB01_011F, 0xEB03_015F];
        const CSET_LO: u32 = 0x9A9F_27E9;
        const ADD: [u32; 2] = [0x8B02_0028, 0x8B04_006A];
        const ADDS: [u32; 2] = [0xAB02_0028, 0xAB04_006A];
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..5).map(|_| a.new_label()).collect();
        a.bind(labels[0]);
        a.cbz(Size::X, Gpr::new(0), labels[2]);
        for arm in 0..2 {
            a.bind(labels[arm + 1]);
            for word in [ADD[arm], CMP[arm], CSET_LO] {
                a.items.push(Item::Word(word));
            }
            a.b_cond(crate::enc::regs::Cond::Lo, labels[3]);
            a.b(labels[4]);
        }
        for &label in &labels[3..] {
            a.bind(label);
            step(&mut a, 1);
            a.emit(A64Inst::ret());
        }
        let blocks: Vec<_> = labels.iter().map(|&l| (l, Heat::Cold)).collect();
        let none: Option<&FxHashSet<u32>> = None;
        a.merge_tails(&blocks, labels[0], &Limits::default(), none);
        a.peephole_extra();
        let has = |word: u32| a.items.iter().any(|item| matches!(item, Item::Word(w) if *w == word));
        assert!(ADD.into_iter().all(has) && !ADDS.into_iter().any(has));
    }

    #[test]
    fn blocks_with_another_frame_share_nothing() {
        let code = four_blocks(Heat::Apart, different_head_same_tail);
        assert_eq!(code.len(), 2 + 4 * 3 + 1);
    }

    #[test]
    fn calls_with_other_landing_pads_stay_apart() {
        for (second_pad, len) in [(7, 1 + 4 + 2), (8, 1 + 4 + 4)] {
        let mut a = Assembler::new();
        let labels: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        let mut unwinds = Vec::new();
        a.bind(labels[0]);
        a.b_cond(crate::enc::regs::Cond::Eq, labels[2]);
        for &block in &labels[1..] {
            a.bind(block);
            step(&mut a, 100 + unwinds.len() as u16);
            step(&mut a, 1);
            let (start, end) = a.bl_sym_span(PANIC, 0);
            unwinds.push((start, end, if block == labels[1] { 7 } else { second_pad }));
            a.emit(A64Inst::Brk { imm: 1 });
        }
        let blocks: Vec<_> = labels.iter().map(|&l| (l, Heat::Cold)).collect();
        let limits = Limits {
            unwinds,
            ..Limits::default()
        };
        let none: Option<&FxHashSet<u32>> = None;
        a.merge_tails(&blocks, labels[0], &limits, none);
        let code = a.finish().expect("assemble").code;
        assert_eq!(code.len() / 4, len);
        }
    }

    #[test]
    fn epilogues_with_an_unwind_entry_are_shared_whole() {
        for (loads, gone) in [([5, 5], 1), ([5, 6], 0)] {
            let mut a = Assembler::new();
            let labels: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
            let mut epilogues = Vec::new();
            a.bind(labels[0]);
            a.b_cond(crate::enc::regs::Cond::Eq, labels[2]);
            for (&block, load) in labels[1..].iter().zip(loads) {
                a.bind(block);
                step(&mut a, 100 + epilogues.len() as u16);
                let start = a.new_label();
                a.bind(start);
                epilogues.push(start);
                step(&mut a, load);
                step(&mut a, 2);
                a.emit(A64Inst::ret());
            }
            let blocks: Vec<_> = labels.iter().map(|&l| (l, Heat::Cold)).collect();
            let limits = Limits { epilogues, ..Limits::default() };
            let none: Option<&FxHashSet<u32>> = None;
            assert_eq!(a.merge_tails(&blocks, labels[0], &limits, none).len(), gone);
            let code = a.finish().expect("assemble").code;
            assert_eq!(code.len() / 4, 1 + 4 + 4 - 2 * gone);
        }
    }
}
