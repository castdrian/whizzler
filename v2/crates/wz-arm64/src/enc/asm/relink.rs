//! Moves code that is only entered by jumps behind one of those jumps, which then falls into it.
use rustc_hash::{FxHashMap, FxHashSet};

use super::tail_merge::{Heat, Limits, ends_block, is_call, is_position_dependent};
use super::{Assembler, BranchKind, Item, Label, drain_anchors_to, is_brk_word, is_udf_word};

/// Items `start..end`, entered only at the start or at labels, and never left at the end.
struct Chunk {
    start: usize,
    end: usize,
    heat: Heat,
}

#[derive(Clone, Copy)]
struct Link {
    from: usize,
    to: usize,
    /// The conditional branch before the jump swaps targets with it.
    inverted: bool,
}

#[derive(Clone, Copy, Default)]
struct Joined {
    next: Option<Link>,
    has_previous: bool,
}

impl Assembler {
    /// Reorders the code between jumps so that fewer jumps are needed. Reports whether it did.
    pub fn relink_jumps(&mut self, blocks: &[(Label, Heat)], limits: &Limits) -> bool {
        let Some(chunks) = self.chunks(blocks, limits) else {
            return false;
        };
        let chunks = self.without_unreached(chunks, limits);
        let joined = join(&chunks, &self.links(&chunks));
        let whole = chunks.last().is_some_and(|c| c.end == self.items.len())
            && chunks.windows(2).all(|pair| pair[0].end == pair[1].start);
        if whole && joined.iter().all(|j| j.next.is_none()) {
            return false;
        }
        self.reorder(&chunks, &joined);
        true
    }

    fn chunks(&self, blocks: &[(Label, Heat)], limits: &Limits) -> Option<Vec<Chunk>> {
        let heats: FxHashMap<Label, Heat> = blocks.iter().copied().collect();
        let dead_ends: FxHashSet<Label> = limits.dead_ends.iter().copied().collect();
        let mut opens: FxHashSet<Label> = heats.keys().copied().collect();
        opens.extend(limits.unwinds.iter().map(|site| site.0));
        opens.extend(limits.frame_exits.iter().chain(&limits.epilogues));
        let frame_exits: FxHashSet<Label> = limits.frame_exits.iter().copied().collect();
        let referenced = self.referenced_labels();
        let opens = |label: &Label| referenced[label.index() as usize] || opens.contains(label);
        let items = &self.items;
        let mut chunks = Vec::new();
        let (mut start, mut at) = (0, 0);
        while at < items.len() {
            let left = match &items[at] {
                Item::Word(w) if is_position_dependent(*w) => return None,
                Item::Word(w) if is_brk_word(*w) || is_udf_word(*w) => true,
                item => ends_block(item) || (is_call(item) && followed_by(items, at, &dead_ends)),
            };
            at += 1;
            if !left {
                continue;
            }
            let labels = items[at..].iter().take_while(|i| matches!(i, Item::Bind(_))).count();
            if items.get(at + labels).is_some_and(is_data) {
                continue;
            }
            let binds = &items[at..at + labels];
            let closing = binds.iter().take_while(|i| matches!(i, Item::Bind(l) if !opens(l))).count();
            if binds[closing..].iter().any(|i| matches!(i, Item::Bind(l) if !opens(l))) {
                continue;
            }
            chunks.push((start, at + closing));
            start = at + closing;
        }
        if start < items.len() {
            return None;
        }
        let heat = |&(start, end): &(usize, usize)| {
            items[start..end]
                .iter()
                .filter_map(|item| match item {
                    Item::Bind(label) if frame_exits.contains(label) => Some(Heat::Apart),
                    Item::Bind(label) => heats.get(label).copied(),
                    _ => None,
                })
                .min_by_key(|&heat| (heat != Heat::Apart, heat))
                .unwrap_or(Heat::Cold)
        };
        Some(chunks.iter().map(|c| Chunk { start: c.0, end: c.1, heat: heat(c) }).collect())
    }

    /// Leaves out code that nothing jumps to. Its labels stay, as they may bound other code.
    fn without_unreached(&mut self, chunks: Vec<Chunk>, limits: &Limits) -> Vec<Chunk> {
        let mut reached = self.referenced_labels();
        for label in &limits.landing_pads {
            reached[label.index() as usize] = true;
        }
        let mut kept: Vec<Chunk> = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let items = &self.items[chunk.start..chunk.end];
            let labels = items.iter().take_while(|i| matches!(i, Item::Bind(_))).count();
            let is_reached = items.iter().any(|i| matches!(i, Item::Bind(l) if reached[l.index() as usize]));
            match kept.last_mut() {
                Some(last) if !is_reached && last.end == chunk.start && labels + 1 == items.len() => {
                    last.end += labels;
                }
                _ => kept.push(chunk),
            }
        }
        kept
    }

    /// The jumps that could fall into their target, the most useful ones first.
    fn links(&self, chunks: &[Chunk]) -> Vec<Link> {
        let mut heads: FxHashMap<Label, usize> = FxHashMap::default();
        for (c, chunk) in chunks.iter().enumerate().skip(1) {
            for item in &self.items[chunk.start..chunk.end] {
                let Item::Bind(label) = item else { break };
                heads.insert(*label, c);
            }
        }
        let mut links = Vec::new();
        for (from, chunk) in chunks.iter().enumerate() {
            let Some((at, target)) = self.last_jump(chunk) else {
                continue;
            };
            if let Some(&to) = heads.get(&target) {
                links.push(Link { from, to, inverted: false });
            }
            if at > chunk.start
                && let Item::Branch { kind, target } = &self.items[at - 1]
                && inverse(*kind).is_some()
                && let Some(&to) = heads.get(target)
            {
                links.push(Link { from, to, inverted: true });
            }
        }
        let is_apart = |c: usize| chunks[c].heat == Heat::Apart;
        links.retain(|link| link.from != link.to && !is_apart(link.from) && !is_apart(link.to));
        links.sort_by_key(|link| {
            let (from, to) = (chunks[link.from].heat, chunks[link.to].heat);
            (from != to, from, link.inverted, link.to != link.from + 1, link.from)
        });
        links
    }

    fn last_jump(&self, chunk: &Chunk) -> Option<(usize, Label)> {
        let at = (chunk.start..chunk.end)
            .rev()
            .find(|&i| !matches!(self.items[i], Item::Bind(_)))?;
        match self.items[at] {
            Item::Branch { kind: BranchKind::B, target } => Some((at, target)),
            _ => None,
        }
    }

    fn reorder(&mut self, chunks: &[Chunk], joined: &[Joined]) {
        let mut chains: Vec<(usize, usize)> = Vec::new();
        for first in (0..chunks.len()).filter(|&c| !joined[c].has_previous) {
            let place = chain(joined, first).min_by_key(|&c| (chunks[c].heat == Heat::Cold, c));
            chains.extend(place.map(|c| (c, first)));
        }
        chains.sort_by_key(|&(place, first)| (first != 0, place));
        for link in joined.iter().filter_map(|j| j.next).filter(|link| link.inverted) {
            self.swap_targets(&chunks[link.from]);
        }
        let jumps: Vec<Option<usize>> = chunks
            .iter()
            .zip(joined)
            .map(|(chunk, j)| j.next.and_then(|_| self.last_jump(chunk)).map(|jump| jump.0))
            .collect();
        let mut old: Vec<Option<Item>> = std::mem::take(&mut self.items).into_iter().map(Some).collect();
        let anchors = std::mem::take(&mut self.debug_anchors);
        for c in chains.iter().flat_map(|&(_, first)| chain(joined, first)) {
            let Chunk { start, end, .. } = chunks[c];
            let from = anchors.partition_point(|a| (a.0 as usize) < start);
            let to = anchors.partition_point(|a| (a.0 as usize) < end);
            let mut moved = anchors[from..to].to_vec();
            let (mut read, mut write) = (0, 0);
            for i in start..end {
                drain_anchors_to(&mut moved, &mut read, &mut write, i as u32, self.items.len() as u32);
                self.items.extend(old[i].take().filter(|_| jumps[c] != Some(i)));
            }
            moved.truncate(write);
            if let (Some(last), Some(first)) = (self.debug_anchors.last(), moved.first())
                && last.0 == first.0
            {
                self.debug_anchors.pop();
            }
            self.debug_anchors.append(&mut moved);
        }
    }

    fn swap_targets(&mut self, chunk: &Chunk) {
        let Some((at, jump)) = self.last_jump(chunk) else {
            return;
        };
        if let Item::Branch { kind, target } = self.items[at - 1]
            && let Some(kind) = inverse(kind)
        {
            self.items[at - 1] = Item::Branch { kind, target: jump };
            self.items[at] = Item::Branch { kind: BranchKind::B, target };
        }
    }
}

fn join(chunks: &[Chunk], links: &[Link]) -> Vec<Joined> {
    let mut joined = vec![Joined::default(); chunks.len()];
    let mut last: Vec<usize> = (0..chunks.len()).collect();
    let mut first: Vec<usize> = (0..chunks.len()).collect();
    for &link in links {
        let Link { from, to, .. } = link;
        if joined[from].next.is_some() || joined[to].has_previous || first[from] == to {
            continue;
        }
        joined[from].next = Some(link);
        joined[to].has_previous = true;
        let (head, tail) = (first[from], last[to]);
        last[head] = tail;
        first[tail] = head;
    }
    joined
}

fn chain(joined: &[Joined], first: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(first), |&c| joined[c].next.map(|link| link.to))
}

fn followed_by(items: &[Item], at: usize, labels: &FxHashSet<Label>) -> bool {
    items[at + 1..]
        .iter()
        .map_while(|item| match item {
            Item::Bind(label) => Some(label),
            _ => None,
        })
        .any(|label| labels.contains(label))
}

fn is_data(item: &Item) -> bool {
    matches!(
        item,
        Item::Abs64 { .. } | Item::Bytes(_) | Item::Align { .. } | Item::JumpTable { .. } | Item::Pool { .. }
    )
}

fn inverse(kind: BranchKind) -> Option<BranchKind> {
    match kind {
        BranchKind::BCond(cond) if cond.enc() < 14 => Some(BranchKind::BCond(cond.invert())),
        BranchKind::Cbz { nonzero, size, rt } => Some(BranchKind::Cbz { nonzero: !nonzero, size, rt }),
        BranchKind::Tbz { nonzero, rt, bit } => Some(BranchKind::Tbz { nonzero: !nonzero, rt, bit }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::inst::{A64Inst, AddSubOp};
    use crate::enc::regs::{Cond, Gpr, Size};

    const RET: u32 = 0xD65F_03C0;

    fn step(a: &mut Assembler, amount: u16) {
        let reg = Gpr::new(1);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, reg, reg, amount));
    }

    fn add(amount: u32) -> u32 {
        0x9100_0021 | amount << 10
    }

    fn relinked(mut a: Assembler, blocks: &[(Label, Heat)]) -> Option<Vec<u32>> {
        let moved = a.relink_jumps(blocks, &Limits::default());
        let out = a.finish().expect("assemble");
        let words = out.code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()));
        moved.then(|| words.collect())
    }

    #[test]
    fn a_jump_falls_into_code_that_only_jumps_reach() {
        let mut a = Assembler::new();
        let l: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        a.bind(l[0]);
        step(&mut a, 1);
        a.b(l[2]);
        a.bind(l[1]);
        step(&mut a, 2);
        a.emit(A64Inst::ret());
        a.bind(l[2]);
        step(&mut a, 3);
        a.b(l[1]);
        let blocks: Vec<_> = l.iter().map(|&l| (l, Heat::Straight)).collect();
        assert_eq!(relinked(a, &blocks), Some(vec![add(1), add(3), add(2), RET]));
    }

    #[test]
    fn a_conditional_branch_swaps_targets_with_the_jump_behind_it() {
        let mut a = Assembler::new();
        let l: Vec<Label> = (0..4).map(|_| a.new_label()).collect();
        a.bind(l[0]);
        step(&mut a, 1);
        a.bind(l[1]);
        step(&mut a, 2);
        a.b_cond(Cond::Eq, l[3]);
        a.b(l[1]);
        a.bind(l[2]);
        a.emit(A64Inst::ret());
        a.bind(l[3]);
        step(&mut a, 3);
        a.b(l[2]);
        let blocks: Vec<_> = l.iter().map(|&l| (l, Heat::Straight)).collect();
        let back = 0x5400_0000 | (0x7_FFFF << 5) | 1;
        assert_eq!(relinked(a, &blocks), Some(vec![add(1), add(2), back, add(3), RET]));
    }

    #[test]
    fn a_loop_of_jumps_stays_a_loop() {
        let mut a = Assembler::new();
        let l: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        a.bind(l[0]);
        a.emit(A64Inst::ret());
        a.bind(l[1]);
        step(&mut a, 1);
        a.b(l[2]);
        a.bind(l[2]);
        step(&mut a, 2);
        a.b(l[1]);
        let blocks: Vec<_> = l.iter().map(|&l| (l, Heat::Loop)).collect();
        let back = 0x1400_0000 | 0x3FF_FFFE;
        assert_eq!(relinked(a, &blocks), Some(vec![RET, add(1), add(2), back]));
    }

    #[test]
    fn a_trap_that_nothing_reaches_goes_away_but_a_landing_pad_stays() {
        for is_landing_pad in [false, true] {
            let mut a = Assembler::new();
            let l: Vec<Label> = (0..2).map(|_| a.new_label()).collect();
            a.bind(l[0]);
            a.emit(A64Inst::ret());
            a.bind(l[1]);
            a.emit(A64Inst::Brk { imm: 1 });
            let blocks: Vec<_> = l.iter().map(|&l| (l, Heat::Straight)).collect();
            let landing_pads = if is_landing_pad { vec![l[1]] } else { Vec::new() };
            let limits = Limits { landing_pads, ..Limits::default() };
            assert_eq!(a.relink_jumps(&blocks, &limits), !is_landing_pad);
            assert_eq!(a.finish().expect("assemble").code.len(), if is_landing_pad { 8 } else { 4 });
        }
    }

    #[test]
    fn code_with_another_frame_stays_in_place() {
        let mut a = Assembler::new();
        let l: Vec<Label> = (0..3).map(|_| a.new_label()).collect();
        a.bind(l[0]);
        a.b(l[2]);
        a.bind(l[1]);
        step(&mut a, 2);
        a.b(l[2]);
        a.bind(l[2]);
        a.emit(A64Inst::ret());
        let blocks = [(l[0], Heat::Straight), (l[1], Heat::Apart), (l[2], Heat::Apart)];
        assert!(!a.relink_jumps(&blocks, &Limits { landing_pads: vec![l[1]], ..Limits::default() }));
    }

    #[test]
    fn code_that_runs_off_its_end_stays_in_place() {
        let mut a = Assembler::new();
        let l: Vec<Label> = (0..2).map(|_| a.new_label()).collect();
        a.bind(l[0]);
        a.b(l[1]);
        a.bind(l[1]);
        step(&mut a, 1);
        let blocks: Vec<_> = l.iter().map(|&l| (l, Heat::Straight)).collect();
        assert_eq!(relinked(a, &blocks), None);
    }
}
