//! Keeps values readable everywhere after their block got copies.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, ValueFlags, ValueId};

use super::util::{for_each_inst_value_use, replace_use_in_inst};
use crate::analysis::CfgInfo;

/// What a block starts with: a value from above, or a merge at the start of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Value(ValueId),
    Merge(BlockId),
}

/// The edges of a function and the readers of its values, kept current while blocks are copied.
pub(super) struct Joiner {
    preds: Vec<Vec<BlockId>>,
    users: Vec<Vec<InstId>>,
    remaining: usize,
}

impl Joiner {
    pub(super) fn new(func: &Function, cfg: &CfgInfo, budget: usize) -> Self {
        let mut joiner = Self {
            preds: (0..func.blocks.len()).map(|at| cfg.preds(BlockId::from_usize(at)).to_vec()).collect(),
            users: vec![Vec::new(); func.values.len()],
            remaining: budget,
        };
        for block in 0..func.blocks.len() {
            for id in func.block_insts(BlockId::from_usize(block)) {
                joiner.note_uses(func, id);
            }
        }
        joiner
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.remaining == 0
    }

    pub(super) fn preds(&self, block: BlockId) -> &[BlockId] {
        &self.preds[block.index()]
    }

    pub(super) fn note_uses(&mut self, func: &Function, id: InstId) {
        let users = &mut self.users;
        for_each_inst_value_use(func, &func.insts[id.index()], |value| {
            if value.is_valid() {
                if value.index() >= users.len() {
                    users.resize(func.values.len(), Vec::new());
                }
                users[value.index()].push(id);
            }
        });
    }

    /// Whether `value` is read outside `block`, or again in `block` after leaving it.
    pub(super) fn is_used_outside(&self, func: &Function, value: ValueId, block: BlockId) -> bool {
        self.users.get(value.index()).is_some_and(|users| {
            users.iter().any(|&user| {
                let at = func.inst_links[user.index()].block;
                let returns = func.insts[user.index()].op == Opcode::Phi;
                at.is_valid() && (at != block || returns) && reads(func, user, value)
            })
        })
    }

    pub(super) fn remove_edge(&mut self, from: BlockId, to: BlockId) {
        self.preds[to.index()].retain(|&pred| pred != from);
    }

    /// Records that `detour` now leads from `preds` to `target` in place of `block`.
    pub(super) fn add_block(&mut self, detour: BlockId, preds: &[BlockId], target: BlockId, block: BlockId) {
        if detour.index() >= self.preds.len() {
            self.preds.resize(detour.index() + 1, Vec::new());
        }
        self.preds[detour.index()] = preds.to_vec();
        self.preds[target.index()].push(detour);
        self.preds[block.index()].retain(|pred| !preds.contains(pred));
    }

    pub(super) fn add_phi(
        &mut self,
        func: &mut Function,
        block: BlockId,
        like: ValueId,
        edges: &[(BlockId, ValueId)],
    ) -> ValueId {
        let ty = func.value_type(like).expect("a phi has a type");
        let result = func.alloc_value(u32::MAX, ty, ValueFlags::NONE);
        let words: Vec<u32> = edges.iter().flat_map(|edge| [edge.0.raw(), edge.1.raw()]).collect();
        let (ops_start, ops_len) = func.push_operands(&words);
        let phi = Inst { op: Opcode::Phi, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0 };
        let first = func.blocks[block.index()].first_inst;
        let id = if first.is_valid() {
            func.insert_inst_before(first, phi)
        } else {
            func.append_inst(block, phi)
        };
        func.values[result.index()].def = id.raw();
        self.note_uses(func, id);
        result
    }

    /// Lets every reader of `value` outside `home` read what reaches it from `sources`, the
    /// blocks that define it now.
    pub(super) fn rejoin(
        &mut self,
        func: &mut Function,
        value: ValueId,
        home: BlockId,
        sources: &[(BlockId, ValueId)],
    ) {
        let defined: FxHashMap<BlockId, ValueId> = sources.iter().copied().collect();
        let users = self.users.get(value.index()).cloned().unwrap_or_default();
        let mut seen = FxHashSet::default();
        let mut plain: Vec<(InstId, BlockId)> = Vec::new();
        let mut merged: Vec<(InstId, Vec<BlockId>)> = Vec::new();
        for user in users {
            let at = func.inst_links[user.index()].block;
            if at.is_invalid() || !seen.insert(user) || !reads(func, user, value) {
                continue;
            }
            if func.insts[user.index()].op == Opcode::Phi {
                let mut edges = Vec::new();
                func.for_each_phi_incoming(&func.insts[user.index()], |from, read| {
                    if read == value && from != home {
                        edges.push(from);
                    }
                });
                merged.push((user, edges));
            } else if at != home {
                plain.push((user, at));
            }
        }
        let starts = plain.iter().map(|&(_, at)| at);
        let ends = merged.iter().flat_map(|(_, edges)| edges.iter().copied());
        let wanted = starts.chain(ends.filter(|from| !defined.contains_key(from)));
        let merges = self.find_merges(wanted.collect(), &defined);
        let mut placed: FxHashMap<BlockId, ValueId> = FxHashMap::default();
        for (user, at) in plain {
            let source = merges.at_start(at);
            let read = self.place(func, value, source, &merges, &mut placed);
            if replace_use_in_inst(func, user, value, read) {
                self.note_uses(func, user);
            }
        }
        for (user, edges) in merged {
            for from in edges {
                let source = merges.at_end(from);
                let read = self.place(func, value, source, &merges, &mut placed);
                replace_incoming(func, user, from, read);
            }
            self.note_uses(func, user);
        }
    }

    fn find_merges(&mut self, mut open: Vec<BlockId>, defined: &FxHashMap<BlockId, ValueId>) -> Merges {
        let mut starts: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        while let Some(block) = open.pop() {
            if starts.contains_key(&block) {
                continue;
            }
            self.remaining = self.remaining.saturating_sub(1);
            let preds = self.preds[block.index()].clone();
            open.extend(preds.iter().filter(|pred| !defined.contains_key(pred)));
            starts.insert(block, preds);
        }
        let mut merges = Merges { starts, defined: defined.clone(), replaced: FxHashMap::default() };
        merges.simplify();
        merges
    }

    /// The value `source` stands for, with the phis it needs.
    fn place(
        &mut self,
        func: &mut Function,
        like: ValueId,
        source: Source,
        merges: &Merges,
        placed: &mut FxHashMap<BlockId, ValueId>,
    ) -> ValueId {
        let block = match source {
            Source::Value(value) => return value,
            Source::Merge(block) => block,
        };
        if let Some(&value) = placed.get(&block) {
            return value;
        }
        let mut order = vec![block];
        let mut next = 0;
        while let Some(&at) = order.get(next) {
            next += 1;
            placed.entry(at).or_insert_with(|| {
                func.alloc_value(u32::MAX, func.values[like.index()].ty, ValueFlags::NONE)
            });
            for &pred in &merges.starts[&at] {
                if let Source::Merge(above) = merges.at_end(pred)
                    && !placed.contains_key(&above)
                    && !order.contains(&above)
                {
                    order.push(above);
                }
            }
        }
        for at in order {
            let words: Vec<u32> = merges.starts[&at]
                .iter()
                .flat_map(|&pred| {
                    let read = match merges.at_end(pred) {
                        Source::Value(value) => value,
                        Source::Merge(above) => placed[&above],
                    };
                    [pred.raw(), read.raw()]
                })
                .collect();
            let (ops_start, ops_len) = func.push_operands(&words);
            let result = placed[&at];
            let phi = Inst { op: Opcode::Phi, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0 };
            let id = func.insert_inst_before(func.blocks[at.index()].first_inst, phi);
            func.values[result.index()].def = id.raw();
            self.note_uses(func, id);
        }
        placed[&block]
    }
}

struct Merges {
    /// The predecessors of each block whose start matters.
    starts: FxHashMap<BlockId, Vec<BlockId>>,
    defined: FxHashMap<BlockId, ValueId>,
    /// Blocks whose edges all bring the same source.
    replaced: FxHashMap<BlockId, Source>,
}

impl Merges {
    fn at_end(&self, block: BlockId) -> Source {
        match self.defined.get(&block) {
            Some(&value) => Source::Value(value),
            None => self.at_start(block),
        }
    }

    fn at_start(&self, block: BlockId) -> Source {
        let mut source = Source::Merge(block);
        while let Source::Merge(at) = source
            && let Some(&above) = self.replaced.get(&at)
        {
            source = above;
        }
        source
    }

    fn simplify(&mut self) {
        let mut blocks: Vec<BlockId> = self.starts.keys().copied().collect();
        blocks.sort_unstable_by_key(|block| block.index());
        loop {
            let before = blocks.len();
            blocks.retain(|&block| {
                let mut only = None;
                let is_merge = self.starts[&block].iter().any(|&pred| {
                    let source = self.at_end(pred);
                    source != Source::Merge(block) && *only.get_or_insert(source) != source
                });
                if let (false, Some(source)) = (is_merge, only) {
                    self.replaced.insert(block, source);
                }
                is_merge || only.is_none()
            });
            if blocks.len() == before {
                return;
            }
        }
    }
}

fn reads(func: &Function, user: InstId, value: ValueId) -> bool {
    let mut found = false;
    for_each_inst_value_use(func, &func.insts[user.index()], |read| found |= read == value);
    found
}

fn replace_incoming(func: &mut Function, phi: InstId, from: BlockId, value: ValueId) {
    let mut words = func.inst_raw_operands(&func.insts[phi.index()]).to_vec();
    for pair in words.chunks_exact_mut(2).filter(|pair| pair[0] == from.raw()) {
        pair[1] = value.raw();
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi.index()].ops_start = ops_start;
    func.insts[phi.index()].ops_len = ops_len;
}
