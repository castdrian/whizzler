//! Inline short dynamic/ordering `memcmp` fast-path expansion (`MemcmpInlinePass`).
//!
//! Calls whose length is a constant `n <= 16` take the whole expansion below, which
//! then folds to a few instructions. An ordering call with a dynamic length inside a
//! loop takes only steps 1 and 2 before the library call. A function that calls nothing
//! else takes the whole expansion too, as its short comparisons then need no frame. Every
//! other call stays as it is, since the length dispatch costs about 35 instructions.
//! 1. `n == 0` -> `0`
//! 2. 1st-byte fast reject: `a[0] != b[0]` -> `zext(a[0]) - zext(b[0])` (~80%+ of
//!    lexicographical B-tree string comparisons exit in 4 instructions!)
//! 3. `n == 1` -> `0`
//! 4. `n in 2..=3`: inline byte compares for bytes 1 and 2
//! 5. `n in 4..=8`: two overlapping `i32` unaligned loads (`0` and `n - 4`) with `Bswap`
//! 6. `n in 9..=16`: two overlapping `i64` unaligned loads (`0` and `n - 8`) with `Bswap`
//! 7. `n > 16`: fallback `Call(@memcmp, a, b, n)`
//!
//! Also inlines core's forward byte searches at O3 on AArch64. A shared
//! zero-allocation pre-scan skips functions without eligible direct callees.

use wz_ir::{
    BlockId, CallTarget, ConstData, FuncEntry, FuncId, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, RegionId, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::Tier;
use crate::passes::util::{const_int_of, for_each_inst_value_use, rename_phi_pred};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[path = "memchr_inline.rs"]
mod memchr_inline;

const MAX_MEMCMP_INLINE_SITES: usize = 6;
const MAX_CONST_INLINE_LEN: u128 = 16;

/// Expands short `memcmp` calls inline on little-endian AArch64/x86-64.
pub struct MemcmpInlinePass;

impl FunctionPass for MemcmpInlinePass {
    fn name(&self) -> &'static str {
        "memcmp-inline"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || crate::optimize_for_size(cfg.level)
            || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
            || crate::analysis::callgraph::has_cold_body(func)
            || func.aux_calls.is_empty()
            || func.blocks.is_empty()
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(m) = module else {
            return Ok(PreservedAnalyses::ALL);
        };

        // TargetSpec only accepts little-endian aarch64 (no aarch64_be).
        let scan_bytes =
            cfg.level == OptLevel::Aggressive && cfg.target.target.arch == Arch::AArch64;
        let mut has_memcmp_aux = false;
        let mut has_memchr_aux = false;
        for cd in &func.aux_calls {
            if let CallTarget::Direct(id) = cd.target {
                has_memcmp_aux |= is_memcmp(m, id);
                if scan_bytes && !has_memchr_aux {
                    has_memchr_aux = memchr_inline::matches_callee(m, id);
                }
                if has_memcmp_aux && (!scan_bytes || has_memchr_aux) {
                    break;
                }
            }
        }
        let mut preserved = PreservedAnalyses::ALL;
        if has_memchr_aux && memchr_inline::run(func, m) {
            preserved = PreservedAnalyses::NONE;
            analyses.invalidate(preserved);
        }
        if !has_memcmp_aux {
            return Ok(preserved);
        }

        // Collect eligible call sites lazily after confirming at least one exists.
        let cold_tiers = analyses.cold_tiers(func, module);
        let mut sites: Vec<MemcmpSite> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].cold || cold_tiers.tier(bb) == Tier::Cold {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Call || inst.result.is_invalid() {
                    continue;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                if !is_memcmp(m, callee_id) {
                    continue;
                }
                let Some(res_ty) = func.value_type(inst.result) else {
                    continue;
                };
                if !matches!(res_ty, TypeId::I32 | TypeId::I64) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() != 3 {
                    continue;
                }
                let p1 = ValueId::new(ops[0]);
                let p2 = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if func.value_type(p1) != Some(TypeId::PTR)
                    || func.value_type(p2) != Some(TypeId::PTR)
                {
                    continue;
                }
                let Some(len_ty) = func.value_type(len_v) else {
                    continue;
                };
                if !matches!(len_ty, TypeId::I32 | TypeId::I64) {
                    continue;
                }
                let const_len = const_int_of(func, len_v).map(|(c, _)| c);
                let saves_frame = const_len.is_none() && makes_one_call(func);
                let expand = match const_len {
                    Some(c) => c != 0 && c <= MAX_CONST_INLINE_LEN,
                    None => cold_tiers.tier(bb) == Tier::Hot,
                } && !all_uses_are_eq_ne_zero(func, inst.result);
                if !expand && !saves_frame {
                    continue;
                }
                sites.push(MemcmpSite {
                    bb,
                    call_iid: iid,
                    p1,
                    p2,
                    len_v,
                    len_ty,
                    res_v: inst.result,
                    res_ty,
                    call_aux: inst.aux,
                    first_byte_only: const_len.is_none() && !saves_frame,
                });
                if sites.len() >= MAX_MEMCMP_INLINE_SITES {
                    break;
                }
            }
            if sites.len() >= MAX_MEMCMP_INLINE_SITES {
                break;
            }
        }
        if sites.is_empty() {
            return Ok(preserved);
        }

        sites.reverse();
        for site in sites {
            expand_memcmp_site(func, site);
        }

        Ok(PreservedAnalyses::NONE)
    }
}

struct MemcmpSite {
    bb: BlockId,
    call_iid: InstId,
    p1: ValueId,
    p2: ValueId,
    len_v: ValueId,
    len_ty: TypeId,
    res_v: ValueId,
    res_ty: TypeId,
    call_aux: u16,
    first_byte_only: bool,
}

/// Whether `func` makes a single call outside cold blocks, besides calls it returns with.
fn makes_one_call(func: &Function) -> bool {
    let warm = (0..func.blocks.len()).filter(|&bi| !func.blocks[bi].cold);
    let needs_frame = |iid: &InstId| {
        let next = func.inst_links[iid.index()].next;
        matches!(func.insts[iid.index()].op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
            && !(next.is_valid() && func.insts[next.index()].op == Opcode::Return)
    };
    warm.flat_map(|bi| func.block_insts(BlockId::from_usize(bi))).filter(needs_frame).take(2).count() == 1
}

/// Whether `callee_id` is the extern `memcmp` with its standard signature. `bcmp` only
/// reports equality, which is no cheaper inline than behind the call.
fn is_memcmp(module: &Module, callee_id: FuncId) -> bool {
    let Some(&FuncEntry::Extern(ext_idx)) = module.func_index.get(callee_id.index()) else {
        return false;
    };
    let Some(ext) = module.extern_funcs.get(ext_idx as usize) else {
        return false;
    };
    ext.name.strip_prefix('_').unwrap_or(ext.name.as_str()) == "memcmp"
        && !ext.sig.variadic
        && matches!(
            ext.sig.params[..],
            [TypeId::PTR, TypeId::PTR, TypeId::I32 | TypeId::I64]
        )
        && matches!(ext.sig.returns[..], [TypeId::I32 | TypeId::I64])
}

fn all_uses_are_eq_ne_zero(func: &Function, target: ValueId) -> bool {
    let mut saw_use = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let mut uses_target = false;
            for_each_inst_value_use(func, &inst, |u| {
                if u == target {
                    uses_target = true;
                }
            });
            if !uses_target {
                continue;
            }
            saw_use = true;
            if inst.op != Opcode::ICmp {
                return false;
            }
            let pred = ICmpPred::from_u16(inst.aux);
            if !matches!(pred, Some(ICmpPred::Eq | ICmpPred::Ne)) {
                return false;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return false;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if a == target { b } else { a };
            if const_int_of(func, other).map(|(c, _)| c) != Some(0) {
                return false;
            }
        }
    }
    saw_use
}

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, flags);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_jump(func: &mut Function, bb: BlockId, dst: BlockId) {
    let (ops_start, ops_len) = func.push_operands(&[dst.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
) {
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), then_bb.raw(), else_bb.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_icmp(
    func: &mut Function,
    bb: BlockId,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    append_val_inst(
        func,
        bb,
        Opcode::ICmp,
        TypeId::I1,
        &[a.raw(), b.raw()],
        pred as u16,
        ValueFlags::NONE,
    )
}

fn append_byte_diff(
    func: &mut Function,
    bb: BlockId,
    p1: ValueId,
    p2: ValueId,
    off: u64,
    res_ty: TypeId,
) -> ValueId {
    let (q1, q2) = if off == 0 {
        (p1, p2)
    } else {
        let co = append_const_int(func, bb, TypeId::I64, u128::from(off));
        let a = append_val_inst(
            func,
            bb,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[p1.raw(), co.raw()],
            0,
            ValueFlags::NONE,
        );
        let b = append_val_inst(
            func,
            bb,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[p2.raw(), co.raw()],
            0,
            ValueFlags::NONE,
        );
        (a, b)
    };
    let b1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        TypeId::I8,
        &[q1.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b2 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        TypeId::I8,
        &[q2.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let z1 = append_val_inst(
        func,
        bb,
        Opcode::ZExt,
        res_ty,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let z2 = append_val_inst(
        func,
        bb,
        Opcode::ZExt,
        res_ty,
        &[b2.raw()],
        0,
        ValueFlags::NONE,
    );
    append_val_inst(
        func,
        bb,
        Opcode::Sub,
        res_ty,
        &[z1.raw(), z2.raw()],
        0,
        ValueFlags::NONE,
    )
}

fn emit_word_cmp_result(
    func: &mut Function,
    bb: BlockId,
    aw: ValueId,
    bw: ValueId,
    res_ty: TypeId,
    allow_zero: bool,
) -> ValueId {
    let neg1 = append_const_int(
        func,
        bb,
        res_ty,
        if res_ty == TypeId::I32 {
            u128::from(u32::MAX)
        } else {
            u128::from(u64::MAX)
        },
    );
    let pos1 = append_const_int(func, bb, res_ty, 1);
    let lt = append_icmp(func, bb, ICmpPred::Ult, aw, bw);
    let sign = append_val_inst(
        func,
        bb,
        Opcode::Select,
        res_ty,
        &[lt.raw(), neg1.raw(), pos1.raw()],
        0,
        ValueFlags::NONE,
    );
    if !allow_zero {
        return sign;
    }
    let zero = append_const_int(func, bb, res_ty, 0);
    let eq = append_icmp(func, bb, ICmpPred::Eq, aw, bw);
    append_val_inst(
        func,
        bb,
        Opcode::Select,
        res_ty,
        &[eq.raw(), zero.raw(), sign.raw()],
        0,
        ValueFlags::NONE,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_overlap_chunk_blocks(
    func: &mut Function,
    bb: BlockId,
    cont_bb: BlockId,
    _region: RegionId,
    p1: ValueId,
    p2: ValueId,
    len_v: ValueId,
    len_ty: TypeId,
    word_ty: TypeId,
    word_bytes: u64,
    res_ty: TypeId,
    incomings: &mut Vec<(BlockId, ValueId)>,
) {
    let wb_c = append_const_int(func, bb, len_ty, u128::from(word_bytes));
    let off_raw = append_val_inst(
        func,
        bb,
        Opcode::Sub,
        len_ty,
        &[len_v.raw(), wb_c.raw()],
        0,
        ValueFlags::NONE,
    );
    let off64 = if len_ty == TypeId::I64 {
        off_raw
    } else {
        append_val_inst(
            func,
            bb,
            Opcode::ZExt,
            TypeId::I64,
            &[off_raw.raw()],
            0,
            ValueFlags::NONE,
        )
    };
    let a0 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p1.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b0 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p2.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let p1_hi = append_val_inst(
        func,
        bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p1.raw(), off64.raw()],
        0,
        ValueFlags::NONE,
    );
    let p2_hi = append_val_inst(
        func,
        bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[p2.raw(), off64.raw()],
        0,
        ValueFlags::NONE,
    );
    let a1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p1_hi.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let b1 = append_val_inst(
        func,
        bb,
        Opcode::Load,
        word_ty,
        &[p2_hi.raw(), 1],
        0,
        ValueFlags::NONE,
    );

    let aw0 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[a0.raw()],
        0,
        ValueFlags::NONE,
    );
    let bw0 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[b0.raw()],
        0,
        ValueFlags::NONE,
    );
    let aw1 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[a1.raw()],
        0,
        ValueFlags::NONE,
    );
    let bw1 = append_val_inst(
        func,
        bb,
        Opcode::Bswap,
        word_ty,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let ne0 = append_icmp(func, bb, ICmpPred::Ne, a0, b0);
    let fa = append_val_inst(
        func,
        bb,
        Opcode::Select,
        word_ty,
        &[ne0.raw(), aw0.raw(), aw1.raw()],
        0,
        ValueFlags::NONE,
    );
    let fb = append_val_inst(
        func,
        bb,
        Opcode::Select,
        word_ty,
        &[ne0.raw(), bw0.raw(), bw1.raw()],
        0,
        ValueFlags::NONE,
    );
    let res = emit_word_cmp_result(func, bb, fa, fb, res_ty, true);
    append_jump(func, bb, cont_bb);
    incomings.push((bb, res));
}

/// Compares lengths 2 to 16 whose first bytes are equal; returns the entry block.
fn expand_length_dispatch(
    func: &mut Function,
    s: &MemcmpSite,
    region: RegionId,
    c0_res: ValueId,
    cont_bb: BlockId,
    bb_fallback: BlockId,
    incomings: &mut Vec<(BlockId, ValueId)>,
) -> BlockId {
    let [bb_gt1, bb_lt4, bb_2_3, bb_len2, bb_b2, bb_le8, bb_4_8, bb_le16, bb_9_16] =
        std::array::from_fn(|_| {
            let bb = func.create_block();
            func.blocks[bb.index()].region = region;
            bb
        });

    let c1_len = append_const_int(func, bb_gt1, s.len_ty, 1);
    let is_one = append_icmp(func, bb_gt1, ICmpPred::Eq, s.len_v, c1_len);
    append_branch(func, bb_gt1, is_one, cont_bb, bb_lt4);
    incomings.push((bb_gt1, c0_res));

    let c4_len = append_const_int(func, bb_lt4, s.len_ty, 4);
    let lt4 = append_icmp(func, bb_lt4, ICmpPred::Ult, s.len_v, c4_len);
    append_branch(func, bb_lt4, lt4, bb_2_3, bb_le8);

    let d1 = append_byte_diff(func, bb_2_3, s.p1, s.p2, 1, s.res_ty);
    let b1_ne = append_icmp(func, bb_2_3, ICmpPred::Ne, d1, c0_res);
    append_branch(func, bb_2_3, b1_ne, cont_bb, bb_len2);
    incomings.push((bb_2_3, d1));

    let c2_len = append_const_int(func, bb_len2, s.len_ty, 2);
    let is_two = append_icmp(func, bb_len2, ICmpPred::Eq, s.len_v, c2_len);
    append_branch(func, bb_len2, is_two, cont_bb, bb_b2);
    incomings.push((bb_len2, c0_res));

    let d2 = append_byte_diff(func, bb_b2, s.p1, s.p2, 2, s.res_ty);
    append_jump(func, bb_b2, cont_bb);
    incomings.push((bb_b2, d2));

    let c8_len = append_const_int(func, bb_le8, s.len_ty, 8);
    let le8 = append_icmp(func, bb_le8, ICmpPred::Ule, s.len_v, c8_len);
    append_branch(func, bb_le8, le8, bb_4_8, bb_le16);

    emit_overlap_chunk_blocks(
        func,
        bb_4_8,
        cont_bb,
        region,
        s.p1,
        s.p2,
        s.len_v,
        s.len_ty,
        TypeId::I32,
        4,
        s.res_ty,
        incomings,
    );

    let c16_len = append_const_int(func, bb_le16, s.len_ty, 16);
    let le16 = append_icmp(func, bb_le16, ICmpPred::Ule, s.len_v, c16_len);
    append_branch(func, bb_le16, le16, bb_9_16, bb_fallback);

    emit_overlap_chunk_blocks(
        func,
        bb_9_16,
        cont_bb,
        region,
        s.p1,
        s.p2,
        s.len_v,
        s.len_ty,
        TypeId::I64,
        8,
        s.res_ty,
        incomings,
    );
    bb_gt1
}

fn expand_memcmp_site(func: &mut Function, s: MemcmpSite) {
    let region = func.blocks[s.bb.index()].region;

    let cont_bb = func.create_block();
    func.blocks[cont_bb.index()].region = region;
    func.blocks[cont_bb.index()].cold = func.blocks[s.bb.index()].cold;

    let first_after = func.inst_links[s.call_iid.index()].next;
    let old_last = func.blocks[s.bb.index()].last_inst;
    let old_succs: Vec<BlockId> = if old_last.is_valid() {
        func.terminator_succs(&func.insts[old_last.index()])
    } else {
        Vec::new()
    };

    let prev_of_call = func.inst_links[s.call_iid.index()].prev;
    if prev_of_call.is_valid() {
        func.inst_links[prev_of_call.index()].next = InstId::INVALID;
    } else {
        func.blocks[s.bb.index()].first_inst = InstId::INVALID;
    }
    func.blocks[s.bb.index()].last_inst = prev_of_call;
    func.inst_links[s.call_iid.index()].prev = InstId::INVALID;
    func.inst_links[s.call_iid.index()].next = InstId::INVALID;
    func.inst_links[s.call_iid.index()].block = BlockId::INVALID;

    if first_after.is_valid() {
        func.inst_links[first_after.index()].prev = InstId::INVALID;
        func.blocks[cont_bb.index()].first_inst = first_after;
        func.blocks[cont_bb.index()].last_inst = old_last;
        let mut cur = first_after;
        while cur.is_valid() {
            func.inst_links[cur.index()].block = cont_bb;
            cur = func.inst_links[cur.index()].next;
        }
    }
    for succ in old_succs {
        rename_phi_pred(func, succ, s.bb, cont_bb);
    }

    let bb_b0 = func.create_block();
    let bb_fallback = func.create_block();
    for b in [bb_b0, bb_fallback] {
        func.blocks[b.index()].region = region;
    }

    let mut incomings: Vec<(BlockId, ValueId)> = Vec::with_capacity(12);

    let c0_len = append_const_int(func, s.bb, s.len_ty, 0);
    let c0_res = append_const_int(func, s.bb, s.res_ty, 0);
    let is_zero = append_icmp(func, s.bb, ICmpPred::Eq, s.len_v, c0_len);
    append_branch(func, s.bb, is_zero, cont_bb, bb_b0);
    incomings.push((s.bb, c0_res));

    let d0 = append_byte_diff(func, bb_b0, s.p1, s.p2, 0, s.res_ty);
    let b0_ne = append_icmp(func, bb_b0, ICmpPred::Ne, d0, c0_res);
    let bb_equal = if s.first_byte_only {
        bb_fallback
    } else {
        expand_length_dispatch(func, &s, region, c0_res, cont_bb, bb_fallback, &mut incomings)
    };
    append_branch(func, bb_b0, b0_ne, cont_bb, bb_equal);
    incomings.push((bb_b0, d0));

    let fb_res = append_val_inst(
        func,
        bb_fallback,
        Opcode::Call,
        s.res_ty,
        &[s.p1.raw(), s.p2.raw(), s.len_v.raw()],
        s.call_aux,
        ValueFlags::NONE,
    );
    append_jump(func, bb_fallback, cont_bb);
    incomings.push((bb_fallback, fb_res));

    let mut phi_words = Vec::with_capacity(incomings.len() * 2);
    for (pred, val) in incomings {
        phi_words.push(pred.raw());
        phi_words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&phi_words);
    let phi_inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: s.res_v,
        ops_start,
        ops_len,
        aux: 0,
    };
    let cont_first = func.blocks[cont_bb.index()].first_inst;
    let phi_iid = if cont_first.is_valid() {
        func.insert_inst_before(cont_first, phi_inst)
    } else {
        func.append_inst(cont_bb, phi_inst)
    };
    func.values[s.res_v.index()].def = phi_iid.raw();
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        ExternAction, InterpConfig, InterpError, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, ShadowMemory, Signature, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    fn memcmp_host(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p1) = args[0] else {
            panic!("expected ptr arg0");
        };
        let InterpValue::Ptr(p2) = args[1] else {
            panic!("expected ptr arg1");
        };
        let InterpValue::Int { bits, .. } = args[2] else {
            panic!("expected int len");
        };
        let n = bits as usize;
        if n == 0 {
            return Ok(ExternAction::Return(vec![InterpValue::i32(0)]));
        }
        let b1 = mem.read_alloc_bytes(p1.alloc.unwrap()).unwrap();
        let b2 = mem.read_alloc_bytes(p2.alloc.unwrap()).unwrap();
        let o1 = p1.offset as usize;
        let o2 = p2.offset as usize;
        let r = match b1[o1..o1 + n].cmp(&b2[o2..o2 + n]) {
            std::cmp::Ordering::Less => -1i32,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        Ok(ExternAction::Return(vec![InterpValue::i32(r)]))
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Site {
        Straight,
        InLoop,
        OnlyCall,
    }

    fn fixture(site: Site, const_len: Option<u64>) -> (Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let params = vec![TypeId::PTR, TypeId::PTR, TypeId::I64];
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            Signature::new(params.clone(), vec![TypeId::I32], CallingConv::C),
        );
        let step_fn = mb.declare_extern("step", Signature::new(vec![], vec![], CallingConv::C));
        let fid =
            mb.declare_function("cmp", params, vec![TypeId::I32], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (a, b) = (fb.param(0), fb.param(1));
        let one = fb.const_int(TypeId::I64, 1);
        let n = const_len.map_or(fb.param(2), |c| fb.const_int(TypeId::I64, u128::from(c)));
        if site == Site::Straight {
            let r = fb.call(memcmp_fn, &[a, b, n], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
        } else if site == Site::OnlyCall {
            let r = fb.call(memcmp_fn, &[a, b, n], TypeId::I32, None, None).unwrap();
            let zero = fb.const_int(TypeId::I32, 0);
            let differs = fb.icmp(ICmpPred::Ne, r, zero);
            let differs = fb.cast(Opcode::ZExt, differs, TypeId::I32);
            fb.ret(&[differs]);
        } else {
            let start = fb.const_int(TypeId::I64, 0);
            let (body, exit) = (fb.create_block(), fb.create_block());
            fb.jump(body);
            fb.switch_to_block(body);
            let (phi, i) = fb.phi(TypeId::I64, &[(entry, start)]);
            let r = fb.call(memcmp_fn, &[a, b, n], TypeId::I32, None, None).unwrap();
            fb.call(step_fn, &[], TypeId::VOID, None, None);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.add_phi_incoming(phi, body, next);
            let more = fb.icmp(ICmpPred::Ult, i, one);
            fb.branch(more, body, exit);
            fb.switch_to_block(exit);
            fb.ret(&[r]);
        }
        fb.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid)
    }

    fn optimize(m: &mut Module) -> PreservedAnalyses {
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, m.target);
        let mut f = m.functions[0].clone();
        let preserved = MemcmpInlinePass
            .run(&mut f, Some(m), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        m.functions[0] = f;
        verify_module(m).unwrap();
        preserved
    }

    type Host = fn(&mut ShadowMemory, &[InterpValue]) -> Result<ExternAction, InterpError>;

    fn no_library_call(
        _: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        panic!("library call for length {:?}", args[2]);
    }

    fn compare(m: &Module, fid: FuncId, a: &[u8], b: &[u8], host: Host) -> i32 {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        interp.register_extern("memcmp", host);
        interp.register_extern("step", |_, _| Ok(ExternAction::Return(vec![])));
        let mut pointer = |bytes: &[u8]| match bytes {
            [] => wz_ir::Pointer { alloc: None, offset: 1 },
            _ => interp.memory_mut().alloc_external(bytes, 1, false),
        };
        let args = [
            InterpValue::Ptr(pointer(a)),
            InterpValue::Ptr(pointer(b)),
            InterpValue::i64(a.len() as i64),
        ];
        match interp.run(fid, &args).unwrap().status {
            InterpStatus::Returned(vals) => match vals[0] {
                InterpValue::Int { bits, .. } => (bits as i32).signum(),
                _ => panic!("expected int return"),
            },
            other => panic!("unexpected status: {other:?}"),
        }
    }

    fn cases(len: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        let base: Vec<u8> = (0..len).map(|i| (0x41 + (i as u8 * 7)) ^ 0x10).collect();
        let mut out = vec![(base.clone(), base.clone())];
        for pos in 0..len {
            for (x, y) in [(1, 2), (0x7f, 0x80), (0x00, 0xff)] {
                let (mut lo, mut hi) = (base.clone(), base.clone());
                lo[pos] = x;
                hi[pos] = y;
                out.push((lo.clone(), hi.clone()));
                out.push((hi, lo));
            }
        }
        out
    }

    #[test]
    fn constant_lengths_expand_without_a_library_call() {
        for len in 1..=16usize {
            let (mut m, fid) = fixture(Site::Straight, Some(len as u64));
            assert_eq!(optimize(&mut m), PreservedAnalyses::NONE);
            for (a, b) in cases(len) {
                let want = a.cmp(&b) as i32;
                assert_eq!(compare(&m, fid, &a, &b, no_library_call), want, "len={len} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn dynamic_ordering_in_a_loop_tests_only_the_first_byte_inline() {
        let (mut m, fid) = fixture(Site::InLoop, None);
        let before = m.functions[0].insts.len();
        assert_eq!(optimize(&mut m), PreservedAnalyses::NONE);
        assert!(m.functions[0].insts.len() - before < 20);
        for len in 0..=24usize {
            for (a, b) in cases(len) {
                let decided = len == 0 || a[0] != b[0];
                let host = if decided { no_library_call } else { memcmp_host };
                let want = a.cmp(&b) as i32;
                assert_eq!(compare(&m, fid, &a, &b, host), want, "len={len} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn the_only_call_of_a_function_compares_short_lengths_inline() {
        let (mut m, fid) = fixture(Site::OnlyCall, None);
        assert_eq!(optimize(&mut m), PreservedAnalyses::NONE);
        for len in 0..=24usize {
            for (a, b) in cases(len) {
                let host = if len <= 16 { no_library_call } else { memcmp_host };
                let want = i32::from(a != b);
                assert_eq!(compare(&m, fid, &a, &b, host), want, "len={len} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn dynamic_ordering_outside_a_loop_stays_a_library_call() {
        let (mut m, _) = fixture(Site::Straight, None);
        let before = m.functions[0].insts.len();
        assert_eq!(optimize(&mut m), PreservedAnalyses::ALL);
        assert_eq!(m.functions[0].insts.len(), before);
    }
}
