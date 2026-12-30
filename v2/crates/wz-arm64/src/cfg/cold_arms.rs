use wz_ir::{BlockId, Function, Opcode};

use super::MBlockInfo;

const MAX_ARM_INSTS: usize = 12;

/// A cold block that its branch skips over, and that falls into the code after it.
pub(super) struct ColdArm {
    pub(super) branch: usize,
    pub(super) block: usize,
}

/// Cold arms to lay out in line: out of line each costs a jump back, and in straight code
/// that saves the common path nothing but a short forward branch. A function whose common
/// path makes no call keeps them out of line, since they are what needs its frame.
pub(super) fn inline_arms(f: &Function, blocks: &[MBlockInfo]) -> Vec<ColdArm> {
    let calls = |ir: BlockId| {
        f.block_insts(ir).any(|inst| {
            matches!(
                f.insts[inst.index()].op,
                Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
            )
        })
    };
    if !blocks.iter().any(|b| !b.cold && b.ir.is_some_and(calls)) {
        return Vec::new();
    }
    (1..blocks.len()).filter_map(|block| inline_arm(f, blocks, block)).collect()
}

fn inline_arm(f: &Function, blocks: &[MBlockInfo], block: usize) -> Option<ColdArm> {
    let arm = &blocks[block];
    let (&[branch], &[join]) = (arm.preds.as_slice(), arm.succs.as_slice()) else {
        return None;
    };
    let from = &blocks[branch as usize];
    let straight = |b: &MBlockInfo| !b.cold && b.loop_depth == 0;
    let skips = |to: u32| {
        let next = &blocks[to as usize];
        to == join || (next.ir.is_none() && !next.cold && next.succs == [join])
    };
    let fits = arm.cold
        && straight(from)
        && straight(&blocks[join as usize])
        && from.succs.len() == 2
        && from.succs.iter().any(|&to| to != block as u32 && skips(to))
        && f.block_insts(arm.ir?).take(MAX_ARM_INSTS + 1).count() <= MAX_ARM_INSTS;
    fits.then_some(ColdArm {
        branch: branch as usize,
        block,
    })
}

#[cfg(test)]
mod tests {
    use wz_ir::{BlockId, ICmpPred, ModuleBuilder, Signature, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use super::super::build_with_opt;

    fn order(join_calls: bool) -> (u32, u32) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let free = mb.declare_extern("free", Signature::new(vec![], vec![], CallingConv::C));
        let fid = mb.declare_function("f", vec![TypeId::I64], vec![], CallingConv::C);
        let blocks: [BlockId; 3];
        {
            let mut fb = mb.build_function(fid);
            blocks = std::array::from_fn(|_| fb.create_block());
            let [entry, arm, join] = blocks;
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let empty = fb.icmp(ICmpPred::Eq, fb.param(0), zero);
            fb.branch(empty, join, arm);
            fb.switch_to_block(arm);
            fb.call(free, &[], TypeId::VOID, None, None);
            fb.jump(join);
            fb.switch_to_block(join);
            if join_calls {
                fb.call(free, &[], TypeId::VOID, None, None);
            }
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        let f = m.defined_func_mut(fid).unwrap();
        f.blocks[blocks[1].index()].cold = true;
        let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
        let place = |b: BlockId| cfg.ir_to_m[b.index()].unwrap();
        assert!(cfg.blocks[place(blocks[1]) as usize].cold);
        (place(blocks[1]), place(blocks[2]))
    }

    #[test]
    fn a_cold_arm_that_rejoins_falls_through() {
        let (arm, join) = order(true);
        assert!(arm < join);
    }

    #[test]
    fn a_cold_arm_that_alone_needs_the_frame_stays_out_of_line() {
        let (arm, join) = order(false);
        assert!(join < arm);
    }
}
