use super::*;

#[test]
fn elides_mid_function_unreachable_brk_after_call_and_keeps_trailing_and_trap() {
    let mut vc = VCode::default();
    let push = |vc: &mut VCode, kind: MKind, is_call: bool| {
        vc.insts.push(crate::vcode::VInst {
            kind,
            ops_start: 0,
            ops_len: 0,
            is_call,
            move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
    };
    // b0: Call; Unreachable (mid-function -> brk #1 elided)
    push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(5)) }, true);
    push(&mut vc, MKind::Unreachable { imm: 1 }, false);
    // b1: Call; Trap (explicit Trap -> brk #1 kept)
    push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(6)) }, true);
    push(&mut vc, MKind::Trap { imm: 1 }, false);
    // b2: Nop; Unreachable (collapsed into b1's Trap via trap_tail_labels!)
    push(&mut vc, MKind::Nop, false);
    push(&mut vc, MKind::Unreachable { imm: 1 }, false);
    // b3: Call; Unreachable (trailing at code_end -> brk #1 elided too)
    push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(7)) }, true);
    push(&mut vc, MKind::Unreachable { imm: 1 }, false);
    vc.blocks.push(crate::vcode::VBlock { start: 0, end: 2, ..crate::vcode::VBlock::default() });
    vc.blocks.push(crate::vcode::VBlock { start: 2, end: 4, ..crate::vcode::VBlock::default() });
    vc.blocks.push(crate::vcode::VBlock { start: 4, end: 6, ..crate::vcode::VBlock::default() });
    vc.blocks.push(crate::vcode::VBlock { start: 6, end: 8, ..crate::vcode::VBlock::default() });

    let alloc = AllocOutput {
        inst_op_start: vec![0; 9],
        ..AllocOutput::default()
    };
    let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let ctx = crate::ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&mi_m, &ctx);
    let lowered = Lowered {
        vcode: vc,
        frame_objs: Vec::new(),
        out_args: 0,
        landing_pads: Vec::new(),
        itanium_personality: None,
        itanium_landing_pads: Vec::new(),
        has_calls: true,
        has_inline_asm: false,
        force_fp: false,
        is_naked: false,
    };
    for shrink_wrap in [None, Some(crate::frame::ShrinkWrapPlan { slow_bb: 0, framed: vec![true; 4], head_teardowns: vec![], tail_teardowns: vec![] })] {
        let layout = FrameLayout { os: Os::MacOs, shrink_wrap, ..FrameLayout::default() };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, false, 0, OptLevel::Default).unwrap();
        let ws: Vec<u32> = em.asm.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        assert_eq!(ws.iter().filter(|&&w| w == brk1).count(), 1, "expected 1 brk #1 total: {ws:#x?}");
        assert_ne!(ws.last().copied(), Some(brk1), "a call that never returns ends the function");
        assert!(!ws.windows(2).any(|w| w == [brk1, brk1]), "no consecutive brk; brk allowed");
    }
}
