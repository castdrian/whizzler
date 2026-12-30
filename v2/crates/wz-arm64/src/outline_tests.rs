use super::*;
use wz_ir::FuncId;

#[test]
fn skips_functions_with_soft_flushed_literal_pool_ending_in_ret_word() {
    // Two identical functions whose trailing 16B literal pool ends with RET_WORD (0xD65F_03C0)
    // and whose code_end equals bytes.len() (soft-flushed before code_end_lbl).
    let words: [u32; 6] = [
        0xD503_201F, // nop
        RET_WORD,    // real ret
        0x0000_0000, // literal pool data
        0x0000_0000,
        0x0000_0000,
        RET_WORD,    // literal pool bytes matching RET_WORD
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let make_fn = |id: u32| CompiledFunction {
        func: FuncId::new(id),
        bytes: bytes.clone(),
        relocs: Vec::new(),
        align: 16,
        unwind: frameless_stub_unwind(ObjectFormat::MachO),
        inst_offsets: Vec::new(),
    };
    let mut funcs = vec![make_fn(0), make_fn(1)];
    let metas = vec![
        OutlineFuncMeta {
            code_end: bytes.len() as u32,
            prolog_end: 0,
            has_jump_table: false,
            has_shrink_wrap: false,
            has_literal_pool: true,
            has_out_args: false,
            is_cold: false,
            non_code_ranges: Vec::new(),
            pc_rel_targets: Vec::new(),
            dead_ends: vec![],
            shrink_wrap: None,
        };
        2
    ];
    let mut next_sym = 100u32;
    let outlined = outline_module_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
    assert!(
        outlined.is_empty(),
        "functions with has_literal_pool=true must never be tail-outlined"
    );
    assert_eq!(funcs[0].bytes, bytes);
    assert_eq!(funcs[1].bytes, bytes);
}

#[test]
fn cold_tails_outlines_panic_and_trap_tails_without_touching_hot_epilogues() {
    let mov_x0_7 = encode(&A64Inst::MovWide {
        op: crate::enc::MovWideOp::Movz,
        size: crate::enc::Size::X,
        rd: crate::enc::Gpr::new(0),
        imm16: 7,
        shift: 0,
    });
    let mov_x1_9 = encode(&A64Inst::MovWide {
        op: crate::enc::MovWideOp::Movz,
        size: crate::enc::Size::X,
        rd: crate::enc::Gpr::new(1),
        imm16: 9,
        shift: 0,
    });
    let bl_word = 0x9400_0000u32;
    let brk_1 = encode(&A64Inst::Brk { imm: 1 });
    let udf_0 = encode(&A64Inst::Udf { imm: 0 });
    let nop = encode(&A64Inst::Nop);
    let mov_sp_fp = encode(&A64Inst::mov(
        crate::enc::Size::X,
        crate::enc::Gpr::SP,
        crate::enc::Gpr::FP,
    ));
    let ldp_fp_lr = encode(&A64Inst::LoadStorePair {
        op: crate::enc::PairOp::LdpX,
        rt: crate::enc::Gpr::FP,
        rt2: crate::enc::Gpr::LR,
        rn: crate::enc::Gpr::SP,
        mode: crate::enc::PairMode::PostIndex,
        offset: 16,
    });

    let panic_words = [nop, mov_x0_7, mov_x1_9, bl_word, brk_1];
    let panic_bytes: Vec<u8> = panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let panic_reloc = Relocation {
        offset: 12,
        symbol: ObjSymbolId(50),
        kind: RelocKind::Arm64Call26,
        addend: 0,
    };

    let trap_words = [nop, mov_x0_7, mov_x1_9, udf_0];
    let trap_bytes: Vec<u8> = trap_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let epil_words = [nop, mov_sp_fp, ldp_fp_lr, RET_WORD];
    let epil_bytes: Vec<u8> = epil_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mk = |id: u32, bytes: &[u8], relocs: Vec<Relocation>| CompiledFunction {
        func: FuncId::new(id),
        bytes: bytes.to_vec(),
        relocs,
        align: 4,
        unwind: frameless_stub_unwind(ObjectFormat::MachO),
        inst_offsets: Vec::new(),
    };
    let mut funcs = vec![
        mk(0, &panic_bytes, vec![panic_reloc.clone()]),
        mk(1, &panic_bytes, vec![panic_reloc.clone()]),
        mk(2, &panic_bytes, vec![panic_reloc.clone()]),
        mk(3, &panic_bytes, vec![panic_reloc.clone()]),
        mk(4, &trap_bytes, Vec::new()),
        mk(5, &trap_bytes, Vec::new()),
        mk(6, &trap_bytes, Vec::new()),
        mk(7, &epil_bytes, Vec::new()),
        mk(8, &epil_bytes, Vec::new()),
        mk(9, &epil_bytes, Vec::new()),
        mk(10, &epil_bytes, Vec::new()),
    ];
    let metas: Vec<OutlineFuncMeta> = funcs
        .iter()
        .map(|cf| OutlineFuncMeta {
            code_end: cf.bytes.len() as u32,
            prolog_end: 4,
            has_jump_table: false,
            has_shrink_wrap: false,
            has_literal_pool: false,
            has_out_args: false,
            is_cold: false,
            non_code_ranges: Vec::new(),
            pc_rel_targets: Vec::new(),
            dead_ends: vec![],
            shrink_wrap: None,
        })
        .collect();

    let mut next_sym = 200u32;
    let outlined =
        outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);

    // Both the panic tail (`bl; brk #1`) and trap tail (`udf #0`) must be outlined.
    assert_eq!(outlined.len(), 2, "expected 2 cold stubs, got {outlined:?}");
    assert!(outlined.iter().all(|o| o.name.starts_with("__wz_out_")));
    let stp_fp_lr = encode(&A64Inst::LoadStorePair {
        op: PairOp::StpX,
        rt: Gpr::FP,
        rt2: Gpr::LR,
        rn: Gpr::SP,
        mode: PairMode::PreIndex,
        offset: -16,
    });
    let mov_fp_sp = encode(&A64Inst::mov(Size::X, Gpr::FP, Gpr::SP));
    let panic_stub = outlined
        .iter()
        .find(|o| o.relocs.len() == 1 && o.relocs[0].symbol == ObjSymbolId(50))
        .expect("expected panic stub");
    assert_eq!(panic_stub.relocs[0].offset, 16, "bl reloc must shift by +8 for frame prologue");
    assert!(matches!(
        panic_stub.unwind,
        UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAME, .. }
    ));
    let stub_words = words_of(&panic_stub.bytes).unwrap();
    assert_eq!(&stub_words[..2], &[stp_fp_lr, mov_fp_sp]);

    let trap_stub = outlined
        .iter()
        .find(|o| o.relocs.is_empty())
        .expect("expected trap stub");
    assert!(matches!(
        trap_stub.unwind,
        UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAMELESS, .. }
    ));

    // Panic callers must end in `bl __wz_out_*; brk #1` (12 bytes: `nop`, `bl`, `brk #1`).
    for cf in &funcs[..4] {
        assert_eq!(cf.bytes.len(), 12);
        let ws = words_of(&cf.bytes).unwrap();
        assert_eq!(ws[1], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[2], brk_1);
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.offset == 4 && r.kind == RelocKind::Arm64Call26)
        );
    }
    // Trap callers remain `b __wz_out_*` (8 bytes: `nop`, `b`).
    for cf in &funcs[4..7] {
        assert_eq!(cf.bytes.len(), 8);
        assert!(
            cf.relocs
                .iter()
                .any(|r| r.offset == 4 && r.kind == RelocKind::Arm64Branch26)
        );
    }
    // Normal hot epilogue functions must remain completely untouched.
    for cf in &funcs[7..] {
        assert_eq!(cf.bytes, epil_bytes);
        assert!(cf.relocs.is_empty());
    }

    // ELF emits 0-CSR DWARF CFI for framed panic stubs.
    let mut elf_funcs = vec![
        mk(0, &panic_bytes, vec![panic_reloc.clone()]),
        mk(1, &panic_bytes, vec![panic_reloc.clone()]),
        mk(2, &panic_bytes, vec![panic_reloc.clone()]),
        mk(3, &panic_bytes, vec![panic_reloc.clone()]),
    ];
    let elf_metas = vec![
        OutlineFuncMeta {
            code_end: panic_bytes.len() as u32,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        };
        4
    ];
    let elf_out =
        outline_module_cold_tails(&mut elf_funcs, &elf_metas, ObjectFormat::Elf, &mut next_sym, 0);
    assert_eq!(elf_out.len(), 1);
    assert!(matches!(
        &elf_out[0].unwind,
        UnwindRecord::DwarfCfi { cfi_ops, .. } if cfi_ops == &[
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfaOffset(16),
            CfiOp::Offset { reg: 29, offset: -16 },
            CfiOp::Offset { reg: 30, offset: -8 },
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfaRegister(29),
        ]
    ));

    // COFF skips `bl; brk` panic tails under `cold_tails_only`, while still outlining trap tails.
    let mut coff_funcs = vec![
        mk(0, &panic_bytes, vec![panic_reloc.clone()]),
        mk(1, &panic_bytes, vec![panic_reloc.clone()]),
        mk(2, &panic_bytes, vec![panic_reloc.clone()]),
        mk(3, &panic_bytes, vec![panic_reloc.clone()]),
        mk(4, &trap_bytes, Vec::new()),
        mk(5, &trap_bytes, Vec::new()),
        mk(6, &trap_bytes, Vec::new()),
    ];
    let coff_metas: Vec<OutlineFuncMeta> = coff_funcs
        .iter()
        .map(|cf| OutlineFuncMeta {
            code_end: cf.bytes.len() as u32,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        })
        .collect();
    let coff_out = outline_module_cold_tails(
        &mut coff_funcs,
        &coff_metas,
        ObjectFormat::Coff,
        &mut next_sym,
        0,
    );
    assert_eq!(coff_out.len(), 1);
    assert!(coff_out[0].relocs.is_empty());
    for cf in &coff_funcs[..4] {
        assert_eq!(cf.bytes, panic_bytes);
    }

    // Reject any `sp`-touching instruction inside framed `cold_tails_only` panic tails.
    let add_sp = encode(&A64Inst::add_imm(
        crate::enc::AddSubOp::Add,
        Size::X,
        Gpr::new(0),
        Gpr::SP,
        16,
    ));
    let sp_panic_words = [nop, add_sp, mov_x0_7, mov_x1_9, bl_word, brk_1];
    let sp_panic_bytes: Vec<u8> = sp_panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sp_reloc = Relocation {
        offset: 16,
        symbol: ObjSymbolId(50),
        kind: RelocKind::Arm64Call26,
        addend: 0,
    };
    let mut sp_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk(id, &sp_panic_bytes, vec![sp_reloc.clone()]))
        .collect();
    let sp_metas = vec![
        OutlineFuncMeta {
            code_end: sp_panic_bytes.len() as u32,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        };
        4
    ];
    // `mov_x0_7; mov_x1_9; bl; brk` after `add_sp` IS safe (4 words, doesn't touch sp),
    // while `add_sp` itself must NEVER be pulled into the stub.
    let sp_out = outline_module_cold_tails(
        &mut sp_funcs,
        &sp_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
    );
    assert_eq!(sp_out.len(), 1);
    assert!(
        !words_of(&sp_out[0].bytes).unwrap().contains(&add_sp),
        "framed panic stub must never contain an sp-touching instruction"
    );

    // Reject callers with `has_out_args: true` (framed stub shifts SP by -16,
    // which would corrupt outgoing stack args at `[sp, #0..]`).
    let mut outarg_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk(id, &panic_bytes, vec![panic_reloc.clone()]))
        .collect();
    let outarg_metas = vec![
        OutlineFuncMeta {
            code_end: panic_bytes.len() as u32,
            prolog_end: 4,
            has_out_args: true,
            ..OutlineFuncMeta::default()
        };
        4
    ];
    assert!(
        outline_module_cold_tails(
            &mut outarg_funcs,
            &outarg_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "framed panic outlining must skip functions with outgoing stack arguments"
    );

    // Allow epilogue (`...; ret`) outlining in cold-tail mode strictly when `is_cold: true`.
    let mut cold_epil_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk(id, &epil_bytes, Vec::new()))
        .collect();
    let cold_epil_metas: Vec<OutlineFuncMeta> = cold_epil_funcs
        .iter()
        .enumerate()
        .map(|(i, cf)| OutlineFuncMeta {
            code_end: cf.bytes.len() as u32,
            prolog_end: 4,
            is_cold: i < 2,
            ..OutlineFuncMeta::default()
        })
        .collect();
    let cold_epil_out = outline_module_cold_tails(
        &mut cold_epil_funcs,
        &cold_epil_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
    );
    assert_eq!(cold_epil_out.len(), 1, "expected 1 cold epilogue stub");
    assert!(cold_epil_out[0].name.starts_with("__wz_epil_"));
    assert_eq!(cold_epil_funcs[0].bytes.len(), 8);
    assert_eq!(cold_epil_funcs[1].bytes.len(), 8);
    assert_eq!(cold_epil_funcs[2].bytes, epil_bytes, "non-cold epilogue must stay untouched");
    assert_eq!(cold_epil_funcs[3].bytes, epil_bytes, "non-cold epilogue must stay untouched");

    // Reject FP (`x29`) loads (e.g. incoming stack args `[x29, #16]`) inside framed stubs.
    let ldr_fp_inarg = encode(&A64Inst::ldst(
        crate::enc::LdStOp::LdrX,
        Gpr::new(0),
        Gpr::FP,
        crate::enc::AddrMode::Scaled(16),
    ));
    let fp_panic_words = [nop, ldr_fp_inarg, mov_x1_9, bl_word, brk_1];
    let fp_panic_bytes: Vec<u8> = fp_panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut fp_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk(id, &fp_panic_bytes, vec![panic_reloc.clone()]))
        .collect();
    let fp_metas = vec![
        OutlineFuncMeta {
            code_end: fp_panic_bytes.len() as u32,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        };
        4
    ];
    assert!(
        outline_module_cold_tails(
            &mut fp_funcs,
            &fp_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "framed panic outlining must never pull FP-relative loads into a framed stub"
    );
}

#[test]
fn cold_tails_outlines_adrp_pageoff_pairs_and_guards_splits_and_lsda() {
    use wz_obj::{ItaniumCallSite, ItaniumLsda};

    let nop = encode(&A64Inst::Nop);
    let adrp_x0 = encode(&A64Inst::Adrp {
        rd: Gpr::new(0),
        pages: 0,
    });
    let add_x0 = encode(&A64Inst::add_imm(
        crate::enc::AddSubOp::Add,
        Size::X,
        Gpr::new(0),
        Gpr::new(0),
        0,
    ));
    let ldr_x1 = encode(&A64Inst::ldst(
        crate::enc::LdStOp::LdrX,
        Gpr::new(1),
        Gpr::new(0),
        crate::enc::AddrMode::Scaled(0),
    ));
    let bl_word = 0x9400_0000u32;
    let brk_1 = encode(&A64Inst::Brk { imm: 1 });
    let panic_sym = ObjSymbolId(50);
    let loc_sym = ObjSymbolId(77);

    let mk_fn = |id: u32,
                 words: &[u32],
                 relocs: Vec<Relocation>,
                 unwind: UnwindRecord,
                 inst_offsets: Vec<(u32, u32)>| CompiledFunction {
        func: FuncId::new(id),
        bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        relocs,
        align: 4,
        unwind,
        inst_offsets,
    };
    let meta_of = |cf: &CompiledFunction, prolog_end: u32| OutlineFuncMeta {
        code_end: cf.bytes.len() as u32,
        prolog_end,
        has_jump_table: false,
        has_shrink_wrap: false,
        has_literal_pool: false,
        has_out_args: false,
        is_cold: false,
        non_code_ranges: Vec::new(),
        pc_rel_targets: Vec::new(),
        dead_ends: vec![],
        shrink_wrap: None,
    };

    // 1. Paired `adrp + add` panic sites with debug `inst_offsets` are outlined cleanly.
    let pair_words = [nop, adrp_x0, add_x0, bl_word, brk_1];
    let pair_relocs = vec![
        Relocation {
            offset: 4,
            symbol: loc_sym,
            kind: RelocKind::Arm64Page21,
            addend: 8,
        },
        Relocation {
            offset: 8,
            symbol: loc_sym,
            kind: RelocKind::Arm64PageOff12,
            addend: 8,
        },
        Relocation {
            offset: 12,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        },
    ];
    let mut funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &pair_words,
                pair_relocs.clone(),
                frameless_stub_unwind(ObjectFormat::MachO),
                vec![(10, 0), (11, 8), (12, 12), (13, 16)],
            )
        })
        .collect();
    let metas: Vec<OutlineFuncMeta> = funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    let mut next_sym = 300u32;
    let out = outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].relocs.len(), 3);
    assert_eq!(out[0].relocs[0].offset, 8);
    assert_eq!(out[0].relocs[0].kind, RelocKind::Arm64Page21);
    assert_eq!(out[0].relocs[1].offset, 12);
    assert_eq!(out[0].relocs[1].kind, RelocKind::Arm64PageOff12);
    assert_eq!(out[0].relocs[2].offset, 16);
    assert_eq!(out[0].relocs[2].kind, RelocKind::Arm64Call26);
    // Debug line entry at offset 8 (>= cut_byte=4) is re-anchored to the `bl` at 4.
    for cf in &funcs {
        assert_eq!(cf.bytes.len(), 12);
        assert_eq!(cf.inst_offsets, vec![(10, 0), (11, 4)]);
        assert!(cf.inst_offsets.iter().all(|&(_, off)| (off as usize) < cf.bytes.len()));
    }

    // 2. Paired `adrp + ldr` (`Arm64PageOff12LdSt8`) is also outlined cleanly.
    let ldr_words = [nop, adrp_x0, ldr_x1, bl_word, brk_1];
    let ldr_relocs = vec![
        Relocation {
            offset: 4,
            symbol: loc_sym,
            kind: RelocKind::Arm64Page21,
            addend: 0,
        },
        Relocation {
            offset: 8,
            symbol: loc_sym,
            kind: RelocKind::Arm64PageOff12LdSt8,
            addend: 0,
        },
        Relocation {
            offset: 12,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        },
    ];
    let mut ldr_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &ldr_words,
                ldr_relocs.clone(),
                frameless_stub_unwind(ObjectFormat::Elf),
                Vec::new(),
            )
        })
        .collect();
    let ldr_metas: Vec<OutlineFuncMeta> = ldr_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    let ldr_out =
        outline_module_cold_tails(&mut ldr_funcs, &ldr_metas, ObjectFormat::Elf, &mut next_sym, 0);
    assert_eq!(ldr_out.len(), 1);
    assert_eq!(ldr_out[0].relocs[1].kind, RelocKind::Arm64PageOff12LdSt8);

    // 3. Split guard: `adrp` before `prolog_end` (cannot be included) must reject `add` consumer.
    let mut split_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &[nop, adrp_x0, nop, add_x0, nop, bl_word, brk_1],
                vec![
                    Relocation {
                        offset: 4,
                        symbol: loc_sym,
                        kind: RelocKind::Arm64Page21,
                        addend: 0,
                    },
                    Relocation {
                        offset: 12,
                        symbol: loc_sym,
                        kind: RelocKind::Arm64PageOff12,
                        addend: 0,
                    },
                    Relocation {
                        offset: 20,
                        symbol: panic_sym,
                        kind: RelocKind::Arm64Call26,
                        addend: 0,
                    },
                ],
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let split_metas: Vec<OutlineFuncMeta> =
        split_funcs.iter().map(|cf| meta_of(cf, 8)).collect();
    let split_out = outline_module_cold_tails(
        &mut split_funcs,
        &split_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
    );
    assert!(split_out.is_empty(), "must never split adrp from its pageoff consumer");

    // 4. Clobbered base register between `adrp` and `add` must reject the cut.
    let mov_x0_1 = encode(&A64Inst::MovWide {
        op: crate::enc::MovWideOp::Movz,
        size: Size::X,
        rd: Gpr::new(0),
        imm16: 1,
        shift: 0,
    });
    let mut clobber_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &[nop, adrp_x0, mov_x0_1, add_x0, bl_word, brk_1],
                vec![
                    Relocation {
                        offset: 4,
                        symbol: loc_sym,
                        kind: RelocKind::Arm64Page21,
                        addend: 0,
                    },
                    Relocation {
                        offset: 12,
                        symbol: loc_sym,
                        kind: RelocKind::Arm64PageOff12,
                        addend: 0,
                    },
                    Relocation {
                        offset: 16,
                        symbol: panic_sym,
                        kind: RelocKind::Arm64Call26,
                        addend: 0,
                    },
                ],
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let clobber_metas: Vec<OutlineFuncMeta> =
        clobber_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    assert!(
        outline_module_cold_tails(
            &mut clobber_funcs,
            &clobber_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "clobbered adrp register must reject pageoff tail"
    );

    // 5. Un-relocated `adrp` and reserved-register `adrp x16` must be rejected.
    let adrp_x16 = encode(&A64Inst::Adrp {
        rd: Gpr::new(16),
        pages: 0,
    });
    let add_x16 = encode(&A64Inst::add_imm(
        crate::enc::AddSubOp::Add,
        Size::X,
        Gpr::new(16),
        Gpr::new(16),
        0,
    ));
    let mut unrel_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &[nop, adrp_x0, nop, bl_word, brk_1],
                vec![Relocation {
                    offset: 12,
                    symbol: panic_sym,
                    kind: RelocKind::Arm64Call26,
                    addend: 0,
                }],
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let unrel_metas: Vec<OutlineFuncMeta> = unrel_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    assert!(
        outline_module_cold_tails(
            &mut unrel_funcs,
            &unrel_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "un-relocated adrp must never be outlined"
    );
    let mut x16_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| {
            mk_fn(
                id,
                &[nop, adrp_x16, add_x16, bl_word, brk_1],
                pair_relocs.clone(),
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let x16_metas: Vec<OutlineFuncMeta> = x16_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    assert!(
        outline_module_cold_tails(
            &mut x16_funcs,
            &x16_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "framed stub must reject adrp touching reserved register x16"
    );

    // 6. LSDA with clean trailing `lp == 0 && action == 0` gap is outlined and resized.
    let lsda_words = [nop, nop, nop, adrp_x0, add_x0, bl_word, brk_1]; // len = 28
    let lsda_relocs = vec![
        Relocation {
            offset: 12,
            symbol: loc_sym,
            kind: RelocKind::Arm64Page21,
            addend: 0,
        },
        Relocation {
            offset: 16,
            symbol: loc_sym,
            kind: RelocKind::Arm64PageOff12,
            addend: 0,
        },
        Relocation {
            offset: 20,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        },
    ];
    let lsda_ok = UnwindRecord::MachoCompact {
        encoding: UNWIND_ARM64_MODE_FRAME,
        fallback_cfi: None,
        lsda: Some(ItaniumLsda {
            call_sites: vec![
                ItaniumCallSite {
                    start: 0,
                    length: 8,
                    landing_pad: 8,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 8,
                    length: 4,
                    landing_pad: 0,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 12,
                    length: 16,
                    landing_pad: 0,
                    action: 0,
                },
            ],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        }),
        personality: None,
    };
    let mut lsda_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk_fn(id, &lsda_words, lsda_relocs.clone(), lsda_ok.clone(), Vec::new()))
        .collect();
    let lsda_metas: Vec<OutlineFuncMeta> = lsda_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    let lsda_out =
        outline_module_cold_tails(&mut lsda_funcs, &lsda_metas, ObjectFormat::MachO, &mut next_sym, 0);
    assert_eq!(lsda_out.len(), 1);
    for cf in &lsda_funcs {
        // Cut at 12, replaced with 8B `bl; brk #1` -> new_len = 20, trailing gap length = 8.
        assert_eq!(cf.bytes.len(), 20);
        if let UnwindRecord::MachoCompact {
            lsda: Some(lsda), ..
        } = &cf.unwind
        {
            let last = lsda.call_sites.last().unwrap();
            assert_eq!(last.start, 12);
            assert_eq!(last.length, 8);
            assert_eq!(last.landing_pad, 0);
            assert_eq!(last.action, 0);
        } else {
            panic!("expected MachoCompact LSDA");
        }
    }

    // 7. LSDA whose landing_pad lies inside trailing gap must be rejected (fail-closed).
    let lsda_bad = UnwindRecord::MachoCompact {
        encoding: UNWIND_ARM64_MODE_FRAME,
        fallback_cfi: None,
        lsda: Some(ItaniumLsda {
            call_sites: vec![
                ItaniumCallSite {
                    start: 0,
                    length: 12,
                    landing_pad: 12,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 12,
                    length: 16,
                    landing_pad: 0,
                    action: 0,
                },
            ],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        }),
        personality: None,
    };
    let mut bad_lsda_funcs: Vec<CompiledFunction> = (0..4)
        .map(|id| mk_fn(id, &lsda_words, lsda_relocs.clone(), lsda_bad.clone(), Vec::new()))
        .collect();
    let bad_lsda_metas: Vec<OutlineFuncMeta> =
        bad_lsda_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    assert!(
        outline_module_cold_tails(
            &mut bad_lsda_funcs,
            &bad_lsda_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "LSDA with landing_pad >= trailing gap start must not be outlined"
    );

    // 8. 3-inst framed `bl; brk` tail requires >= 6 sites (5 skipped, 6 outlined).
    let short_words = [nop, mov_x0_1, bl_word, brk_1];
    let short_relocs = vec![Relocation {
        offset: 8,
        symbol: panic_sym,
        kind: RelocKind::Arm64Call26,
        addend: 0,
    }];
    let mut five_funcs: Vec<CompiledFunction> = (0..5)
        .map(|id| {
            mk_fn(
                id,
                &short_words,
                short_relocs.clone(),
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let five_metas: Vec<OutlineFuncMeta> = five_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    assert!(
        outline_module_cold_tails(
            &mut five_funcs,
            &five_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "3-inst framed bl;brk tail with 5 sites must not be outlined"
    );
    let mut six_funcs: Vec<CompiledFunction> = (0..6)
        .map(|id| {
            mk_fn(
                id,
                &short_words,
                short_relocs.clone(),
                frameless_stub_unwind(ObjectFormat::MachO),
                Vec::new(),
            )
        })
        .collect();
    let six_metas: Vec<OutlineFuncMeta> = six_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
    let six_out = outline_module_cold_tails(
        &mut six_funcs,
        &six_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
    );
    assert_eq!(six_out.len(), 1, "3-inst framed bl;brk tail with 6 sites must be outlined");
    assert_eq!(six_out[0].bytes.len(), 20, "8B prologue + 12B tail = 20B stub");
    for cf in &six_funcs {
        assert_eq!(cf.bytes.len(), 12, "4B prefix + 8B bl;brk = 12B");
    }
}

#[test]
fn cold_tails_outlines_after_earlier_jump_table_and_blocks_overlap_or_target() {
    let nop = encode(&A64Inst::Nop);
    let adrp_x0 = encode(&A64Inst::Adrp {
        rd: Gpr::new(0),
        pages: 0,
    });
    let add_x0 = encode(&A64Inst::add_imm(
        crate::enc::AddSubOp::Add,
        Size::X,
        Gpr::new(0),
        Gpr::new(0),
        0,
    ));
    let bl_word = 0x9400_0000u32;
    let brk_1 = encode(&A64Inst::Brk { imm: 1 });
    let panic_sym = ObjSymbolId(50);
    let loc_sym = ObjSymbolId(77);
    // Layout: [0..4) nop, [4..12) jump table data (even if bytes resemble branches),
    //         [12..28) cold panic tail `adrp x0; add x0; bl panic; brk #1`.
    let fake_b_into_tail = encode(&A64Inst::B { offset: 12 });
    let words = [nop, fake_b_into_tail, nop, adrp_x0, add_x0, bl_word, brk_1];
    let relocs = vec![
        Relocation {
            offset: 12,
            symbol: loc_sym,
            kind: RelocKind::Arm64Page21,
            addend: 0,
        },
        Relocation {
            offset: 16,
            symbol: loc_sym,
            kind: RelocKind::Arm64PageOff12,
            addend: 0,
        },
        Relocation {
            offset: 20,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        },
    ];
    let mk_fn = |id: u32| CompiledFunction {
        func: FuncId::new(id),
        bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        relocs: relocs.clone(),
        align: 4,
        unwind: frameless_stub_unwind(ObjectFormat::MachO),
        inst_offsets: Vec::new(),
    };

    // 1. Jump table at [4..12) with target at cut boundary (12) still outlines [12..28).
    let mut ok_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
    let ok_metas = vec![
        OutlineFuncMeta {
            code_end: 28,
            prolog_end: 4,
            has_jump_table: true,
            non_code_ranges: vec![(4, 12)],
            pc_rel_targets: vec![12],
            dead_ends: vec![],
            ..OutlineFuncMeta::default()
        };
        4
    ];
    let mut next_sym = 300u32;
    let ok_out = outline_module_cold_tails(
        &mut ok_funcs,
        &ok_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
    );
    assert_eq!(ok_out.len(), 1, "jump table before cold tail must allow outlining");
    for cf in &ok_funcs {
        assert_eq!(cf.bytes.len(), 20, "12B prefix/table + 8B bl;brk = 20B");
    }

    // 2. Jump table target strictly inside (12..28) blocks cutting across it.
    let mut tgt_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
    let tgt_metas = vec![
        OutlineFuncMeta {
            code_end: 28,
            prolog_end: 4,
            has_jump_table: true,
            non_code_ranges: vec![(4, 12)],
            pc_rel_targets: vec![20],
            dead_ends: vec![],
            ..OutlineFuncMeta::default()
        };
        4
    ];
    assert!(
        outline_module_cold_tails(
            &mut tgt_funcs,
            &tgt_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "jump table target strictly inside tail must block outlining"
    );

    // 3. Jump table / literal pool overlapping [12..28) blocks outlining.
    let mut ov_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
    let ov_metas = vec![
        OutlineFuncMeta {
            code_end: 28,
            prolog_end: 4,
            has_jump_table: true,
            non_code_ranges: vec![(12, 20)],
            pc_rel_targets: Vec::new(),
            dead_ends: vec![],
            ..OutlineFuncMeta::default()
        };
        4
    ];
    assert!(
        outline_module_cold_tails(
            &mut ov_funcs,
            &ov_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        )
        .is_empty(),
        "non_code_ranges overlapping tail must block outlining"
    );
}

#[test]
fn cold_tails_outlines_interior_panic_sites_and_remaps_branches_lsda_and_debug() {
    use wz_obj::{ItaniumCallSite, ItaniumLsda};

    let nop = encode(&A64Inst::Nop);
    let adrp_x0 = encode(&A64Inst::Adrp { rd: Gpr::new(0), pages: 0 });
    let add_x0 = encode(&A64Inst::add_imm(crate::enc::AddSubOp::Add, Size::X, Gpr::new(0), Gpr::new(0), 0));
    let bl_word = 0x9400_0000u32;
    let brk_1 = encode(&A64Inst::Brk { imm: 1 });
    let panic_sym = ObjSymbolId(50);
    let loc_sym = ObjSymbolId(77);

    // Layout (12 words = 48 bytes):
    //   0: nop (prolog)
    //   1: b.eq word 6 (+20B, skips first interior panic)
    //   2..6: interior panic #1 (`adrp x0; add x0; bl panic; brk #1`)
    //   6: b.eq word 11 (+20B, skips second interior panic)
    //   7..11: interior panic #2 (`adrp x0; add x0; bl panic; brk #1`)
    //   11: ret
    let b_eq_skip = encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 20 });
    let words = [
        nop, b_eq_skip,
        adrp_x0, add_x0, bl_word, brk_1,
        b_eq_skip,
        adrp_x0, add_x0, bl_word, brk_1,
        RET_WORD,
    ];
    let relocs = vec![
        Relocation { offset: 8, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 12, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 16, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        Relocation { offset: 28, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 32, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 36, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
    ];
    let lsda = ItaniumLsda {
        call_sites: vec![
            ItaniumCallSite { start: 0, length: 8, landing_pad: 44, action: 0 },
            ItaniumCallSite { start: 8, length: 40, landing_pad: 0, action: 0 },
        ],
        actions: Vec::new(),
        type_table: Vec::new(),
        filter_table: Vec::new(),
    };
    let mk_fn = |id: u32| CompiledFunction {
        func: FuncId::new(id),
        bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        relocs: relocs.clone(),
        align: 4,
        unwind: UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: Some(lsda.clone()),
            personality: None,
        },
        inst_offsets: vec![(1, 0), (2, 12), (3, 44)],
    };
    let mut funcs = vec![mk_fn(0), mk_fn(1)];
    let metas = vec![
        OutlineFuncMeta {
            code_end: 48,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        };
        2
    ];
    let mut next_sym = 500u32;
    let out = outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
    // 2 funcs x 2 identical 4-inst interior sites = 4 sites -> deduplicated to 1 stub!
    assert_eq!(out.len(), 1, "expected 1 shared interior cold stub");
    assert_eq!(out[0].bytes.len(), 24, "8B frame prologue + 16B body");
    for cf in &funcs {
        // Each function shrinks from 12 words (48B) to 6 words (24B):
        // 0:nop, 1:b.eq ->3 (+8B), 2:bl stub, 3:b.eq ->5 (+8B), 4:bl stub, 5:ret
        // (trailing `brk #1` omitted at interior `bl __wz_out_*` sites while LR < code_end).
        assert_eq!(cf.bytes.len(), 24);
        let ws = words_of(&cf.bytes).unwrap();
        assert_eq!(ws[1], encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 8 }));
        assert_eq!(ws[2], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[3], encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 8 }));
        assert_eq!(ws[4], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[5], RET_WORD);
        assert_eq!(cf.relocs.len(), 2);
        assert_eq!(cf.relocs[0].offset, 8);
        assert_eq!(cf.relocs[1].offset, 16);
        assert_eq!(cf.inst_offsets, vec![(1, 0), (2, 8), (3, 20)]);
        if let UnwindRecord::MachoCompact { lsda: Some(l), .. } = &cf.unwind {
            assert_eq!(l.call_sites[0].landing_pad, 20);
            assert_eq!(l.call_sites[1].start, 8);
            assert_eq!(l.call_sites[1].length, 16);
        } else {
            panic!("expected MachoCompact LSDA");
        }
    }

    // Negative guard: landing pad strictly inside interior panic site blocks outlining.
    let bad_lsda = ItaniumLsda {
        call_sites: vec![
            ItaniumCallSite { start: 0, length: 8, landing_pad: 12, action: 0 },
            ItaniumCallSite { start: 8, length: 40, landing_pad: 0, action: 0 },
        ],
        actions: Vec::new(),
        type_table: Vec::new(),
        filter_table: Vec::new(),
    };
    let mut bad_funcs: Vec<CompiledFunction> = (0..2)
        .map(|id| {
            let mut f = mk_fn(id);
            f.unwind = UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAME,
                fallback_cfi: None,
                lsda: Some(bad_lsda.clone()),
                personality: None,
            };
            f
        })
        .collect();
    assert!(
        outline_module_cold_tails(&mut bad_funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0)
            .is_empty(),
        "landing pad inside interior panic slice must block outlining"
    );

    // Negative guard: unrelocated `adr` anywhere in function blocks interior compaction.
    let mut adr_words = words;
    adr_words[0] = encode(&A64Inst::Adr { rd: Gpr::new(1), offset: 4 });
    let mut adr_funcs: Vec<CompiledFunction> = (0..2)
        .map(|id| {
            let mut f = mk_fn(id);
            f.bytes = adr_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            f
        })
        .collect();
    assert!(
        outline_module_cold_tails(&mut adr_funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0)
            .is_empty(),
        "unrelocated adr must block interior compaction"
    );
}

#[test]
fn cold_tails_outlines_trapless_noreturn_panic_and_lp_nonzero_and_after_jump_table() {
    use wz_obj::{ItaniumCallSite, ItaniumLsda};

    let nop = encode(&A64Inst::Nop);
    let adrp_x0 = encode(&A64Inst::Adrp {
        rd: Gpr::new(0),
        pages: 0,
    });
    let add_x0 = encode(&A64Inst::add_imm(
        crate::enc::AddSubOp::Add,
        Size::X,
        Gpr::new(0),
        Gpr::new(0),
        0,
    ));
    let bl_word = 0x9400_0000u32;
    let brk_1 = encode(&A64Inst::Brk { imm: 1 });
    let panic_sym = ObjSymbolId(50);
    let unknown_sym = ObjSymbolId(51);
    let loc_sym = ObjSymbolId(77);
    let mut noreturn_syms = HashSet::new();
    noreturn_syms.insert(panic_sym.0);

    // 1. Mix of trapless `bl <noreturn>` (3 words -> 1 word) and trapped `bl <noreturn>; brk #1`
    //    (4 words -> 2 words) inside a SINGLE `lp != 0, action == 1` LSDA call-site range.
    let b_eq_3 = encode(&A64Inst::BCond {
        cond: crate::enc::Cond::Eq,
        offset: 16,
    });
    let b_eq_4 = encode(&A64Inst::BCond {
        cond: crate::enc::Cond::Eq,
        offset: 20,
    });
    let words = [
        nop, b_eq_3, adrp_x0, add_x0, bl_word, // 2..5 (trapless, 3 words)
        b_eq_4, adrp_x0, add_x0, bl_word, brk_1, // 6..10 (trapped, 4 words)
        RET_WORD, // 10 (byte 40)
    ];
    let relocs = vec![
        Relocation { offset: 8, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 12, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 16, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        Relocation { offset: 24, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 28, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 32, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
    ];
    let lsda = ItaniumLsda {
        call_sites: vec![ItaniumCallSite {
            start: 0,
            length: 44,
            landing_pad: 40,
            action: 1,
        }],
        actions: Vec::new(),
        type_table: Vec::new(),
        filter_table: Vec::new(),
    };
    let mk_fn = |id: u32, ws: &[u32], rs: Vec<Relocation>, l: Option<ItaniumLsda>| CompiledFunction {
        func: FuncId::new(id),
        bytes: ws.iter().flat_map(|w| w.to_le_bytes()).collect(),
        relocs: rs,
        align: 4,
        unwind: UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: l,
            personality: None,
        },
        inst_offsets: vec![(1, 0), (2, 16), (3, 40)]
            .into_iter()
            .filter(|&(_, off)| (off as usize) <= ws.len() * 4)
            .collect(),
    };
    let mut funcs = vec![
        mk_fn(0, &words, relocs.clone(), Some(lsda.clone())),
        mk_fn(1, &words, relocs.clone(), Some(lsda.clone())),
    ];
    let metas = vec![
        OutlineFuncMeta {
            code_end: 44,
            prolog_end: 4,
            ..OutlineFuncMeta::default()
        };
        2
    ];
    let mut next_sym = 700u32;
    let out = outline_module_cold_tails_with_noreturn(
        &mut funcs,
        &metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
        &noreturn_syms,
    );
    assert_eq!(out.len(), 1, "trapless and trapped panic sites must share 1 stub");
    assert_eq!(out[0].bytes.len(), 24, "8B frame prolog + 16B (adrp; add; bl; brk #1)");
    for cf in &funcs {
        // 0:nop, 1:b.eq->3, 2:bl stub, 3:b.eq->5, 4:bl stub, 5:ret = 6 words (24B)
        assert_eq!(cf.bytes.len(), 24);
        let ws = words_of(&cf.bytes).unwrap();
        assert_eq!(ws[2], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[4], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[5], RET_WORD);
        if let UnwindRecord::MachoCompact { lsda: Some(l), .. } = &cf.unwind {
            assert_eq!(l.call_sites[0].start, 0);
            assert_eq!(l.call_sites[0].length, 24);
            assert_eq!(l.call_sites[0].landing_pad, 20);
            assert_eq!(l.call_sites[0].action, 1);
        } else {
            panic!("expected MachoCompact LSDA");
        }
    }

    // 2. Non-noreturn `bl <unknown_sym>` without trailing `brk #1` must NOT be outlined.
    let mut unk_relocs = relocs.clone();
    unk_relocs[2].symbol = unknown_sym;
    unk_relocs[5].symbol = unknown_sym;
    let mut unk_funcs = vec![
        mk_fn(0, &words, unk_relocs.clone(), Some(lsda.clone())),
        mk_fn(1, &words, unk_relocs.clone(), Some(lsda.clone())),
    ];
    // Note: word 6..10 still has brk #1 (2 sites * 8 = 16 <= 24 stub cost -> unprofitable).
    assert!(
        outline_module_cold_tails_with_noreturn(
            &mut unk_funcs,
            &metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
        )
        .is_empty(),
        "trapless call to unknown non-noreturn symbol must not be outlined"
    );

    // 3. Function with jump table metadata: site strictly AFTER jump table & targets outlines.
    let adr_x16 = encode(&A64Inst::Adr { rd: Gpr::new(16), offset: 8 });
    let jt_words = [
        nop, adr_x16, nop, 0u32, // word 3 is jump-table data (byte 12..16)
        nop, // word 4 is pc_rel_target (byte 16)
        adrp_x0, add_x0, bl_word, brk_1, // 5..9 (after table & target)
        adrp_x0, add_x0, bl_word, brk_1, // 9..13
        RET_WORD,
    ];
    let jt_relocs = vec![
        Relocation { offset: 20, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 24, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 28, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        Relocation { offset: 36, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
        Relocation { offset: 40, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
        Relocation { offset: 44, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
    ];
    let mut jt_funcs = vec![
        mk_fn(0, &jt_words, jt_relocs.clone(), None),
        mk_fn(1, &jt_words, jt_relocs.clone(), None),
    ];
    let jt_metas = vec![
        OutlineFuncMeta {
            code_end: 56,
            prolog_end: 4,
            has_jump_table: true,
            non_code_ranges: vec![(12, 16)],
            pc_rel_targets: vec![16],
            dead_ends: vec![],
            ..OutlineFuncMeta::default()
        };
        2
    ];
    let jt_out = outline_module_cold_tails_with_noreturn(
        &mut jt_funcs,
        &jt_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
        &noreturn_syms,
    );
    assert_eq!(jt_out.len(), 1, "interior panic strictly after jump table must outline");
    assert_eq!(jt_funcs[0].bytes.len(), 32, "5 prefix words + 2*bl + ret = 8 words");

    // 4. `has_out_args = true` allows interior outlining when callee is in `no_stack_arg_syms`
    //    and tail has no SP-relative loads/stores; also verifies 3-inst interior sites outline
    //    at `min_sites = 3` (saving 3*(12-4) - 20 = 4B).
    let mov_x0_1 = encode(&A64Inst::MovWide {
        op: crate::enc::MovWideOp::Movz,
        size: Size::X,
        rd: Gpr::new(0),
        imm16: 1,
        shift: 0,
    });
    let site3_words = [
        nop,
        mov_x0_1,
        bl_word,
        brk_1, // words 1..4 (3-inst trapped interior site)
        RET_WORD,
    ];
    let site3_relocs = vec![Relocation {
        offset: 8,
        symbol: panic_sym,
        kind: RelocKind::Arm64Call26,
        addend: 0,
    }];
    let mut no_stack_args = HashSet::new();
    no_stack_args.insert(panic_sym.0);
    let mut outarg3_funcs: Vec<CompiledFunction> = (0..3)
        .map(|id| mk_fn(id, &site3_words, site3_relocs.clone(), None))
        .collect();
    let outarg3_metas = vec![
        OutlineFuncMeta {
            code_end: 20,
            prolog_end: 4,
            has_out_args: true,
            ..OutlineFuncMeta::default()
        };
        3
    ];
    let outarg3_out = outline_module_cold_tails_with_syms(
        &mut outarg3_funcs,
        &outarg3_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
        &noreturn_syms,
        &no_stack_args,
    );
    assert_eq!(outarg3_out.len(), 1, "3-inst interior panic in has_out_args fn must outline at 3 sites");
    for cf in &outarg3_funcs {
        let ws = words_of(&cf.bytes).unwrap();
        assert_eq!(ws.len(), 3, "nop; bl stub; ret (no interior brk #1)");
        assert_eq!(ws[1], encode(&A64Inst::Bl { offset: 0 }));
        assert_eq!(ws[2], RET_WORD);
    }

    // Negative guard: `has_out_args = true` rejects callee NOT in `no_stack_arg_syms`.
    let mut blocked_funcs: Vec<CompiledFunction> = (0..3)
        .map(|id| mk_fn(id, &site3_words, site3_relocs.clone(), None))
        .collect();
    let empty_no_stack: HashSet<u32> = HashSet::new();
    assert!(
        outline_module_cold_tails_with_syms(
            &mut blocked_funcs,
            &outarg3_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
            &empty_no_stack,
        )
        .is_empty(),
        "has_out_args caller must reject callee not proven stack-arg-free"
    );

    // 5. Trailing `is_noreturn` (`...; bl sym; brk #1`) aligns with interior outlining:
    //    allowed when `has_out_args = true` and callee is in `no_stack_arg_syms`, rejected otherwise.
    //    4 sites of a 4-inst tail (16B -> 8B replacement): gross 32B > stub cost (16B + 8B = 24B).
    let trailing_words = [nop, mov_x0_1, mov_x0_1, bl_word, brk_1];
    let trailing_relocs = vec![Relocation {
        offset: 12,
        symbol: panic_sym,
        kind: RelocKind::Arm64Call26,
        addend: 0,
    }];
    let mut trailing_ok: Vec<CompiledFunction> = (0..4)
        .map(|id| mk_fn(id, &trailing_words, trailing_relocs.clone(), None))
        .collect();
    let trailing_metas = vec![
        OutlineFuncMeta {
            code_end: 20,
            prolog_end: 4,
            has_out_args: true,
            ..OutlineFuncMeta::default()
        };
        4
    ];
    let trailing_out = outline_module_cold_tails_with_syms(
        &mut trailing_ok,
        &trailing_metas,
        ObjectFormat::MachO,
        &mut next_sym,
        0,
        &noreturn_syms,
        &no_stack_args,
    );
    assert_eq!(
        trailing_out.len(),
        1,
        "trailing noreturn tail in has_out_args fn must outline when callee has no stack args"
    );
    let mut trailing_blocked: Vec<CompiledFunction> = (0..4)
        .map(|id| mk_fn(id, &trailing_words, trailing_relocs.clone(), None))
        .collect();
    assert!(
        outline_module_cold_tails_with_syms(
            &mut trailing_blocked,
            &trailing_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
            &empty_no_stack,
        )
        .is_empty(),
        "trailing noreturn tail in has_out_args fn must reject callee not proven stack-arg-free"
    );
}
