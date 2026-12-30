use super::*;

#[test]
fn copy_dyn_32_stub_emits_frameless_tail_branch_for_macho_elf_and_coff() {
    let copy_sym = SymRef(10);
    let memcpy_sym = SymRef(3);
    let b_memcpy = encode(&A64Inst::B { offset: 0 });
    for (fmt, want_reloc, expect_macho_frameless) in [
        (ObjectFormat::MachO, wz_obj::RelocKind::Arm64Branch26, true),
        (ObjectFormat::Elf, wz_obj::RelocKind::Arm64Branch26, false),
        (ObjectFormat::Coff, wz_obj::RelocKind::CoffArm64Branch26, false),
    ] {
        let stub = emit_copy_dyn_32_stub(fmt, copy_sym, memcpy_sym).expect("emit stub");
        assert_eq!(stub.sym, copy_sym);
        assert_eq!(stub.name, "__wz_copy_dyn_32");
        assert_eq!(stub.relocs.len(), 1);
        assert_eq!(stub.relocs[0].symbol.0, memcpy_sym.0);
        assert_eq!(stub.relocs[0].kind, want_reloc);
        let ws: Vec<u32> = stub
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(ws.contains(&b_memcpy), "expected tail branch `b memcpy` in stub: {ws:#x?}");
        assert!(ws.contains(&encode(&A64Inst::ret())), "expected `ret` in stub");
        if expect_macho_frameless {
            assert!(matches!(
                stub.unwind,
                UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAMELESS, .. }
            ));
        }
    }
}
