use super::*;

#[test]
fn instcombine_available_externally_rodata_and_memcmp_up_to_48_bytes() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let key34 = *b"abcdefghijklmnopqrstuvwxyz01234567";
    let key48 = *b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHijkl";

    // 1. Positive: `AvailableExternally` 34-byte and 48-byte `.rodata` keys lower cleanly
    //    to 5 / 6 inline I64 loads + immediate compares, matching interpreter semantics.
    for (len, key_bytes, expected_loads) in [
        (34usize, key34.as_slice(), 5usize),
        (48usize, key48.as_slice(), 6usize),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let ro_key = mb.add_data("RO_KEY", 1, DataSection::Rodata, key_bytes.to_vec());
        let mut diff_bytes = key_bytes.to_vec();
        diff_bytes[len - 1] ^= 0x01;
        let ro_diff = mb.add_data("RO_DIFF", 1, DataSection::Rodata, diff_bytes);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "cmp_ro_key",
            vec![TypeId::I1],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let use_same = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p_key = fb.addr_of_data(ro_key);
            let p_diff = fb.addr_of_data(ro_diff);
            // Select keeps the runtime side non-constant so `.rodata` folding only
            // resolves `p_key` (not `p_rt`).
            let p_rt = fb.select(use_same, p_key, p_diff);
            let c_len = fb.const_int(TypeId::I64, len as u128);
            let z32 = fb.const_zero(TypeId::I32);
            let mc = fb
                .call(memcmp_fn, &[p_rt, p_key, c_len], TypeId::I32, None, None)
                .unwrap();
            let eq = fb.icmp(ICmpPred::Eq, mc, z32);
            fb.ret(&[eq]);
            fb.finish();
        }
        let mut module = mb.finish();
        module.data_objects[ro_key.index()].linkage = Linkage::AvailableExternally;
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Call), "{len}-byte AvailableExternally .rodata memcmp must inline");
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Load).count(),
            expected_loads,
            "{len}-byte .rodata memcmp must emit {expected_loads} I64 loads"
        );

        for (same, expected) in [(true, true), (false, false)] {
            let mut it = wz_ir::Interpreter::new(&module, InterpConfig::default());
            let out = it.run(fid, &[InterpValue::bool_val(same)]).unwrap();
            assert_eq!(
                out.status,
                wz_ir::InterpStatus::Returned(vec![InterpValue::bool_val(expected)])
            );
        }
    }

    // 2. Negative: non-.rodata 34-byte memcmp, 49-byte .rodata memcmp, WeakAny .rodata
    //    34-byte memcmp, and LinkOnceAny / writable .rodata loads must NOT fold.
    let mut mb = ModuleBuilder::new(target);
    let ro34_weak = mb.add_data("RO34_WEAK", 1, DataSection::Rodata, key34.to_vec());
    let ro49 = mb.add_data("RO49", 1, DataSection::Rodata, vec![b'z'; 49]);
    let ro_linkonce_any = mb.add_data("RO_LOA", 1, DataSection::Rodata, vec![0x42; 8]);
    let ro_writable = mb.add_data("RO_WR", 1, DataSection::Rodata, vec![0x43; 8]);
    let memcmp_fn = mb.declare_extern(
        "memcmp",
        wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::C,
        ),
    );
    let fid = mb.declare_function(
        "neg_ro_memcmp_and_loads",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I1],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let p1 = fb.param(0);
        let p2 = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let c34 = fb.const_int(TypeId::I64, 34);
        let c49 = fb.const_int(TypeId::I64, 49);
        let z32 = fb.const_zero(TypeId::I32);
        let z8 = fb.const_zero(TypeId::I8);
        let g_weak = fb.addr_of_data(ro34_weak);
        let g_49 = fb.addr_of_data(ro49);
        let g_loa = fb.addr_of_data(ro_linkonce_any);
        let g_wr = fb.addr_of_data(ro_writable);

        let m_rt = fb.call(memcmp_fn, &[p1, p2, c34], TypeId::I32, None, None).unwrap();
        let m_weak = fb.call(memcmp_fn, &[p1, g_weak, c34], TypeId::I32, None, None).unwrap();
        let m_49 = fb.call(memcmp_fn, &[p1, g_49, c49], TypeId::I32, None, None).unwrap();
        let l_loa = fb.load(g_loa, TypeId::I8, 1);
        let l_wr = fb.load(g_wr, TypeId::I8, 1);

        let o1 = fb.binop(Opcode::Or, InstFlags::NONE, m_rt, m_weak);
        let o2 = fb.binop(Opcode::Or, InstFlags::NONE, o1, m_49);
        let c1 = fb.icmp(ICmpPred::Eq, o2, z32);
        let lo = fb.binop(Opcode::Or, InstFlags::NONE, l_loa, l_wr);
        let c2 = fb.icmp(ICmpPred::Eq, lo, z8);
        let res = fb.binop(Opcode::And, InstFlags::NONE, c1, c2);
        fb.ret(&[res]);
        fb.finish();
    }
    let mut module = mb.finish();
    module.data_objects[ro34_weak.index()].linkage = Linkage::WeakAny;
    module.data_objects[ro_linkonce_any.index()].linkage = Linkage::LinkOnceAny;
    module.data_objects[ro_writable.index()].writable = true;

    let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
    pipe.add_function_pass(InstCombinePass);
    pipe.run_module(&mut module, None).unwrap();
    wz_ir::verify_module(&module).unwrap();

    let f = module.defined_func(fid).unwrap();
    let ops: Vec<Opcode> = f
        .block_insts(BlockId::new(0))
        .map(|iid| f.insts[iid.index()].op)
        .collect();
    assert_eq!(
        ops.iter().filter(|&&o| o == Opcode::Call).count(),
        3,
        "runtime-only 34B, WeakAny 34B, and 49B memcmp calls must NOT inline"
    );
    assert_eq!(
        ops.iter().filter(|&&o| o == Opcode::Load).count(),
        2,
        "LinkOnceAny and writable .rodata loads must NOT fold"
    );
}
