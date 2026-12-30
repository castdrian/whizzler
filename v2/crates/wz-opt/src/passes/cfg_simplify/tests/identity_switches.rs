use super::*;

#[test]
fn cfg_simplify_collapses_identity_switch_arms_and_threads_phi_switch() {
    let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    // 1. Identity switch arms (`b't' => b't', b'r' => b'r', b'n' => b'n', b'"' => b'"'`).
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "identity_sw",
        vec![TypeId::I8],
        vec![TypeId::I8],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let b = fb.param(0);
        let bb0 = fb.create_block();
        let a_t = fb.create_block();
        let a_r = fb.create_block();
        let a_n = fb.create_block();
        let a_q = fb.create_block();
        let def = fb.create_block();
        let merge = fb.create_block();
        fb.switch_to_block(bb0);
        fb.switch(
            b,
            def,
            vec![
                (u128::from(b't'), a_t),
                (u128::from(b'r'), a_r),
                (u128::from(b'n'), a_n),
                (u128::from(b'"'), a_q),
            ],
        );
        let mut incs = Vec::new();
        for (abb, ch) in [(a_t, b't'), (a_r, b'r'), (a_n, b'n'), (a_q, b'"')] {
            fb.switch_to_block(abb);
            let cv = fb.const_int(TypeId::I8, u128::from(ch));
            incs.push((abb, cv));
            fb.jump(merge);
        }
        fb.switch_to_block(def);
        let cz = fb.const_zero(TypeId::I8);
        incs.push((def, cz));
        fb.jump(merge);
        fb.switch_to_block(merge);
        let (_, out) = fb.phi(TypeId::I8, &incs);
        fb.ret(&[out]);
        fb.finish();
    }
    let mut module = mb.finish();
    let before_vals: Vec<_> = b"trn\"x"
        .iter()
        .copied()
        .map(|ch| {
            wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::int(u128::from(ch), 8)])
                .unwrap()
        })
        .collect();
    CfgSimplifyPass
        .run(
            module.defined_func_mut(fid).unwrap(),
            None,
            &cfg,
            &mut FunctionAnalysisCache::default(),
        )
        .unwrap();
    wz_ir::verify_function(&module, fid).unwrap();
    let f = module.defined_func(fid).unwrap();
    let has_switch = (0..f.blocks.len()).any(|bi| {
        f.block_insts(BlockId::from_usize(bi))
            .any(|iid| f.insts[iid.index()].op == Opcode::Switch)
    });
    assert!(
        !has_switch,
        "identity 4-case switch should collapse into 1 shared arm and lower to bit-test"
    );
    for (ch, want) in b"trn\"x".iter().copied().zip(before_vals) {
        let got = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
            .run(fid, &[wz_ir::InterpValue::int(u128::from(ch), 8)])
            .unwrap();
        assert_eq!(got.status, want.status);
        assert_eq!(got.memory_digest, want.memory_digest);
    }

    // 2. `Phi` + `Switch` jump threading (Field-tag dispatch).
    let mut mb2 = ModuleBuilder::new(target);
    let fid2 = mb2.declare_function(
        "phi_sw_thread",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb2.build_function(fid2);
        let flag = fb.param(0);
        let bb0 = fb.create_block();
        let p1 = fb.create_block();
        let p2 = fb.create_block();
        let disp = fb.create_block();
        let c0_bb = fb.create_block();
        let c1_bb = fb.create_block();
        let def_bb = fb.create_block();
        fb.switch_to_block(bb0);
        fb.branch(flag, p1, p2);
        fb.switch_to_block(p1);
        let t0 = fb.const_int(TypeId::I8, 0);
        fb.jump(disp);
        fb.switch_to_block(p2);
        let t1 = fb.const_int(TypeId::I8, 1);
        fb.jump(disp);
        fb.switch_to_block(disp);
        let (_, tag) = fb.phi(TypeId::I8, &[(p1, t0), (p2, t1)]);
        fb.switch(tag, def_bb, vec![(0, c0_bb), (1, c1_bb)]);
        fb.switch_to_block(c0_bb);
        let r0 = fb.const_int(TypeId::I64, 11);
        fb.ret(&[r0]);
        fb.switch_to_block(c1_bb);
        let r1 = fb.const_int(TypeId::I64, 22);
        fb.ret(&[r1]);
        fb.switch_to_block(def_bb);
        let r2 = fb.const_int(TypeId::I64, 33);
        fb.ret(&[r2]);
        fb.finish();
    }
    let mut mod2 = mb2.finish();
    CfgSimplifyPass
        .run(
            mod2.defined_func_mut(fid2).unwrap(),
            None,
            &cfg,
            &mut FunctionAnalysisCache::default(),
        )
        .unwrap();
    wz_ir::verify_function(&mod2, fid2).unwrap();
    for (fl, want) in [(true, 11i64), (false, 22i64)] {
        let res = wz_ir::Interpreter::new(&mod2, wz_ir::InterpConfig::default())
            .run(fid2, &[wz_ir::InterpValue::bool_val(fl)])
            .unwrap();
        assert_eq!(
            res.status,
            wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
        );
    }
    let f2 = mod2.defined_func(fid2).unwrap();
    let has_sw2 = (0..f2.blocks.len()).any(|bi| {
        f2.block_insts(BlockId::from_usize(bi))
            .any(|iid| f2.insts[iid.index()].op == Opcode::Switch)
    });
    assert!(!has_sw2, "Phi+Switch dispatch must thread away completely");
}
