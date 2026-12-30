use super::*;

#[test]
fn cfg_simplify_threads_result_option_two_stage_merge() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "result_option_two_stage",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p_err, p_none, p_some, err_bb, some_bb, none_bb);
    {
        let mut fb = mb.build_function(fid);
        let kind = fb.param(0);
        let payload = fb.param(1);
        let entry = fb.create_block();
        p_none = fb.create_block();
        p_some = fb.create_block();
        p_err = fb.create_block();
        let m_res = fb.create_block();
        let ok_bb = fb.create_block();
        err_bb = fb.create_block();
        some_bb = fb.create_block();
        none_bb = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_zero(TypeId::I64);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c0_i8 = fb.const_zero(TypeId::I8);
        let c1_i8 = fb.const_int(TypeId::I8, 1);
        let c99 = fb.const_int(TypeId::I64, 99);
        fb.switch(kind, p_err, vec![(0, p_none), (1, p_some)]);

        fb.switch_to_block(p_none);
        fb.jump(m_res);

        fb.switch_to_block(p_some);
        fb.jump(m_res);

        fb.switch_to_block(p_err);
        fb.jump(m_res);

        // Stage 1 merge: Result<Option<i64>, ()>
        fb.switch_to_block(m_res);
        let (_, phi_err) = fb.phi(TypeId::I8, &[(p_none, c0_i8), (p_some, c0_i8), (p_err, c1_i8)]);
        let (_, phi_some) = fb.phi(TypeId::I8, &[(p_none, c0_i8), (p_some, c1_i8), (p_err, c0_i8)]);
        let (_, phi_val) = fb.phi(TypeId::I64, &[(p_none, c0), (p_some, payload), (p_err, c0)]);
        let is_err = fb.icmp(ICmpPred::Ne, phi_err, c0_i8);
        fb.branch(is_err, err_bb, ok_bb);

        // Stage 2 merge: Option<i64> (single pred `m_res`).
        fb.switch_to_block(ok_bb);
        let is_some = fb.icmp(ICmpPred::Ne, phi_some, c0_i8);
        fb.branch(is_some, some_bb, none_bb);

        fb.switch_to_block(err_bb);
        fb.ret(&[c99]);

        fb.switch_to_block(some_bb);
        let out = fb.add(phi_val, c1);
        fb.ret(&[out]);

        fb.switch_to_block(none_bb);
        fb.ret(&[c0]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(crate::passes::InstCombinePass);
    pipe.add_function_pass(CfgSimplifyPass);
    for (k, p) in [(0i64, 42), (1, 42), (2, 42)] {
        let after_cfg = diff_check_pass(
            &module,
            &CfgSimplifyPass,
            fid,
            &[InterpValue::i64(k), InterpValue::i64(p)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("Result<Option<T>, E> two-stage threading must preserve semantics");
        wz_ir::verify_function(&after_cfg, fid).expect("post-pass IR must verify");
        let _ = (p_err, p_none, p_some, err_bb, some_bb, none_bb);
        let after = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::i64(k), InterpValue::i64(p)],
            InterpConfig::default(),
        )
        .expect("post-cleanup IR must preserve semantics");
        wz_ir::verify_function(&after, fid).expect("post-cleanup IR must verify");
        let f = after.defined_func(fid).unwrap();
        let cinfo = CfgInfo::compute(f);
        let has_phi = cinfo.rpo().iter().any(|&b| {
            f.block_insts(b)
                .any(|iid| f.insts[iid.index()].op == Opcode::Phi)
        });
        assert!(
            !has_phi,
            "both Result and Option tag Phis should collapse completely after 2-stage threading"
        );
    }
}
