use super::*;

#[test]
fn inline_invoke_sites_rewrites_inner_calls_and_prunes_dead_landing_pads() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let personality = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let ext_may_unwind = mb.declare_extern(
        "ext_may_unwind",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );

    // Leaf callee (no calls): inlining at Invoke should make dead LandingPad prunable.
    let leaf = mb.declare_function(
        "leaf_add",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(leaf);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c7 = fb.const_int(TypeId::I64, 7);
        let sum = fb.add(x, c7);
        fb.ret(&[sum]);
        fb.finish();
    }

    // Non-leaf EH-free callee with a Call inside a branch: inlining at Invoke must rewrite
    // its inner Call into an Invoke targeting the caller's unwind block.
    let wrapper = mb.declare_function(
        "wrapper_with_call",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(wrapper);
        let x = fb.param(0);
        let slow = fb.param(1);
        let b0 = fb.create_block();
        let b_slow = fb.create_block();
        let b_fast = fb.create_block();
        let b_merge = fb.create_block();
        fb.switch_to_block(b0);
        fb.branch(slow, b_slow, b_fast);

        fb.switch_to_block(b_slow);
        let r_slow = fb
            .call(ext_may_unwind, &[x], TypeId::I64, None, None)
            .unwrap();
        fb.jump(b_merge);

        fb.switch_to_block(b_fast);
        let c1 = fb.const_int(TypeId::I64, 1);
        let r_fast = fb.add(x, c1);
        fb.jump(b_merge);

        fb.switch_to_block(b_merge);
        let (_, res) = fb.phi(TypeId::I64, &[(b_slow, r_slow), (b_fast, r_fast)]);
        fb.ret(&[res]);
        fb.finish();
    }

    let mut cmeta = FunctionMeta::new(target.features);
    cmeta.personality = Some(personality);
    let caller = mb.declare_function_with_meta(
        "caller_with_invokes",
        Signature::new(vec![TypeId::I64, TypeId::I1], vec![TypeId::I64], CallingConv::Rust),
        cmeta,
    );
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let slow = fb.param(1);
        let b0 = fb.create_block();
        let b_norm1 = fb.create_block();
        let b_lp1 = fb.create_block();
        let b_norm2 = fb.create_block();
        let b_lp2 = fb.create_block();

        fb.switch_to_block(b0);
        let r1 = fb
            .invoke(leaf, &[x], TypeId::I64, b_norm1, b_lp1, None, None)
            .1
            .unwrap();

        fb.switch_to_block(b_lp1);
        let (_, exn1) = fb.landingpad(TypeId::I64, personality, true, vec![]);
        fb.resume(exn1);

        fb.switch_to_block(b_norm1);
        let r2 = fb
            .invoke(wrapper, &[r1, slow], TypeId::I64, b_norm2, b_lp2, None, None)
            .1
            .unwrap();

        fb.switch_to_block(b_lp2);
        let (_, lp_phi) = fb.phi(TypeId::I64, &[(b_norm1, r1)]);
        let (_, exn2) = fb.landingpad(TypeId::I64, personality, true, vec![]);
        let _ = lp_phi;
        fb.resume(exn2);

        fb.switch_to_block(b_norm2);
        fb.ret(&[r2]);
        fb.finish();
    }

    let before = mb.finish();
    verify_module(&before).expect("pre-inline Invoke module must verify");

    let mut after = before.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut cache = AnalysisCache::new();
    InlinePass.run(&mut after, &cfg, &mut cache, None).unwrap();
    verify_module(&after).expect("post-inline Invoke module must verify");

    diff_check_module(
        &before,
        &after,
        caller,
        &[InterpValue::i64(42), InterpValue::bool_val(false)],
        InterpConfig::default(),
    )
    .unwrap();

    let cf = after.defined_func(caller).unwrap();
    let mut invokes = Vec::new();
    for bi in 0..cf.blocks.len() {
        for iid in cf.block_insts(BlockId::from_usize(bi)) {
            let inst = cf.insts[iid.index()];
            if inst.op == Opcode::Invoke
                && let CallTarget::Direct(cid) = cf.aux_calls[inst.aux as usize].target
            {
                invokes.push(cid);
            }
        }
    }
    assert!(!invokes.contains(&leaf), "leaf Invoke should be inlined");
    assert!(!invokes.contains(&wrapper), "wrapper Invoke should be inlined");
    assert!(
        invokes.contains(&ext_may_unwind),
        "inner Call inside inlined wrapper must be rewritten to Invoke targeting unwind_bb"
    );
}
