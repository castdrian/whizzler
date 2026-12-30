//! Cross-partition `extern_nounwind` LSDA coalescing tests split out of `lib.rs`.

use super::*;
use wz_ir::{FunctionBuilder, FunctionMeta, Signature, TypeId};
use wz_target::{CallingConv, TargetSpec};

#[test]
fn extern_nounwind_suppresses_lsda_gap_for_cross_partition_call() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let void_sig = Signature::new(vec![], vec![], CallingConv::C);
    let pers = m.declare_extern_func("rust_eh_personality", void_sig.clone());
    let may_unwind = m.declare_extern_func("external_may_unwind", void_sig.clone());
    let ext_leaf = m.declare_extern_func("ext_leaf", void_sig.clone());

    let local_wrap = m.define_function(
        "local_wrap_ext_leaf",
        void_sig.clone(),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(local_wrap).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        fb.call(ext_leaf, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
    }

    let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    let caller_fid = m.define_function("caller_with_ext_leaf", void_sig, Some(meta));
    {
        let f = m.defined_func_mut(caller_fid).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        let mid = fb.create_block();
        let done = fb.create_block();
        let lp = fb.create_block();

        fb.switch_to_block(entry);
        fb.invoke(may_unwind, &[], TypeId::VOID, mid, lp, None, None);

        fb.switch_to_block(mid);
        fb.call(ext_leaf, &[], TypeId::VOID, None, None);
        fb.call(local_wrap, &[], TypeId::VOID, None, None);
        fb.invoke(may_unwind, &[], TypeId::VOID, done, lp, None, None);

        fb.switch_to_block(done);
        fb.ret(&[]);

        fb.switch_to_block(lp);
        let _ = fb.landingpad(lp_ty, pers, true, Vec::new());
        fb.ret(&[]);
    }

    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    let invoking_sites = |compiled: &CompiledModule| -> usize {
        let cf = compiled
            .functions
            .iter()
            .find(|c| c.func == caller_fid)
            .unwrap();
        match &cf.unwind {
            UnwindRecord::MachoCompact {
                lsda: Some(lsda), ..
            } => lsda
                .call_sites
                .iter()
                .filter(|cs| cs.landing_pad != 0)
                .count(),
            other => panic!("expected MachoCompact LSDA, got {other:?}"),
        }
    };

    // Without extern_nounwind: `ext_leaf` (and local wrapper calling it) splits the LSDA.
    let without = compile_module_with_opt_mono_cache_threads_and_nounwind(
        &m,
        &ctx,
        OptLevel::Default,
        None,
        1,
        None,
    )
    .expect("compile without extern_nounwind");
    assert_eq!(invoking_sites(&without), 2);

    // With extern_nounwind = {"ext_leaf"}: both `ext_leaf` and `local_wrap_ext_leaf` are
    // treated as nounwind, coalescing the two invokes into 1 LSDA call-site entry.
    let mut ext_nw = rustc_hash::FxHashSet::default();
    ext_nw.insert("ext_leaf".to_string());
    let with = compile_module_with_opt_mono_cache_threads_and_nounwind(
        &m,
        &ctx,
        OptLevel::Default,
        None,
        1,
        Some(&ext_nw),
    )
    .expect("compile with extern_nounwind");
    assert_eq!(invoking_sites(&with), 1);
}

#[test]
fn diverging_invoke_keeps_its_landing_pad_and_explicit_traps() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(vec![], vec![], CallingConv::C);
    let pers = m.declare_extern_func("rust_eh_personality", sig.clone());
    let callee = m.declare_extern_func("may_throw", sig.clone());
    let pair = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
    for explicit in [false, true] {
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let name = if explicit { "trap" } else { "diverge" };
        let fid = m.define_function(name, sig.clone(), Some(meta));
        let mut fb = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let entry = fb.create_block();
        let normal = fb.create_block();
        let cleanup = fb.create_block();
        fb.switch_to_block(entry);
        fb.invoke(callee, &[], TypeId::VOID, normal, cleanup, None, None);
        fb.switch_to_block(normal);
        if explicit {
            fb.trap(wz_ir::TrapCode::Abort);
        } else {
            fb.unreachable();
        }
        fb.switch_to_block(cleanup);
        fb.landingpad(pair, pers, true, Vec::new());
        fb.ret(&[]);
    }
    let syms: Vec<_> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).unwrap();
    assert_eq!(compiled.functions.len(), 2);
    for (i, f) in compiled.functions.iter().enumerate() {
        let UnwindRecord::MachoCompact { lsda: Some(lsda), .. } = &f.unwind else {
            panic!("missing unwind information");
        };
        let site = lsda.call_sites.iter().find(|s| s.landing_pad != 0).unwrap();
        assert!((site.landing_pad as usize) < f.bytes.len());
        let has_trap = f.bytes.as_chunks::<4>().0.contains(&0xd420_0020u32.to_le_bytes());
        assert_eq!(has_trap, i == 1, "only explicit traps need a brk before the landing pad");
    }
}

#[test]
fn equal_calls_with_other_values_for_their_cleanup_stay_apart() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (second, calls) in [(2, 2), (1, 1)] {
        let mut m = Module::new(target);
        let sig = |params| Signature::new(params, vec![], CallingConv::C);
        let pers = m.declare_extern_func("rust_eh_personality", sig(vec![]));
        let panics = m.declare_extern_func("may_panic", sig(vec![TypeId::I64]));
        let clean_up = m.declare_extern_func("clean_up", sig(vec![TypeId::I64]));
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = m.define_function("two_panics", sig(vec![TypeId::I1]), Some(meta));
        let func = m.defined_func_mut(fid).unwrap();
        let flag = func.params[0];
        let mut fb = FunctionBuilder::new(func);
        let [entry, first, other, dead, pad] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let held = [1, second].map(|value| fb.const_int(TypeId::I64, value));
        fb.branch(flag, first, other);
        for block in [first, other] {
            fb.switch_to_block(block);
            let code = fb.const_int(TypeId::I64, 8);
            fb.invoke(panics, &[code], TypeId::VOID, dead, pad, None, None);
        }
        fb.switch_to_block(dead);
        fb.unreachable();
        fb.switch_to_block(pad);
        let (_, held) = fb.phi(TypeId::I64, &[(first, held[0]), (other, held[1])]);
        fb.landingpad(TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(), pers, true, Vec::new());
        fb.call(clean_up, &[held], TypeId::VOID, None, None);
        fb.ret(&[]);
        let syms: Vec<_> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).unwrap();
        let panics = syms[panics.index()].0;
        let relocs = &compiled.functions[0].relocs;
        assert_eq!(relocs.iter().filter(|reloc| reloc.symbol.0 == panics).count(), calls);
    }
}

#[test]
fn a_call_that_returns_before_a_shared_panic_is_not_outlined_as_the_last_one() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = |params| Signature::new(params, vec![], CallingConv::C);
    let panics = m.declare_extern_func("panics", sig(vec![TypeId::I64, TypeId::I64]));
    let returns = m.declare_extern_func("returns", sig(vec![TypeId::I64, TypeId::I64]));
    for at in 0..12 {
        let meta = FunctionMeta::new(target.features);
        let fid = m.define_function(format!("user_{at}"), sig(vec![TypeId::I64, TypeId::I64]), Some(meta));
        let func = m.defined_func_mut(fid).unwrap();
        let params = [func.params[0], func.params[1]];
        let mut fb = FunctionBuilder::new(func);
        let [entry, checked, done, short, long] = std::array::from_fn(|_| fb.create_block());
        let call = |fb: &mut FunctionBuilder<'_>, callee, args: [u128; 2]| {
            let args = args.map(|value| fb.const_int(TypeId::I64, value));
            fb.call(callee, &args, TypeId::VOID, None, None);
        };
        fb.switch_to_block(entry);
        let limits = [100 + at, 200 + at].map(|value| fb.const_int(TypeId::I64, value));
        let is_bad = fb.icmp(wz_ir::ICmpPred::Ugt, params[0], limits[0]);
        fb.branch(is_bad, long, checked);
        fb.switch_to_block(checked);
        let is_worse = fb.icmp(wz_ir::ICmpPred::Ugt, params[1], limits[1]);
        fb.branch(is_worse, short, done);
        fb.switch_to_block(done);
        fb.ret(&[]);
        fb.switch_to_block(short);
        call(&mut fb, panics, [77, 78]);
        fb.unreachable();
        fb.switch_to_block(long);
        call(&mut fb, returns, [5, 3]);
        call(&mut fb, panics, [77, 78]);
        fb.unreachable();
    }
    let syms: Vec<_> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).unwrap();
    let returns = syms[returns.index()].0;
    assert!(!compiled.outlined_functions.is_empty());
    for f in &compiled.outlined_functions {
        assert!(f.relocs.iter().all(|reloc| reloc.symbol.0 != returns));
    }
}
