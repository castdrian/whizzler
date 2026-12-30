use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Signature, TypeId, verify_module};
use wz_target::OptLevel;

use super::HotFastPathSplitPass;
use super::tests::{emit_arith_chain, test_target};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};

#[test]
fn freeing_a_real_allocation_after_a_loop_is_never_split() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let free = mb.declare_extern(
        "mi_free_small",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
    );
    let fid = mb.declare_function(
        "drop_slow",
        vec![TypeId::I64, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (address, out, count) = (fb.param(0), fb.param(1), fb.param(2));
        let entry = fb.create_block();
        let header = fb.create_block();
        let body = fb.create_block();
        let after = fb.create_block();
        let release = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let dangling = fb.const_int(TypeId::I64, u128::from(u64::MAX));
        fb.jump(header);

        fb.switch_to_block(header);
        let (index_phi, index) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, index, count);
        fb.branch(more, body, after);

        fb.switch_to_block(body);
        let work = emit_arith_chain(&mut fb, index, one, 25);
        fb.store(out, work, 8);
        let next = fb.add(index, one);
        fb.add_phi_incoming(index_phi, body, next);
        fb.jump(header);

        fb.switch_to_block(after);
        let real = fb.icmp(ICmpPred::Ne, address, dangling);
        fb.branch(real, release, done);

        fb.switch_to_block(release);
        let left = emit_arith_chain(&mut fb, address, one, 8);
        fb.store(out, left, 8);
        fb.call(free, &[address], TypeId::VOID, None, None);
        fb.jump(done);

        fb.switch_to_block(done);
        fb.ret(&[]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    HotFastPathSplitPass
        .run(&mut module, &config, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(&module).unwrap();
    assert_eq!(module.functions.len(), 1, "the usual release was split off");
}

/// Walks a list to its end and then either answers or takes a fallback of `fallback` additions
/// around a call. With `calls_early` the function also calls something before the loop. Returns
/// how many functions exist after the split.
fn functions_after_splitting_post_loop_fallback(fallback: usize, calls_early: bool) -> usize {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let release = mb.declare_extern(
        "release",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
    );
    let fid = mb.declare_function(
        "walk",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let list = fb.param(0);
        let count = fb.param(1);
        let entry = fb.create_block();
        let header = fb.create_block();
        let after = fb.create_block();
        let slow = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let padded = emit_arith_chain(&mut fb, count, one, 50);
        if calls_early {
            fb.call(release, &[list, padded], TypeId::VOID, None, None);
        }
        fb.jump(header);

        fb.switch_to_block(header);
        let (index_phi, index) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let next = fb.add(index, one);
        fb.add_phi_incoming(index_phi, header, next);
        let more = fb.icmp(ICmpPred::Ult, next, count);
        fb.branch(more, header, after);

        fb.switch_to_block(after);
        let state = fb.load(list, TypeId::I64, 8);
        let held = fb.icmp(ICmpPred::Eq, state, zero);
        fb.branch(held, done, slow);

        fb.switch_to_block(slow);
        let sum = emit_arith_chain(&mut fb, state, next, fallback);
        fb.call(release, &[list, sum], TypeId::VOID, None, None);
        fb.ret(&[sum]);

        fb.switch_to_block(done);
        let answer = emit_arith_chain(&mut fb, padded, next, 4);
        fb.ret(&[answer]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    HotFastPathSplitPass
        .run(&mut module, &cfg, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(&module).unwrap();
    module.functions.len()
}

#[test]
fn small_post_loop_fallback_moves_out_when_it_holds_the_only_call() {
    assert_eq!(functions_after_splitting_post_loop_fallback(10, false), 2);
}

#[test]
fn small_post_loop_fallback_stays_when_the_function_calls_anyway() {
    assert_eq!(functions_after_splitting_post_loop_fallback(10, true), 1);
}

#[test]
fn large_post_loop_fallback_moves_out_when_the_function_calls_anyway() {
    assert_eq!(functions_after_splitting_post_loop_fallback(20, true), 2);
}
