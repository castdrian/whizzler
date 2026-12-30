use wz_ir::{
    BlockId, CallTarget, FuncId, FunctionMeta, InstFlags, Linkage, Module, ModuleBuilder, Opcode, Signature, TypeId,
    verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::passes::InlinePass;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

fn calls_left(steps: u128, callers: usize) -> usize {
    calls_left_with(steps, 0, None, callers)
}

/// Inlines a function of `steps` instructions into the loops of `callers` functions. The function
/// makes `calls` calls when its second argument is not zero.
fn calls_left_with(steps: u128, calls: usize, flag: Option<u128>, callers: usize) -> usize {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.linkage = Linkage::Internal;
    let sig = || Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let log = mb.declare_extern("log", Signature::new(vec![TypeId::I64], vec![], CallingConv::C));
    let callee = mb.declare_function_with_meta("mix", sig(), meta);
    {
        let mut b = mb.build_function(callee);
        let [entry, calling, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let mut x = b.load(b.param(0), TypeId::I64, 8);
        for step in 0..steps {
            let by = b.const_int(TypeId::I64, step * 2 + 3);
            x = b.binop([Opcode::Mul, Opcode::Xor][step as usize % 2], InstFlags::NONE, x, by);
        }
        let is_quiet = b.icmp(wz_ir::ICmpPred::Eq, b.param(1), zero);
        b.branch(is_quiet, done, calling);
        b.switch_to_block(calling);
        for _ in 0..calls {
            b.call(log, &[x], TypeId::VOID, None, None);
        }
        b.jump(done);
        b.switch_to_block(done);
        b.ret(&[x]);
        b.finish();
    }
    for index in 0..callers {
        let caller = mb.declare_function_with_meta(format!("caller_{index}"), sig(), FunctionMeta::new(target.features));
        let mut b = mb.build_function(caller);
        let [entry, body, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let (start, one, end) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 1000));
        b.jump(body);
        b.switch_to_block(body);
        let (phi, count) = b.phi(TypeId::I64, &[(entry, start)]);
        let flag = flag.map_or(b.param(1), |bits| b.const_int(TypeId::I64, bits));
        let mixed = b.call(callee, &[b.param(0), flag], TypeId::I64, None, None).unwrap();
        b.store(b.param(0), mixed, 8);
        let next = b.add(count, one);
        b.add_phi_incoming(phi, body, next);
        let more = b.icmp(wz_ir::ICmpPred::Ult, next, end);
        b.branch(more, body, done);
        b.switch_to_block(done);
        b.ret(&[count]);
        b.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig { whole_program: true, ..OptPipelineConfig::for_level(OptLevel::Aggressive, target) });
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    calls_to(&module, callee)
}

fn calls_to(module: &Module, callee: FuncId) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| (0..f.blocks.len()).flat_map(move |b| f.block_insts(BlockId::from_usize(b)).map(move |i| (f, f.insts[i.index()]))))
        .filter(|(f, i)| i.op == Opcode::Call && f.aux_calls[i.aux as usize].target == CallTarget::Direct(callee))
        .count()
}

#[test]
fn a_large_function_is_not_copied_into_several_loops() {
    assert_eq!(calls_left(70, 2), 2);
}

#[test]
fn a_small_function_is_copied_into_several_loops() {
    assert_eq!(calls_left(12, 2), 0);
}

#[test]
fn a_large_function_moves_into_its_only_caller() {
    assert_eq!(calls_left(70, 1), 0);
}

#[test]
fn a_function_full_of_calls_is_not_copied_into_several_loops() {
    assert_eq!(calls_left_with(40, 8, None, 2), 2);
}

#[test]
fn a_constant_that_folds_the_calls_away_lets_the_function_be_copied() {
    assert_eq!(calls_left_with(40, 8, Some(0), 2), 0);
}
