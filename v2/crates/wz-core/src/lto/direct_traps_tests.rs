use wz_ir::{verify_module, DataSection, ModuleBuilder, TypeId};
use wz_target::{CallingConv, TargetSpec};

use super::*;

/// Partition 0 defines `panic(len)`, which stores first when `writes`. Partition 1 passes a panic
/// on in `fail(len)`, and `check(len)` calls that unless `len` is zero.
fn partitions(writes: bool) -> Vec<(Module, WzModuleMeta)> {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let params = || vec![TypeId::I64];

    let mut mb = ModuleBuilder::new(target);
    let seen = mb.add_data("SEEN", 8, DataSection::Data, vec![0; 8]);
    let panic = mb.declare_function("panic", params(), vec![], CallingConv::Rust);
    let mut b = mb.build_function(panic);
    let block = b.create_block();
    b.switch_to_block(block);
    if writes {
        let address = b.addr_of_data(seen);
        let len = b.param(0);
        b.store(address, len, 8);
    }
    b.trap(wz_ir::TrapCode::Overflow);
    b.finish();
    let mut first = mb.finish();
    first.functions[0].meta.linkage = Linkage::External;

    let mut mb = ModuleBuilder::new(target);
    let sig = wz_ir::Signature::new(params(), vec![], CallingConv::Rust);
    let panic = mb.declare_extern("panic", sig);
    let fail = mb.declare_function("fail", params(), vec![], CallingConv::Rust);
    let check = mb.declare_function("check", params(), vec![], CallingConv::Rust);
    for (func, callee) in [(fail, panic), (check, fail)] {
        let mut b = mb.build_function(func);
        let [entry, fails, passes] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let len = b.param(0);
        if func == check {
            let zero = b.const_int(TypeId::I64, 0);
            let empty = b.icmp(wz_ir::ICmpPred::Eq, len, zero);
            b.branch(empty, passes, fails);
        } else {
            b.jump(fails);
        }
        b.switch_to_block(fails);
        b.call(callee, &[len], TypeId::VOID, None, None);
        b.unreachable();
        b.switch_to_block(passes);
        b.ret(&[]);
        b.finish();
    }
    let mut second = mb.finish();
    let fail = second.functions.iter_mut().find(|func| func.name == "fail").unwrap();
    fail.meta.linkage = Linkage::Internal;
    vec![(first, WzModuleMeta::default()), (second, WzModuleMeta::default())]
}

fn calls(partitions: &[(Module, WzModuleMeta)]) -> usize {
    let linked = |func: &Function| {
        (0..func.blocks.len())
            .flat_map(|block| func.block_insts(BlockId::from_usize(block)).collect::<Vec<_>>())
            .filter(|at| func.insts[at.index()].op == Opcode::Call)
            .count()
    };
    partitions.iter().flat_map(|(ir, _)| &ir.functions).map(linked).sum()
}

#[test]
fn callers_trap_instead_of_calling_a_trap() {
    let mut parts = partitions(false);
    assert_eq!(trap_directly(&mut parts), 1);
    assert_eq!(calls(&parts), 1);
    for (ir, _) in &parts {
        verify_module(ir).unwrap();
    }
}

#[test]
fn a_function_that_writes_before_it_traps_is_still_called() {
    let mut parts = partitions(true);
    assert_eq!((trap_directly(&mut parts), calls(&parts)), (0, 2));
}

#[test]
fn a_function_that_may_be_replaced_is_still_called() {
    let mut parts = partitions(false);
    parts[0].0.functions[0].meta.linkage = Linkage::WeakAny;
    assert_eq!((trap_directly(&mut parts), calls(&parts)), (0, 2));
}
