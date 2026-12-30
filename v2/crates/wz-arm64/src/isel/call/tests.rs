use wz_ir::{Module, ModuleBuilder, Signature, TypeId, verify_module};
use wz_regalloc::{Constraint, Operand};
use wz_target::{CallingConv, TargetSpec};

use crate::isel::{ModuleInfo, lower_function};
use crate::regs::px;
use crate::vcode::MKind;
use crate::{ModuleCtx, SymRef};

fn with_ctx<R>(module: &Module, f: impl FnOnce(&ModuleCtx<'_>) -> R) -> R {
    verify_module(module).unwrap();
    let func_syms: Vec<SymRef> = (0..module.func_index.len() as u32).map(SymRef).collect();
    f(&ModuleCtx {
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
    })
}

#[test]
fn an_undefined_argument_needs_no_register() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let params = vec![TypeId::I64, TypeId::I64, TypeId::I64];
    let callee = mb.declare_extern("callee", Signature::new(params, vec![], CallingConv::Rust));
    let caller = mb.declare_function("caller", vec![TypeId::I64], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (x, undef) = (fb.param(0), fb.const_undef(TypeId::I64));
        fb.call(callee, &[x, undef, x], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    let module = mb.finish();
    let lowered = with_ctx(&module, |ctx| {
        lower_function(&ModuleInfo::new(&module, ctx), &module.functions[0]).unwrap()
    });
    let vcode = &lowered.vcode;
    let call = vcode.insts.iter().position(|i| matches!(i.kind, MKind::Call { .. })).unwrap();
    let passed = |n| vcode.inst_ops(call).iter().any(|op| matches!(op, Operand::Use(_, Constraint::Fixed(p)) if *p == px(n)));
    assert_eq!([0, 1, 2].map(passed), [true, false, true]);
}

#[test]
fn a_slot_address_is_computed_for_each_call_that_takes_it() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let callee = mb.declare_extern("callee", Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust));
    let caller = mb.declare_function("caller", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let slot = fb.create_slot(64, 8);
        let address = fb.addr_of_slot(slot);
        for _ in 0..3 {
            fb.call(callee, &[address], TypeId::VOID, None, None);
        }
        fb.ret(&[]);
        fb.finish();
    }
    let module = mb.finish();
    let lowered = with_ctx(&module, |ctx| {
        lower_function(&ModuleInfo::new(&module, ctx), &module.functions[0]).unwrap()
    });
    let vcode = &lowered.vcode;
    let used = |n: usize| match vcode.inst_ops(n).first() {
        Some(&Operand::Use(v, _)) => v,
        _ => panic!("the call takes an address"),
    };
    let calls: Vec<_> = (0..vcode.insts.len())
        .filter(|&i| matches!(vcode.insts[i].kind, MKind::Call { .. }))
        .map(used)
        .collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0] != calls[1] && calls[1] != calls[2]);
}
