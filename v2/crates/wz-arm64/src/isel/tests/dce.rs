use super::*;

#[test]
fn dce_preserves_addr_used_by_atomic_load() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
    let fid = m.define_function("atomic_slot", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let p0 = f.params[0];
    {
        let mut b = FunctionBuilder::new(f);
        let slot = b.create_slot(16, 8);
        b.switch_to_block(bb);
        let s_addr = b.addr_of_slot(slot);
        let c8 = b.const_int(TypeId::I64, 8);
        let p = b.ptr_offset(s_addr, c8);
        b.store(p, p0, 8);
        let v = b.atomic_load(p, TypeId::I64, 8, AtomicOrder::Acquire);
        b.ret(&[v]);
    }

    let (lowered, _) = compile_and_lower(&m);
    assert!(
        lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::FrameAddr { .. })),
        "FrameAddr used by atomic_load must be preserved"
    );
}
