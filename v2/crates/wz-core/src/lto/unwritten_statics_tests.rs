use wz_ir::{AtomicOrder, ModuleBuilder, TypeId};
use wz_target::{CallingConv, TargetSpec};

use super::*;

/// How the second partition uses the static that the first one defines and loads.
#[derive(Clone, Copy, PartialEq)]
enum Use {
    Load,
    Store,
    Pass,
}

fn partitions(other: Use, linkage: Linkage) -> Vec<(Module, WzModuleMeta)> {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    [Use::Load, other]
        .into_iter()
        .enumerate()
        .map(|(at, used)| {
            let mut mb = ModuleBuilder::new(target);
            let bytes = if at == 0 { vec![5, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0] } else { vec![] };
            let level = mb.add_data("LEVEL", 8, DataSection::Data, bytes);
            let f = mb.declare_function(
                format!("f{at}"),
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(f);
            let block = b.create_block();
            b.switch_to_block(block);
            let base = b.addr_of_data(level);
            let eight = b.const_int(TypeId::I64, 8);
            let address = b.ptr_offset(base, eight);
            let given = b.param(0);
            let value = match used {
                Use::Load => b.atomic_load(address, TypeId::I64, 8, AtomicOrder::Acquire),
                Use::Store => {
                    b.store(address, given, 8);
                    given
                }
                Use::Pass => b.call(f, &[address], TypeId::I64, None, None).unwrap(),
            };
            b.ret(&[value]);
            b.finish();
            let mut module = mb.finish();
            module.data_objects[level.index()].linkage = linkage;
            module.data_objects[level.index()].writable = true;
            let mut meta = WzModuleMeta::default();
            if at == 1 {
                meta.extern_data.insert(level);
            }
            (module, meta)
        })
        .collect()
}

fn atomic_loads(partitions: &[(Module, WzModuleMeta)]) -> usize {
    let insts = partitions.iter().flat_map(|(ir, _)| &ir.functions).flat_map(|f| &f.insts);
    insts.filter(|inst| inst.op == Opcode::AtomicLoad).count()
}

#[test]
fn a_static_that_is_only_loaded_becomes_a_constant_everywhere() {
    let mut parts = partitions(Use::Load, Linkage::External);
    assert_eq!(fold_unwritten_statics(&mut parts, &FxHashSet::default()), 1);
    let data = &parts[0].0.data_objects[0];
    assert_eq!((data.section, data.writable), (DataSection::Rodata, false));
    assert_eq!(atomic_loads(&parts), 0);
}

#[test]
fn a_static_that_may_be_written_stays() {
    for used in [Use::Store, Use::Pass] {
        let mut parts = partitions(used, Linkage::External);
        assert_eq!(fold_unwritten_statics(&mut parts, &FxHashSet::default()), 0);
        assert!(parts[0].0.data_objects[0].writable);
        assert_eq!(atomic_loads(&parts), 1);
    }
}

#[test]
fn a_static_other_code_can_reach_stays() {
    for root in ["LEVEL", "_LEVEL"] {
        let mut parts = partitions(Use::Load, Linkage::External);
        let roots = std::iter::once(root.to_owned()).collect();
        assert_eq!(fold_unwritten_statics(&mut parts, &roots), 0);
    }
    let mut parts = partitions(Use::Load, Linkage::External);
    parts[0].1.used_symbols.push("LEVEL".to_owned());
    assert_eq!(fold_unwritten_statics(&mut parts, &FxHashSet::default()), 0);
    let mut parts = partitions(Use::Load, Linkage::WeakAny);
    assert_eq!(fold_unwritten_statics(&mut parts, &FxHashSet::default()), 0);
}

#[test]
fn statics_of_the_same_name_in_two_partitions_are_told_apart() {
    let mut parts = partitions(Use::Store, Linkage::Internal);
    parts[1].1.extern_data.clear();
    parts[1].0.data_objects[0].bytes = vec![0; 16];
    assert_eq!(fold_unwritten_statics(&mut parts, &FxHashSet::default()), 1);
    assert!(!parts[0].0.data_objects[0].writable && parts[1].0.data_objects[0].writable);
}
