//! Addresses that constants hold, such as the text of a constant string slice.
use std::ops::Range;

use wz_ir::{
    DataId, DataObject, DataReloc, DataRelocKind, DataSection, Function, GlobalRef, Inst, InstFlags, InstId, Linkage,
    Module, Opcode, ValueFlags, ValueId,
};

use super::util::resolve_rodata_ptr;

/// The data behind `id`, if the program can never see other contents.
pub(super) fn immutable_data(module: &Module, id: DataId) -> Option<&DataObject> {
    let data = module.data_objects.get(id.index())?;
    let is_final = matches!(
        data.linkage,
        Linkage::Internal
            | Linkage::Private
            | Linkage::External
            | Linkage::LinkOnceOdr
            | Linkage::WeakOdr
            | Linkage::AvailableExternally
    );
    (is_final && data.section == DataSection::Rodata && !data.writable && !data.bytes.is_empty()).then_some(data)
}

/// The relocations that write to any of `bytes`.
pub(super) fn relocs_in<'d>(
    module: &Module,
    data: &'d DataObject,
    bytes: Range<usize>,
) -> impl Iterator<Item = &'d DataReloc> {
    let pointer = module.target.pointer_bytes() as u64;
    let (start, end) = (bytes.start as u64, bytes.end as u64);
    data.relocs.iter().filter(move |reloc| {
        let at = u64::from(reloc.offset);
        at < end && at + reloc.kind.byte_width(pointer) > start
    })
}

/// The data whose address a load of a pointer from `ptr` always gives.
pub(super) fn loaded_address(func: &Function, module: &Module, ptr: ValueId) -> Option<DataId> {
    let (id, start) = resolve_rodata_ptr(func, ptr)?;
    let data = immutable_data(module, id)?;
    let end = start.checked_add(module.target.pointer_bytes())?;
    if end > data.bytes.len() {
        return None;
    }
    let mut relocs = relocs_in(module, data, start..end);
    let reloc = relocs.next()?;
    let is_whole = reloc.offset as usize == start && reloc.kind == DataRelocKind::AbsPtr && reloc.addend == 0;
    match reloc.target {
        GlobalRef::Data(target) if is_whole && relocs.next().is_none() => immutable_data(module, target).map(|_| target),
        _ => None,
    }
}

/// Replaces the load `inst` with the address of `data`.
pub(super) fn load_address(func: &mut Function, inst: InstId, data: DataId) {
    let (ops_start, ops_len) = func.push_operands(&[data.raw()]);
    let result = func.insts[inst.index()].result;
    func.insts[inst.index()] = Inst {
        op: Opcode::AddrOfGlobal,
        flags: InstFlags::NONE,
        result,
        ops_start,
        ops_len,
        aux: 0,
    };
    if let Some(meta) = func.values.get_mut(result.index()) {
        meta.flags = ValueFlags(meta.flags.raw() & !ValueFlags::NO_ALIAS.raw());
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{BlockId, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use crate::passes::instcombine::InstCombinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    use super::*;

    fn loads_left(addend: i64, writable: bool) -> usize {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let text = mb.add_data("TEXT", 1, DataSection::Rodata, b"function".to_vec());
        let mut slice = vec![0; 16];
        slice[8] = 8;
        let section = if writable { DataSection::Data } else { DataSection::Rodata };
        let slice = mb.add_data("SLICE", 8, section, slice);
        mb.add_data_reloc(slice, 0, GlobalRef::Data(text), addend);
        let returns = vec![TypeId::PTR, TypeId::I64];
        let fid = mb.declare_function("slice", vec![], returns, CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let block = fb.create_block();
        fb.switch_to_block(block);
        let at = fb.addr_of_data(slice);
        let eight = fb.const_int(TypeId::I64, 8);
        let len_at = fb.ptr_offset(at, eight);
        let start = fb.load(at, TypeId::PTR, 8);
        let len = fb.load(len_at, TypeId::I64, 8);
        fb.ret(&[start, len]);
        fb.finish();
        let mut module = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();
        let func = module.defined_func(fid).unwrap();
        func.block_insts(BlockId::new(0)).filter(|inst| func.insts[inst.index()].op == Opcode::Load).count()
    }

    #[test]
    fn a_constant_slice_needs_no_loads() {
        assert_eq!(loads_left(0, false), 0);
    }

    #[test]
    fn an_address_inside_other_data_is_still_loaded() {
        assert_eq!(loads_left(4, false), 1);
    }

    #[test]
    fn a_slice_that_can_change_is_loaded() {
        assert_eq!(loads_left(0, true), 2);
    }
}
