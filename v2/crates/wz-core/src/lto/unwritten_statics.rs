//! Turns writable statics that nothing in the program writes into constants.
//!
//! Once a program is complete, many statics keep their first value for good: the level of a log
//! crate whose subscriber is never installed, a hook nobody sets, a feature cache of code that is
//! gone. Loading such a static gives a known value, so the code behind a check of it goes away.
//! Only a whole program can tell, as any other object file could write to the static.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, DataId, DataSection, Function, GlobalRef, InstFlags, Linkage, Module,
    Opcode, ValueId,
};
use wz_opt::passes::util::{inst_value_uses, value_use_counts};

use super::{is_local_linkage, root_name_variants};
use crate::pre_lto::WzModuleMeta;

/// Zeroed statics take no space in a file, so only those that fold away entirely may move out.
const MAX_ZEROED_BYTES: usize = 64;

/// One static across all partitions: a local one belongs to its partition, others to their name.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Local(usize, DataId),
    Named(String),
}

fn key(partition: usize, ir: &Module, id: DataId) -> Key {
    let data = &ir.data_objects[id.index()];
    if is_local_linkage(data.linkage) {
        Key::Local(partition, id)
    } else {
        Key::Named(data.name.clone())
    }
}

/// Marks statics that are only ever loaded as constants. Returns how many there were.
pub fn fold_unwritten_statics(
    partitions: &mut [(Module, WzModuleMeta)],
    external_roots: &FxHashSet<String>,
) -> usize {
    let mut definitions: FxHashMap<Key, (usize, DataId)> = FxHashMap::default();
    let mut written: FxHashSet<Key> = FxHashSet::default();
    for (at, (ir, meta)) in partitions.iter().enumerate() {
        for index in 0..ir.data_objects.len() {
            let id = DataId::from_usize(index);
            if meta.extern_data.contains(&id) {
                continue;
            }
            let key = key(at, ir, id);
            if !can_be_constant(ir, meta, id) || definitions.insert(key.clone(), (at, id)).is_some() {
                written.insert(key);
            }
        }
    }
    let asm: Vec<&str> =
        partitions.iter().flat_map(|(ir, _)| ir.global_asm.iter().map(String::as_str)).collect();
    let roots: FxHashSet<&str> =
        external_roots.iter().flat_map(|root| root_name_variants(root)).collect();
    definitions.retain(|key, &mut (at, id)| {
        let name = partitions[at].0.data_objects[id.index()].name.as_str();
        !written.contains(key)
            && !root_name_variants(name).any(|variant| roots.contains(variant))
            && !asm.iter().any(|asm| asm.contains(name))
    });
    if definitions.is_empty() {
        return 0;
    }

    for (at, (ir, meta)) in partitions.iter().enumerate() {
        let mut escape = |id: DataId| {
            definitions.remove(&key(at, ir, id));
        };
        for &(alias, target, _, _) in &meta.data_aliases {
            escape(alias);
            escape(target);
        }
        for data in &ir.data_objects {
            for reloc in &data.relocs {
                if let GlobalRef::Data(id) = reloc.target {
                    escape(id);
                }
            }
        }
        for func in &ir.functions {
            let loaded = only_loaded(func);
            let (_, _, referenced) = super::collect_function_global_refs(func);
            referenced.into_iter().filter(|id| !loaded.contains(id)).for_each(&mut escape);
        }
    }

    let constants: FxHashSet<Key> = definitions.keys().cloned().collect();
    for (at, (ir, _)) in partitions.iter_mut().enumerate() {
        let ids: FxHashSet<DataId> = (0..ir.data_objects.len())
            .map(DataId::from_usize)
            .filter(|&id| constants.contains(&key(at, ir, id)))
            .collect();
        if ids.is_empty() {
            continue;
        }
        for &id in &ids {
            let data = &mut ir.data_objects[id.index()];
            if !data.bytes.is_empty() {
                data.section = DataSection::Rodata;
                data.writable = false;
            }
        }
        for func in &mut ir.functions {
            load_plainly(func, &ids);
        }
    }
    constants.len()
}

fn can_be_constant(ir: &Module, meta: &WzModuleMeta, id: DataId) -> bool {
    let data = &ir.data_objects[id.index()];
    let small_enough = match data.section {
        DataSection::Data => true,
        DataSection::Bss => data.bytes.len() <= MAX_ZEROED_BYTES,
        _ => false,
    };
    small_enough
        && data.relocs.is_empty()
        && !data.bytes.is_empty()
        && !matches!(
            data.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common | Linkage::AvailableExternally
        )
        && !meta.data_link_sections.contains_key(&id)
        && !meta.dllexport_data.contains(&id)
        && !meta.dllimport_data.contains(&id)
        && !meta.used_symbols.contains(&data.name)
}

/// Addresses inside each static that `func` names, with the static they belong to.
fn addresses(func: &Function) -> FxHashMap<ValueId, DataId> {
    let mut addresses = FxHashMap::default();
    let mut offsets = Vec::new();
    for block in 0..func.blocks.len() {
        for at in func.block_insts(BlockId::from_usize(block)) {
            let inst = &func.insts[at.index()];
            match inst.op {
                Opcode::AddrOfGlobal
                    if inst.ops_len == 1 && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) =>
                {
                    let id = DataId::new(func.operand_pool[inst.ops_start as usize]);
                    addresses.insert(inst.result, id);
                }
                Opcode::PtrOffset => {
                    offsets.push((ValueId::new(func.inst_raw_operands(inst)[0]), inst.result));
                }
                _ => {}
            }
        }
    }
    loop {
        let known = addresses.len();
        for &(base, result) in &offsets {
            if let Some(&id) = addresses.get(&base) {
                addresses.insert(result, id);
            }
        }
        if addresses.len() == known {
            return addresses;
        }
    }
}

/// The statics whose address `func` uses for nothing but loads.
fn only_loaded(func: &Function) -> FxHashSet<DataId> {
    let addresses = addresses(func);
    if addresses.is_empty() {
        return FxHashSet::default();
    }
    let mut other_uses = value_use_counts(func);
    let mut in_asm = FxHashSet::default();
    for block in 0..func.blocks.len() {
        for at in func.block_insts(BlockId::from_usize(block)) {
            let inst = &func.insts[at.index()];
            if matches!(inst.op, Opcode::InlineAsm | Opcode::InlineAsmBr)
                && let Some(asm) = func.aux_asm.get(inst.aux as usize)
            {
                in_asm.extend(asm.operands.iter().filter_map(|operand| match *operand {
                    AsmOperandKind::Sym(GlobalRef::Data(id)) => Some(id),
                    _ => None,
                }));
            }
            let reads = matches!(inst.op, Opcode::Load | Opcode::AtomicLoad | Opcode::PtrOffset)
                && !inst.flags.contains(InstFlags::VOLATILE);
            if !reads {
                continue;
            }
            let uses = inst_value_uses(func, inst);
            let Some(address) = uses.first().filter(|address| addresses.contains_key(address)) else {
                continue;
            };
            if !uses[1..].contains(address) {
                other_uses[address.index()] -= 1;
            }
        }
    }
    let mut loaded: FxHashSet<DataId> = addresses.values().copied().collect();
    for (address, id) in &addresses {
        if other_uses[address.index()] > 0 {
            loaded.remove(id);
        }
    }
    loaded.retain(|id| !in_asm.contains(id));
    loaded
}

/// Lets the ordinary folding of constant memory see the loads: nothing they could race with is
/// left.
fn load_plainly(func: &mut Function, constants: &FxHashSet<DataId>) {
    let addresses = addresses(func);
    for block in 0..func.blocks.len() {
        let insts: Vec<_> = func.block_insts(BlockId::from_usize(block)).collect();
        for at in insts {
            let inst = func.insts[at.index()];
            if inst.op == Opcode::AtomicLoad
                && addresses
                    .get(&ValueId::new(func.inst_raw_operands(&inst)[0]))
                    .is_some_and(|id| constants.contains(id))
            {
                let load = &mut func.insts[at.index()];
                load.op = Opcode::Load;
                load.aux = 0;
            }
        }
    }
}

#[cfg(test)]
#[path = "unwritten_statics_tests.rs"]
mod tests;
