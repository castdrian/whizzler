//! Direct calls to the C allocator in a linked program.
//!
//! Without a `#[global_allocator]` the `__rust_*` allocator shims forward to `std`'s system
//! allocator, which on Unix ignores the size and alignment of a freed block and passes ordinary
//! requests straight to `malloc`. Once the whole program is known, callers name the C functions
//! themselves, so nothing has to compute or pass the arguments that would be thrown away.

use std::collections::HashSet;

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallData, CallTarget, FuncId, Function, InstId, Module, Opcode, Signature, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, CallingConv, Os};

use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::DseAdcePass;
use crate::passes::const_specialize::call_arg_slice;
use crate::passes::util::{batch_unlink_insts_clean, const_int_of};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

/// Largest alignment that `malloc` guarantees on 64-bit Unix (`std`'s `MIN_ALIGN`).
const MIN_ALIGN: u128 = 16;

/// Replaces calls to `std`'s system allocator by calls to `malloc`, `realloc` and `free`.
///
/// Only for a complete program: the passes that know the Rust allocator functions by name have
/// to run first. `linked` tells which functions the linker needs, among them the ones that the
/// allocator shims forward to.
pub fn call_system_allocator_directly(
    module: &mut Module,
    cfg: &OptPipelineConfig,
    linked: &HashSet<String>,
) -> Result<bool, String> {
    let target = module.target;
    if !matches!(target.os, Os::MacOs | Os::Linux)
        || !matches!(target.arch, Arch::AArch64 | Arch::X86_64)
    {
        return Ok(false);
    }
    let system = system_allocator_functions(module, linked);
    if system.is_empty() {
        return Ok(false);
    }
    let malloc = c_function(module, "malloc", vec![TypeId::I64], vec![TypeId::PTR]);
    let realloc = c_function(module, "realloc", vec![TypeId::PTR, TypeId::I64], vec![TypeId::PTR]);
    let free = c_function(module, "free", vec![TypeId::PTR], vec![]);
    let mut changed = false;
    for func in &mut module.functions {
        let mut rewrites = Vec::new();
        let mut markers = Vec::new();
        for block in (0..func.blocks.len()).map(BlockId::from_usize) {
            for id in func.block_insts(block) {
                let Some((kind, args)) = system_call(func, &system, id) else {
                    continue;
                };
                if kind == AllocatorKind::NoAllocShimMarker && func.insts[id.index()].op == Opcode::Call {
                    markers.push(id);
                }
                let direct = match (kind, args.as_slice()) {
                    (AllocatorKind::Dealloc, &[ptr, _, _]) => free.map(|f| (f, vec![ptr])),
                    (AllocatorKind::Alloc, &[size, align]) if fits_malloc(func, size, align) => {
                        malloc.map(|f| (f, vec![size]))
                    }
                    (AllocatorKind::Realloc, &[ptr, _, align, size]) if fits_malloc(func, size, align) => {
                        realloc.map(|f| (f, vec![ptr, size]))
                    }
                    _ => None,
                };
                if let Some((callee, args)) = direct {
                    rewrites.push((id.index(), callee, args));
                }
            }
        }
        if rewrites.is_empty() && markers.is_empty() {
            continue;
        }
        for (inst, callee, args) in rewrites {
            let raw: Vec<u32> = args.iter().map(|a| a.raw()).collect();
            let (ops_start, ops_len) = func.push_operands(&raw);
            let aux = func.insts[inst].aux as usize;
            func.aux_calls[aux].target = CallTarget::Direct(callee);
            func.insts[inst].ops_start = ops_start;
            func.insts[inst].ops_len = ops_len;
        }
        batch_unlink_insts_clean(func, &markers);
        DseAdcePass.run(func, None, cfg, &mut FunctionAnalysisCache::new())?;
        changed = true;
    }
    Ok(changed)
}

/// The allocator shims that only forward to `std`, and the marker that does nothing at all.
fn system_allocator_functions(module: &Module, linked: &HashSet<String>) -> FxHashMap<FuncId, AllocatorKind> {
    module
        .extern_funcs
        .iter()
        .filter_map(|f| Some((f, classify_callee_allocator(module, f.id)?)))
        .filter(|&(f, kind)| {
            kind == AllocatorKind::NoAllocShimMarker
                || std_name(&f.name, kind).is_some_and(|name| linked.contains(&name))
        })
        .map(|(f, kind)| (f.id, kind))
        .collect()
}

/// The function of `std` behind a shim: `__rdl_dealloc` for `__rust_dealloc`, mangled alike.
fn std_name(shim: &str, kind: AllocatorKind) -> Option<String> {
    let method = match kind {
        AllocatorKind::Alloc => "alloc",
        AllocatorKind::Realloc => "realloc",
        AllocatorKind::Dealloc => "dealloc",
        _ => return None,
    };
    let (from, to) = (format!("__rust_{method}"), format!("__rdl_{method}"));
    if let Some(prefix) = shim.strip_suffix(&format!("{}_{from}", from.len())) {
        return Some(format!("{prefix}{}_{to}", to.len()));
    }
    shim.strip_suffix(&from).map(|prefix| format!("{prefix}{to}"))
}

fn system_call(
    func: &Function,
    system: &FxHashMap<FuncId, AllocatorKind>,
    inst: InstId,
) -> Option<(AllocatorKind, Vec<ValueId>)> {
    let inst = &func.insts[inst.index()];
    if !matches!(inst.op, Opcode::Call | Opcode::TailCall) {
        return None;
    }
    let CallData { target: CallTarget::Direct(callee), .. } = func.aux_calls.get(inst.aux as usize)? else {
        return None;
    };
    let kind = *system.get(callee)?;
    Some((kind, call_arg_slice(func, inst).iter().map(|&v| ValueId::new(v)).collect()))
}

/// Whether `std` passes a request on to `malloc`: the size is never zero, so it reaches the
/// alignment as soon as it is a multiple of it.
fn fits_malloc(func: &Function, size: ValueId, align: ValueId) -> bool {
    let Some((align, _)) = const_int_of(func, align) else {
        return false;
    };
    align.is_power_of_two() && align <= MIN_ALIGN && is_multiple_of(func, size, align)
}

fn is_multiple_of(func: &Function, size: ValueId, align: u128) -> bool {
    if align == 1 {
        return true;
    }
    if let Some((bits, _)) = const_int_of(func, size) {
        return bits != 0 && bits.is_multiple_of(align);
    }
    let Some(meta) = func.value_meta(size).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM)) else {
        return false;
    };
    let inst = &func.insts[meta.def as usize];
    let &[lhs, rhs] = func.inst_raw_operands(inst) else {
        return false;
    };
    let constant = |v| const_int_of(func, ValueId::new(v)).map(|(bits, _)| bits);
    match inst.op {
        Opcode::Shl => constant(rhs).is_some_and(|by| by < 64 && (1u128 << by).is_multiple_of(align)),
        Opcode::Mul => [lhs, rhs].into_iter().any(|v| constant(v).is_some_and(|by| by.is_multiple_of(align))),
        _ => false,
    }
}

fn c_function(
    module: &mut Module,
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
) -> Option<FuncId> {
    if module.functions.iter().any(|f| f.name == name) {
        return None;
    }
    let sig = Signature::new(params, returns, CallingConv::C);
    if let Some(known) = module.extern_funcs.iter().find(|f| f.name == name) {
        return (known.sig.params == sig.params && known.sig.returns == sig.returns).then_some(known.id);
    }
    Some(module.declare_extern_func(name, sig))
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallTarget, CallingConv, FuncId, InstFlags, Module, ModuleBuilder, Opcode, Signature, TargetSpec,
        TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::call_system_allocator_directly;
    use crate::pipeline::OptPipelineConfig;

    const SIZE: TypeId = TypeId::I64;
    const PTR: TypeId = TypeId::PTR;

    /// Frees and allocates blocks of eight-byte elements and of bytes, like a `Vec` does.
    fn program(target: &str) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse(target).unwrap());
        let mut shim = |name: &str, params: Vec<TypeId>, returns: Vec<TypeId>| {
            mb.declare_extern(name, Signature::new(params, returns, CallingConv::C))
        };
        let marker = shim("__rust_no_alloc_shim_is_unstable_v2", vec![], vec![]);
        let alloc = shim("_RNvCs1_7___rustc12___rust_alloc", vec![SIZE, SIZE], vec![PTR]);
        let dealloc = shim("_RNvCs1_7___rustc14___rust_dealloc", vec![PTR, SIZE, SIZE], vec![]);
        let id = mb.declare_function("entry", vec![PTR, SIZE], vec![PTR], CallingConv::Rust);
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (old, count) = (fb.param(0), fb.param(1));
        let eight = fb.const_int(SIZE, 8);
        let one = fb.const_int(SIZE, 1);
        let three = fb.const_int(SIZE, 3);
        let bytes = fb.binop(Opcode::Mul, InstFlags::NONE, count, three);
        fb.call(dealloc, &[old, bytes, one], TypeId::VOID, None, None);
        fb.call(marker, &[], TypeId::VOID, None, None);
        let words = fb.binop(Opcode::Mul, InstFlags::NONE, count, eight);
        let a = fb.call(alloc, &[words, eight], PTR, None, None).unwrap();
        let b = fb.call(alloc, &[count, eight], PTR, None, None).unwrap();
        fb.store(a, b, 8);
        fb.ret(&[b]);
        (mb.finish(), id)
    }

    fn lowered(target: &str, linked: &[&str]) -> (Vec<(String, usize)>, usize) {
        let (mut module, entry) = program(target);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let linked = linked.iter().map(|name| name.to_string()).collect();
        call_system_allocator_directly(&mut module, &cfg, &linked).unwrap();
        verify_module(&module).unwrap();
        let func = module.defined_func(entry).unwrap();
        let insts: Vec<_> = func.block_insts(wz_ir::BlockId::new(0)).map(|i| &func.insts[i.index()]).collect();
        let calls = insts
            .iter()
            .filter(|i| i.op == Opcode::Call)
            .map(|i| {
                let CallTarget::Direct(callee) = func.aux_calls[i.aux as usize].target else { unreachable!() };
                (module.func_name(callee).unwrap().to_string(), func.inst_raw_operands(i).len())
            })
            .collect();
        (calls, insts.iter().filter(|i| i.op == Opcode::Mul).count())
    }

    const STD: [&str; 2] = ["_RNvCs1_7___rustc11___rdl_alloc", "_RNvCs1_7___rustc13___rdl_dealloc"];
    const ALLOC: (&str, usize) = ("_RNvCs1_7___rustc12___rust_alloc", 2);
    const DEALLOC: (&str, usize) = ("_RNvCs1_7___rustc14___rust_dealloc", 3);

    fn named(calls: &[(&str, usize)]) -> Vec<(String, usize)> {
        calls.iter().map(|&(name, args)| (name.to_string(), args)).collect()
    }

    #[test]
    fn the_default_allocator_is_called_without_the_arguments_it_ignores() {
        let (calls, muls) = lowered("aarch64-apple-darwin", &STD);
        assert_eq!(calls, named(&[("free", 1), ("malloc", 1), ALLOC]));
        assert_eq!(muls, 1);
    }

    #[test]
    fn another_allocator_keeps_its_calls() {
        let (calls, muls) = lowered("aarch64-apple-darwin", &[]);
        assert_eq!(calls, named(&[DEALLOC, ALLOC, ALLOC]));
        assert_eq!(muls, 2);
    }

    #[test]
    fn windows_has_no_malloc_behind_its_allocator() {
        let (calls, _) = lowered("aarch64-pc-windows-msvc", &STD);
        let marker = ("__rust_no_alloc_shim_is_unstable_v2", 0);
        assert_eq!(calls, named(&[DEALLOC, marker, ALLOC, ALLOC]));
    }
}
