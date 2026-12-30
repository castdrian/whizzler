//! Replaces calls to functions that do nothing but trap with the trap itself.
//!
//! When panics abort at once, everything a panic would have printed is gone and each of its entry
//! points is a single trapping instruction. Every caller still sets up the message, keeps values
//! alive for it and links a frame to make the call.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, CallTarget, FuncEntry, FuncId, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode, ValueId};

use super::is_local_linkage;
use crate::pre_lto::WzModuleMeta;

/// The code of the trap that a function runs before anything else can be observed.
type TrapCode = u16;

/// Traps where the partitions call a function that only traps. Returns how many calls went.
pub fn trap_directly(partitions: &mut [(Module, WzModuleMeta)]) -> usize {
    let mut replaced = 0;
    loop {
        let mut named: FxHashMap<String, Option<TrapCode>> = FxHashMap::default();
        for (ir, _) in partitions.iter() {
            for func in &ir.functions {
                if is_local_linkage(func.meta.linkage) {
                    continue;
                }
                let code = if may_be_replaced(func.meta.linkage) { None } else { only_traps(func) };
                named
                    .entry(func.name.clone())
                    .and_modify(|known| *known = known.filter(|&known| Some(known) == code))
                    .or_insert(code);
            }
        }
        named.retain(|_, code| code.is_some());
        let round: usize =
            partitions.iter_mut().map(|(ir, _)| trap_in_module(ir, &named)).sum();
        if round == 0 {
            return replaced;
        }
        replaced += round;
    }
}

fn may_be_replaced(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
}

fn only_traps(func: &Function) -> Option<TrapCode> {
    let entry = func.blocks.first()?;
    let last = func.insts.get(entry.last_inst.index())?;
    if last.op != Opcode::Trap {
        return None;
    }
    func.block_insts(BlockId::new(0))
        .all(|at| at == entry.last_inst || is_unobserved(&func.insts[at.index()]))
        .then_some(last.aux)
}

/// Whether nobody can tell that `inst` ran once the function has trapped.
fn is_unobserved(inst: &Inst) -> bool {
    matches!(
        inst.op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    ) || inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE)
}

fn trap_in_module(ir: &mut Module, named: &FxHashMap<String, Option<TrapCode>>) -> usize {
    let codes: FxHashMap<FuncId, TrapCode> = (0..ir.func_index.len())
        .filter_map(|index| {
            let id = FuncId::from_usize(index);
            let code = match ir.func_index[index] {
                FuncEntry::Defined(at) => {
                    let func = &ir.functions[at as usize];
                    if is_local_linkage(func.meta.linkage) {
                        only_traps(func)
                    } else {
                        named.get(&func.name).copied().flatten()
                    }
                }
                FuncEntry::Extern(at) => {
                    named.get(&ir.extern_funcs[at as usize].name).copied().flatten()
                }
            };
            Some((id, code?))
        })
        .collect();
    if codes.is_empty() {
        return 0;
    }
    ir.functions.iter_mut().map(|func| trap_in_function(func, &codes)).sum()
}

fn trap_in_function(func: &mut Function, codes: &FxHashMap<FuncId, TrapCode>) -> usize {
    let mut replaced = 0;
    for block in (0..func.blocks.len()).map(BlockId::from_usize) {
        let end = func.blocks[block.index()].last_inst;
        if end.is_invalid() {
            continue;
        }
        let ends = matches!(
            func.insts[end.index()].op,
            Opcode::Unreachable | Opcode::Trap | Opcode::TailCall
        );
        let insts: Vec<InstId> = if ends { func.block_insts(block).collect() } else { continue };
        let Some((at, code)) = insts.iter().enumerate().find_map(|(at, inst)| {
            let inst = &func.insts[inst.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::TailCall) {
                return None;
            }
            let CallTarget::Direct(callee) = func.aux_calls.get(inst.aux as usize)?.target else {
                return None;
            };
            Some((at, *codes.get(&callee)?))
        }) else {
            continue;
        };
        for &inst in &insts[at..insts.len() - 1] {
            func.unlink_inst(inst);
        }
        let trap = &mut func.insts[end.index()];
        trap.op = Opcode::Trap;
        trap.aux = code;
        trap.ops_len = 0;
        trap.result = ValueId::INVALID;
        func.blocks[block.index()].cold = block.index() != 0;
        replaced += 1;
    }
    replaced
}

#[cfg(test)]
#[path = "direct_traps_tests.rs"]
mod tests;
