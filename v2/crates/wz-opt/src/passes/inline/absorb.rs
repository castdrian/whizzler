//! Functions that a finished program calls from one place only.
//!
//! The partitions of a program are optimised on their own, so a function whose only caller lives
//! in another partition keeps its frame, its saved registers and the moves around its call. Once
//! the partitions are one module again, such a function moves into its caller and disappears.
use super::*;
use crate::passes::const_specialize::propagate_uniform_const_params;
use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass, SccpPass, SroaMem2RegPass};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass};
use wz_ir::GlobalRef;

/// Largest function that moves. The frame that disappears no longer matters beyond this, while
/// more values compete for the registers of the caller.
const MAX_INSTS: usize = 400;
/// Largest caller after the move, which bounds the time spent on one function.
const MAX_CALLER_INSTS: usize = 6_000;
/// Most stack that a caller takes over, because it needs the room on every path.
const MAX_STACK_BYTES: u64 = 256;
/// The same limit inside a recursion, where every level pays.
const MAX_RECURSIVE_STACK_BYTES: u64 = 32;

/// How far a constant travels through functions that only pass it on.
const MAX_CONSTANT_ROUNDS: usize = 3;

/// The only call to a function.
#[derive(Clone, Copy)]
struct Site {
    caller: FuncId,
    call: InstId,
}

/// Moves every function with a single caller into it, and returns how many moved.
///
/// Only for a complete program whose unexported functions are internal.
pub fn absorb_sole_callees(module: &mut Module, cfg: &OptPipelineConfig, threads: usize) -> Result<usize, String> {
    if cfg.level != OptLevel::Aggressive {
        return Ok(0);
    }
    let sites = sole_sites(module);
    let mut analyses = AnalysisCache::new();
    let graph = analyses.call_graph(module);
    let mut recursive: FxHashSet<FuncId> = FxHashSet::default();
    let mut order: Vec<FuncId> = Vec::new();
    for scc in &graph.sccs {
        if scc.len() > 1 {
            recursive.extend(scc.iter().copied());
        }
        order.extend(scc.iter().copied().filter(|id| sites.contains_key(id)));
    }
    for func in &module.functions {
        if func.aux_calls.iter().any(|call| call.target == CallTarget::Direct(func.id)) {
            recursive.insert(func.id);
        }
    }
    let mut changed: FxHashSet<FuncId> = FxHashSet::default();
    let mut moved = 0;
    for callee in order {
        let site = sites[&callee];
        let max_stack =
            if recursive.contains(&site.caller) { MAX_RECURSIVE_STACK_BYTES } else { MAX_STACK_BYTES };
        if !recursive.contains(&callee) && absorb(module, callee, site, max_stack, cfg) {
            changed.insert(site.caller);
            moved += 1;
        }
    }
    for _ in 0..MAX_CONSTANT_ROUNDS {
        let settled = propagate_uniform_const_params(module, true);
        if settled.is_empty() {
            break;
        }
        changed.extend(settled);
    }
    clean_up(module, &changed, cfg, threads)?;
    Ok(moved)
}

/// The call sites of internal functions that nothing but one plain call refers to.
fn sole_sites(module: &Module) -> FxHashMap<FuncId, Site> {
    let mut sites: FxHashMap<FuncId, Option<Site>> = FxHashMap::default();
    for data in &module.data_objects {
        for reloc in &data.relocs {
            if let GlobalRef::Func(id) = reloc.target {
                sites.insert(id, None);
            }
        }
    }
    sites.extend(module.aliases.iter().map(|alias| (alias.target, None)));
    for func in &module.functions {
        sites.extend(func.meta.personality.map(|id| (id, None)));
        let mut calls = vec![0usize; func.aux_calls.len()];
        for block in (0..func.blocks.len()).map(BlockId::from_usize) {
            for call in func.block_insts(block) {
                let inst = &func.insts[call.index()];
                match inst.op {
                    Opcode::AddrOfGlobal if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                        sites.insert(FuncId::new(func.inst_raw_operands(inst)[0]), None);
                    }
                    Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                        let Some(CallTarget::Direct(callee)) = func.aux_calls.get(inst.aux as usize).map(|c| c.target.clone())
                        else {
                            continue;
                        };
                        calls[inst.aux as usize] += 1;
                        let site = (inst.op == Opcode::Call && callee != func.id)
                            .then_some(Site { caller: func.id, call });
                        sites.entry(callee).and_modify(|known| *known = None).or_insert(site);
                    }
                    Opcode::LandingPad => {
                        if let Some(EhAux::LandingPad { personality, .. }) = func.aux_eh.get(inst.aux as usize) {
                            sites.insert(*personality, None);
                        }
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr => {
                        let operands = func.aux_asm.get(inst.aux as usize).map_or(&[][..], |asm| &asm.operands);
                        for operand in operands {
                            if let AsmOperandKind::Sym(GlobalRef::Func(id)) = operand {
                                sites.insert(*id, None);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    sites
        .into_iter()
        .filter_map(|(id, site)| {
            let callee = module.defined_func(id)?;
            let vanishes = matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
                && !callee.meta.pin_identity
                && !callee.meta.no_inline
                && !callee.name.contains(".__wz_")
                && !module.global_asm.iter().any(|asm| asm.contains(callee.name.as_str()));
            site.filter(|_| vanishes).map(|site| (id, site))
        })
        .collect()
}

fn absorb(module: &mut Module, callee_id: FuncId, site: Site, max_stack: u64, cfg: &OptPipelineConfig) -> bool {
    let (Some(caller), Some(callee)) = (module.defined_func(site.caller), module.defined_func(callee_id)) else {
        return false;
    };
    let mut summary = summarize_callee(module, callee);
    let caller_insts: usize =
        (0..caller.blocks.len()).map(|b| caller.block_insts(BlockId::from_usize(b)).count()).sum();
    if summary.live_insts > MAX_INSTS
        || caller_insts + summary.live_insts > MAX_CALLER_INSTS
        || summary.live_stack_bytes > max_stack
        || summary.has_itanium_eh
        || summary.has_seh
    {
        return false;
    }
    summary.has_calls = true;
    let call = caller.insts[site.call.index()];
    if caller.aux_calls[call.aux as usize].funclet.is_some() {
        return false;
    }
    let mut body = callee.clone();
    let is_cold = body.meta.cold;
    body.meta.cold = false;
    if !is_callee_inlinable_with_summary(caller, &body, &summary, BlockId::INVALID, &call, None, None, &mut None, &mut None) {
        return false;
    }
    let pair = if callee.sig.returns.len() == 2 && call.result.is_valid() {
        let Some(extracts) = collect_only_pair_extracts(caller, call.result) else {
            return false;
        };
        Some(extracts)
    } else {
        None
    };
    if is_cold {
        body.blocks.iter_mut().for_each(|block| block.cold = true);
    }
    let block = caller.inst_links[site.call.index()].block;
    let tier = if is_cold || caller.blocks[block.index()].cold { Tier::Cold } else { Tier::Default };
    let pointer = if cfg.target.target.pointer_bytes() == 4 { TypeId::I32 } else { TypeId::I64 };
    let caller = module.defined_func_mut(site.caller).unwrap();
    let mut tiers = vec![Tier::Default; caller.blocks.len()];
    inline_call_site(
        caller,
        &body,
        block,
        site.call,
        tier,
        None,
        &mut tiers,
        pair,
        None,
        None,
        pointer,
        &FxHashSet::default(),
        None,
    );
    true
}

/// Lets the callers use what they now know about arguments and results.
fn clean_up(
    module: &mut Module,
    changed: &FxHashSet<FuncId>,
    cfg: &OptPipelineConfig,
    threads: usize,
) -> Result<(), String> {
    let mut callers: Vec<&mut Function> =
        module.functions.iter_mut().filter(|func| changed.contains(&func.id)).collect();
    let size = callers.len().div_ceil(threads.clamp(1, 8)).max(1);
    std::thread::scope(|scope| {
        let workers: Vec<_> = callers
            .chunks_mut(size)
            .map(|chunk| scope.spawn(move || chunk.iter_mut().try_for_each(|func| clean_up_caller(func, cfg))))
            .collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a caller failed to optimise"))
    })
}

fn clean_up_caller(func: &mut Function, cfg: &OptPipelineConfig) -> Result<(), String> {
    func.compact_aux_tables();
    if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(func).is_none() {
        func.recompute_cfg();
    }
    let mut analyses = FunctionAnalysisCache::new();
    let passes: [&dyn FunctionPass; 7] =
        [&SroaMem2RegPass, &SccpPass, &InstCombinePass, &GvnPass, &CfgSimplifyPass, &InstCombinePass, &DseAdcePass];
    for pass in passes {
        let preserved = pass.run(func, None, cfg, &mut analyses)?;
        analyses.invalidate(preserved);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use wz_ir::{ModuleBuilder, TargetSpec, verify_module};

    use super::*;

    const LEAF: usize = 6;

    /// `entry` calls `once` one time and `twice` two times; `once` calls `inner`, and `taken` is
    /// called once but its address is in use as well.
    fn program() -> Module {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let mut declare = |name: &str| {
            mb.declare_function(name, vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust)
        };
        let [entry, once, inner, twice, taken] = ["entry", "once", "inner", "twice", "taken"].map(&mut declare);
        for (id, factor) in [(inner, 3), (twice, 5), (taken, 7)] {
            let mut fb = mb.build_function(id);
            let block = fb.create_block();
            fb.switch_to_block(block);
            let mut value = fb.param(0);
            let factor = fb.const_int(TypeId::I64, factor);
            for _ in 0..LEAF {
                value = fb.mul(value, factor);
                value = fb.add(value, factor);
            }
            fb.ret(&[value]);
            fb.finish();
        }
        for (id, callees) in [(once, vec![inner]), (entry, vec![once, twice, twice, taken])] {
            let mut fb = mb.build_function(id);
            let block = fb.create_block();
            fb.switch_to_block(block);
            let mut value = fb.param(0);
            for callee in callees {
                value = fb.call(callee, &[value], TypeId::I64, None, None).unwrap();
            }
            fb.ret(&[value]);
            fb.finish();
        }
        let table = mb.add_data("TABLE", 8, wz_ir::DataSection::Rodata, vec![0; 8]);
        mb.add_data_reloc(table, 0, GlobalRef::Func(taken), 0);
        let mut module = mb.finish();
        for func in &mut module.functions {
            func.meta.linkage = if func.id == entry { Linkage::External } else { Linkage::Internal };
        }
        module
    }

    fn absorbed(mut module: Module) -> (usize, Vec<String>) {
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let moved = absorb_sole_callees(&mut module, &cfg, 2).unwrap();
        verify_module(&module).unwrap();
        let entry = module.functions.iter().find(|func| func.name == "entry").unwrap();
        let calls = entry.block_insts(BlockId::new(0)).filter(|call| entry.insts[call.index()].op == Opcode::Call);
        let names = calls.map(|call| {
            let CallTarget::Direct(callee) = entry.aux_calls[entry.insts[call.index()].aux as usize].target else {
                unreachable!()
            };
            module.func_name(callee).unwrap().to_owned()
        });
        (moved, names.collect())
    }

    #[test]
    fn a_function_with_one_caller_moves_into_it() {
        assert_eq!(absorbed(program()), (2, ["twice", "twice", "taken"].map(str::to_owned).to_vec()));
    }

    #[test]
    fn a_function_learns_what_every_caller_passes() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let mut declare = |name: &str, params: usize| {
            mb.declare_function(name, vec![TypeId::I64; params], vec![TypeId::I64], CallingConv::Rust)
        };
        let [entry, scale] = [declare("entry", 1), declare("scale", 2)];
        let mut fb = mb.build_function(scale);
        let block = fb.create_block();
        fb.switch_to_block(block);
        let (value, factor) = (fb.param(0), fb.param(1));
        let product = fb.mul(value, factor);
        fb.ret(&[product]);
        fb.finish();
        let mut fb = mb.build_function(entry);
        let block = fb.create_block();
        fb.switch_to_block(block);
        let mut value = fb.param(0);
        for _ in 0..2 {
            let factor = fb.const_int(TypeId::I64, 21);
            value = fb.call(scale, &[value, factor], TypeId::I64, None, None).unwrap();
        }
        fb.ret(&[value]);
        fb.finish();
        let mut module = mb.finish();
        for func in &mut module.functions {
            func.meta.linkage = if func.id == entry { Linkage::External } else { Linkage::Internal };
        }
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        absorb_sole_callees(&mut module, &cfg, 1).unwrap();
        verify_module(&module).unwrap();
        let scale = module.defined_func(scale).unwrap();
        let uses = crate::passes::util::value_use_counts(scale);
        assert_eq!((uses[scale.params[0].index()], uses[scale.params[1].index()]), (1, 0));
    }

    #[test]
    fn a_function_that_must_stay_is_still_called() {
        let mut module = program();
        module.functions.iter_mut().find(|func| func.name == "once").unwrap().meta.no_inline = true;
        assert_eq!(absorbed(module), (1, ["once", "twice", "twice", "taken"].map(str::to_owned).to_vec()));
    }
}
