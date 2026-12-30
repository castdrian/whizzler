//! Runs steps back from a pointer and atomic counters natively against the same sums in C.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::fmt::Write as _;

use wz_ir::{AtomicOrder, AtomicRmwOp, FuncId, InstFlags, Module, ModuleBuilder, Opcode, TypeId};
use wz_target::{Arm64Features, CallingConv, CpuFeatures, TargetSpec};

const COUNTS: [u64; 6] = [0, 1, 7, 4095, 1 << 40, u64::MAX];

/// Compiles `module` at `-O3`, checks that every one of `checks`, a C condition, holds and returns
/// the machine code.
fn run(scratch: &str, mut module: Module, functions: &[FuncId], declarations: &str, checks: &[String]) -> Vec<u32> {
    for &function in functions {
        module.defined_func_mut(function).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    }
    wz_ir::verify_module(&module).unwrap();
    let mut source = format!("#include <stdint.h>\n#include <stdio.h>\n{declarations}\nint main(void) {{\n");
    for check in checks {
        let quoted = check.replace('"', "'");
        writeln!(source, "if (!({check})) {{ puts(\"{quoted}\"); return 1; }}").unwrap();
    }
    source.push_str("return 0;\n}\n");
    let dir = common::scratch_dir(scratch);
    let object = dir.join("code.o");
    let bytes = common::object_bytes(&module).unwrap();
    std::fs::write(&object, &bytes).unwrap();
    let (code, out, err) = common::link_and_run(&dir, &[object], &source);
    assert_eq!(code, 0, "{out}{err}");
    let _ = std::fs::remove_dir_all(&dir);
    bytes.chunks_exact(4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect()
}

#[test]
fn stepping_back_from_a_pointer_matches_c() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let (mut functions, mut declarations, mut checks) = (Vec::new(), String::new(), Vec::new());
    for inner in [0u32, 2, 60] {
        for outer in [0u32, 3, 5] {
            for is_reused in [false, true] {
                let name = format!("back_{inner}_{outer}_{is_reused}");
                let returns = vec![TypeId::PTR, TypeId::I64];
                let id = mb.declare_function(&name, vec![TypeId::PTR, TypeId::I64], returns, CallingConv::Aapcs64);
                let mut fb = mb.build_function(id);
                let block = fb.create_block();
                let (base, mut count) = (fb.param(0), fb.param(1));
                fb.switch_to_block(block);
                let zero = fb.const_int(TypeId::I64, 0);
                if inner > 0 {
                    let by = fb.const_int(TypeId::I64, inner.into());
                    count = fb.binop(Opcode::Shl, InstFlags::NONE, count, by);
                }
                let negated = fb.binop(Opcode::Sub, InstFlags::NONE, zero, count);
                let mut offset = negated;
                if outer > 0 {
                    let by = fb.const_int(TypeId::I64, outer.into());
                    offset = fb.binop(Opcode::Shl, InstFlags::NONE, negated, by);
                }
                let back = fb.ptr_offset(base, offset);
                fb.ret(&[back, if is_reused { negated } else { zero }]);
                fb.finish();
                functions.push(id);
                writeln!(declarations, "extern struct {{ uint64_t back, count; }} {name}(uint64_t, uint64_t);").unwrap();
                for count in COUNTS {
                    let shift = |by: u32| if inner + by < 64 { count << (inner + by) } else { 0 };
                    let back = 0x1000_u64.wrapping_sub(shift(outer));
                    let other = if is_reused { shift(0).wrapping_neg() } else { 0 };
                    checks.push(format!("{name}(0x1000, {count}ull).back == {back}ull"));
                    checks.push(format!("{name}(0x1000, {count}ull).count == {other}ull"));
                }
            }
        }
    }
    let module = mb.finish();
    let code = run("step-back", module, &functions, &declarations, &checks);
    let subtracts_shifted = |word: &&u32| **word & 0xffe0_0000 == 0xcb00_0000 && **word >> 5 & 31 != 31;
    assert!(code.iter().filter(subtracts_shifted).count() >= 7);
}

#[test]
fn atomic_counters_match_c() {
    let without_lse = CpuFeatures::AArch64(Arm64Features { neon: true, ..Arm64Features::default() });
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target.with_features(without_lse).unwrap());
    let (mut functions, mut declarations, mut checks) = (Vec::new(), String::new(), Vec::new());
    for (ty, bits) in [(TypeId::I8, 8u32), (TypeId::I16, 16), (TypeId::I32, 32), (TypeId::I64, 64)] {
        let mask = u64::MAX >> (64 - bits);
        writeln!(declarations, "static uint{bits}_t cell{bits};").unwrap();
        for (op, sign) in [(AtomicRmwOp::Add, "+"), (AtomicRmwOp::Sub, "-")] {
            for step in [0, 1, 2, 4095, 4096, 1 << 20, u64::MAX, u64::MAX - 4094].map(|step| step & mask) {
                let name = format!("count_{}", functions.len());
                let id = mb.declare_function(&name, vec![TypeId::PTR], vec![ty], CallingConv::Aapcs64);
                let mut fb = mb.build_function(id);
                let block = fb.create_block();
                let cell = fb.param(0);
                fb.switch_to_block(block);
                let value = fb.const_int(ty, step.into());
                let old = fb.atomic_rmw(op, cell, value, bits / 8, AtomicOrder::AcqRel);
                fb.ret(&[old]);
                fb.finish();
                functions.push(id);
                writeln!(declarations, "extern uint{bits}_t {name}(void *);").unwrap();
                for old in [0, 1, 200, u64::MAX].map(|old| old & mask) {
                    checks.push(format!(
                        "(cell{bits} = {old}ull, {name}(&cell{bits})) == {old}ull && cell{bits} == (uint{bits}_t)({old}ull {sign} {step}ull)"
                    ));
                }
            }
        }
    }
    let module = mb.finish();
    let code = run("atomic-counters", module, &functions, &declarations, &checks);
    let steps_by_immediate = |word: &&u32| **word & 0x1f80_001f == 0x1100_0011;
    assert!(code.iter().filter(steps_by_immediate).count() >= 32);
}
