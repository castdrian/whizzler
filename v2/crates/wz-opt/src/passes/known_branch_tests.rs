use std::fmt::Write;

use wz_ir::{FuncId, InterpConfig, InterpValue, Interpreter, ValueRange, parse_module, verify_module};

use super::*;
use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass};
use crate::pipeline::OptPipeline;

fn results(module: &Module) -> Vec<Option<String>> {
    (0..12)
        .map(|x| {
            let mut run = Interpreter::new(module, InterpConfig::default());
            let outcome = run.run(FuncId::new(0), &[InterpValue::int(x, 64)]);
            outcome.ok().map(|outcome| format!("{:?}", outcome.status))
        })
        .collect()
}

/// Runs the pass on `module`, whose results have to stay the same.
fn send(module: &mut Module, source: &str) -> bool {
    let before = results(module);
    let changed = send_known_branches(module.defined_func_mut(FuncId::new(0)).unwrap());
    if let Err(errors) = verify_module(module) {
        panic!("{errors:?}\n{source}\n{}", wz_ir::print_module(module));
    }
    assert!(before.iter().all(Option::is_some), "{source}");
    assert_eq!(before, results(module), "{source}");
    changed
}

fn tidy(module: &mut Module, add: impl FnOnce(&mut OptPipeline)) {
    let mut pipe =
        OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, module.target));
    add(&mut pipe);
    pipe.run_module(module, None).unwrap();
}

fn branches(module: &Module) -> usize {
    let func = module.defined_func(FuncId::new(0)).unwrap();
    let cfg = CfgInfo::compute(func);
    cfg.rpo()
        .iter()
        .filter(|block| {
            let last = func.blocks[block.index()].last_inst;
            matches!(func.insts[last.index()].op, Opcode::Branch | Opcode::Switch)
        })
        .count()
}

const DECIDED: &str = "target = \"aarch64-apple-darwin\"
func @f(%x: i64) -> i64 {
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %five: i64 = const.i64 5
  %big: i1 = icmp.ugt %x, %five
  br %big, bb1, bb2
bb1:
  jmp bb3
bb2:
  jmp bb3
bb3:
  %found: i64 = phi [bb1: %zero], [bb2: %one]
  %value: i64 = phi [bb1: %five], [bb2: %x]
  %none: i1 = icmp.eq %found, %zero
  br %none, bb4, bb5
bb4:
  %sum: i64 = add.wrap %value, %five
  ret %sum
bb5:
  %sent: i64 = add.wrap %value, %found
  ret %sent
}";

#[test]
fn a_path_that_knows_the_answer_skips_the_test() {
    let mut module = parse_module(DECIDED).unwrap();
    assert!(send(&mut module, DECIDED));
    assert_eq!(branches(&module), 1);
}

#[test]
fn a_removed_test_takes_its_metadata_along() {
    let mut module = parse_module(DECIDED).unwrap();
    let func = module.defined_func_mut(FuncId::new(0)).unwrap();
    let merge = BlockId::new(3);
    let found = func.insts[func.blocks[merge.index()].first_inst.index()].result;
    func.set_branch_weight(merge, 100, 1);
    func.set_value_range(found, ValueRange::new(0, 1));
    verify_module(&module).unwrap();
    assert!(send(&mut module, DECIDED));
}

#[test]
fn a_loop_whose_first_test_is_known_starts_in_its_body() {
    let source = "target = \"aarch64-apple-darwin\"
func @f(%x: i64) -> i64 {
bb0:
  %zero: i64 = const.i64 0
  %three: i64 = const.i64 3
  %one: i64 = const.i64 1
  jmp bb1
bb1:
  %left: i64 = phi [bb0: %three], [bb2: %next]
  %sum: i64 = phi [bb0: %x], [bb2: %more]
  %done: i1 = icmp.eq %left, %zero
  br %done, bb3, bb2
bb2:
  %next: i64 = sub.wrap %left, %one
  %more: i64 = add.wrap %sum, %left
  jmp bb1
bb3:
  %all: i64 = add.wrap %sum, %left
  ret %all
}";
    let mut module = parse_module(source).unwrap();
    assert!(send(&mut module, source));
    let source = source.replace(
        "  jmp bb1\nbb1:\n  %left: i64 = phi [bb0: %three]",
        "  %odd: i1 = icmp.eq %x, %one\n  br %odd, bb4, bb5\nbb4:\n  jmp bb1\nbb5:\n  jmp bb1\n\
         bb1:\n  %left: i64 = phi [bb4: %three], [bb5: %one]",
    );
    let source = source.replace("%sum: i64 = phi [bb0: %x]", "%sum: i64 = phi [bb4: %x], [bb5: %one]");
    let mut module = parse_module(&source).unwrap();
    assert!(send(&mut module, &source));
}

struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % limit
    }
}

/// A program of small blocks that pass constants and values to each other in every direction.
fn random_program(seed: u64) -> String {
    const VALUES: [&str; 3] = ["a", "b", "fuel"];
    let mut random = Random(seed);
    let size = 4 + random.below(7) as usize;
    let exit = size + 1;
    let mut edges: Vec<Vec<(usize, [String; 3])>> = vec![Vec::new(); exit + 1];
    let start = |random: &mut Random| ["%x".into(), format!("%c{}", random.below(4)), "%c9".into()];
    edges[1].push((0, start(&mut random)));
    let mut ends = vec![String::new(); size + 1];
    let mut checks = String::new();
    let mut check = exit;
    for block in 1..=size {
        let mut targets = vec![block + 1];
        while targets.len() < 2 + random.below(2) as usize {
            let target = 1 + random.below(exit as u64) as usize;
            if !targets.contains(&target) {
                targets.push(target);
            }
        }
        let mut names = Vec::new();
        for target in targets {
            let mut from = block;
            let mut fuel = format!("%fuel{block}");
            if target <= block {
                check += 1;
                from = check;
                let _ = write!(
                    checks,
                    "bb{check}:\n  %g{check}: i64 = sub.wrap {fuel}, %c1
  %z{check}: i1 = icmp.eq %g{check}, %c0\n  br %z{check}, bb{exit}, bb{target}\n"
                );
                fuel = format!("%g{check}");
                edges[exit].push((from, [format!("%a{block}"), format!("%m{block}"), fuel.clone()]));
            }
            let mut pick = || match random.below(7) {
                0 => format!("%a{block}"),
                1 => format!("%b{block}"),
                2 => format!("%m{block}"),
                other => format!("%c{}", other - 3),
            };
            let values = [pick(), pick(), fuel];
            edges[target].push((from, values));
            names.push(if from == block { target } else { check });
        }
        let test = ["%a", "%b", "%m"][random.below(3) as usize];
        let limit = random.below(4);
        ends[block] = if let [first, second, third] = names[..] {
            format!("  switch {test}{block}, default bb{first} [{limit} -> bb{second}, 9 -> bb{third}]\n")
        } else {
            let pred = ["eq", "ne", "ult", "ugt"][random.below(4) as usize];
            format!(
                "  %t{block}: i1 = icmp.{pred} {test}{block}, %c{limit}\n  br %t{block}, bb{}, bb{}\n",
                names[0], names[1]
            )
        };
    }
    let mut text = "target = \"aarch64-apple-darwin\"\nfunc @f(%x: i64) -> i64 {\nbb0:\n".to_string();
    for constant in [0, 1, 2, 3, 9] {
        let _ = writeln!(text, "  %c{constant}: i64 = const.i64 {constant}");
    }
    text.push_str("  jmp bb1\n");
    for block in 1..=exit {
        let _ = writeln!(text, "bb{block}:");
        for (at, name) in VALUES.iter().enumerate() {
            let incoming: Vec<String> =
                edges[block].iter().map(|(from, values)| format!("[bb{from}: {}]", values[at])).collect();
            let _ = writeln!(text, "  %{name}{block}: i64 = phi {}", incoming.join(", "));
        }
        let op = ["add.wrap", "xor", "and", "sub.wrap"][random.below(4) as usize];
        let other = ["%a", "%fuel"][random.below(2) as usize];
        let _ = writeln!(text, "  %m{block}: i64 = {op} %b{block}, {other}{block}");
        if block == exit {
            let _ = writeln!(text, "  %r: i64 = xor %m{exit}, %a{exit}\n  ret %r");
        } else {
            text.push_str(&ends[block]);
        }
    }
    text + &checks + "}"
}

#[test]
fn random_programs_keep_their_results() {
    let mut changed = 0;
    for seed in 0..1500 {
        let source = random_program(seed);
        let mut module = parse_module(&source).unwrap_or_else(|error| panic!("{error:?}\n{source}"));
        verify_module(&module).unwrap();
        for _ in 0..3 {
            tidy(&mut module, |pipe| {
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(GvnPass);
                pipe.add_function_pass(DseAdcePass);
            });
            changed += usize::from(send(&mut module, &source));
            tidy(&mut module, |pipe| pipe.add_function_pass(CfgSimplifyPass));
        }
        assert_eq!(results(&parse_module(&source).unwrap()), results(&module), "{source}");
    }
    assert!(changed > 700, "{changed}");
}
