use wz_ir::{Module, parse_module, verify_module};
use wz_target::OptLevel;

use crate::passes::CfgSimplifyPass;
use crate::passes::known_branch::KnownBranchPass;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

/// Skips `%skipped` numbers in the first round, which `bb2` calls unlikely, then counts to `%end`.
fn skipping_loop(skipped: &str) -> String {
    format!(
        "target = \"aarch64-apple-darwin\"
func @f(%end: i64, %start: i64) -> i64 {{
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %first: i64 = {skipped}
  jmp bb1
bb1:
  %n: i64 = phi [bb0: %first], [bb4: %zero]
  %at: i64 = phi [bb0: %zero], [bb4: %next]
  %skips: i1 = icmp.ne %n, %zero
  br %skips, bb2, bb3
bb2:
  %jumped: i64 = add %at, %n
  %past: i1 = icmp.uge %jumped, %end
  br %past, bb5, bb4
bb3:
  %done: i1 = icmp.uge %at, %end
  br %done, bb5, bb4
bb4:
  %now: i64 = phi [bb2: %jumped], [bb3: %at]
  %next: i64 = add %now, %one
  jmp bb1
bb5:
  %result: i64 = phi [bb2: %jumped], [bb3: %at]
  ret %result
}}
"
    )
}

fn cold_blocks(text: &str, mark: usize) -> usize {
    let mut module: Module = parse_module(text).unwrap_or_else(|err| panic!("{err:?}\n{text}"));
    module.functions[0].blocks[mark].cold = true;
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, module.target));
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(KnownBranchPass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    let func = &module.functions[0];
    func.blocks.iter().filter(|block| block.cold && block.last_inst.is_valid()).count()
}

#[test]
fn a_step_that_every_run_takes_is_not_unlikely() {
    assert_eq!(cold_blocks(&skipping_loop("const.i64 1"), 2), 0);
}

#[test]
fn a_step_that_may_not_be_taken_stays_unlikely() {
    assert_eq!(cold_blocks(&skipping_loop("add %start, %zero"), 2), 1);
}

#[test]
fn code_that_always_led_to_an_unlikely_block_leaves_it_unlikely() {
    let text = "target = \"aarch64-apple-darwin\"
extern func @g(i64) -> i64 [cc=rust linkage=external vis=default]
func @f(%x: i64) -> i64 {
bb0:
  %five: i64 = const.i64 5
  %big: i1 = icmp.ugt %x, %five
  br %big, bb1, bb3
bb1:
  %more: i64 = mul %x, %five
  jmp bb2
bb2:
  %given: i64 = phi [bb1: %more], [bb3: %five]
  %other: i64 = call @g(%given)
  jmp bb4
bb3:
  %same: i1 = icmp.eq %x, %five
  br %same, bb2, bb4
bb4:
  %result: i64 = phi [bb2: %other], [bb3: %x]
  ret %result
}
";
    assert_eq!(cold_blocks(text, 2), 1);
}
