use wz_ir::{FuncId, InterpConfig, InterpValue, Interpreter, parse_module, verify_module};

use super::*;

/// Whether the pass changes `body`, whose result has to stay the same for every argument.
fn compares_unscaled(body: &str) -> bool {
    let source =
        format!("target = \"aarch64-apple-darwin\"\nfunc @f(%x: i64) -> i64 {{\nbb0:\n{body}\n}}");
    let original = parse_module(&source).unwrap();
    let mut module = original.clone();
    let id = FuncId::new(0);
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    let func = module.defined_func_mut(id).unwrap();
    let preserved =
        CompareScaledPass.run(func, None, &cfg, &mut FunctionAnalysisCache::new()).unwrap();
    verify_module(&module).unwrap();
    for x in (0..40).chain([1 << 30, 1 << 58, 1 << 59, u128::from(u64::MAX)]) {
        let result = |module: &Module| {
            let run = Interpreter::new(module, InterpConfig::default());
            run.run(id, &[InterpValue::int(x, 64)]).ok().map(|outcome| outcome.status)
        };
        let before = result(&original);
        assert!(before.is_none() || before == result(&module), "{x}\n{body}");
    }
    preserved != PreservedAnalyses::ALL
}

fn compare(product: &str, pred: &str, limit: i64, limit_first: bool) -> bool {
    let sides = if limit_first { "%l, %p" } else { "%p, %l" };
    compares_unscaled(&format!(
        "  %k: i64 = const.i64 5
  %l: i64 = const.i64 {limit}
  %p: i64 = {product}
  %c: i1 = icmp.{pred} {sides}
  %r: i64 = zext %c
  ret %r"
    ))
}

#[test]
fn a_product_that_cannot_wrap_is_compared_through_its_factor() {
    for product in ["shl.nuw %x, %k", "mul.nuw %x, %k", "mul.nuw %k, %x"] {
        for pred in ["ult", "ule", "ugt", "uge"] {
            for limit in [0, 1, 31, 32, 33, 100, 1024] {
                assert!(compare(product, pred, limit, false), "{product} {pred} {limit}");
                assert!(compare(product, pred, limit, true), "{product} {pred} {limit}");
            }
        }
    }
    assert!(compare("shl.nuw %x, %k", "eq", 64, false));
    assert!(compare("mul.nuw %x, %k", "ne", 10, true));
}

#[test]
fn other_compares_stay() {
    assert!(!compare("shl.nuw %x, %k", "eq", 33, false));
    assert!(!compare("shl.nuw %x, %k", "slt", 64, false));
    assert!(!compare("shl.wrap %x, %k", "ult", 64, false));
    assert!(!compare("mul.wrap %x, %k", "ult", 64, false));
}
