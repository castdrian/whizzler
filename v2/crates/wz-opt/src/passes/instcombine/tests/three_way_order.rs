use super::*;

#[test]
fn instcombine_folds_three_way_ord_cmp_zero() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let test_vals: &[u32] = &[0, 1, 2, 0x7fff_ffff, 0x8000_0000, u32::MAX];

    for &(signed, ord_style) in &[
        (false, 0u8),
        (false, 1),
        (false, 2),
        (true, 0),
        (true, 1),
        (true, 2),
    ] {
        for &cmp_pred in &[
            ICmpPred::Eq,
            ICmpPred::Ne,
            ICmpPred::Slt,
            ICmpPred::Sle,
            ICmpPred::Sgt,
            ICmpPred::Sge,
        ] {
            for &swap_zero in &[false, true] {
                let mut mb = ModuleBuilder::new(target);
                let fid = mb.declare_function(
                    "ord_cmp_zero",
                    vec![TypeId::I32, TypeId::I32],
                    vec![TypeId::I1],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(fid);
                    let bb0 = fb.create_block();
                    fb.switch_to_block(bb0);
                    let a = fb.param(0);
                    let b = fb.param(1);
                    let neg1 = fb.const_int(TypeId::I8, 0xff);
                    let zero8 = fb.const_int(TypeId::I8, 0);
                    let pos1 = fb.const_int(TypeId::I8, 1);
                    let lt_p = if signed { ICmpPred::Slt } else { ICmpPred::Ult };
                    let gt_p = if signed { ICmpPred::Sgt } else { ICmpPred::Ugt };
                    let ord = match ord_style {
                        // Rust's exact Ord::cmp lowering: Select(lt, -1, ZExt(ne))
                        0 => {
                            let clt = fb.icmp(lt_p, a, b);
                            let cne = fb.icmp(ICmpPred::Ne, a, b);
                            let zne = fb.cast(Opcode::ZExt, cne, TypeId::I8);
                            fb.select(clt, neg1, zne)
                        }
                        // Swapped operand ordering: Select(b < a, -1, ZExt(a != b)) -> cmp(b, a)
                        1 => {
                            let cgt = fb.icmp(lt_p, b, a);
                            let cne = fb.icmp(ICmpPred::Ne, a, b);
                            let zne = fb.cast(Opcode::ZExt, cne, TypeId::I8);
                            fb.select(cgt, neg1, zne)
                        }
                        // Nested Select: Select(eq, 0, Select(gt, 1, -1))
                        _ => {
                            let ceq = fb.icmp(ICmpPred::Eq, a, b);
                            let cgt = fb.icmp(gt_p, a, b);
                            let inner = fb.select(cgt, pos1, neg1);
                            fb.select(ceq, zero8, inner)
                        }
                    };
                    let ord64 = fb.cast(Opcode::SExt, ord, TypeId::I64);
                    let z64 = fb.const_int(TypeId::I64, 0);
                    let res = if swap_zero {
                        fb.icmp(cmp_pred, z64, ord64)
                    } else {
                        fb.icmp(cmp_pred, ord64, z64)
                    };
                    fb.ret(&[res]);
                    fb.finish();
                }
                let module = mb.finish();
                let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(crate::passes::DseAdcePass);
                for &av in test_vals {
                    for &bv in test_vals {
                        let after = crate::fuzz::diff_check_pipeline(
                            &module,
                            &pipe,
                            fid,
                            &[
                                InterpValue::int(u128::from(av), 32),
                                InterpValue::int(u128::from(bv), 32),
                            ],
                            InterpConfig::default(),
                        )
                        .expect("three-way Ord::cmp fold must preserve semantics");
                        wz_ir::verify_module(&after).unwrap();
                        let f = after.defined_func(fid).unwrap();
                        let sel_cnt = f
                            .block_insts(BlockId::new(0))
                            .filter(|&iid| f.insts[iid.index()].op == Opcode::Select)
                            .count();
                        assert_eq!(sel_cnt, 0, "3-way Select chain must fold away completely");
                        let icmp_cnt = f
                            .block_insts(BlockId::new(0))
                            .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
                            .count();
                        assert_eq!(icmp_cnt, 1, "3-way cmp must collapse to a single ICmp");
                    }
                }
            }
        }
    }
}
