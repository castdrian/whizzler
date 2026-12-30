//! Subtracts where the IR adds a negated value, and keeps small steps of atomic counters out of
//! registers.
//!
//! The IR can only add to a pointer, so stepping back by `n` elements, as every hash table lookup
//! does, reads `base + ((0 - n) << 3)`. One `sub` with a shifted operand does all of it.

use wz_ir::{AtomicRmwOp, ValueId};
use wz_regalloc::{Constraint, Operand, VReg};

use super::int::addsub_imm;
use super::{Lower, ValState};
use crate::enc::{A64Inst, AddSubOp, Gpr, Shift, Size};
use crate::vcode::MKind;

/// The most a 64-bit operand can be shifted by.
const MAX_SHIFT: u8 = 63;

impl Lower<'_> {
    /// `0 - value`.
    pub(super) fn negated(&mut self, size: Size, value: VReg) -> VReg {
        let result = self.new_g();
        self.real(|o| {
            let rd = o.dg(result);
            A64Inst::neg(size, rd, o.ug(value))
        });
        result
    }

    /// `base + (offset << shift)` as one subtraction, when the instruction before negates
    /// `offset`, which is in `register` and has no other reader.
    pub(super) fn step_back(
        &mut self,
        base: VReg,
        offset: ValueId,
        register: VReg,
        shift: u8,
    ) -> Option<VReg> {
        if self.is_o0 || base == register || self.use_count(offset) != 1 {
            return None;
        }
        let (value, amount) = self.take_last_negation(offset, register, MAX_SHIFT - shift)?;
        let result = self.new_g();
        self.real(|o| {
            let rd = o.dg(result);
            let rn = o.ug(base);
            A64Inst::AddSubShifted {
                op: AddSubOp::Sub,
                size: Size::X,
                rd,
                rn,
                rm: o.ug(value),
                shift: Shift::Lsl,
                amount: amount + shift,
            }
        });
        Some(result)
    }

    /// Like [`Self::try_take_last_lsl64`] for `neg register, value, lsl #amount`.
    fn take_last_negation(
        &mut self,
        offset: ValueId,
        register: VReg,
        max_amount: u8,
    ) -> Option<(VReg, u8)> {
        let meta = self.f.values.get(offset.index())?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return None;
        }
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        if self.vc.insts.len() <= block_start {
            return None;
        }
        let last = self.vc.insts.last()?;
        let MKind::Real(A64Inst::AddSubShifted {
            op: AddSubOp::Sub,
            size: Size::X,
            rn: Gpr::ZR,
            shift: Shift::Lsl,
            amount,
            ..
        }) = last.kind
        else {
            return None;
        };
        let start = last.ops_start as usize;
        if last.ir_inst != Some(meta.def)
            || amount > max_amount
            || last.ops_len != 2
            || start + 2 != self.vc.ops.len()
            || self.vc.ops[start] != Operand::Def(register, Constraint::AnyReg)
        {
            return None;
        }
        let Operand::Use(value, Constraint::AnyReg) = self.vc.ops[start + 1] else {
            return None;
        };
        self.vc.insts.pop();
        self.vc.ops.truncate(start);
        self.fused[offset.index()] = true;
        self.vals[offset.index()] = ValState::Unset;
        Some((value, amount))
    }

    /// The immediate that `op` with the constant `value` of `bits` bits adds or subtracts.
    pub(super) fn atomic_step(
        &self,
        op: AtomicRmwOp,
        value: ValueId,
        bits: u32,
    ) -> Option<(AddSubOp, u16)> {
        let (same, opposite) = match op {
            AtomicRmwOp::Add => (AddSubOp::Add, AddSubOp::Sub),
            AtomicRmwOp::Sub => (AddSubOp::Sub, AddSubOp::Add),
            _ => return None,
        };
        let mask = u64::MAX >> (64 - bits);
        let value = self.const_int(value)? as u64 & mask;
        let step = |op, value| match addsub_imm(value) {
            Some((step, false)) => Some((op, step)),
            _ => None,
        };
        step(same, value).or_else(|| step(opposite, value.wrapping_neg() & mask))
    }
}
