//! An executable range of a program, decoded (`Code`), and what its call instructions call
//! (`Call`): by relocation, by a syscall's hash, or by a relative target, as
//! `semantics::classify_calls` resolves them; and the successors of each instruction within its
//! function (`successors`).
//!
//! Decoding is deliberately conservative across SBPF versions: any instruction not recognised as a
//! constant move, a jump, a call, a store or an exit is treated as overwriting its destination
//! register with an unknown value. That can lose precision but never invents a constant.

use crate::{
    program::regions::ReadOnly,
    sbpf::{Instr, OP_CALL, OP_EXIT, OP_JA, OP_LDDW, OP_RETURN, is_cond_jump, is_cond_jump32},
};
use rustc_hash::FxHashMap;

pub type Calls = FxHashMap<usize, Call>;
/// Call instructions after which execution does not go on: calls to a function or syscall that
/// never returns (see `callgraph::CallGraph::stops`).
pub type Stops = rustc_hash::FxHashSet<usize>;
pub type RelocCalls = FxHashMap<usize, RelocCall>;

pub struct Code {
    /// File offset of slot 0.
    pub file_base: usize,
    /// Virtual address of slot 0.
    pub vaddr_base: u64,
    pub instrs: Vec<Instr>,
    by_slot: FxHashMap<usize, usize>,
    /// Model 64-bit add/sub (see `models_alu`). False until the caller, which knows the SBPF
    /// version, sets it: unknown versions stay conservative.
    pub model_alu: bool,
    /// Follow 32-bit conditional jumps (see `has_jmp32`). False until the caller sets it.
    pub jmp32: bool,
    /// The program's data the VM maps read-only with its code: none until the caller, which loads
    /// the program, sets it.
    pub read_only: ReadOnly,
}

impl Code {
    /// Whether `opc` is a conditional jump, 64-bit or, where this version has them, 32-bit.
    pub fn is_cond_jump(&self, opc: u8) -> bool {
        is_cond_jump(opc) || (self.jmp32 && is_cond_jump32(opc))
    }

    pub fn decode(text: &[u8], file_base: usize, vaddr_base: u64) -> Self {
        let n = text.len() / 8;
        let mut instrs = Vec::with_capacity(n);
        let mut by_slot = FxHashMap::default();
        let mut slot = 0;
        while slot < n {
            let b = &text[slot * 8..slot * 8 + 8];
            let opc = b[0];
            let imm = i32::from_le_bytes(b[4..8].try_into().unwrap());
            let (len, imm64) = if opc == OP_LDDW && slot + 1 < n {
                let hi = u32::from_le_bytes(text[slot * 8 + 12..slot * 8 + 16].try_into().unwrap());
                (2, ((u64::from(hi) << 32) | u64::from(imm as u32)) as i64)
            } else {
                (1, i64::from(imm))
            };
            by_slot.insert(slot, instrs.len());
            instrs.push(Instr {
                slot,
                opc,
                dst: b[1] & 0x0f,
                src: b[1] >> 4,
                off: i16::from_le_bytes([b[2], b[3]]),
                imm,
                imm64,
                len,
            });
            slot += len;
        }
        Self {
            file_base,
            vaddr_base,
            instrs,
            by_slot,
            model_alu: false,
            jmp32: false,
            read_only: ReadOnly::default(),
        }
    }

    pub fn idx_at_slot(&self, slot: i64) -> Option<usize> {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.by_slot.get(&s).copied())
    }

    pub fn idx_at_file(&self, off: usize) -> Option<usize> {
        let rel = off.checked_sub(self.file_base)?;
        (rel % 8 == 0)
            .then(|| self.idx_at_slot((rel / 8) as i64))
            .flatten()
    }

    pub fn idx_at_vaddr(&self, vaddr: u64) -> Option<usize> {
        let rel = vaddr.checked_sub(self.vaddr_base)?;
        (rel % 8 == 0)
            .then(|| self.idx_at_slot((rel / 8) as i64))
            .flatten()
    }

    pub fn file_off(&self, idx: usize) -> usize {
        self.file_base + self.instrs[idx].slot * 8
    }
}

/// What a relocation says about the call instruction it patches.
#[derive(Clone, Debug)]
pub enum RelocCall {
    Syscall(String),
    /// Internal function, by file offset of its first instruction.
    Internal(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    Syscall {
        name: String,
        via_reloc: bool,
    },
    /// Internal function call, by instruction index of the callee.
    Internal(usize),
    /// `callx`: target not known statically.
    Indirect,
    /// `call` with src = 0 whose immediate is neither a known syscall hash nor
    /// a valid relative target: probably a syscall the semantics lack.
    Unresolved(u32),
    /// Relocated or malformed call we could not resolve.
    Unknown,
}

/// Intra-procedural successors: calls fall through unless they are in `stops`, exits have none.
pub fn successors(code: &Code, stops: &Stops, idx: usize, out: &mut Vec<usize>) {
    out.clear();
    let i = &code.instrs[idx];
    let target = || code.idx_at_slot(i.slot as i64 + 1 + i64::from(i.off));
    let fall = || code.idx_at_slot((i.slot + i.len) as i64);
    match i.opc {
        OP_EXIT | OP_RETURN => {}
        OP_CALL if stops.contains(&idx) => {}
        OP_JA => out.extend(target()),
        o if code.is_cond_jump(o) => {
            out.extend(target());
            out.extend(fall());
        }
        _ => out.extend(fall()),
    }
}
