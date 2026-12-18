//! The allocator a program's code shows (`allocator`): the word its cursor may be, and what keeps
//! the model from being tried. Which word it is, its code says only by the stores it makes; whether
//! it is the model's, only the proof can say (`proof`), so the cursor is a candidate here, the
//! lowest word of the heap's region the code stores 8 bytes to at a constant address.

use crate::{
    model::allocator::Allocator,
    program::{
        code::{Call, Calls, Code},
        regions::ReadOnly,
    },
    sbpf::{
        OP_LDDW,
        memory_map::in_heap,
        registers::{Reg, Regs},
        store_size,
    },
    semantics::Semantics,
};
use std::fmt;

/// Why the model is not tried, or does not stand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotModelled {
    /// No store of 8 bytes at a constant address in the heap's region: no cursor.
    NoCursor,
    /// The runtime does not say it zero-fills the heap (`RuntimeHeap::zero_filled`), which the
    /// proof takes as its base.
    HeapNotZeroFilled,
    /// Addresses taken exactly (`Addressing::Exact`), without the block model the proof needs.
    ExactAddressing,
    /// The code's instruction set is one the interpreter does not model stores of.
    InstructionsNotModelled,
    /// A syscall of the runtime handing out heap memory itself (`Semantics::hands_out_heap`) is
    /// called here (address): it hands out heap memory the cursor does not.
    RuntimeAllocator(String, u64),
    /// Read-only data holds the cursor's address at this address, from which code could load a
    /// pointer to the cursor through which the proof sees no store: an allocator not inlined, its
    /// cursor's address a field of a static, as the SDK's `BumpAllocator` has it. A constant the
    /// code loads from such data at a constant address is one, which the proof checks as such.
    CursorAddressInData(u64),
    /// An obligation of the proof does not hold at this instruction (address).
    Unproved(crate::analysis::allocator::proof::Obligation, u64),
}

impl fmt::Display for NotModelled {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            NotModelled::NoCursor => write!(f, "no_cursor"),
            NotModelled::HeapNotZeroFilled => write!(f, "not_modelled: heap not zero-filled"),
            NotModelled::ExactAddressing => write!(f, "not_modelled: addressing exact"),
            NotModelled::InstructionsNotModelled => {
                write!(f, "not_modelled: instructions not modelled")
            }
            NotModelled::RuntimeAllocator(name, at) => {
                write!(f, "not_modelled: {name} called at {at:#x}")
            }
            NotModelled::CursorAddressInData(at) => {
                write!(
                    f,
                    "not_modelled: cursor address in read-only data at {at:#x}"
                )
            }
            NotModelled::Unproved(obligation, at) => {
                write!(f, "not_modelled: {obligation} at {at:#x}")
            }
        }
    }
}

/// The allocator `code`, whose calls are `calls`, may have under `semantics`, the model to be
/// tried with: the cursor, the lowest word of the heap's region an 8-byte store in the code is at,
/// the address a constant loaded into its register on the straight line before it, plus its
/// offset, handing out the heap the runtime gives (`Semantics::heap`); or why the model is not
/// tried: no such store, stores not modelled, a heap the runtime does not zero-fill, a syscall
/// handing out heap memory itself called, or the cursor's address held in read-only data
/// (`word_in`).
pub fn allocator(
    code: &Code,
    calls: &Calls,
    semantics: &Semantics,
) -> Result<Allocator, NotModelled> {
    let vaddr = |idx: usize| code.vaddr_base + 8 * code.instrs[idx].slot as u64;
    let mut cursor: Option<u64> = None;
    let mut loaded: Regs<Option<i64>> = Regs::default();
    for i in &code.instrs {
        let dst = Reg::new(i.dst);
        match store_size(i.opc) {
            Some(8) => {
                let at = dst
                    .and_then(|r| loaded[r])
                    .and_then(|k| k.checked_add(i64::from(i.off)));
                if let Some(k) = at.filter(|&k| in_heap(k as u64)) {
                    cursor = Some(cursor.map_or(k as u64, |c| c.min(k as u64)));
                }
            }
            Some(_) => {}
            None if i.opc == OP_LDDW => {
                if let Some(r) = dst {
                    loaded[r] = Some(i.imm64);
                }
            }
            // Every class but stores and jumps sets its destination.
            None if matches!(i.opc & 0x07, 0x00 | 0x01 | 0x04 | 0x07) => {
                if let Some(r) = dst {
                    loaded[r] = None;
                }
            }
            // A jump, a call or an exit ends the straight line.
            None => loaded = Regs::default(),
        }
    }
    let cursor = cursor.ok_or(NotModelled::NoCursor)?;
    if !code.model_alu {
        return Err(NotModelled::InstructionsNotModelled);
    }
    if !semantics.heap.zero_filled {
        return Err(NotModelled::HeapNotZeroFilled);
    }
    let runtime = calls.iter().find_map(|(&idx, call)| match call {
        Call::Syscall { name, .. } if semantics.hands_out_heap(name) => {
            Some(NotModelled::RuntimeAllocator(name.clone(), vaddr(idx)))
        }
        _ => None,
    });
    if let Some(why) = runtime {
        return Err(why);
    }
    if let Some(at) = word_in(&code.read_only, cursor) {
        return Err(NotModelled::CursorAddressInData(at));
    }
    Ok(Allocator {
        cursor,
        heap_end: semantics.heap.end(),
    })
}

/// The address of the first 8-byte-aligned word of `read_only` holding `value`.
fn word_in(read_only: &ReadOnly, value: u64) -> Option<u64> {
    read_only
        .words()
        .find_map(|(at, word)| (word as u64 == value).then_some(at))
}
