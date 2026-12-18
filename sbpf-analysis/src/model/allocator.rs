//! The allocator model: the program's allocator, which the analysis infers and proves for each
//! program (`analysis::allocator`), and what it may take of the memory it hands out.
//!
//! The model is a bump allocator handing out memory downward, as the Solana SDK's `BumpAllocator`
//! (`solana-program-entrypoint`) and Pinocchio's are: a cursor, an 8-byte word at a constant
//! address in the heap's region, holds zero before the first allocation and then the start of the
//! block handed out last; an allocation stores a lower address there and hands out the memory from
//! it up to the old one, or up to the heap's end the first time.
//!
//! What the analysis takes of it (`Allocator`): the cursor holds zero or an address past its own
//! word, up to the end of the largest heap the runtime maps (`RuntimeHeap`, `Allocator::held`); a
//! store to it stores no more than it held, unless it held zero; and the block handed out starts at
//! the value stored, which no memory reached before then is part of
//! (`domain::symbolic::Base::Fresh`). That is an inductive invariant, proved for each program on
//! the states the analysis reaches with it assumed (`analysis::allocator::proof`): where the
//! runtime zero-fills the heap (`RuntimeHeap::zero_filled`), it holds before the program runs, and
//! each store to the cursor keeps it, which the proof checks of every one. Where the runtime does
//! not say so, or a check fails, the program is analysed again without the model (`analysis`).
//!
//! Assumed, not checked, as the block model of addresses is (`addressing`), and only with it:
//! - the allocator keeps `GlobalAlloc`'s contract (core `alloc::GlobalAlloc`): it does not touch a
//!   block once handed out, and the program stays within the block it was handed;
//! - no pointer into the heap is made from a number but by the allocator handing it out. Rust's
//!   provenance rules (std `ptr` module, "Provenance") leave a pointer built from an integer no
//!   memory to access unless the address was exposed by a pointer first; the Stacked and Tree
//!   Borrows models (Jung et al., POPL 2020; Villani et al., PLDI 2025) and Miri check them. The
//!   allocator itself is the one place compiled code makes heap pointers from numbers, through its
//!   cursor. The proof rules out the forms of this the analysis sees in the code: the cursor's
//!   address in read-only data, and an address it keeps counted from a heap constant written
//!   through, or passed to a call reading it; one a join or memory leaves it no longer seeing as
//!   such is the assumption's.
//!
//! An allocator handing out memory upward, from its cursor to a higher address, is not the model's:
//! its stores to the cursor break `CursorMonotone`, and the program is analysed without it.
//!
//! References: the heap's region (`memory_map::HEAP_ADDRESSES`); its largest size and whether it
//! starts zeroed are the runtime's to say (`RuntimeHeap`, given with `semantics::Semantics`).

use crate::{
    lattice::wrapped::Wrapped,
    sbpf::{
        Instr, load_size,
        memory_map::{MM_HEAP_START, REGION_SIZE},
        store_size,
    },
};

/// What the runtime gives a program as its heap, at the start of the heap's region: the most bytes
/// it maps (`bytes`), and whether they hold zero when the program starts (`zero_filled`), which the
/// proof of the model takes as its base (`analysis::allocator::proof`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeHeap {
    pub bytes: u64,
    pub zero_filled: bool,
}

impl RuntimeHeap {
    /// A heap of which nothing is known: the whole region, holding what it may.
    pub const UNKNOWN: RuntimeHeap = RuntimeHeap {
        bytes: REGION_SIZE,
        zero_filled: false,
    };

    /// Where the largest heap ends.
    pub const fn end(self) -> u64 {
        MM_HEAP_START + self.bytes
    }
}

/// A bump allocator handing out memory downward from the heap's end (`heap_end`), its cursor the
/// 8-byte word at address `cursor` (see the module's documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocator {
    pub cursor: u64,
    pub heap_end: u64,
}

impl Allocator {
    /// The numbers the cursor may hold, read unsigned: zero, or an address past its own word up to
    /// the heap's end, which the smallest arc holding both covers.
    pub fn held(self) -> Wrapped {
        Wrapped::from_to(0, self.heap_end)
    }

    /// The numbers a store to the cursor may store, read unsigned: an address past its own word up
    /// to the heap's end, from where a block is handed out.
    pub fn stored(self) -> (u64, u64) {
        (self.cursor + 8, self.heap_end)
    }

    /// The access instruction `i` makes of the cursor, where `address` gives the constant address
    /// a register it names holds before it, if one: a load or a store of 8 bytes at the cursor's
    /// address, the address through its register plus its offset; none for any other access, or
    /// none. The one test of which accesses are the cursor's, for the analysis to model them
    /// (`interpret::transfer`) and the proof to check them (`analysis::allocator::proof`).
    pub fn access(self, i: &Instr, address: impl Fn(u8) -> Option<i64>) -> Option<CursorAccess> {
        let (access, through, size) = match (load_size(i.opc), store_size(i.opc)) {
            (Some(size), _) => (CursorAccess::Load, i.src, size),
            (None, Some(size)) => (CursorAccess::Store, i.dst, size),
            (None, None) => return None,
        };
        let at = address(through).and_then(|a| a.checked_add(i64::from(i.off)));
        (size == 8 && at == Some(self.cursor as i64)).then_some(access)
    }
}

/// An access an instruction makes of the cursor's 8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CursorAccess {
    Load,
    Store,
}
