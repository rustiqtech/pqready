//! What the analysis may take of an address moved by a number (`Addressing`): exactly what the
//! VM computes, or that it stays in the memory the address points into.

use crate::{lattice::wrapped::Wrapped, sbpf::memory_map};

/// How an address moved by a number is taken.
///
/// The VM adds numbers modulo 2^64 and checks only that an access falls in some region of its
/// memory map, whichever address it came from. A compiled program keeps to a stricter rule its
/// source language sets: Rust's `pointer::add` requires the result to stay in the same allocated
/// object, which the compiler passes on as LLVM's `getelementptr inbounds`, and formal models of
/// such languages make memory blocks a pointer cannot leave by arithmetic (Leroy and Blazy, "Formal
/// verification of a C-like memory model", JAR 2008; Memarian et al., "Exploring C semantics and
/// pointer provenance", POPL 2019). Analyses of executables take the same rule: a value-set
/// analysis's address is a region and an offset, and arithmetic moves only the offset (Balakrishnan
/// and Reps, "WYSINWYX", TOPLAS 2010). Offsets past the frame or a register's memory are taken so
/// already (`lattice::offset`); this says how addresses known only by their numbers are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Addressing {
    /// As the VM computes: the numbers an address moved may be are what modular arithmetic
    /// gives. Nothing assumed.
    #[default]
    Exact,
    /// An address in the heap's or the input's region, moved by any number, stays in the regions it
    /// points into, as an allocated object lies in one region: the rule above, which the program's
    /// language sets and the VM does not check. A number past the input's region, as a negative one
    /// is, is no address (`memory_map::regions_of_address`).
    WithinBlock,
}

impl Addressing {
    /// The numbers an address with numbers `from` may be once moved, where exact arithmetic gives
    /// `exact`: those; or, `WithinBlock`, where `from` are those of an address in the heap's or the
    /// input's region (`memory_map::regions_of_address`) and `exact` goes outside its regions,
    /// those regions.  Of a number moved by an address, as of an index into memory, the same: which
    /// of two operands is the address, numbers alone cannot tell.
    pub fn moved(self, from: Wrapped, exact: Wrapped) -> Wrapped {
        match self {
            Addressing::Exact => exact,
            Addressing::WithinBlock => match memory_map::regions_of_address(from) {
                Some(regions) if !regions.covers(exact) => regions,
                _ => exact,
            },
        }
    }

    /// Whether memory from an address with numbers `from`, moved by an offset from `lo` to `hi`
    /// (None: unbounded that way), is outside the stack (`memory_map::STACK_ADDRESSES`).
    pub fn off_stack(self, from: Wrapped, lo: Option<i64>, hi: Option<i64>) -> bool {
        let (stack_lo, stack_hi) = memory_map::STACK_ADDRESSES;
        let exact = from.plus_between(lo, hi);
        self.moved(from, exact).avoids(stack_lo, stack_hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbpf::memory_map::{MM_HEAP_START, MM_STACK_START, REGION_SIZE};

    #[test]
    fn a_heap_address_moved_by_anything_stays_off_the_stack_only_within_blocks() {
        let heap = Wrapped::from_to(MM_HEAP_START + 8, MM_HEAP_START + 0x8000);
        // Moved by a number not known.
        assert!(!Addressing::Exact.off_stack(heap, None, None));
        assert!(Addressing::WithinBlock.off_stack(heap, None, None));
        // Moved back past the heap's start.
        assert!(!Addressing::Exact.off_stack(heap, Some(-16), Some(-16)));
        assert!(Addressing::WithinBlock.off_stack(heap, Some(-16), Some(-16)));
        // Forward by a little, exactly.
        assert!(Addressing::Exact.off_stack(heap, Some(0x22), Some(0x22)));
        // A negative number is no address: moved, it is what arithmetic gives.
        let minus_eight = Wrapped::of(-8);
        let exact = minus_eight.plus(16);
        assert_eq!(Addressing::WithinBlock.moved(minus_eight, exact), exact);
        // Nor is zero or an address taken as one arc: it holds every negative number.
        let either = Wrapped::from_to(MM_HEAP_START + 8, 0);
        assert!(!Addressing::WithinBlock.off_stack(either, None, None));
        // Numbers in the stack's region are not moved within a block: frames are told apart by
        // their own bases.
        let stack = Wrapped::of(MM_STACK_START as i64);
        assert!(!Addressing::WithinBlock.off_stack(stack, None, None));
        assert_eq!(
            Addressing::WithinBlock.moved(heap, Wrapped::ALL),
            Wrapped::from_to(MM_HEAP_START, MM_HEAP_START + REGION_SIZE - 1)
        );
    }
}
