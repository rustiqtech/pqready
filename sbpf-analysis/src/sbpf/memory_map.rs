//! The VM's memory map: each region the addresses from a multiple of 2^32, the program's read-only
//! data and code in the first, then the stack, the heap and the program's input (sbpf `ebpf.rs`:
//! `MM_REGION_SIZE`, `MM_RODATA_START`, `MM_STACK_START`, `MM_HEAP_START`, `MM_INPUT_START`;
//! `memory_region.rs`, where a region is found by an address's high 32 bits).

use crate::lattice::wrapped::Wrapped;

/// Bytes of address space each region has.
pub const REGION_SIZE: u64 = 1 << 32;

/// Where the stack's region starts.
pub const MM_STACK_START: u64 = 0x2_0000_0000;

/// Where the heap's region starts.
pub const MM_HEAP_START: u64 = 0x3_0000_0000;

/// Where the program input's region starts.
pub const MM_INPUT_START: u64 = 0x4_0000_0000;

/// The last address of the program input's region, the last the VM maps: nothing is mapped past it,
/// so no number past it is an address of anything.
pub const MM_INPUT_END: u64 = MM_INPUT_START + REGION_SIZE - 1;

/// The addresses of the stack's region. No address outside them reaches a stack frame.
pub const STACK_ADDRESSES: (u64, u64) = (MM_STACK_START, MM_HEAP_START - 1);

/// The addresses of the heap's region.
pub const HEAP_ADDRESSES: (u64, u64) = (MM_HEAP_START, MM_INPUT_START - 1);

/// Bytes of the largest heap a transaction may request (agave compute budget
/// `MAX_HEAP_FRAME_BYTES`, 256 KiB): what the runtime maps of the heap's region at most.
pub const MAX_HEAP_BYTES: u64 = 256 * 1024;

/// Where the largest heap ends.
pub const HEAP_END: u64 = MM_HEAP_START + MAX_HEAP_BYTES;

/// Whether `address` is in the heap's region (`HEAP_ADDRESSES`).
pub fn in_heap(address: u64) -> bool {
    let (lo, hi) = HEAP_ADDRESSES;
    (lo..=hi).contains(&address)
}

/// Whether every one of `numbers` is below the stack's region: in the program's region, which the
/// VM maps read-only, or below it, where nothing is mapped (sbpf `memory_region.rs`; the loader
/// rejects writable sections), so that no write through such an address succeeds. A null or
/// dangling pointer is such a number.
pub fn below_stack(numbers: Wrapped) -> bool {
    numbers.avoids(MM_STACK_START, u64::MAX)
}

/// The regions an address with numbers `numbers` points into, where some of them are addresses in
/// the heap's or the input's region, none is in the stack's and none past the input's, where
/// nothing is mapped, as a negative number is: the smallest arc of whole regions holding them all,
/// those below the stack's (no memory, as for a null pointer, or the program's own) with those of
/// the heap and the input; none otherwise, or where that arc takes in the stack's.
pub fn regions_of_address(numbers: Wrapped) -> Option<Wrapped> {
    let (stack_lo, stack_hi) = STACK_ADDRESSES;
    if !numbers.avoids(stack_lo, stack_hi) || !numbers.avoids(MM_INPUT_END + 1, u64::MAX) {
        return None;
    }
    let whole = |part: Wrapped| {
        let (lo, hi) = part.bounds();
        Wrapped::from_to(lo & !(REGION_SIZE - 1), hi | (REGION_SIZE - 1))
    };
    let high = whole(numbers.meet_range(MM_HEAP_START, MM_INPUT_END)?);
    let regions = match numbers.meet_range(0, stack_lo - 1) {
        Some(low) => whole(low).hull(high),
        None => high,
    };
    regions.avoids(stack_lo, stack_hi).then_some(regions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_in_the_heap_or_the_input_points_into_their_whole_regions() {
        let heap = Wrapped::from_to(MM_HEAP_START + 8, MM_HEAP_START + 0x8000);
        assert_eq!(
            regions_of_address(heap),
            Some(Wrapped::from_to(MM_HEAP_START, MM_INPUT_START - 1))
        );
        // Zero too, but the heap's region alone: round the circle the other way takes in the stack.
        let either = Wrapped::from_to(MM_HEAP_START + 8, MM_INPUT_START + 8);
        assert_eq!(
            regions_of_address(either),
            Some(Wrapped::from_to(MM_HEAP_START, MM_INPUT_END))
        );
        // Zero too: round the circle one way takes in the stack, the other numbers past the input,
        // as zero or an allocator's result, read as one arc, does.
        let bounded = Wrapped::from_to(0, MM_HEAP_START + 0x8000);
        assert_eq!(regions_of_address(bounded), None);
        let null_or_heap = Wrapped::from_to(MM_HEAP_START + 8, 0);
        assert_eq!(regions_of_address(null_or_heap), None);
        // Negative numbers, and numbers past the input, are no addresses.
        assert_eq!(regions_of_address(Wrapped::of(-8)), None);
        assert_eq!(
            regions_of_address(Wrapped::of(MM_INPUT_END as i64 + 1)),
            None
        );
        // No address from the heap up: the stack's, small numbers, or zero alone.
        assert_eq!(regions_of_address(Wrapped::of(MM_STACK_START as i64)), None);
        assert_eq!(regions_of_address(Wrapped::from_to(0, 100)), None);
        assert_eq!(regions_of_address(Wrapped::of(0)), None);
        assert_eq!(regions_of_address(Wrapped::ALL), None);
    }

    #[test]
    fn null_dangling_and_program_addresses_are_below_the_stack() {
        assert!(below_stack(Wrapped::from_to(0, 8)));
        assert!(below_stack(Wrapped::of(0x1_0000_0100)));
        assert!(!below_stack(Wrapped::from_to(0, MM_HEAP_START)));
        assert!(!below_stack(Wrapped::of(MM_STACK_START as i64)));
    }
}
