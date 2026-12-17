//! The VM's memory map: each region the addresses from a multiple of 2^32, the program's
//! read-only data and code in the first, then the stack, the heap and the program's input (sbpf
//! `ebpf.rs`: `MM_REGION_SIZE`, `MM_RODATA_START`, `MM_STACK_START`, `MM_HEAP_START`,
//! `MM_INPUT_START`; `memory_region.rs`, where a region is found by an address's high 32 bits).

use crate::domain::wrapped::Wrapped;

/// Bytes of address space each region has.
pub const REGION_SIZE: u64 = 1 << 32;

/// Where the stack's region starts.
pub const MM_STACK_START: u64 = 0x2_0000_0000;

/// Where the heap's region starts.
pub const MM_HEAP_START: u64 = 0x3_0000_0000;

/// Where the program input's region starts.
pub const MM_INPUT_START: u64 = 0x4_0000_0000;

/// The addresses of the stack's region. No address outside them reaches a stack frame.
pub const STACK_ADDRESSES: (u64, u64) = (MM_STACK_START, MM_HEAP_START - 1);

/// The regions an address with numbers `numbers` points into, where some of them are addresses
/// in the heap's region or above and none is in the stack's: the smallest arc of whole regions
/// holding them all, those below the stack's (no memory, as for a null pointer, or the program's
/// own) with those from the heap's up; none otherwise, or where that arc takes in the stack's.
pub fn regions_of_address(numbers: Wrapped) -> Option<Wrapped> {
    let (stack_lo, stack_hi) = STACK_ADDRESSES;
    if !numbers.avoids(stack_lo, stack_hi) {
        return None;
    }
    let whole = |part: Wrapped| {
        let (lo, hi) = part.bounds();
        Wrapped::from_to(lo & !(REGION_SIZE - 1), hi | (REGION_SIZE - 1))
    };
    let high = whole(numbers.meet_range(MM_HEAP_START, u64::MAX)?);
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
    fn an_address_from_the_heap_up_points_into_whole_regions_round_past_the_stack() {
        // An allocator's result: zero, or the heap's start plus 8 and above.
        let either = Wrapped::from_to(MM_HEAP_START + 8, 0);
        assert_eq!(
            regions_of_address(either),
            Some(Wrapped::from_to(MM_HEAP_START, REGION_SIZE - 1))
        );
        let heap = Wrapped::from_to(MM_HEAP_START + 8, MM_HEAP_START + 0x8000);
        assert_eq!(
            regions_of_address(heap),
            Some(Wrapped::from_to(MM_HEAP_START, MM_INPUT_START - 1))
        );
        // Zero too, but the heap's region alone: round the circle the other way takes in the stack.
        let bounded = Wrapped::from_to(0, MM_HEAP_START + 0x8000);
        assert_eq!(regions_of_address(bounded), None);
        // No address from the heap up: the stack's, small numbers, or zero alone.
        assert_eq!(regions_of_address(Wrapped::of(MM_STACK_START as i64)), None);
        assert_eq!(regions_of_address(Wrapped::from_to(0, 100)), None);
        assert_eq!(regions_of_address(Wrapped::of(0)), None);
        assert_eq!(regions_of_address(Wrapped::ALL), None);
    }
}
