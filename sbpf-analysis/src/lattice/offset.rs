//! Offsets past a base address, as the analysis knows them: exactly, or between bounds.
//!
//! Offsets are integers, and moving one is taken not to overflow, as an address moved is taken to
//! stay in the same memory (`Offset::ANY`); so an offset bounded on one side only stays so. Bounds
//! on the numbers the VM computes with, wrapping included, are `wrapped::Wrapped`'s.
//!
//! The bounds are private to this module. Every way of building an offset keeps the lower bound
//! not above the upper, and never uses a value standing for a missing bound as a bound. So each
//! set of offsets has exactly one form, equality of offsets is equality of the sets, and a known
//! offset is the one whose bounds are equal.

use crate::lattice::join::{Join, Merge};
use std::{fmt, ops::Add};

/// Bytes past where a base address points: every offset from `lo` to `hi`, both included;
/// `i64::MIN` for no lower bound, `i64::MAX` for no upper. Neither is ever a bound itself, so a
/// bound fits in 8 bytes, and an offset in 16. Ordered by bounds, which only sets need.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Offset {
    lo: i64,
    hi: i64,
}

impl Add for Offset {
    type Output = Offset;

    /// Moved by one of `other`'s offsets: from the sum of the lowest to the sum of the highest. A
    /// bound missing from either, or that would overflow or land on a value standing for a missing
    /// bound, is dropped.
    fn add(self, other: Offset) -> Offset {
        let sum = |a: Option<i64>, b: Option<i64>| {
            a.zip(b)
                .and_then(|(a, b)| a.checked_add(b))
                .filter(|&k| is_bound(k))
        };
        Offset::from_bounds(sum(self.lo(), other.lo()), sum(self.hi(), other.hi()))
    }
}

impl Add<i64> for Offset {
    type Output = Offset;

    /// `delta` bytes further. A bound that would overflow, or land on a value standing for a
    /// missing bound, is dropped.
    fn add(self, delta: i64) -> Offset {
        let moved = |k: Option<i64>| {
            k.and_then(|k| k.checked_add(delta))
                .filter(|&k| is_bound(k))
        };
        Offset::from_bounds(moved(self.lo()), moved(self.hi()))
    }
}

impl Offset {
    pub const ZERO: Offset = Offset::at(0);
    /// Not known: a value not known is added to the address. The address is assumed to stay in
    /// the same memory.
    pub const ANY: Offset = Offset {
        lo: i64::MIN,
        hi: i64::MAX,
    };

    /// Exactly `k`. `i64::MIN` and `i64::MAX` stand for missing bounds, so those are not known.
    #[inline]
    pub const fn at(k: i64) -> Offset {
        if k == i64::MIN || k == i64::MAX {
            Offset::ANY
        } else {
            Offset { lo: k, hi: k }
        }
    }

    /// The offsets from `lo` to `hi` (None: no bound that way); None if `lo` is above `hi`, or a
    /// bound is `i64::MIN` or `i64::MAX`.
    #[allow(dead_code)] // So far used only by tests.
    pub fn between(lo: Option<i64>, hi: Option<i64>) -> Option<Offset> {
        let ordered = lo.zip(hi).is_none_or(|(a, b)| a <= b);
        (ordered && [lo, hi].iter().flatten().all(|&k| is_bound(k)))
            .then(|| Offset::from_bounds(lo, hi))
    }

    /// The offset, if known.
    #[inline]
    pub const fn exact(self) -> Option<i64> {
        if self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }

    /// The lowest offset this can be, if bounded.
    #[inline]
    pub const fn lo(self) -> Option<i64> {
        if self.lo == i64::MIN {
            None
        } else {
            Some(self.lo)
        }
    }

    /// The highest offset this can be, if bounded.
    #[inline]
    pub const fn hi(self) -> Option<i64> {
        if self.hi == i64::MAX {
            None
        } else {
            Some(self.hi)
        }
    }

    /// The bytes `len` bytes (None: unbounded) from this offset may cover: from the lowest offset
    /// to the highest plus `len`, None for no bound that way.
    pub fn bytes(self, len: Option<i64>) -> (Option<i64>, Option<i64>) {
        let end = self.hi().zip(len).map(|(h, n)| h.saturating_add(n));
        (self.lo(), end)
    }

    /// The offset with these bounds, for callers that keep `lo` not above `hi` and both
    /// `is_bound` (see `between` for one that checks).
    fn from_bounds(lo: Option<i64>, hi: Option<i64>) -> Offset {
        debug_assert!(lo.zip(hi).is_none_or(|(a, b)| a <= b));
        debug_assert!([lo, hi].iter().flatten().all(|&k| is_bound(k)));
        Offset {
            lo: lo.unwrap_or(i64::MIN),
            hi: hi.unwrap_or(i64::MAX),
        }
    }
}

impl Join for Offset {
    /// Joined, the bounds of both: the lower lower bound and the higher upper one. Widened, from a
    /// range (`self`), a bound that would move outward is dropped instead. Widening a known offset
    /// keeps both bounds, so that a loop's first pass gives a range rather than no bound.
    fn merge_into(&mut self, other: &Offset, how: Merge) -> bool {
        let widen = how == Merge::Widen && self.exact().is_none();
        let lo = match (self.lo(), other.lo()) {
            (Some(a), Some(b)) if !widen || b >= a => Some(a.min(b)),
            _ => None,
        };
        let hi = match (self.hi(), other.hi()) {
            (Some(a), Some(b)) if !widen || b <= a => Some(a.max(b)),
            _ => None,
        };
        let merged = Offset::from_bounds(lo, hi);
        let changed = merged != *self;
        *self = merged;
        changed
    }
}

/// Whether `k` can be a bound: not one of the values standing for a missing bound.
const fn is_bound(k: i64) -> bool {
    k != i64::MIN && k != i64::MAX
}

impl fmt::Debug for Offset {
    /// As a Rust range: `8`, `0..=8`, `8..`, `..=8`, `..`.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match (self.exact(), self.lo(), self.hi()) {
            (Some(k), _, _) => write!(f, "{k}"),
            (None, Some(a), Some(b)) => write!(f, "{a}..={b}"),
            (None, Some(a), None) => write!(f, "{a}.."),
            (None, None, Some(b)) => write!(f, "..={b}"),
            (None, None, None) => write!(f, ".."),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::join::Merge;

    /// The offset with these bounds, written as a range: `range(Some(0), Some(8))` is `0..=8`.
    fn range(lo: Option<i64>, hi: Option<i64>) -> Offset {
        Offset::between(lo, hi).expect("valid bounds")
    }

    #[test]
    fn offsets_print_as_ranges() {
        let shown = [
            Offset::at(8),
            range(Some(0), Some(8)),
            range(Some(8), None),
            range(None, Some(8)),
            Offset::ANY,
        ]
        .map(|o| format!("{o:?}"));
        assert_eq!(shown, ["8", "0..=8", "8..", "..=8", ".."]);
    }

    #[test]
    fn a_known_offset_is_the_range_with_equal_bounds() {
        assert_eq!(range(Some(8), Some(8)), Offset::at(8));
        assert_eq!(Offset::at(8).exact(), Some(8));
        assert_eq!(range(Some(0), Some(8)).exact(), None);
        // The values standing for missing bounds are not offsets.
        assert_eq!(Offset::at(i64::MAX), Offset::ANY);
    }

    #[test]
    fn between_refuses_bounds_it_cannot_hold() {
        assert_eq!(Offset::between(Some(8), Some(0)), None);
        assert_eq!(Offset::between(Some(i64::MIN), None), None);
        assert_eq!(Offset::between(None, Some(i64::MAX)), None);
        assert_eq!(Offset::between(None, None), Some(Offset::ANY));
    }

    #[test]
    fn offsets_join_to_the_bounds_of_both_in_any_order() {
        let at = Offset::at;
        let join = |a: Offset, b: Offset| a.merged(&b, Merge::Join);
        assert_eq!(join(at(0), at(0)), at(0));
        assert_eq!(join(at(0), at(8)), range(Some(0), Some(8)));
        assert_eq!(
            join(range(Some(0), Some(8)), at(16)),
            range(Some(0), Some(16))
        );
        assert_eq!(
            join(range(Some(0), Some(8)), at(-8)),
            range(Some(-8), Some(8))
        );
        assert_eq!(join(range(Some(0), None), at(-8)), range(Some(-8), None));
        assert_eq!(join(at(0), Offset::ANY), Offset::ANY);
        // 0, 8 and 16 arriving in either order.
        assert_eq!(
            join(join(at(0), at(8)), at(16)),
            join(join(at(16), at(0)), at(8))
        );
    }

    #[test]
    fn offsets_widen_by_dropping_a_bound_that_moves_out() {
        let at = Offset::at;
        // From a known offset, both bounds: where two paths meet.
        assert_eq!(at(0).merged(&at(0), Merge::Widen), at(0));
        assert_eq!(at(0).merged(&at(8), Merge::Widen), range(Some(0), Some(8)));
        assert_eq!(
            at(0).merged(&at(-8), Merge::Widen),
            range(Some(-8), Some(0))
        );
        // From a range, a bound moving outward is dropped: as in a loop.
        assert_eq!(
            range(Some(0), Some(8)).merged(&at(4), Merge::Widen),
            range(Some(0), Some(8))
        );
        assert_eq!(
            range(Some(0), Some(8)).merged(&at(16), Merge::Widen),
            range(Some(0), None)
        );
        assert_eq!(
            range(Some(0), Some(8)).merged(&at(-8), Merge::Widen),
            range(None, Some(8))
        );
        assert_eq!(
            range(Some(0), None).merged(&at(-8), Merge::Widen),
            Offset::ANY
        );
        assert_eq!(at(0).merged(&Offset::ANY, Merge::Widen), Offset::ANY);
    }

    #[test]
    fn adding_moves_both_bounds_and_drops_one_that_overflows() {
        assert_eq!(range(Some(0), Some(8)) + 8, range(Some(8), Some(16)));
        assert_eq!(range(Some(0), None) + -8, range(Some(-8), None));
        // Past the top, or onto a value standing for a missing bound, a bound goes.
        let near_the_top = i64::MAX - 8;
        assert_eq!(
            range(Some(0), Some(8)) + near_the_top,
            range(Some(near_the_top), None)
        );
        assert_eq!(range(Some(0), Some(8)) + i64::MAX, Offset::ANY);
    }

    #[test]
    fn adding_offsets_adds_their_bounds() {
        assert_eq!(Offset::at(8) + Offset::at(8), Offset::at(16));
        assert_eq!(
            range(Some(0), Some(8)) + range(Some(8), None),
            range(Some(8), None)
        );
        assert_eq!(range(None, Some(8)) + Offset::at(-8), range(None, Some(0)));
        assert_eq!(Offset::at(i64::MAX - 1) + Offset::at(1), Offset::ANY);
    }

    #[test]
    fn bytes_span_from_the_lowest_offset_to_the_highest_plus_the_length() {
        assert_eq!(Offset::at(8).bytes(Some(8)), (Some(8), Some(16)));
        assert_eq!(range(Some(0), Some(8)).bytes(Some(4)), (Some(0), Some(12)));
        assert_eq!(range(Some(0), Some(8)).bytes(None), (Some(0), None));
        assert_eq!(range(None, Some(8)).bytes(Some(4)), (None, Some(12)));
    }
}
