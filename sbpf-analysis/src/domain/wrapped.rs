//! Unsigned bounds on a number (`Wrapped`): an arc of the circle 64-bit numbers wrap around on, as
//! machine arithmetic has them, so that adding a constant keeps the bounds exact and numbers
//! either side of zero are bounded still. A wrapped interval (Navas, Schachte, Søndergaard and
//! Stuckey, "Signedness-agnostic program analysis: precise integer bounds for low-level code",
//! APLAS 2012).
//!
//! Unlike an offset past a base (`offset::Offset`), which is an integer taken never to overflow,
//! as an address is taken to stay in the same memory, these bounds hold of the numbers the VM
//! computes with, wrapping included; what an address may be assumed to stay in is
//! `semantics::addressing`'s.

use std::fmt;

/// The numbers from `lo` up to `hi`, as unsigned 64-bit numbers, going on past the largest to zero
/// where `hi` is below `lo`. Every number is one arc (`Wrapped::ALL`); none is not one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Wrapped {
    lo: u64,
    hi: u64,
}

impl Default for Wrapped {
    /// Every number: nothing known.
    fn default() -> Wrapped {
        Wrapped::ALL
    }
}

impl fmt::Debug for Wrapped {
    /// `0x300000008..=0x0`; `..` for every number.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.is_all() {
            true => write!(f, ".."),
            false => write!(f, "{:#x}..={:#x}", self.lo, self.hi),
        }
    }
}

impl Wrapped {
    /// Every number.
    pub const ALL: Wrapped = Wrapped {
        lo: 0,
        hi: u64::MAX,
    };

    /// The numbers from `lo` up to `hi`, past the largest and on from zero where `hi < lo`.
    pub const fn from_to(lo: u64, hi: u64) -> Wrapped {
        match hi.wrapping_add(1) == lo {
            true => Wrapped::ALL,
            false => Wrapped { lo, hi },
        }
    }

    /// The number `k`, read unsigned.
    pub const fn of(k: i64) -> Wrapped {
        Wrapped {
            lo: k as u64,
            hi: k as u64,
        }
    }

    /// The smallest arc holding every one of `numbers`, read unsigned; none for none.
    pub fn holding(numbers: impl IntoIterator<Item = i64>) -> Option<Wrapped> {
        numbers.into_iter().map(Wrapped::of).reduce(Wrapped::hull)
    }

    /// Where the arc starts and where it ends.
    pub const fn bounds(self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    pub const fn is_all(self) -> bool {
        self.lo == 0 && self.hi == u64::MAX
    }

    /// How far past `lo` the arc goes: one less than the numbers on it.
    const fn span(self) -> u64 {
        self.hi.wrapping_sub(self.lo)
    }

    /// Whether every number of `other` is on this arc: every arc is on the whole circle; on any
    /// other, from where it starts, `other` starts and ends without going past its end.
    pub const fn covers(self, other: Wrapped) -> bool {
        let start = other.lo.wrapping_sub(self.lo);
        self.is_all() || (start <= self.span() && other.span() <= self.span() - start)
    }

    /// The smallest arc holding both: one of them, or one running from either's start to the
    /// other's end; every number where none of those holds both.
    pub fn hull(self, other: Wrapped) -> Wrapped {
        [
            self,
            other,
            Wrapped::from_to(self.lo, other.hi),
            Wrapped::from_to(other.lo, self.hi),
        ]
        .into_iter()
        .filter(|arc| arc.covers(self) && arc.covers(other))
        .min_by_key(|arc| arc.span())
        .unwrap_or(Wrapped::ALL)
    }

    /// These numbers plus `k`, wrapping: exact.
    pub const fn plus(self, k: i64) -> Wrapped {
        match self.is_all() {
            true => Wrapped::ALL,
            false => Wrapped::from_to(
                self.lo.wrapping_add(k as u64),
                self.hi.wrapping_add(k as u64),
            ),
        }
    }

    /// These numbers plus any from `lo` up to `hi`, signed; every number where either is not
    /// bounded, or where the sums go round the whole circle.
    pub fn plus_between(self, lo: Option<i64>, hi: Option<i64>) -> Wrapped {
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return Wrapped::ALL;
        };
        let added = (i128::from(hi) - i128::from(lo)) as u128;
        let span = u128::from(self.span()) + added;
        if self.is_all() || lo > hi || span >= u128::from(u64::MAX) {
            return Wrapped::ALL;
        }
        let start = self.lo.wrapping_add(lo as u64);
        Wrapped::from_to(start, start.wrapping_add(span as u64))
    }

    /// These numbers as ranges that do not wrap: one, or two either side of zero.
    fn ranges(self) -> impl Iterator<Item = (u64, u64)> {
        let parts = match self.lo <= self.hi {
            true => [Some((self.lo, self.hi)), None],
            false => [Some((self.lo, u64::MAX)), Some((0, self.hi))],
        };
        parts.into_iter().flatten()
    }

    /// Those of these numbers from `lo` up to `hi` (`lo ≤ hi`, not wrapping): the smallest arc
    /// holding them, or none.
    pub fn meet_range(self, lo: u64, hi: u64) -> Option<Wrapped> {
        self.ranges()
            .filter_map(|(a, b)| {
                let (a, b) = (a.max(lo), b.min(hi));
                (a <= b).then(|| Wrapped::from_to(a, b))
            })
            .reduce(Wrapped::hull)
    }

    /// The numbers both hold: the smallest arc holding them, or none.
    pub fn meet(self, other: Wrapped) -> Option<Wrapped> {
        other
            .ranges()
            .filter_map(|(lo, hi)| self.meet_range(lo, hi))
            .reduce(Wrapped::hull)
    }

    /// Whether none of these numbers is from `lo` up to `hi` (`lo ≤ hi`).
    pub fn avoids(self, lo: u64, hi: u64) -> bool {
        self.meet_range(lo, hi).is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: u64 = u64::MAX;

    #[test]
    fn an_arc_round_the_whole_circle_is_every_number() {
        assert_eq!(Wrapped::from_to(5, 4), Wrapped::ALL);
        assert!(Wrapped::from_to(5, 3).covers(Wrapped::of(9)));
        assert!(!Wrapped::from_to(5, 3).covers(Wrapped::of(4)));
        assert!(Wrapped::ALL.covers(Wrapped::from_to(9, 2)));
    }

    #[test]
    fn the_hull_of_zero_and_high_numbers_wraps_past_the_largest() {
        // As an allocator returns: zero, or an address at least as high as the heap's.
        let heap = Wrapped::from_to(0x3_0000_0008, MAX);
        let either = Wrapped::of(0).hull(heap);
        assert_eq!(either, Wrapped::from_to(0x3_0000_0008, 0));
        assert!(either.avoids(0x2_0000_0000, 0x2_ffff_ffff));
        // Not wrapping is the smaller arc here.
        assert_eq!(
            Wrapped::of(3).hull(Wrapped::of(10)),
            Wrapped::from_to(3, 10)
        );
        // Arcs covering the circle between them leave nothing out.
        let halves = Wrapped::from_to(0, 1 << 63).hull(Wrapped::from_to(1 << 63, 0));
        assert_eq!(halves, Wrapped::ALL);
        assert_eq!(Wrapped::holding([1, -1]), Some(Wrapped::from_to(MAX, 1)));
    }

    #[test]
    fn adding_shifts_the_arc_round() {
        let either = Wrapped::from_to(0x3_0000_0008, 0);
        assert_eq!(either.plus(0x18), Wrapped::from_to(0x3_0000_0020, 0x18));
        assert_eq!(either.plus(-8), Wrapped::from_to(0x3_0000_0000, MAX - 7));
        assert_eq!(Wrapped::ALL.plus(1), Wrapped::ALL);
        assert_eq!(
            Wrapped::of(10).plus_between(Some(-2), Some(3)),
            Wrapped::from_to(8, 13)
        );
        assert_eq!(Wrapped::of(10).plus_between(None, Some(3)), Wrapped::ALL);
        assert_eq!(
            Wrapped::from_to(1, MAX - 1).plus_between(Some(0), Some(1)),
            Wrapped::from_to(1, MAX)
        );
        assert_eq!(
            Wrapped::from_to(1, MAX).plus_between(Some(0), Some(1)),
            Wrapped::ALL
        );
    }

    #[test]
    fn a_range_kept_of_an_arc_is_what_both_hold() {
        let either = Wrapped::from_to(0x3_0000_0008, 0);
        assert_eq!(
            either.meet_range(1, MAX),
            Some(Wrapped::from_to(0x3_0000_0008, MAX))
        );
        assert_eq!(either.meet_range(0, 5), Some(Wrapped::of(0)));
        assert_eq!(either.meet_range(1, 5), None);
        // Both pieces of a wrapping arc kept: the arc round between them.
        assert_eq!(
            Wrapped::from_to(MAX - 1, 1).meet_range(0, MAX),
            Some(Wrapped::from_to(MAX - 1, 1))
        );
        assert_eq!(Wrapped::ALL.meet_range(4, 6), Some(Wrapped::from_to(4, 6)));
    }
}
