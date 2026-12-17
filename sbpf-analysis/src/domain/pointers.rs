//! The pointers followed from a register's memory to the memory a place or argument memory names.
//!
//! The fields are private: every way of building a path keeps the entries past its length zero,
//! so each path has one form, and equality, order and hashing are those of the sequence. Offsets
//! are 16-bit and at most `MAX_POINTERS` are followed, which keeps a `Val` at 32 bytes. A path that
//! would need a larger offset or more pointers is not built: the memory is then not named, never
//! named wrongly.

use std::fmt;

/// The most pointers followed from a register's memory.
pub const MAX_POINTERS: usize = 2;

/// The pointers followed from where a register points on entry, in order: each the 8 bytes at an
/// offset into the memory the one before it, or the register, points to.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pointers {
    len: u8,
    at: [i16; MAX_POINTERS],
}

impl Pointers {
    /// The register's own memory: no pointer followed.
    pub const NONE: Pointers = Pointers {
        len: 0,
        at: [0; MAX_POINTERS],
    };

    /// Where the first pointer is: one, `at` bytes into the register's memory.
    pub const fn at(at: i16) -> Pointers {
        let mut p = Pointers::NONE;
        p.at[0] = at;
        p.len = 1;
        p
    }

    /// Whether no pointer is followed.
    pub const fn is_none(self) -> bool {
        self.len == 0
    }

    /// These pointers, then the one `at` bytes into the memory the last points to; None past
    /// `MAX_POINTERS`, or where `at` does not fit.
    pub fn then(self, at: i64) -> Option<Pointers> {
        let n = usize::from(self.len);
        if n == MAX_POINTERS {
            return None;
        }
        let mut p = self;
        p.at[n] = i16::try_from(at).ok()?;
        p.len += 1;
        Some(p)
    }

    /// These pointers, then `other`'s; None past `MAX_POINTERS`.
    pub fn then_all(self, other: Pointers) -> Option<Pointers> {
        other
            .as_slice()
            .iter()
            .try_fold(self, |p, &at| p.then(i64::from(at)))
    }

    /// Where the first pointer is, and the pointers after it; None without one.
    pub fn split_first(self) -> Option<(i64, Pointers)> {
        let (&first, rest) = self.as_slice().split_first()?;
        let rest = rest
            .iter()
            .try_fold(Pointers::NONE, |p, &at| p.then(i64::from(at)))?;
        Some((i64::from(first), rest))
    }

    /// The same pointers, the first `by` bytes further into the register's memory, as when the
    /// register was moved before a call; None without a first pointer, or where it does not fit.
    pub fn moved(self, by: i64) -> Option<Pointers> {
        let (first, rest) = self.split_first()?;
        Pointers::NONE.then(first.checked_add(by)?)?.then_all(rest)
    }

    /// Where each pointer is, in order.
    pub fn as_slice(&self) -> &[i16] {
        &self.at[..usize::from(self.len)]
    }
}

impl fmt::Debug for Pointers {
    /// Each pointer's offset in brackets: `[0][8]`; `[]` for none.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.is_none() {
            return f.write_str("[]");
        }
        self.as_slice()
            .iter()
            .try_for_each(|at| write!(f, "[{at}]"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_built_one_pointer_at_a_time_up_to_the_most() {
        let two = Pointers::at(0).then(8).unwrap();
        assert_eq!(two.as_slice(), [0, 8]);
        assert_eq!(format!("{two:?}"), "[0][8]");
        assert_eq!(two.then(16), None);
        assert_eq!(Pointers::NONE.then(0).unwrap().then(8), Some(two));
        assert_eq!(Pointers::at(0).then_all(Pointers::at(8)), Some(two));
        assert_eq!(two.then_all(Pointers::NONE), Some(two));
        assert_eq!(two.then_all(Pointers::at(1)), None);
    }

    #[test]
    fn an_offset_too_large_is_refused_not_cut() {
        assert_eq!(Pointers::NONE.then(i64::from(i16::MAX) + 1), None);
        assert_eq!(Pointers::NONE.then(-0x10000), None);
        assert_eq!(Pointers::at(i16::MAX).moved(1), None);
        assert!(Pointers::NONE.then(i64::from(i16::MIN)).is_some());
    }

    #[test]
    fn moving_shifts_the_first_pointer_only() {
        let two = Pointers::at(0).then(8).unwrap();
        assert_eq!(two.moved(16).unwrap().as_slice(), [16, 8]);
        assert_eq!(two.split_first(), Some((0, Pointers::at(8))));
        assert_eq!(Pointers::NONE.moved(8), None);
        assert_eq!(Pointers::NONE.split_first(), None);
    }

    #[test]
    fn paths_built_differently_are_equal() {
        // The unused entry is zero however the path was reached.
        let a = Pointers::at(5).then(9).unwrap().split_first().unwrap().1;
        assert_eq!(a, Pointers::at(9));
        assert_eq!(Pointers::at(9).moved(0), Some(Pointers::at(9)));
    }
}
