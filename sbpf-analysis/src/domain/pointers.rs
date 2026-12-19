//! The pointers followed from a register's memory to the memory a place or argument memory names.
//!
//! Each pointer is the 8 bytes at an offset into the memory before it (`Step`): an exact offset,
//! or one not known, a pointer at some offset of that memory, as an element of an array of
//! pointers is. A path follows any number of pointers, one by one; it may end in any further
//! pointers, none or more (`beyond`), where the analysis widened paths that went on growing, as a
//! function walking a list does through a recursive call (`widened`), rather than cutting paths at
//! a depth. That is a widening on access paths (Cousot and Cousot, "Abstract Interpretation", POPL
//! 1977), coarser than Deutsch's paths with repeated parts ("Interprocedural May-Alias Analysis for
//! Pointers: Beyond k-limiting", PLDI 1994): what follows the part the paths share is any
//! pointers, not the part that repeats. A path naming one memory (`is_singular`) has every offset
//! exact and none beyond: only through such a path can a store be known to have written what it
//! stores, as a store through any other may write only one of the memories it names (a weak
//! update).
//!
//! The representation is private: each path has one form, so equality and hashing are those of
//! the sequence, and order is by length, then `beyond`, then the offsets. Short paths are held in
//! place; longer ones are interned, once per process, so that a path stays `Copy` (`Repr`).
//! Offsets are 16-bit, an offset not known being the one value no exact offset is given
//! (`INEXACT`): an exact offset that does not fit is taken as not known, so a path is always
//! built, and memory is never named wrongly.

use crate::lattice::offset::Offset;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::{
    cmp::Ordering,
    fmt,
    sync::{Arc, OnceLock, RwLock},
};

/// The entry of a pointer at an offset not known.
const INEXACT: i16 = i16::MIN;

/// How many pointers a path holds in place; longer paths are interned. Only how a path is held:
/// nothing the analysis says depends on it.
const IN_PLACE: usize = 4;

/// Where a pointer is in the memory before it: at a known offset, or at one not known.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Step {
    Exact(i64),
    Inexact,
}

impl Step {
    /// A pointer at `offset`: exact where the offset is.
    pub fn at(offset: Offset) -> Step {
        offset.exact().map_or(Step::Inexact, Step::Exact)
    }

    /// The entry this step is kept as: an offset not fitting is not known.
    fn entry(self) -> i16 {
        match self {
            Step::Exact(at) => i16::try_from(at)
                .ok()
                .filter(|&at| at != INEXACT)
                .unwrap_or(INEXACT),
            Step::Inexact => INEXACT,
        }
    }

    fn of(entry: i16) -> Step {
        if entry == INEXACT {
            Step::Inexact
        } else {
            Step::Exact(i64::from(entry))
        }
    }

    /// The offset, where it is known.
    pub fn exact(self) -> Option<i64> {
        match self {
            Step::Exact(at) => Some(at),
            Step::Inexact => None,
        }
    }
}

impl fmt::Display for Step {
    /// The offset, or `*` where it is not known.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Step::Exact(at) => write!(f, "{at}"),
            Step::Inexact => f.write_str("*"),
        }
    }
}

/// The pointers followed from where a register points on entry, in order: each the 8 bytes at an
/// offset into the memory the one before it, or the register, points to; with `beyond`, any further
/// pointers past the last, none or more.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Pointers {
    repr: Repr,
    beyond: bool,
}

/// The entries of a path: up to `IN_PLACE` in place, the entries past its length zero; or, past
/// that, the number its entries are interned as (`intern`).
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum Repr {
    InPlace { len: u8, at: [i16; IN_PLACE] },
    Interned(u32),
}

/// The paths of more than `IN_PLACE` pointers seen, each numbered once.
#[derive(Default)]
struct Interned {
    numbers: FxHashMap<Arc<[i16]>, u32>,
    entries: Vec<Arc<[i16]>>,
}

fn interned() -> &'static RwLock<Interned> {
    static INTERNED: OnceLock<RwLock<Interned>> = OnceLock::new();
    INTERNED.get_or_init(RwLock::default)
}

/// The number `entries` are interned as.
fn intern(entries: &[i16]) -> u32 {
    if let Some(&n) = interned().read().expect("paths").numbers.get(entries) {
        return n;
    }
    let mut paths = interned().write().expect("paths");
    if let Some(&n) = paths.numbers.get(entries) {
        return n;
    }
    let n = u32::try_from(paths.entries.len()).expect("fewer than 2^32 paths");
    let entries: Arc<[i16]> = entries.into();
    paths.entries.push(entries.clone());
    paths.numbers.insert(entries, n);
    n
}

impl Repr {
    fn of(entries: &[i16]) -> Repr {
        if entries.len() > IN_PLACE {
            return Repr::Interned(intern(entries));
        }
        let mut at = [0; IN_PLACE];
        at[..entries.len()].copy_from_slice(entries);
        Repr::InPlace {
            len: entries.len() as u8,
            at,
        }
    }

    fn entries(self) -> SmallVec<[i16; IN_PLACE]> {
        match self {
            Repr::InPlace { len, at } => at[..usize::from(len)].iter().copied().collect(),
            Repr::Interned(n) => {
                let paths = interned().read().expect("paths");
                paths.entries[n as usize].iter().copied().collect()
            }
        }
    }
}

impl Pointers {
    /// The register's own memory: no pointer followed.
    pub const NONE: Pointers = Pointers {
        repr: Repr::InPlace {
            len: 0,
            at: [0; IN_PLACE],
        },
        beyond: false,
    };

    /// Where the first pointer is: one, `at` bytes into the register's memory.
    pub const fn at(at: i16) -> Pointers {
        let mut entries = [0; IN_PLACE];
        entries[0] = at;
        Pointers {
            repr: Repr::InPlace {
                len: 1,
                at: entries,
            },
            beyond: false,
        }
    }

    fn of(entries: &[i16], beyond: bool) -> Pointers {
        Pointers {
            repr: Repr::of(entries),
            beyond,
        }
    }

    /// Whether no pointer is followed, nor any beyond.
    pub fn is_none(self) -> bool {
        self == Pointers::NONE
    }

    /// How many pointers it names one by one.
    pub fn count(self) -> usize {
        match self.repr {
            Repr::InPlace { len, .. } => usize::from(len),
            Repr::Interned(_) => self.repr.entries().len(),
        }
    }

    /// Whether the path names one memory: every offset known, none beyond.
    pub fn is_singular(self) -> bool {
        !self.beyond && !self.repr.entries().contains(&INEXACT)
    }

    /// These pointers, then the one at `step` into the memory the last points to; with any beyond,
    /// these pointers still, which name it.
    pub fn then(self, step: Step) -> Pointers {
        if self.beyond {
            return self;
        }
        let mut entries = self.repr.entries();
        entries.push(step.entry());
        Pointers::of(&entries, false)
    }

    /// These pointers, then `other`'s.
    pub fn then_all(self, other: Pointers) -> Pointers {
        let mut p = other.steps().fold(self, Pointers::then);
        p.beyond |= other.beyond;
        p
    }

    /// Where the first pointer is, and the pointers after it; None without one.
    pub fn split_first(self) -> Option<(Step, Pointers)> {
        let entries = self.repr.entries();
        let (&first, rest) = entries.split_first()?;
        Some((Step::of(first), Pointers::of(rest, self.beyond)))
    }

    /// The same pointers, the first `by` bytes further into the register's memory (not known: at an
    /// offset not known), as when the register was moved before a call; None without a first
    /// pointer.
    pub fn moved(self, by: Option<i64>) -> Option<Pointers> {
        let (first, rest) = self.split_first()?;
        let first = match (first, by) {
            (Step::Exact(at), Some(by)) => at.checked_add(by).map_or(Step::Inexact, Step::Exact),
            _ => Step::Inexact,
        };
        Some(Pointers::NONE.then(first).then_all(rest))
    }

    /// Each pointer's step, in order.
    pub fn steps(self) -> impl Iterator<Item = Step> {
        self.repr.entries().into_iter().map(Step::of)
    }

    /// This path widened by `last`, a path found before for the same memory, where this one moved
    /// on from it: past a pointer more, the pointers both start with, then any beyond, which name
    /// both and whatever longer paths a further round could find; with as many pointers, each
    /// at an offset the two differ in taken as not known, as a pointer moved on every round is.
    /// `last` itself where it names this path already; None where this path is shorter.
    pub fn widened(self, last: Pointers) -> Option<Pointers> {
        let (mine, theirs) = (self.repr.entries(), last.repr.entries());
        let shared = mine.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
        let widened = match mine.len().cmp(&theirs.len()) {
            _ if last.beyond && shared == theirs.len() => return Some(last),
            Ordering::Greater => Pointers::of(&mine[..shared], true),
            Ordering::Equal => {
                let either = |(&a, &b): (&i16, &i16)| if a == b { a } else { INEXACT };
                let entries: SmallVec<[i16; IN_PLACE]> =
                    mine.iter().zip(&theirs).map(either).collect();
                Pointers::of(&entries, self.beyond || last.beyond)
            }
            Ordering::Less => return None,
        };
        Some(widened)
    }

    /// How many leading pointers this path and `other` share.
    pub fn shared(self, other: Pointers) -> usize {
        let (mine, theirs) = (self.repr.entries(), other.repr.entries());
        mine.iter().zip(&theirs).take_while(|(a, b)| a == b).count()
    }
}

impl Ord for Pointers {
    /// By length, then whether any are beyond, then the offsets in order.
    fn cmp(&self, other: &Self) -> Ordering {
        let key = |p: &Pointers| (p.count(), p.beyond);
        key(self)
            .cmp(&key(other))
            .then_with(|| self.repr.entries().cmp(&other.repr.entries()))
    }
}

impl PartialOrd for Pointers {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Pointers {
    /// Each pointer's step in brackets, then `..` for any beyond: `[0][*]..`; empty for none.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.steps().try_for_each(|s| write!(f, "[{s}]"))?;
        if self.beyond {
            f.write_str("..")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Pointers {
    /// As shown (`Display`), `[]` for none.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.is_none() {
            return f.write_str("[]");
        }
        write!(f, "{self}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(at: i64) -> Step {
        Step::Exact(at)
    }

    fn path(at: &[i64]) -> Pointers {
        at.iter().fold(Pointers::NONE, |p, &k| p.then(exact(k)))
    }

    #[test]
    fn a_path_is_built_one_pointer_at_a_time() {
        let two = Pointers::at(0).then(exact(8));
        assert_eq!(two.steps().collect::<Vec<_>>(), [exact(0), exact(8)]);
        assert_eq!(format!("{two:?}"), "[0][8]");
        assert_eq!(path(&[0, 8]), two);
        assert_eq!(Pointers::at(0).then_all(Pointers::at(8)), two);
        assert_eq!(two.then_all(Pointers::NONE), two);
        assert!(two.is_singular());
    }

    #[test]
    fn a_path_follows_any_number_of_pointers_one_by_one() {
        // However held, a path is its pointers: equal, ordered and split by them alone.
        let long: Vec<i64> = (0..40).map(|k| 8 * k).collect();
        let p = path(&long);
        assert_eq!(p.count(), 40);
        assert!(p.is_singular());
        assert_eq!(p, path(&long));
        assert_eq!(
            p.steps().map(|s| s.exact().unwrap()).collect::<Vec<_>>(),
            long
        );
        assert_eq!(p.split_first(), Some((exact(0), path(&long[1..]))));
        assert_eq!(path(&long[..5]).split_first().unwrap().1, path(&long[1..5]));
        assert!(path(&long[..4]) < path(&long[..5]));
        assert!(path(&long[..5]) < p);
        assert!(path(&[0, 0, 0, 0, 0, 1]) < path(&[0, 0, 0, 0, 0, 2]));
    }

    #[test]
    fn a_path_that_goes_on_growing_is_widened_where_it_parts() {
        // A recursive walk finds r1[8], then r1[8][8], and so on: widened, r1[8] and any beyond,
        // which names every longer path from there.
        let (one, two) = (path(&[8]), path(&[8, 8]));
        let widened = two.widened(one).unwrap();
        assert_eq!(format!("{widened}"), "[8]..");
        assert!(!widened.is_singular());
        assert_eq!(widened.then(exact(8)), widened);
        assert_eq!(path(&[8, 8, 8]).widened(widened), Some(widened));
        // Callers moving it on at the front: what the paths share, then any.
        let at_front = path(&[16, 8]).widened(path(&[8])).unwrap();
        assert_eq!(format!("{at_front}"), "..");
        assert_eq!(
            path(&[16, 16, 8]).widened(path(&[16, 8])),
            Some(path(&[16]).then_all(at_front))
        );
        // A path shorter than the last is not widened.
        assert_eq!(path(&[0]).widened(path(&[8, 8])), None);
    }

    #[test]
    fn a_pointer_moved_on_every_round_is_at_an_offset_not_known() {
        // A walk passing on &p->items[1] finds r1[0], then r1[8], then r1[16]: widened, a pointer
        // anywhere in r1's memory, which names each.
        let moved = path(&[8]).widened(path(&[0])).unwrap();
        assert_eq!(moved, Pointers::NONE.then(Step::Inexact));
        assert_eq!(path(&[16]).widened(moved), Some(moved));
        assert_eq!(
            path(&[0, 8]).widened(path(&[0, 16])).unwrap().to_string(),
            "[0][*]"
        );
    }

    #[test]
    fn an_offset_not_known_names_a_pointer_anywhere_in_the_memory() {
        let some = Pointers::NONE.then(Step::Inexact).then(exact(8));
        assert!(!some.is_singular());
        assert_eq!(format!("{some}"), "[*][8]");
        assert_eq!(some.split_first(), Some((Step::Inexact, Pointers::at(8))));
    }

    #[test]
    fn an_offset_too_large_is_taken_as_not_known_not_cut() {
        let wide = Pointers::NONE.then(exact(i64::from(i16::MAX) + 1));
        assert_eq!(wide.steps().next(), Some(Step::Inexact));
        assert_eq!(Pointers::NONE.then(exact(i64::from(INEXACT))), wide);
        assert_eq!(Pointers::at(i16::MAX).moved(Some(1)), Some(wide));
        let lowest = Pointers::NONE.then(exact(i64::from(INEXACT) + 1));
        assert!(lowest.is_singular());
    }

    #[test]
    fn moving_shifts_the_first_pointer_only() {
        let two = Pointers::at(0).then(exact(8));
        assert_eq!(two.moved(Some(16)), Some(Pointers::at(16).then(exact(8))));
        assert_eq!(
            two.moved(None),
            Some(Pointers::NONE.then(Step::Inexact).then(exact(8)))
        );
        assert_eq!(two.split_first(), Some((exact(0), Pointers::at(8))));
        assert_eq!(Pointers::NONE.moved(Some(8)), None);
        assert_eq!(Pointers::NONE.split_first(), None);
    }

    #[test]
    fn paths_built_differently_are_equal() {
        // The unused entries are zero however the path was reached.
        let a = Pointers::at(5).then(exact(9)).split_first().unwrap().1;
        assert_eq!(a, Pointers::at(9));
        assert_eq!(Pointers::at(9).moved(Some(0)), Some(Pointers::at(9)));
    }
}
