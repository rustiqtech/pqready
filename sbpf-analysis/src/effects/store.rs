//! What memory a function is given holds when it returns, run by run (`PartialStore`): constants,
//! a word as its callers can read it, or copies of memory it is given; met over its returns.

use crate::{
    domain::{const_set::ConstSet, offset::Offset, value::MAX_SET, wrapped::Wrapped},
    effects::memory::{ArgMemory, ArgStart, Len},
    sbpf::registers::Reg,
};
use imbl::OrdMap;
use std::collections::BTreeSet;

/// A partial store: what memory a function is given holds, as far as is known, in terms of its
/// registers on entry: where, and what. Each run of bytes is at an exact offset, and holds one
/// thing: the runs through one register and pointers are apart, and those going on from one
/// another are one (`insert_run`). (A store here is memory's contents, as in a program's state;
/// a store instruction changes it.) Persistent, as a function's state keeps one before every
/// instruction (see `interpret`).
pub type PartialStore = OrdMap<ArgMemory, Contents>;

/// What a run of a partial store holds.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Contents {
    /// Each `width` bytes (1, 2, 4 or 8) hold one of these constants (at most `MAX_SET`), each the
    /// value a load of that width reads: the run is of whole `width`-byte units.
    Constant { width: u8, values: ConstSet },
    /// 8 bytes, a word as its callers can read it (`Word`).
    Word(Word),
    /// What the same number of bytes from here held on entry.
    CopyOf(ArgStart),
}

/// An 8-byte word a function leaves in memory, as its callers can read it: one of `numbers`, read
/// unsigned, or what one of `given`'s registers holds on entry plus an offset, as an address a
/// function stores there may be one it allocated or one it was given. None of `numbers`: only
/// those. At most `MAX_SET` of `given`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Word {
    pub numbers: Option<Wrapped>,
    pub given: BTreeSet<(Reg, i64)>,
}

impl Word {
    /// One of `numbers`.
    pub fn numbers(numbers: Wrapped) -> Word {
        Word {
            numbers: Some(numbers),
            given: BTreeSet::new(),
        }
    }

    /// What `reg` holds on entry, plus `offset`.
    pub fn given(reg: Reg, offset: i64) -> Word {
        Word {
            numbers: None,
            given: [(reg, offset)].into(),
        }
    }

    /// What a word holding this or `other` holds: the smallest arc holding either's numbers, and
    /// either's registers; None past `MAX_SET` of those.
    pub fn either(&self, other: &Word) -> Option<Word> {
        let numbers = match (self.numbers, other.numbers) {
            (Some(a), Some(b)) => Some(a.hull(b)),
            (a, b) => a.or(b),
        };
        let given: BTreeSet<(Reg, i64)> = self.given.union(&other.given).copied().collect();
        (given.len() <= MAX_SET).then_some(Word { numbers, given })
    }

    /// The word a run of contents `c` holds, as one: a word's, or 8 bytes of one of constants.
    pub fn of_contents(c: &Contents) -> Option<Word> {
        match c {
            Contents::Word(word) => Some(word.clone()),
            Contents::Constant { width: 8, values } => {
                Wrapped::holding(values.iter().copied()).map(Word::numbers)
            }
            _ => None,
        }
    }
}

/// `runs` as a partial store (`insert_run`).
pub fn merged_runs(runs: impl IntoIterator<Item = (ArgMemory, Contents)>) -> PartialStore {
    let mut store = PartialStore::new();
    for (m, c) in runs {
        insert_run(&mut store, m, c);
    }
    store
}

/// Run `m` holding `c` added to `store`, where it overlaps no run: joined with the run before it
/// and the run after it through the same register and pointers, where it goes on from one, or the
/// other from it, holding the same constants, or copying on from the same memory. Runs of a length
/// taken from a register stay apart.
pub fn insert_run(store: &mut PartialStore, mut m: ArgMemory, mut c: Contents) {
    if let Some((&before, held)) = store.get_prev(&m)
        && let Some(joined) = going_on((before, held), (m, &c))
    {
        c = held.clone();
        store.remove(&before);
        m = joined;
    }
    if let Some((&after, held)) = store.get_next(&m)
        && let Some(joined) = going_on((m, &c), (after, held))
    {
        store.remove(&after);
        m = joined;
    }
    store.insert(m, c);
}

/// The run `last` and the run `next` as one, where `next` goes on from it.
pub(super) fn going_on(
    (last, last_contents): (ArgMemory, &Contents),
    (next, contents): (ArgMemory, &Contents),
) -> Option<ArgMemory> {
    let (Len::Fixed(last_len), Len::Fixed(len)) = (last.len, next.len) else {
        return None;
    };
    let end = last.offset.exact()?.checked_add(last_len)?;
    if (last.reg, last.pointers) != (next.reg, next.pointers) || next.offset.exact()? != end {
        return None;
    }
    let goes_on = match (last_contents, contents) {
        (Contents::Constant { .. }, Contents::Constant { .. }) => last_contents == contents,
        (Contents::CopyOf(a), Contents::CopyOf(b)) => {
            (a.reg, a.pointers) == (b.reg, b.pointers)
                && a.offset.checked_add(last_len) == Some(b.offset)
        }
        _ => false,
    };
    goes_on.then(|| ArgMemory {
        len: Len::Fixed(last_len + len),
        ..last
    })
}

/// The strongest partial store both `a` and `b` imply: on the bytes runs of both cover, constants at
/// the same alignment, one of either's (up to `MAX_SET`), a word either holds (`Word::either`), or
/// copies of the same memory at the same distance from it. A run of a length taken from a register meets only the same run.
pub fn met(a: &PartialStore, b: &PartialStore) -> PartialStore {
    if a.ptr_eq(b) || a == b {
        return a.clone();
    }
    let both = a.iter().flat_map(|(ma, ca)| {
        b.iter()
            .filter_map(move |(mb, cb)| overlap((*ma, ca), (*mb, cb)))
    });
    merged_runs(both.collect::<Vec<_>>())
}

/// What runs `a` and `b` both imply: see `met`.
pub(super) fn overlap(
    a: (ArgMemory, &Contents),
    b: (ArgMemory, &Contents),
) -> Option<(ArgMemory, Contents)> {
    if a == b {
        return Some((a.0, a.1.clone()));
    }
    let ((ma, ca), (mb, cb)) = (a, b);
    let (Len::Fixed(len_a), Len::Fixed(len_b)) = (ma.len, mb.len) else {
        return None;
    };
    let (start_a, start_b) = (ma.offset.exact()?, mb.offset.exact()?);
    if (ma.reg, ma.pointers) != (mb.reg, mb.pointers) {
        return None;
    }
    let lo = start_a.max(start_b);
    let end = start_a.checked_add(len_a)?.min(start_b.checked_add(len_b)?);
    let (contents, end) = match (ca, cb) {
        (
            Contents::Constant { width, values: x },
            Contents::Constant {
                width: other,
                values: y,
            },
        ) if width == other && (start_a - start_b) % i64::from(*width) == 0 => {
            let either: ConstSet = x | y;
            if either.len() > MAX_SET {
                return None;
            }
            let w = i64::from(*width);
            let constants = Contents::Constant {
                width: *width,
                values: either,
            };
            (constants, lo + (end - lo) / w * w)
        }
        (Contents::Word(_), _) | (_, Contents::Word(_)) => {
            // One word, where each run holds it whole.
            let word = |start: i64, len: i64| start <= lo && lo + 8 <= start + len;
            let aligned = |c: &Contents, start: i64| match c {
                Contents::Constant { .. } => (lo - start) % 8 == 0,
                _ => lo == start,
            };
            let whole = word(start_a, len_a) && word(start_b, len_b);
            (whole && aligned(ca, start_a) && aligned(cb, start_b)).then_some(())?;
            let either = Word::of_contents(ca)?.either(&Word::of_contents(cb)?)?;
            (Contents::Word(either), lo + 8)
        }
        (Contents::CopyOf(fa), Contents::CopyOf(fb))
            if (fa.reg, fa.pointers) == (fb.reg, fb.pointers)
                && fa.offset.checked_sub(start_a) == fb.offset.checked_sub(start_b) =>
        {
            let from = ArgStart {
                offset: fa.offset.checked_add(lo - start_a)?,
                ..*fa
            };
            (Contents::CopyOf(from), end)
        }
        _ => return None,
    };
    let memory = ArgMemory {
        offset: Offset::at(lo),
        len: Len::Fixed(end - lo),
        ..ma
    };
    (lo < end).then_some((memory, contents))
}
