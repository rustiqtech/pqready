//! What memory reached from a register holds, run by run (`Run`): constants, a word as callers can
//! read it, a copy of other memory, or memory it was compared with (`Held`). Runs are cut by
//! writes, joined where one goes on from another, and closed into argument memory where the
//! function returns. Only memory named as one holds runs (`Run::is_singular`); where memory may
//! have been written with what is not known is kept apart (`Overwritten`).

use crate::{
    domain::{
        facts::{Fact, entails},
        memory::{ArgMemory, ArgStart, Len},
        store::{Contents, Word},
        symbolic::{Affine, Base, Ident, Sym, Term},
        value::{MAX_SET, Value, part_of},
        zone::{Zone, hull},
    },
    lattice::{const_set::ConstSet, join::Merge, offset::Offset},
    sbpf::registers::Reg,
};
use smallvec::SmallVec;
use std::collections::BTreeSet;
use std::sync::Arc;

/// One of a function's runs of bytes in memory it is given (see `State::store`): `len` bytes, a
/// number, from `start`, an address, holding `held`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) start: Affine,
    pub(crate) len: Affine,
    pub(crate) held: Held,
}

/// What a run holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// Each `width` bytes (1, 2, 4 or 8) one of these constants, as a load of that width reads
    /// them; the run of whole `width`-byte units.
    Constant { width: u8, values: ConstSet },
    /// 8 bytes, a word as the function's callers can read it: one of some numbers, or what a
    /// register held on entry plus an offset (`store::Word`).
    Word(Word),
    /// What the bytes from this address held when loaded: on entry, where nothing the function
    /// may write reaches them (see `effects::summaries::settle`).
    Copy(Affine),
    /// Compared with the bytes from this address, byte for byte (see `State::compared`).
    Against(Affine),
}

impl Held {
    /// What a run holding this holds from `by` bytes on.
    pub(crate) fn moved(&self, by: Affine) -> Option<Held> {
        match self {
            Held::Constant { width, .. } => {
                let k = by.constant()?;
                (k % i64::from(*width) == 0).then(|| self.clone())
            }
            Held::Word(_) => (by.constant() == Some(0)).then(|| self.clone()),
            Held::Copy(from) => Some(Held::Copy(Affine::added(*from, by)?)),
            Held::Against(other) => Some(Held::Against(Affine::added(*other, by)?)),
        }
    }

    /// The word a run holding this holds, as one: a word's, or 8 bytes of one of constants.
    fn word(&self) -> Option<Word> {
        match self {
            Held::Word(word) => Some(word.clone()),
            Held::Constant { width: 8, values } => Word::of_constants(values),
            _ => None,
        }
    }

    /// What a run holding this on one path and `other` on another holds: the same; constants of
    /// one width, one of either's (up to `MAX_SET`); or a word either holds (`Word::either`), which,
    /// merged as `Merge::Widen` has it, must be this one's, so that a bound moving at a loop's
    /// head ends.
    pub(crate) fn joined(&self, other: &Held, how: Merge) -> Option<Held> {
        match (self, other) {
            (a, b) if a == b => Some(a.clone()),
            (Held::Word(_), _) | (_, Held::Word(_)) => {
                let mine = self.word()?;
                let either = mine.either(&other.word()?)?;
                (how == Merge::Join || either == mine).then_some(Held::Word(either))
            }
            (
                Held::Constant { width, values },
                Held::Constant {
                    width: theirs,
                    values: others,
                },
            ) if width == theirs => {
                let values: ConstSet = values | others;
                (values.len() <= MAX_SET).then_some(Held::Constant {
                    width: *width,
                    values,
                })
            }
            _ => None,
        }
    }

    /// Its addresses, for symbols to be checked.
    pub(crate) fn address(&self) -> Option<Affine> {
        match self {
            Held::Constant { .. } | Held::Word(_) => None,
            Held::Copy(a) | Held::Against(a) => Some(*a),
        }
    }
}

/// Where memory the function is given may have been written with what is not known, on some path
/// since entry (`Overwrite`): a load there reads what it was written with, of which nothing is
/// known, but where a load reads a value the state follows (as a write through another base whose
/// value is not known leaves it, `forget_write`); so memory not written over holds what it held
/// on entry as far as a load can tell, which a callee leaves its callers (`Word::kept`).
pub(crate) type Overwritten = Arc<BTreeSet<Overwrite>>;

/// Memory written with what is not known: through a base, or anywhere a register may reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Overwrite {
    Through(Base),
    Anywhere,
}

/// Where memory may have been written over on either of two paths: `a`'s and `b`'s, shared with
/// `a` where it holds `b`'s.
pub(crate) fn either_overwritten(a: &Overwritten, b: &Overwritten) -> Overwritten {
    if b.is_subset(a) {
        return a.clone();
    }
    Arc::new(a.union(b).copied().collect())
}

/// `set` with `w` added, shared with others where it is there already.
pub(crate) fn overwrite(set: &mut Overwritten, w: Overwrite) {
    if !set.contains(&w) {
        Arc::make_mut(set).insert(w);
    }
}

impl Run {
    /// Whether what it says is of one memory: it starts in memory a base names one of, and copies
    /// from such memory if it copies. Memory named among many is written by a store through the
    /// name only somewhere among them, so it holds nothing a store is known to have written.
    pub(crate) fn is_singular(&self) -> bool {
        self.start.base.is_singular() && self.held.address().is_none_or(|a| a.base.is_singular())
    }

    /// The symbols it names.
    pub(crate) fn named(&self) -> impl Iterator<Item = Sym> {
        [Some(self.start), Some(self.len), self.held.address()]
            .into_iter()
            .flatten()
            .filter_map(Affine::named)
    }

    /// This run, and `run` starting within it or at its end, as one, where `zone` proves so and
    /// `run` holds what goes on from what this run holds there: up to `run`'s end, or this run's
    /// where `run` ends within it. Where neither end is proven the further, this run is cut where
    /// `run` starts: a run says only what holds, so bytes it no longer covers are not known.
    pub(crate) fn joined(&self, run: &Run, zone: &Zone) -> Option<Run> {
        let into = Affine::subtracted(run.start, self.start)?;
        let within = into.base == Base::Zero
            && entails(zone, &Fact::less_eq(Affine::number(0), into, 0))
            && entails(zone, &Fact::less_eq(into, self.len, 0));
        if !within || self.held.moved(into)? != run.held {
            return None;
        }
        let end = Affine::added(into, run.len)?;
        if entails(zone, &Fact::less_eq(end, self.len, 0)) {
            return Some(self.clone());
        }
        (end.term != Term::Unknown).then(|| Run {
            len: end,
            ..self.clone()
        })
    }
}

/// Runs of bytes in memory a function is given: what it is known to hold, or to have compared.
/// Shared, as a function's state keeps them before every instruction and they are few.
pub(crate) type Runs = Arc<Vec<Run>>;

/// `run` added to `runs`, joined with a run it goes on from, and with one going on from it
/// (`Run::joined`, as `zone` proves), in whichever order they come, as unrolled stores and
/// comparisons may. Nothing where `runs` has it already: one whose length `zone` does not bound
/// is not proven to go on from itself.
pub(crate) fn insert_run(runs: &mut Vec<Run>, mut run: Run, zone: &Zone) {
    if runs.contains(&run) {
        return;
    }
    if let Some((i, joined)) = runs
        .iter()
        .enumerate()
        .find_map(|(i, r)| Some((i, r.joined(&run, zone)?)))
    {
        runs.remove(i);
        run = joined;
    }
    if let Some((i, joined)) = runs
        .iter()
        .enumerate()
        .find_map(|(i, r)| Some((i, run.joined(r, zone)?)))
    {
        runs.remove(i);
        run = joined;
    }
    runs.push(run);
}

/// The part of `run` from `from` bytes into it, `len` bytes, where `zone` proves it within the run;
/// of constants, the whole units; of a word's numbers, the whole word.
pub(crate) fn piece(zone: &Zone, run: &Run, from: Affine, len: Affine) -> Option<Run> {
    let len = match run.held {
        Held::Constant { width, .. } => {
            let w = i64::from(width);
            Affine::number(len.constant()? / w * w)
        }
        Held::Word(_) => (len.constant() == Some(8)).then_some(len)?,
        _ => len,
    };
    let end = Affine::added(from, len)?;
    let within = entails(zone, &Fact::less_eq(Affine::number(0), from, 0))
        && entails(zone, &Fact::less_eq(Affine::number(0), len, -1))
        && entails(zone, &Fact::less_eq(end, run.len, 0));
    within.then_some(())?;
    Some(Run {
        start: Affine::added(run.start, from)?,
        len,
        held: run.held.moved(from)?,
    })
}

/// `runs` once `size` bytes at address `at` are written (`size` None: from `at` up): every run
/// through another base gone, as its memory may be the same; and of those through `at`'s, the
/// bytes the write may cover, where `zone` does not prove them apart (`trimmed`).
pub(crate) fn forget_write(runs: &mut Runs, zone: &Zone, at: Affine, size: Option<i64>) {
    if runs.is_empty() {
        return;
    }
    let kept = runs
        .iter()
        .filter(|run| run.start.base == at.base)
        .flat_map(|run| trimmed(run, zone, at, size))
        .collect();
    *runs = Arc::new(kept);
}

/// What `run` keeps of what it says once `size` bytes at address `at` (`size` None: from `at` up)
/// are no longer what it says: all of it through another base, or where `zone` proves the bytes
/// apart; else the parts before and after them proven within it (`piece`).
pub(crate) fn trimmed(run: &Run, zone: &Zone, at: Affine, size: Option<i64>) -> SmallVec<[Run; 2]> {
    let mut kept = SmallVec::new();
    let into = (run.start.base == at.base)
        .then(|| Affine::subtracted(at, run.start))
        .flatten();
    let Some(into) = into else {
        if run.start.base != at.base {
            kept.push(run.clone());
        }
        return kept;
    };
    let below = size.is_some_and(|n| entails(zone, &Fact::less_eq(into, Affine::number(0), -n)));
    let above = entails(zone, &Fact::less_eq(run.len, into, 0));
    if below || above {
        kept.push(run.clone());
        return kept;
    }
    kept.extend(piece(zone, run, Affine::number(0), into));
    if let Some(after) = size.and_then(|n| into.plus(n)) {
        let rest = Affine::subtracted(run.len, after);
        kept.extend(rest.and_then(|rest| piece(zone, run, after, rest)));
    }
    kept
}

/// `runs` once the bytes from `lo` to `end` (None: no bound) past `base` may be written, as a
/// callee's effects say: as a store there forgets (`forget_write`), by the hull `zone` gives each
/// run.
pub(crate) fn forget_bytes(
    runs: &mut Runs,
    zone: &Zone,
    base: Base,
    (lo, end): (Option<i64>, Option<i64>),
) {
    if runs.is_empty() {
        return;
    }
    let kept: Vec<Run> = runs
        .iter()
        .filter(|run| {
            if run.start.base != base {
                return false;
            }
            let Some(from) = Affine::subtracted(run.start, Affine::of(base)) else {
                return false;
            };
            let (run_lo, _) = hull(zone, from);
            let (_, run_end) = Affine::added(from, run.len).map_or((None, None), |e| hull(zone, e));
            let after = end.zip(run_lo).is_some_and(|(e, l)| e <= l);
            let before = lo.zip(run_end).is_some_and(|(l, e)| e <= l);
            after || before
        })
        .cloned()
        .collect();
    *runs = Arc::new(kept);
}

/// What `runs` say `size` bytes at address `at` hold, within one run, as `zone` proves: constants,
/// of the unit they are in (`part_of`), a word's numbers, or bytes of a copy.
pub(crate) fn held_at(runs: &Runs, zone: &Zone, at: Affine, size: u8) -> Option<Value> {
    runs.iter().find_map(|run| {
        let into = Affine::subtracted(at, run.start)?;
        match &run.held {
            Held::Constant { width, values } => {
                let w = i64::from(*width);
                let within = into.constant()?.rem_euclid(w);
                let unit = into.plus(-within)?;
                piece(zone, run, unit, Affine::number(w))?;
                Some(Value::one_of(part_of(values, *width, within, size)?))
            }
            Held::Word(word) => {
                let whole = into.constant() == Some(0) && size == 8;
                whole.then_some(())?;
                // In the function's own terms: addresses from its registers on entry, its own
                // blocks.
                let entry = |a| Value::of(Ident::Affine(a));
                word.read(entry, Some, || Value::of(Ident::Loaded(at, size)))
            }
            Held::Copy(_) => match piece(zone, run, into, Affine::number(i64::from(size)))?.held {
                Held::Copy(from) => Some(Value::of(Ident::Loaded(from, size))),
                _ => None,
            },
            Held::Against(_) => None,
        }
    })
}

/// What a run holds where `size` bytes holding `v` are stored: one of a set of constants, cut to
/// them (`Value::truncated`); of a value loaded from as many bytes, what memory reached from a
/// register held; or, a word, as callers can read it (`Word::of`).
pub(crate) fn held_by(v: &Value, size: u8) -> Option<Held> {
    match (&v.truncated(size).consts, v.ident) {
        (Some(set), _) => Some(Held::Constant {
            width: size,
            values: set.clone(),
        }),
        (_, Some(Ident::Loaded(from, n))) if n == size && matches!(from.base, Base::Arg { .. }) => {
            Some(Held::Copy(from))
        }
        _ if size == 8 => Word::of(v).map(Held::Word),
        _ => None,
    }
}

/// What a run holding `held` leaves the function's callers (`Contents`): constants, a word, or a
/// copy of memory a register reaches; nothing of memory it was compared with.
pub(crate) fn contents(held: Held) -> Option<Contents> {
    match held {
        Held::Constant { width, values } => Some(Contents::Constant { width, values }),
        Held::Word(word) => Some(Contents::Word(word)),
        Held::Copy(from) => Some(Contents::CopyOf(arg_start(from)?)),
        Held::Against(_) => None,
    }
}

/// What a function's runs in `runs` close to on return, in its own terms: each from a known offset
/// of memory reached from a register, of its most general length the zone proves: taken from a
/// register on entry where the run covers it (a length below zero being no bytes); else fixed;
/// else the least the zone proves. A run of constants holds whole units, which a register's
/// length need not be, so its length is fixed, by whole units.
pub(crate) fn closed_runs(runs: &Runs, zone: &Zone) -> Vec<(ArgMemory, Held)> {
    runs.iter()
        .filter_map(|run| {
            let Base::Arg { reg, pointers } = run.start.base else {
                return None;
            };
            if run.start.term != Term::None {
                return None;
            }
            let unit = match run.held {
                Held::Constant { width, .. } => Some(i64::from(width)),
                Held::Word(_) => Some(8),
                _ => None,
            };
            let whole = |n: i64| unit.map_or(n, |w| n / w * w);
            let register = unit
                .is_none()
                .then(|| {
                    Reg::inputs().find(|&r| {
                        entails(zone, &Fact::less_eq(Affine::of(Base::entry(r)), run.len, 0))
                    })
                })
                .flatten();
            let len = match (register, run.len.constant()) {
                (Some(r), _) => Len::Reg(r),
                (None, Some(n)) => Len::Fixed(whole(n)),
                (None, None) => Len::Fixed(whole(hull(zone, run.len).0?)),
            };
            if matches!(len, Len::Fixed(n) if n <= 0) {
                return None;
            }
            let memory = ArgMemory {
                reg,
                pointers,
                offset: Offset::at(run.start.k),
                len,
            };
            Some((memory, run.held.clone()))
        })
        .collect()
}

/// The start of memory reached from a register at a known offset, as a partial store names it.
pub(crate) fn arg_start(a: Affine) -> Option<ArgStart> {
    match (a.base, a.term) {
        (Base::Arg { reg, pointers }, Term::None) => Some(ArgStart {
            reg,
            pointers,
            offset: a.k,
        }),
        _ => None,
    }
}
