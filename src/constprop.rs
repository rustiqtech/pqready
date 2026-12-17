//! Constant propagation over the control-flow graph, within and across
//! functions, to resolve the selector argument (r1) of curve and BN254
//! syscalls.
//!
//! Each register holds one of: a small set of known constants, "the value this
//! register had on entry to the current function", or unknown. Within a
//! function, values are propagated forward to a fixpoint, merging at joins
//! (set union; anything else becomes unknown). Across functions, a parameter's
//! possible values are the union of the values passed at every direct call
//! site, iterated to a fixpoint.
//!
//! Soundness assumptions, stated rather than hidden:
//! - Functions that may be entered other than by a direct call (the entry
//!   point, exported symbols, functions whose address is taken) are roots:
//!   their parameters are unknown. If address-taken functions are missed,
//!   their selector sets may be incomplete; `indirect_calls` flags programs
//!   where that could matter.
//! - A selector is reported as known only if every path that reaches the
//!   syscall yields a constant; otherwise the site counts as unknown.

use crate::{
    blocks,
    callgraph::{self, CallGraph},
    effects::{
        self, ArgMemory, ArgStart, Contents, Effects, Exit, Len, Memory, MustEffect, PartialStore,
        ResultAt, Returns,
    },
    join::Merge,
    loops,
    offset::Offset,
    pointers::Pointers,
    registers::{R0, R1, R10, Reg, Regs},
    sbpf::{self, Call, Calls, Code, Instr, Stops},
    symbolic::{Affine, Base, Def, Ident, Loc, Sym, Term, Var},
    zone::Zone,
};
use imbl::{OrdMap, ordmap::DiffItem};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// Larger constant sets collapse to unknown.
pub const MAX_SET: usize = 16;

pub type ConstSet = BTreeSet<i64>;

/// An address the function can name.
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Place {
    /// Address in the function's own stack frame.
    Frame(Offset),
    /// Address `offset` bytes on from where register `reg` points on entry to the function, after
    /// following `pointers`.
    Arg {
        reg: Reg,
        pointers: Pointers,
        offset: Offset,
    },
}

impl fmt::Debug for Place {
    /// `Frame(-8)`; `Arg(r2, 8)`, 8 bytes into r2's memory; `Arg(r2[0], 8)`, 8 bytes on from the
    /// pointer at the start of r2's memory.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Place::Frame(o) => write!(f, "Frame({o:?})"),
            Place::Arg {
                reg,
                pointers,
                offset,
            } => {
                write!(f, "Arg({reg:?}")?;
                for at in pointers.as_slice() {
                    write!(f, "[{at}]")?;
                }
                write!(f, ", {offset:?})")
            }
        }
    }
}

impl Place {
    /// Address `offset` bytes into the memory register `reg` points to on entry.
    #[cfg(test)]
    pub const fn arg(reg: Reg, offset: Offset) -> Place {
        Place::Arg {
            reg,
            pointers: Pointers::NONE,
            offset,
        }
    }

    /// The offset past the base.
    const fn base_offset(self) -> Offset {
        match self {
            Place::Frame(o) | Place::Arg { offset: o, .. } => o,
        }
    }

    /// The same base, `delta` bytes further.
    pub fn offset(self, delta: i64) -> Place {
        match self {
            Place::Frame(o) => Place::Frame(o + delta),
            Place::Arg {
                reg,
                pointers,
                offset,
            } => Place::Arg {
                reg,
                pointers,
                offset: offset + delta,
            },
        }
    }

    /// The offset past the base, if known.
    #[inline]
    pub const fn offset_at(self) -> Option<i64> {
        self.base_offset().exact()
    }

    /// Whether the offset is known.
    #[inline]
    pub const fn has_known_offset(self) -> bool {
        self.offset_at().is_some()
    }

    /// The frame offset, if this is a place in the frame at a known offset.
    #[inline]
    pub const fn frame_at(self) -> Option<i64> {
        match self {
            Place::Frame(o) => o.exact(),
            Place::Arg { .. } => None,
        }
    }

    /// Whether both are in the same memory: the frame, or the memory reached from the same
    /// register by the same pointers.
    fn same_base(self, other: Place) -> bool {
        match (self, other) {
            (Place::Frame(_), Place::Frame(_)) => true,
            (
                Place::Arg {
                    reg: r,
                    pointers: p,
                    ..
                },
                Place::Arg {
                    reg: s,
                    pointers: q,
                    ..
                },
            ) => (r, p) == (s, q),
            _ => false,
        }
    }

    /// How many bytes this place is past `start`: the same base, and both offsets known.
    pub fn distance_from(self, start: Place) -> Option<i64> {
        let (k, s) = (self.offset_at()?, start.offset_at()?);
        self.same_base(start).then(|| k - s)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Val {
    #[default]
    Unknown,
    Consts(ConstSet),
    /// An address in memory reached from a register on entry to the current function: where it
    /// points, or after following pointers (see `Pointers`), plus an offset.
    Entry(Reg, Pointers, Offset),
    /// An address in the function's own stack frame: r10 on entry, plus an offset.
    Stack(Offset),
    /// The value read from this place: 1, 2, 4 or 8 bytes.
    Loaded(Place, u8),
}

impl Val {
    /// The place this value points to, when it is used as an address.
    pub fn place(&self) -> Option<Place> {
        match self {
            Val::Stack(o) => Some(Place::Frame(*o)),
            Val::Entry(reg, pointers, offset) => Some(Place::Arg {
                reg: *reg,
                pointers: *pointers,
                offset: *offset,
            }),
            // A pointer read from a known offset of memory reached from a register: one pointer
            // more to follow, where the path allows.
            Val::Loaded(
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                8,
            ) => Some(Place::Arg {
                reg: *reg,
                pointers: pointers.then(offset.exact()?)?,
                offset: Offset::ZERO,
            }),
            _ => None,
        }
    }

    /// The frame offset, if this is a stack address at a known offset.
    #[inline]
    pub const fn stack_at(&self) -> Option<i64> {
        match self {
            Val::Stack(o) => o.exact(),
            _ => None,
        }
    }

    pub fn single(&self) -> Option<i64> {
        match self {
            Val::Consts(s) if s.len() == 1 => s.first().copied(),
            _ => None,
        }
    }
}

fn consts(c: i64) -> Val {
    Val::Consts(ConstSet::from([c]))
}

/// The known 8-byte slots of a function's own stack frame, closed (`Value::closed`): frame offset
/// and value. Persistent, so that keeping a copy at every call shares what the copies have in
/// common.
pub type Slots = OrdMap<i64, Val>;

/// What a location holds, as a function's state follows it: which value it is (`symbolic::Ident`),
/// where known, and the constants it may be, where they are few (`MAX_SET`), or else those it is
/// not (`excluded`), as a call's result is where it is none of its cases' (`called`); and, for a
/// value an exclusive or and an or of values compute, the values equal where it is zero
/// (`equal_when_zero`), as an unrolled comparison tests them. A zone bounds the numbers identities
/// name (`zone::Zone`); what the rules see of a value is its closed form, a `Val`
/// (`Value::closed`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Value {
    ident: Option<Ident>,
    consts: Option<ConstSet>,
    excluded: Option<ConstSet>,
    equal_when_zero: Equalities,
}

/// Pairs of values, each equal to the other where a value is zero (`Value::equal_when_zero`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Equalities(Option<Arc<[(Ident, Ident)]>>);

impl Equalities {
    fn iter(&self) -> impl Iterator<Item = &(Ident, Ident)> {
        self.0.iter().flat_map(|pairs| pairs.iter())
    }

    fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl FromIterator<(Ident, Ident)> for Equalities {
    fn from_iter<I: IntoIterator<Item = (Ident, Ident)>>(pairs: I) -> Equalities {
        let pairs: Vec<(Ident, Ident)> = pairs.into_iter().collect();
        Equalities((!pairs.is_empty()).then(|| pairs.into()))
    }
}

impl Value {
    /// The constant `k`.
    fn number(k: i64) -> Value {
        Value {
            ident: Some(Ident::Affine(Affine::number(k))),
            consts: Some(ConstSet::from([k])),
            ..Value::default()
        }
    }

    /// The value with identity `ident`: a constant where it is one; else no constants known.
    fn of(ident: Ident) -> Value {
        match ident {
            Ident::Affine(a) if let Some(k) = a.constant() => Value::number(k),
            _ => Value {
                ident: Some(ident),
                ..Value::default()
            },
        }
    }

    /// One of the constants `set`, which value not known beyond that unless it is one.
    fn one_of(set: ConstSet) -> Value {
        Value {
            ident: (set.len() == 1)
                .then(|| set.first().map(|&k| Ident::Affine(Affine::number(k))))
                .flatten(),
            consts: Some(set),
            ..Value::default()
        }
    }

    /// What a load of `width` bytes reads where this value is stored in them: the low `width`
    /// bytes, its constants cut to them, and its identity where it fits, as a value loaded from as
    /// many bytes or fewer does.
    fn truncated(&self, width: u8) -> Value {
        if width >= 8 {
            return self.clone();
        }
        let fits = matches!(self.ident, Some(Ident::Loaded(_, n)) if n <= width);
        let consts = self.consts.as_ref().map(|set| fitting(set, width));
        match (fits, consts) {
            (true, consts) => Value {
                ident: self.ident,
                consts,
                ..Value::default()
            },
            (false, Some(set)) => Value::one_of(set),
            (false, None) => Value::default(),
        }
    }

    /// The symbols it names: its identity's, and those of the values equal where it is zero.
    fn named(&self) -> impl Iterator<Item = Sym> + '_ {
        let pairs = self.equal_when_zero.iter().flat_map(|&(a, b)| [a, b]);
        self.ident.into_iter().chain(pairs).filter_map(Ident::named)
    }

    /// Its identity, where it is an affine form.
    fn affine(&self) -> Option<Affine> {
        match self.ident {
            Some(Ident::Affine(a)) => Some(a),
            _ => None,
        }
    }

    /// The address this value is, used as one (`Ident::as_address`).
    fn address(&self) -> Option<Affine> {
        self.ident?.as_address()
    }

    /// Whether anything is known of it.
    fn is_known(&self) -> bool {
        self.ident.is_some() || self.consts.is_some() || self.excluded.is_some()
    }

    /// This value plus `k`.
    fn plus(&self, k: i64) -> Value {
        if k == 0 {
            return self.clone();
        }
        Value {
            ident: self
                .affine()
                .and_then(|a| a.plus(k))
                .map(Ident::Affine)
                .or_else(|| self.address().and_then(|a| a.plus(k)).map(Ident::Affine)),
            consts: self
                .consts
                .as_ref()
                .map(|set| set.iter().map(|&c| c.wrapping_add(k)).collect()),
            ..Value::default()
        }
    }

    /// What the rules see of this value (`Val`), its offsets bounded by `zone`: its constants; an
    /// address in the frame, or in memory reached from a register on entry; or a value loaded from
    /// a place.
    fn closed(&self, zone: &Zone) -> Val {
        if let Some(c) = &self.consts {
            return Val::Consts(c.clone());
        }
        match self.ident {
            Some(Ident::Affine(a)) => match a.base {
                Base::Frame => Val::Stack(offset_in(a, zone)),
                Base::Arg { reg, pointers } => Val::Entry(reg, pointers, offset_in(a, zone)),
                Base::Zero if a.term == Term::None => consts(a.k),
                _ => Val::Unknown,
            },
            Some(Ident::Loaded(a, size)) => {
                place_in(a, zone).map_or(Val::Unknown, |p| Val::Loaded(p, size))
            }
            None => Val::Unknown,
        }
    }
}

/// The least and greatest number `a` may be past its base, as `zone` bounds its term.
fn bounds_past_base(a: Affine, zone: &Zone) -> (Option<i64>, Option<i64>) {
    let Some((x, y, k)) = Affine::difference(a.past_base(), Affine::number(0)) else {
        return (None, None);
    };
    let add = |b: Option<i64>| b.and_then(|b| k.checked_add(b));
    let sub = |b: Option<i64>| b.and_then(|b| k.checked_sub(b));
    match (x, y) {
        (Var::Zero, Var::Zero) => (Some(k), Some(k)),
        (x, Var::Zero) => (sub(zone.bound(Var::Zero, x)), add(zone.bound(x, Var::Zero))),
        (Var::Zero, y) => (sub(zone.bound(y, Var::Zero)), add(zone.bound(Var::Zero, y))),
        _ => (None, None),
    }
}

/// The offset `a` is past its base, as far as `zone` bounds its term.
fn offset_in(a: Affine, zone: &Zone) -> Offset {
    match a.term {
        Term::None => Offset::at(a.k),
        _ => {
            let (lo, hi) = bounds_past_base(a, zone);
            Offset::between(lo, hi).unwrap_or(Offset::ANY)
        }
    }
}

/// The place address `a` is, as far as `zone` bounds it: none for a constant address.
fn place_in(a: Affine, zone: &Zone) -> Option<Place> {
    let offset = offset_in(a, zone);
    match a.base {
        Base::Frame => Some(Place::Frame(offset)),
        Base::Arg { reg, pointers } => Some(Place::Arg {
            reg,
            pointers,
            offset,
        }),
        Base::Zero => None,
    }
}

/// `a + b`: constants pairwise (unknown past `MAX_SET`); identities as affine forms add
/// (`Affine::added`); an address and a number not affine, the address plus a number not known, as
/// an index into its memory; a number and a pointer read from memory, an address behind it.
fn added(a: &Value, b: &Value) -> Value {
    let consts = match (&a.consts, &b.consts) {
        (Some(x), Some(y)) if x.len() * y.len() <= MAX_SET => Some(
            x.iter()
                .flat_map(|&p| y.iter().map(move |&q| p.wrapping_add(q)))
                .collect(),
        ),
        _ => None,
    };
    let ident = match (a.affine(), b.affine()) {
        (Some(x), Some(y)) => Affine::added(x, y),
        (Some(x), None) | (None, Some(x)) => {
            let other = if a.affine().is_some() { b } else { a };
            if x.base != Base::Zero {
                Some(Affine {
                    term: Term::Unknown,
                    k: 0,
                    ..x
                })
            } else {
                other.address().and_then(|p| Affine::added(p, x))
            }
        }
        (None, None) => None,
    };
    Value {
        ident: ident.map(Ident::Affine),
        consts,
        ..Value::default()
    }
}

/// What two paths' values `a` and `b`, joined, are not, where their constants joined (`consts`)
/// are not known: what each is not, by its exclusions, or as it is none but its constants.
fn joined_excluded(a: &Value, b: &Value, consts: &Option<ConstSet>) -> Option<ConstSet> {
    if consts.is_some() {
        return None;
    }
    let set = match ((&a.excluded, &a.consts), (&b.excluded, &b.consts)) {
        ((Some(x), _), (Some(y), _)) => x & y,
        ((Some(x), _), (None, Some(c))) | ((None, Some(c)), (Some(x), _)) => x - c,
        _ => return None,
    };
    Some(set).filter(|set| !set.is_empty())
}

/// The constants in `set` cut to their low `width` bytes, as a load of that many bytes reads them
/// (zero-extended).
fn fitting(set: &ConstSet, width: u8) -> ConstSet {
    match width {
        8.. => set.clone(),
        w => set.iter().map(|&c| c & ((1_i64 << (8 * w)) - 1)).collect(),
    }
}

/// The constants a load of `size` bytes reads `from` bytes into `width` bytes each holding one of
/// `set`, little-endian: none past them.
fn part_of(set: &ConstSet, width: u8, from: i64, size: u8) -> Option<ConstSet> {
    let fits = from >= 0 && from + i64::from(size) <= i64::from(width);
    fits.then(|| fitting(&set.iter().map(|&c| c >> (8 * from)).collect(), size))
}

/// One of a function's runs of bytes in memory it is given (see `State::store`): `len` bytes, a
/// number, from `start`, an address, holding `held`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Run {
    start: Affine,
    len: Affine,
    held: Held,
}

/// What a run holds.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Held {
    /// Each `width` bytes (1, 2, 4 or 8) one of these constants, as a load of that width reads
    /// them; the run of whole `width`-byte units.
    Constant { width: u8, values: ConstSet },
    /// What the bytes from this address held when loaded: on entry, where the function does not
    /// write them (`effects::settle`).
    Copy(Affine),
    /// Compared with the bytes from this address, byte for byte (see `State::compared`).
    Against(Affine),
}

impl Held {
    /// What a run holding this holds from `by` bytes on.
    fn moved(&self, by: Affine) -> Option<Held> {
        match self {
            Held::Constant { width, .. } => {
                let k = by.constant()?;
                (k % i64::from(*width) == 0).then(|| self.clone())
            }
            Held::Copy(from) => Some(Held::Copy(Affine::added(*from, by)?)),
            Held::Against(other) => Some(Held::Against(Affine::added(*other, by)?)),
        }
    }

    /// What a run holding this on one path and `other` on another holds: the same; or constants of
    /// one width, one of either's (up to `MAX_SET`).
    fn joined(&self, other: &Held) -> Option<Held> {
        match (self, other) {
            (a, b) if a == b => Some(a.clone()),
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
    fn address(&self) -> Option<Affine> {
        match self {
            Held::Constant { .. } => None,
            Held::Copy(a) | Held::Against(a) => Some(*a),
        }
    }
}

impl Run {
    /// The symbols it names.
    fn named(&self) -> impl Iterator<Item = Sym> {
        [Some(self.start), Some(self.len), self.held.address()]
            .into_iter()
            .flatten()
            .filter_map(Affine::named)
    }

    /// This run, and `run` starting within it or at its end, as one, where `zone` proves so and
    /// `run` holds what goes on from what this run holds there: up to `run`'s end, or this run's
    /// where `run` ends within it. Where neither end is proven the further, this run is cut where
    /// `run` starts: a run says only what holds, so bytes it no longer covers are not known.
    fn joined(&self, run: &Run, zone: &Zone) -> Option<Run> {
        let into = Affine::subtracted(run.start, self.start)?;
        let within = into.base == Base::Zero
            && proves(zone, Affine::number(0), into, 0)
            && proves(zone, into, self.len, 0);
        if !within || self.held.moved(into)? != run.held {
            return None;
        }
        let end = Affine::added(into, run.len)?;
        if proves(zone, end, self.len, 0) {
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
type Runs = Arc<Vec<Run>>;

/// `a - b ≤ c`, for numbers or addresses from one base, as `zone` bounds them.
fn proves(zone: &Zone, a: Affine, b: Affine, c: i64) -> bool {
    let Some((x, y, k)) = Affine::difference(a, b) else {
        return false;
    };
    let Some(c) = c.checked_sub(k) else {
        return false;
    };
    match (x, y) {
        (Var::Zero, Var::Zero) => c >= 0,
        (x, y) => zone.proves(x, y, c),
    }
}

/// The lowest and highest number `a` may be, as `zone` bounds it.
fn hull(zone: &Zone, a: Affine) -> (Option<i64>, Option<i64>) {
    if a.base != Base::Zero {
        return (None, None);
    }
    bounds_past_base(a, zone)
}

/// `run` added to `runs`, joined with a run it goes on from, and with one going on from it
/// (`Run::joined`, as `zone` proves), in whichever order they come, as unrolled stores and
/// comparisons may.
fn insert_run(runs: &mut Vec<Run>, mut run: Run, zone: &Zone) {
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
/// of constants, the whole units.
fn piece(zone: &Zone, run: &Run, from: Affine, len: Affine) -> Option<Run> {
    let len = match run.held {
        Held::Constant { width, .. } => {
            let w = i64::from(width);
            Affine::number(len.constant()? / w * w)
        }
        _ => len,
    };
    let end = Affine::added(from, len)?;
    let within = proves(zone, Affine::number(0), from, 0)
        && proves(zone, Affine::number(0), len, -1)
        && proves(zone, end, run.len, 0);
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
fn forget_write(runs: &mut Runs, zone: &Zone, at: Affine, size: Option<i64>) {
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
fn trimmed(run: &Run, zone: &Zone, at: Affine, size: Option<i64>) -> SmallVec<[Run; 2]> {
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
    let below = size.is_some_and(|n| proves(zone, into, Affine::number(0), -n));
    let above = proves(zone, run.len, into, 0);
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
fn forget_bytes(runs: &mut Runs, zone: &Zone, base: Base, (lo, end): (Option<i64>, Option<i64>)) {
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
/// of the unit they are in (`part_of`), or bytes of a copy.
fn held_at(runs: &Runs, zone: &Zone, at: Affine, size: u8) -> Option<Value> {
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
            Held::Copy(_) => match piece(zone, run, into, Affine::number(i64::from(size)))?.held {
                Held::Copy(from) => Some(Value::of(Ident::Loaded(from, size))),
                _ => None,
            },
            Held::Against(_) => None,
        }
    })
}

/// What a run holds where `size` bytes holding `v` are stored: one of a set of constants, cut to
/// them (`Value::truncated`), or, of a value loaded from as many bytes, what memory reached from a
/// register held.
fn held_by(v: &Value, size: u8) -> Option<Held> {
    match (&v.truncated(size).consts, v.ident) {
        (Some(set), _) => Some(Held::Constant {
            width: size,
            values: set.clone(),
        }),
        (_, Some(Ident::Loaded(from, n))) if n == size && matches!(from.base, Base::Arg { .. }) => {
            Some(Held::Copy(from))
        }
        _ => None,
    }
}

/// The abstract state before an instruction: what each register and known frame slot holds
/// (`Value`); runs of bytes in memory the function is given, what it holds as far as is
/// known (`store`), which loads read and the function returns with, closed
/// (`State::exit`), and those it has compared on every path here (`compared`); and how
/// the numbers identities name compare (`zone`).
///
/// A write through one base forgets every run through another (`forget_write`), as the bases may
/// be one memory; what an equality proves is no write, and keeps them (`State::learn`), so the
/// store's runs may be through several bases, each saying what its memory holds.
#[derive(Clone, Debug, PartialEq)]
struct State {
    regs: Regs<Value>,
    frame: Frame,
    store: Runs,
    compared: Runs,
    zone: Zone,
}

/// Whether `ident` names one value: not an address or a value loaded from one at an offset not
/// known (`Term::Unknown`), which may be any of many.
fn names_one(ident: Ident) -> bool {
    match ident {
        Ident::Affine(a) | Ident::Loaded(a, _) => a.term != Term::Unknown,
    }
}

/// Bytes of a function's own stack frame, from frame offset `offset`, as a load or store of `width`
/// bytes (1, 2, 4 or 8) names them: what a frame slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Slot {
    offset: i64,
    width: u8,
}

/// What the known slots of a function's own frame hold, none overlapping another.
type Frame = OrdMap<Slot, Value>;

/// The slot of `width` bytes at frame address `a`, where its offset is known.
fn slot_at(a: Affine, width: u8) -> Option<Slot> {
    match a {
        Affine {
            base: Base::Frame,
            term: Term::None,
            k,
        } => Some(Slot { offset: k, width }),
        _ => None,
    }
}

/// Two paths' affine identities of one location, joined (`State::merge`): the identity after the
/// join, written with a symbol, and the one on each path.
struct JoinedAffine {
    at_join: Affine,
    on_paths: [Affine; 2],
}

/// What a run's length is read against at a join: the number a location holds (`len - L`), or
/// where the run ends, an address (`start + len - L`).
#[derive(Clone, Copy)]
enum Against {
    Number,
    End,
}

/// A run from `start` with lengths `lens` on two paths into a join, whose bounds are `zones`, as
/// one length (None on a path without the run): the same; the shorter where both are constants;
/// or, where on each path it is one of the joined affines (`joined_affines`) plus one constant,
/// read as a number or as where the run ends (`Against`), that affine after the join plus the
/// constant. Failing that, where on each path it is such an affine plus at least some constant,
/// the lesser: a run says only what holds. A path without the run counts where its length
/// would be exactly zero, as what a loop has copied before its first round; or where the run's
/// length on the other path, in terms both share, is no more than zero on this one, as a copy of a
/// length no more than zero copies nothing.
fn joined_len(
    start: Affine,
    lens: [Option<Affine>; 2],
    joined_affines: &[JoinedAffine],
    zones: [&Zone; 2],
) -> Option<Affine> {
    match lens {
        [Some(a), Some(b)] => {
            if a == b && !b.is_earlier() {
                return Some(a);
            }
            if let (Some(x), Some(y)) = (a.constant(), b.constant()) {
                return Some(Affine::number(x.min(y)));
            }
        }
        [Some(len), None] | [None, Some(len)] => {
            let without = usize::from(lens[0].is_some());
            if !len.is_earlier() && proves(zones[without], len, Affine::number(0), 0) {
                return Some(len);
            }
        }
        [None, None] => return None,
    }
    let read = |joined: &JoinedAffine, against: Against, bounded: bool| -> Option<Affine> {
        let mut least: Option<i64> = None;
        for path in 0..2 {
            let len = lens[path].unwrap_or(Affine::number(0));
            let from = match against {
                Against::Number => len,
                Against::End => Affine::added(start, len)?,
            };
            let past = Affine::subtracted(from, joined.on_paths[path])?;
            if past.base != Base::Zero {
                return None;
            }
            let c = match past.constant() {
                Some(c) => c,
                None if bounded && lens[path].is_some() => hull(zones[path], past).0?,
                None => return None,
            };
            if !bounded && least.is_some_and(|l| l != c) {
                return None;
            }
            least = Some(least.map_or(c, |l| l.min(c)));
        }
        let to = joined.at_join.plus(least?)?;
        let len = match against {
            Against::Number => to,
            Against::End => Affine::subtracted(to, start)?,
        };
        let usable = len.base == Base::Zero && len.term != Term::Unknown;
        (usable && len.constant().is_none_or(|n| n > 0)).then_some(len)
    };
    [false, true].into_iter().find_map(|bounded| {
        joined_affines.iter().find_map(|joined| {
            [Against::Number, Against::End]
                .into_iter()
                .find_map(|against| read(joined, against, bounded))
        })
    })
}

/// Two paths' runs into a join, as one (`joined_len`): those starting at the same address and
/// holding the same, or constants of one width, one of either's (`Held::joined`); or on one path
/// only where its length there would be zero. At a loop's head (`Merge::Widen`), a run the head
/// already holds keeps its length or goes, so that the rounds end.
fn joined_runs(
    runs: [&Runs; 2],
    joined_affines: &[JoinedAffine],
    zones: [&Zone; 2],
    how: Merge,
) -> Runs {
    let [mine, theirs] = runs;
    if Arc::ptr_eq(mine, theirs) {
        return mine.clone();
    }
    let mut joined = Vec::new();
    let mut matched = vec![false; theirs.len()];
    for run in mine.iter() {
        // `mine` names no symbol from the visit before, so neither does a run holding the same.
        let other = theirs.iter().enumerate().find_map(|(i, r)| {
            let held = (r.start == run.start)
                .then(|| run.held.joined(&r.held))
                .flatten()?;
            Some((i, held))
        });
        if let Some((i, _)) = other {
            matched[i] = true;
        }
        let lens = [Some(run.len), other.as_ref().map(|&(i, _)| theirs[i].len)];
        let len = joined_len(run.start, lens, joined_affines, zones);
        let len = len.filter(|&len| how == Merge::Join || len == run.len);
        let held = other.map_or_else(|| run.held.clone(), |(_, held)| held);
        joined.extend(len.map(|len| Run {
            start: run.start,
            len,
            held,
        }));
    }
    for (run, _) in theirs.iter().zip(matched).filter(|(_, m)| !m) {
        let fresh = !run.start.is_earlier() && run.held.address().is_none_or(|a| !a.is_earlier());
        let len =
            fresh.then(|| joined_len(run.start, [None, Some(run.len)], joined_affines, zones));
        if let Some(Some(len)) = len {
            joined.push(Run { len, ..run.clone() });
        }
    }
    Arc::new(joined)
}

/// Whether `v` is a value an instruction computed of which `zone` knows nothing: joined with
/// another, the symbol would be bounded by nothing on that path, so nothing at the join.
fn unbounded_computed(v: Affine, zone: &Zone) -> bool {
    v.named()
        .is_some_and(|s| s.is_computed() && !zone.bounds_any(|w| w.sym() == Some(s)))
}

/// `n / d` where `d` divides `n` exactly; none for 0, or where the quotient overflows (`i64::MIN`
/// by -1).
fn exact_quotient(n: i64, d: i64) -> Option<i64> {
    (n.checked_rem(d)? == 0).then(|| n.checked_div(d)).flatten()
}

/// `offsets`, a location's value past its base on two paths, as `factor` times `from`'s plus a
/// constant on both, where they are: from the symbols they name, or, both constants on both paths,
/// from how much each moves.
fn derived(offsets: [Affine; 2], from: [Affine; 2]) -> Option<(i64, i64)> {
    let on = |o: Affine, f: Affine| match (o.term, f.term) {
        (Term::Sym(s, b), Term::Sym(t, a)) if s == t => {
            let factor = exact_quotient(b, a)?;
            Some(Some((factor, o.k.checked_sub(factor.checked_mul(f.k)?)?)))
        }
        (Term::None, Term::None) => Some(None),
        _ => None,
    };
    let fits = |(factor, c): (i64, i64), o: Affine, f: Affine| {
        factor.checked_mul(f.k).and_then(|m| m.checked_add(c)) == Some(o.k)
    };
    let found = match (on(offsets[0], from[0])?, on(offsets[1], from[1])?) {
        (Some(a), Some(b)) => (a == b).then_some(a)?,
        (Some(a), None) => fits(a, offsets[1], from[1]).then_some(a)?,
        (None, Some(b)) => fits(b, offsets[0], from[0]).then_some(b)?,
        (None, None) => {
            let moved = from[1].k.checked_sub(from[0].k)?;
            let by = offsets[1].k.checked_sub(offsets[0].k)?;
            let factor = exact_quotient(by, moved)?;
            (
                factor,
                offsets[0].k.checked_sub(factor.checked_mul(from[0].k)?)?,
            )
        }
    };
    (found.0 != 0).then_some(found)
}

impl State {
    /// The value in the 8-byte frame slot at address `a`, if it is one at a known offset.
    fn slot(&self, a: Affine) -> Option<&Value> {
        self.frame.get(&slot_at(a, 8)?)
    }

    /// What the frame says `size` bytes at address `a` hold: the slot of that width there, such
    /// as a spilled register, or the constants of the part of a slot they are in (`part_of`).
    fn in_frame(&self, a: Affine, size: u8) -> Option<Value> {
        let at = slot_at(a, size)?;
        if let Some(v) = self.frame.get(&at) {
            return Some(v.clone());
        }
        let below = Slot {
            width: u8::MAX,
            ..at
        };
        let (slot, v) = self.frame.range(..=below).next_back()?;
        let set = part_of(
            v.consts.as_ref()?,
            slot.width,
            at.offset - slot.offset,
            size,
        )?;
        Some(Value::one_of(set))
    }

    /// A load of `size` bytes at address `a`: what is known to be there, in the frame
    /// (`in_frame`), or in a run (`held_at`); or else the value loaded from there.
    fn load(&self, a: Affine, size: u8) -> Value {
        let known = match a.base {
            Base::Frame => self.in_frame(a, size),
            Base::Arg { .. } => held_at(&self.store, &self.zone, a, size),
            _ => None,
        };
        known.unwrap_or_else(|| Value::of(Ident::Loaded(a, size)))
    }

    /// A store of `size` bytes of `value` at address `a`, if known: to the frame, it forgets the
    /// slots it overlaps and, at a known offset, sets its own to what a load of it reads
    /// (`Value::truncated`); to memory the function is given, it forgets what the runs say there
    /// (`forget_write`), and goes on from a run it continues or starts one (`insert_run`);
    /// anywhere else, it may be into any argument's memory.
    fn store(&mut self, a: Option<Affine>, size: u8, value: Value) {
        match a {
            Some(a) if a.base == Base::Frame => {
                forget_from(
                    &mut self.frame,
                    offset_in(a, &self.zone),
                    Some(i64::from(size)),
                );
                if let Some(slot) = slot_at(a, size) {
                    self.frame.insert(slot, value.truncated(size));
                }
            }
            Some(a) if matches!(a.base, Base::Arg { .. }) => {
                forget_write(&mut self.store, &self.zone, a, Some(i64::from(size)));
                self.add_run(a, size, &value);
            }
            _ => self.store = Runs::default(),
        }
    }

    /// The run of `size` bytes at address `a` holding `value`, where a run can say what it holds
    /// (`held_by`), added to the store (`insert_run`).
    fn add_run(&mut self, a: Affine, size: u8, value: &Value) {
        if let Some(held) = held_by(value, size) {
            let run = Run {
                start: a,
                len: Affine::number(i64::from(size)),
                held,
            };
            insert_run(Arc::make_mut(&mut self.store), run, &self.zone);
        }
    }

    /// What this state knows once `size` bytes at address `a` are known to hold `value`, what a
    /// load of them reads, as an equality proves of memory, which is not written: as a store there
    /// sets (`State::store`), but in memory the function is given only the runs through `a`'s
    /// base are trimmed (`trimmed`), and in the frame only at a known offset.
    fn learn(&mut self, a: Affine, size: u8, value: &Value) {
        match a.base {
            Base::Frame => {
                if let Some(slot) = slot_at(a, size) {
                    forget_from(&mut self.frame, Offset::at(a.k), Some(i64::from(size)));
                    self.frame.insert(slot, value.clone());
                }
            }
            Base::Arg { .. } => {
                let kept = self
                    .store
                    .iter()
                    .flat_map(|run| trimmed(run, &self.zone, a, Some(i64::from(size))))
                    .collect();
                self.store = Arc::new(kept);
                self.add_run(a, size, value);
            }
            Base::Zero => {}
        }
    }

    /// Whether a load of `size` bytes at address `a` reads the value loaded from there, as the
    /// state follows it: no write it follows has changed those bytes since.
    fn holds_as_loaded(&self, a: Affine, size: u8) -> bool {
        self.load(a, size).ident == Some(Ident::Loaded(a, size))
    }

    /// This state where `a` and `b`, held in registers `holding`, are equal, as on an edge out of a
    /// comparison; None where no execution has them equal, their constants being apart, or those of
    /// one excluded by the other. Each takes the other's constants, as does every location holding
    /// the same value by an affine identity, which names one value throughout; a value loaded
    /// names what its memory held when loaded, which a location loaded before a write holds still,
    /// so only `holding` take its constants. Memory a value was loaded from, where it still holds
    /// it (`holds_as_loaded`), holds the other's constants, or else what memory reached from a
    /// register the other was loaded from holds (`learn`), as a copy of it does: a write the state
    /// follows but whose value it does not know leaves loads reading `Ident::Loaded` there still,
    /// so a value loaded before it is taken as what the memory holds, as elsewhere
    /// (`Held::Copy`).
    fn equal(&mut self, a: &Value, b: &Value, holding: &[Reg]) -> Option<()> {
        let consts = match (&a.consts, &b.consts) {
            (Some(x), Some(y)) => Some(x & y),
            (x, y) => x.clone().or_else(|| y.clone()),
        };
        let excluded = |set: ConstSet| {
            let not = a.excluded.iter().chain(&b.excluded).flatten();
            let kept: ConstSet = &set - &not.copied().collect();
            Some(kept).filter(|kept| !kept.is_empty())
        };
        let consts = match consts {
            Some(set) => Some(excluded(set)?),
            None => None,
        };
        let (a_is, b_is) = (
            a.ident.filter(|&i| names_one(i)),
            b.ident.filter(|&i| names_one(i)),
        );
        if let Some(set) = &consts {
            let same = |v: &Value| {
                matches!(v.ident, Some(Ident::Affine(_))) && (v.ident == a_is || v.ident == b_is)
            };
            let narrowed = |v: &mut Value| -> Option<()> {
                let kept = v
                    .consts
                    .as_ref()
                    .map_or_else(|| set.clone(), |own| own & set);
                (!kept.is_empty()).then_some(())?;
                v.consts = Some(kept);
                Some(())
            };
            for r in Reg::all() {
                if same(&self.regs[r]) || holding.contains(&r) {
                    narrowed(&mut self.regs[r])?;
                }
            }
            let slots: Vec<Slot> = self
                .frame
                .iter()
                .filter(|(_, v)| same(v))
                .map(|(&k, _)| k)
                .collect();
            for k in slots {
                narrowed(self.frame.get_mut(&k).expect("a slot just found"))?;
            }
        }
        for (x, other) in [(a_is, b_is), (b_is, a_is)] {
            let Some(Ident::Loaded(at, size)) = x else {
                continue;
            };
            if !self.holds_as_loaded(at, size) {
                continue;
            }
            match (&consts, other) {
                (Some(set), _) => {
                    // A value loaded from `size` bytes is below 2^(8 size).
                    let within: ConstSet = set
                        .iter()
                        .copied()
                        .filter(|&c| size >= 8 || (0..1_i64 << (8 * size)).contains(&c))
                        .collect();
                    (!within.is_empty()).then_some(())?;
                    self.learn(at, size, &Value::one_of(within));
                }
                (None, Some(Ident::Loaded(from, n)))
                    if n == size && from != at && matches!(from.base, Base::Arg { .. }) =>
                {
                    self.learn(at, size, &Value::of(Ident::Loaded(from, n)));
                }
                _ => {}
            }
        }
        Some(())
    }

    /// A comparison of `a` with `b`: where both are loaded, `size` bytes each, from memory reached
    /// through different bases, a run of each compared with the other (see `compared`).
    fn compare(&mut self, a: &Value, b: &Value) {
        let (Some(Ident::Loaded(x, m)), Some(Ident::Loaded(y, n))) = (a.ident, b.ident) else {
            return;
        };
        let argument = |a: Affine| matches!(a.base, Base::Arg { .. });
        if m != n || x.base == y.base || !argument(x) || !argument(y) {
            return;
        }
        let (start, other) = if x.base < y.base { (x, y) } else { (y, x) };
        let run = Run {
            start,
            len: Affine::number(i64::from(m)),
            held: Held::Against(other),
        };
        if !self.compared.contains(&run) {
            insert_run(Arc::make_mut(&mut self.compared), run, &self.zone);
        }
    }

    /// This state, coming into the block at position `at`: the symbols joined there are from the
    /// visit before (`Sym::earlier`), as the block is reached again.
    fn entering(&self, at: u32) -> Cow<'_, State> {
        let here = |s: Option<Sym>| s.is_some_and(|s| s.joined_at(at));
        let value_here = |v: &Value| v.named().any(|s| here(Some(s)));
        let names_here = Reg::all().any(|r| value_here(&self.regs[r]))
            || self.frame.values().any(value_here)
            || self
                .store
                .iter()
                .chain(self.compared.iter())
                .any(|run| run.named().any(|s| s.joined_at(at)))
            || self
                .zone
                .bounds_any(|v| v.sym().is_some_and(|s| s.joined_at(at)));
        if !names_here {
            return Cow::Borrowed(self);
        }
        let earlier = |v: &Value| Value {
            ident: v.ident.map(|id| id.earlier_at(at)),
            consts: v.consts.clone(),
            excluded: v.excluded.clone(),
            equal_when_zero: v
                .equal_when_zero
                .iter()
                .map(|&(a, b)| (a.earlier_at(at), b.earlier_at(at)))
                .collect(),
        };
        let runs = |runs: &Runs| -> Runs {
            Arc::new(
                runs.iter()
                    .map(|run| Run {
                        start: run.start.earlier_at(at),
                        len: run.len.earlier_at(at),
                        held: match &run.held {
                            Held::Copy(a) => Held::Copy(a.earlier_at(at)),
                            Held::Against(a) => Held::Against(a.earlier_at(at)),
                            held => held.clone(),
                        },
                    })
                    .collect(),
            )
        };
        let mut regs = self.regs.clone();
        for r in Reg::all() {
            regs[r] = earlier(&self.regs[r]);
        }
        Cow::Owned(State {
            regs,
            frame: self.frame.iter().map(|(&k, v)| (k, earlier(v))).collect(),
            store: runs(&self.store),
            compared: runs(&self.compared),
            zone: self.zone.renamed(|v| {
                v.renamed(|s| Sym {
                    earlier: s.earlier || s.joined_at(at),
                    ..s
                })
            }),
        })
    }

    /// This state, kept apart at a block, with nothing left of the visit before: identities and
    /// runs naming its symbols forgotten, and the bounds on them.
    fn without_earlier(mut self) -> State {
        let fresh = |v: &mut Value| {
            if v.ident.is_some_and(Ident::is_earlier) {
                v.ident = None;
            }
            if v.named().any(|s| s.earlier) {
                v.equal_when_zero = Equalities::default();
            }
        };
        for r in Reg::all() {
            fresh(&mut self.regs[r]);
        }
        let earlier: Vec<Slot> = self
            .frame
            .iter()
            .filter(|(_, v)| v.named().any(|s| s.earlier))
            .map(|(&k, _)| k)
            .collect();
        for k in earlier {
            if let Some(v) = self.frame.get_mut(&k) {
                fresh(v);
            }
        }
        for runs in [&mut self.store, &mut self.compared] {
            if runs.iter().any(|run| run.named().any(|s| s.earlier)) {
                let kept = runs
                    .iter()
                    .filter(|run| !run.named().any(|s| s.earlier))
                    .cloned()
                    .collect();
                *runs = Arc::new(kept);
            }
        }
        self.zone = self.zone.projected(|v| v.sym().is_none_or(|s| !s.earlier));
        self
    }

    /// `other` joined into this state at the block at position `at`, as paths join there; whether
    /// it changed. A location keeps what both paths say: the constants of either (unknown past
    /// `MAX_SET`); the identity both hold, but one from the visit before; or, where they differ,
    /// counted from the same base, a symbol (`φ`). Where on both paths it is a location already
    /// given a symbol here times a factor plus a constant (`derived`), as a pointer stepping with a
    /// counter is, it is that symbol times the factor plus the constant; otherwise a symbol of its
    /// own, equal on each path to its value there past the base, which each path's bounds take in.
    /// A value an instruction computed that nothing bounds on its path gets none
    /// (`unbounded_computed`). Frame slots known on one path only go. Runs keep what both paths say
    /// (`joined_runs`). The bounds then keep only the numbers still named, and are joined, or at a
    /// loop's head widened (`how`). A frame slot past 32-bit offsets gets no symbol.
    fn merge(&mut self, other: &State, how: Merge, at: u32) -> bool {
        if self == other {
            return false;
        }
        let zones = [&self.zone, &other.zone];
        // Each location both paths know, but frame slots they share: its values on both.
        let mut locations: Vec<(Option<Loc>, Option<Slot>, &Value, &Value)> = Reg::all()
            .map(|r| (Some(Loc::Reg(r)), None, &self.regs[r], &other.regs[r]))
            .collect();
        let mut frame = self.frame.clone();
        for item in self.frame.diff(&other.frame) {
            match item {
                DiffItem::Add(..) => {}
                DiffItem::Remove(&k, _) => {
                    frame.remove(&k);
                }
                DiffItem::Update {
                    old: (&k, a),
                    new: (_, b),
                } => {
                    let loc = i32::try_from(k.offset).ok().map(Loc::Slot);
                    locations.push((loc, Some(k), a, b));
                }
            }
        }
        let joinable = |x: Affine, y: Affine| {
            x.base == y.base && !unbounded_computed(x, zones[0]) && !unbounded_computed(y, zones[1])
        };
        // The locations given a symbol, those moving least between the paths first, so that one
        // stepping with another is counted by the other's symbol (`derived`).
        let mut stepping: Vec<usize> = (0..locations.len())
            .filter(|&i| {
                let (_, _, a, b) = locations[i];
                matches!((a.ident, b.ident), (Some(Ident::Affine(x)), Some(Ident::Affine(y)))
                    if x != y && joinable(x, y))
            })
            .collect();
        let step = |i: usize| match (locations[i].2.ident, locations[i].3.ident) {
            (Some(Ident::Affine(x)), Some(Ident::Affine(y))) => y.k.abs_diff(x.k),
            _ => u64::MAX,
        };
        stepping.sort_by_key(|&i| (step(i), i));
        let mut fresh: Vec<(Sym, [Affine; 2])> = Vec::new();
        let mut joined_affines: Vec<JoinedAffine> = Vec::new();
        let mut equations: [Vec<(Sym, Affine)>; 2] = [Vec::new(), Vec::new()];
        let mut symbol = |loc: Option<Loc>, x: Affine, y: Affine| {
            let sym = Sym {
                at: Def::Join(at),
                loc: loc?,
                earlier: false,
            };
            equations[0].push((sym, x));
            equations[1].push((sym, y));
            Some(sym)
        };
        let mut stepped: FxHashMap<usize, Affine> = FxHashMap::default();
        for i in stepping {
            let (loc, _, a, b) = locations[i];
            let (Some(Ident::Affine(x)), Some(Ident::Affine(y))) = (a.ident, b.ident) else {
                continue;
            };
            let offsets = [x.past_base(), y.past_base()];
            let derived = fresh.iter().find_map(|&(sym, from)| {
                let (factor, k) = derived(offsets, from)?;
                Some(Affine {
                    base: x.base,
                    term: Term::Sym(sym, factor),
                    k,
                })
            });
            let joined = derived.or_else(|| {
                let sym = symbol(loc, x, y)?;
                fresh.push((sym, offsets));
                Some(Affine {
                    base: x.base,
                    term: Term::Sym(sym, 1),
                    k: 0,
                })
            });
            if let Some(joined) = joined {
                joined_affines.push(JoinedAffine {
                    at_join: joined,
                    on_paths: [x, y],
                });
                stepped.insert(i, joined);
            }
        }
        let mut regs = Regs::default();
        for (i, &(loc, slot, a, b)) in locations.iter().enumerate() {
            let consts = match (&a.consts, &b.consts) {
                (Some(x), Some(y)) => Some(x | y).filter(|u| u.len() <= MAX_SET),
                _ => None,
            };
            let excluded = joined_excluded(a, b, &consts);
            let ident = match (a.ident, b.ident) {
                (Some(x), Some(y)) if x == y && !x.is_earlier() => Some(x),
                (Some(Ident::Affine(_)), Some(Ident::Affine(_))) => {
                    stepped.get(&i).copied().map(Ident::Affine)
                }
                (Some(Ident::Loaded(x, m)), Some(Ident::Loaded(y, n)))
                    if m == n && joinable(x, y) =>
                {
                    symbol(loc, x, y).map(|sym| {
                        let at = Affine {
                            base: x.base,
                            term: Term::Sym(sym, 1),
                            k: 0,
                        };
                        Ident::Loaded(at, m)
                    })
                }
                _ => None,
            };
            let equal_when_zero = match a.equal_when_zero == b.equal_when_zero {
                true => a.equal_when_zero.clone(),
                false => Equalities::default(),
            };
            let value = Value {
                ident,
                consts,
                excluded,
                equal_when_zero,
            };
            match (loc, slot) {
                (Some(Loc::Reg(r)), _) => regs[r] = value,
                (_, Some(k)) if value.is_known() => {
                    frame.insert(k, value);
                }
                (_, Some(k)) => {
                    frame.remove(&k);
                }
                _ => {}
            }
        }
        let store = joined_runs([&self.store, &other.store], &joined_affines, zones, how);
        let compared = joined_runs(
            [&self.compared, &other.compared],
            &joined_affines,
            zones,
            how,
        );
        let named: Vec<Sym> = Reg::all()
            .flat_map(|r| regs[r].named().collect::<Vec<_>>())
            .chain(frame.values().flat_map(Value::named))
            .chain(store.iter().chain(compared.iter()).flat_map(Run::named))
            .collect();
        let named: FxHashSet<Sym> = named.into_iter().collect();
        let bounded = |zone: &Zone, equations: &[(Sym, Affine)]| {
            // Each symbol is its value's offset from the base both paths share.
            let defined: Vec<(Var, Var, i64)> = equations
                .iter()
                .filter(|&&(sym, value)| value.named() != Some(sym))
                .filter_map(|&(sym, value)| Some((Var::Sym(sym), value.term_var()?, value.k)))
                .collect();
            zone.defined(&defined)
                .projected(|v| v.sym().is_none_or(|s| !s.earlier && named.contains(&s)))
        };
        let (mine, theirs) = (
            bounded(&self.zone, &equations[0]),
            bounded(&other.zone, &equations[1]),
        );
        let zone = match how {
            Merge::Join => mine.join(&theirs),
            Merge::Widen => mine.widened(&mine.join(&theirs)),
        };
        let merged = State {
            regs,
            frame,
            store,
            compared,
            zone,
        };
        let changed = merged != *self;
        *self = merged;
        changed
    }

    /// Whether joining `other` in at the block at position `at` changes nothing. A location whose
    /// constants do not take in `other`'s, or whose identity differs from `other`'s but is not a
    /// symbol of this block's (which the join may give it again), changes, as does a frame slot
    /// `other` does not know; only past those is the join made.
    fn covers(&self, other: &State, at: u32) -> bool {
        let keeps = |mine: &Value, theirs: &Value| {
            let consts = match (&mine.consts, &theirs.consts) {
                (None, _) => true,
                (Some(x), Some(y)) => y.is_subset(x),
                (Some(_), None) => false,
            };
            let joined_here = mine
                .ident
                .and_then(Ident::named)
                .is_some_and(|s| s.joined_at(at));
            let excluded = mine.excluded.as_ref().is_none_or(|e| {
                theirs.excluded.as_ref().is_some_and(|t| e.is_subset(t))
                    || theirs.consts.as_ref().is_some_and(|c| c.is_disjoint(e))
            });
            let pairs =
                mine.equal_when_zero.is_empty() || mine.equal_when_zero == theirs.equal_when_zero;
            consts
                && excluded
                && pairs
                && (mine.ident.is_none() || mine.ident == theirs.ident || joined_here)
        };
        let frame_kept = || {
            self.frame.diff(&other.frame).all(|item| match item {
                DiffItem::Add(..) => true,
                DiffItem::Remove(..) => false,
                DiffItem::Update {
                    old: (_, mine),
                    new: (_, theirs),
                } => keeps(mine, theirs),
            })
        };
        Reg::all().all(|r| keeps(&self.regs[r], &other.regs[r]))
            && frame_kept()
            && !self.clone().merge(other, Merge::Join, at)
    }
}

/// How many states a block keeps on entry, each from a different set of paths, before joining
/// them. With 1, one state is joined from every path.
const MAX_STATES: usize = 4;

/// The states on entry to a block, each from a different set of paths; none covers another. Where
/// a backward edge enters, one: widening it ends the cycle.
#[derive(Clone, Debug, Default)]
struct States(SmallVec<[State; 1]>);

impl States {
    /// Add `new`, the state on one more path into the block at position `at`, merged as `how`
    /// says; whether the states changed. Widened into the one state there; otherwise kept apart
    /// unless a state already covers it, dropping those it covers. Past `MAX_STATES`, joined into
    /// the state it differs from in the fewest registers.
    fn add(&mut self, new: &State, how: Merge, at: u32) -> bool {
        let new = new.entering(at);
        if self.0.is_empty() {
            self.0.push(new.into_owned().without_earlier());
            return true;
        }
        if how == Merge::Widen || MAX_STATES == 1 {
            return self.0[0].merge(&new, how, at);
        }
        if self.0.iter().any(|s| s.covers(&new, at)) {
            return false;
        }
        let new = new.into_owned().without_earlier();
        self.0.retain(|s| !new.covers(s, at));
        if self.0.len() < MAX_STATES {
            self.0.push(new);
        } else {
            let differing = |s: &State| Reg::all().filter(|&r| s.regs[r] != new.regs[r]).count();
            let nearest = self.0.iter_mut().min_by_key(|s| differing(s));
            nearest
                .expect("past MAX_STATES")
                .merge(&new, Merge::Join, at);
        }
        true
    }
}

/// Forget the stack slots a write of `len` bytes (None: unbounded) from frame offset `start` may
/// overlap (see `Offset::bytes`).
fn forget_from(frame: &mut Frame, start: Offset, len: Option<i64>) {
    use std::ops::Bound::{Excluded, Included, Unbounded};
    let (lo, end) = start.bytes(len);
    // A slot at `k` covers at most `k..k + 8`, so it may overlap when it starts less than 8 bytes
    // before `lo`, and before the end.
    let at = |offset: i64| Slot { offset, width: 0 };
    let from = lo.map_or(Unbounded, |lo| Included(at(lo.saturating_sub(7))));
    let to = end.map_or(Unbounded, |end| Excluded(at(end)));
    if let (Included(a), Excluded(b)) = (from, to)
        && a >= b
    {
        return;
    }
    let overlapping: Vec<Slot> = frame
        .range((from, to))
        .map(|(&k, _)| k)
        .filter(|k| lo.is_none_or(|lo| k.offset + i64::from(k.width) > lo))
        .collect();
    for k in overlapping {
        frame.remove(&k);
    }
}

/// Forget what a call may write, from its callee's `effects` (see `MayEffect::written`) with what it
/// is given in `st`: the frame slots in the memory written, and what the runs say there
/// (`forget_bytes`), as a store there does. A callee has its own frame, so it reaches the caller's
/// only through what it is given, from there up: where it may write memory not told apart, or
/// behind a pointer, everything from each frame address it is given, and every run; through a
/// register at offsets with no lower bound, everything from where the register points. A write
/// through an address neither in the frame nor in memory reached from a register may be into any
/// argument's memory.
fn call_forgets(out: &mut State, effects: &Effects, st: &State) {
    let written = || {
        effects.may().filter_map(|e| match e.written()? {
            Memory::Arg(m) if m.pointers.is_none() => Some(Some(m)),
            _ => Some(None),
        })
    };
    let address = |r: Reg| st.regs[r].address();
    if written().any(|m| m.is_none()) {
        for r in Reg::inputs() {
            if let Some(a) = address(r).filter(|a| a.base == Base::Frame) {
                forget_from(&mut out.frame, offset_in(a, &st.zone), None);
            }
        }
        out.store = Runs::default();
        return;
    }
    for m in written().flatten() {
        let len = match m.len {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => st.regs[r]
                .consts
                .as_ref()
                .filter(|c| c.len() == 1)
                .and_then(|c| c.first().copied()),
            Len::Unbounded => None,
        }
        .filter(|&n| n >= 0);
        let offset = match m.offset.lo() {
            Some(_) => m.offset,
            None => Offset::between(Some(0), m.offset.hi()).unwrap_or(m.offset),
        };
        match address(m.reg) {
            Some(a) if a.base == Base::Frame => {
                forget_from(&mut out.frame, offset_in(a, &st.zone) + offset, len);
            }
            Some(a) if matches!(a.base, Base::Arg { .. }) => {
                let bytes = (offset_in(a, &st.zone) + offset).bytes(len);
                forget_bytes(&mut out.store, &st.zone, a.base, bytes);
            }
            _ => out.store = Runs::default(),
        }
    }
}

/// The address a callee's argument memory starting at `m` is, in the caller's state `st`: where
/// the register points, then each pointer read on the way, from the caller's frame or from memory
/// it is given (`Ident::as_address`).
fn caller_address(st: &State, reg: Reg, pointers: Pointers, offset: i64) -> Option<Affine> {
    let mut at = st.regs[reg].address()?;
    for &p in pointers.as_slice() {
        let word = at.plus(i64::from(p))?;
        at = match word.base {
            Base::Frame => st.slot(word)?.address()?,
            Base::Arg { .. } => Ident::Loaded(word, 8).as_address()?,
            Base::Zero => return None,
        };
    }
    at.plus(offset)
}

/// Bytes of the VM's stack: 64 frames of 4 KiB (sbpf `Config::stack_size`).
const STACK_SIZE: i64 = 64 * 4096;

/// What a callee returning with a partial store leaves the caller: frame slots, and runs of memory
/// the caller is given.
#[derive(Default)]
struct Returned {
    slots: Vec<(Slot, Value)>,
    runs: Vec<Run>,
}

/// What a callee returning with partial store `returned` leaves its caller, whose state just before
/// the call is `st`. Each run opens in the caller's terms: where it is, through the caller's
/// registers (`caller_address`); its length, fixed, or what the register it is taken from holds
/// at the call; a copy's source likewise, the value on entry to the callee being the caller's at
/// the call. In the caller's frame, unit by unit and of a known length: constants, each unit a
/// slot, or what a load of the memory copied reads (`State::load`), word by word; slots past the
/// VM's stack (`STACK_SIZE`) cannot be.
/// In memory the caller is given, a run of its own: a copy of its frame word by word, or of memory
/// it is given where its own runs say nothing of that memory (a copy of what they say is read
/// word by word). Elsewhere, nothing: what the callee may write is forgotten.
fn returned_with(returned: &PartialStore, st: &State) -> Returned {
    let mut out = Returned::default();
    for (m, contents) in returned {
        let Some(to) = m
            .offset
            .exact()
            .and_then(|k| caller_address(st, m.reg, m.pointers, k))
        else {
            continue;
        };
        let len = match m.len {
            Len::Fixed(n) => Some(Affine::number(n)),
            Len::Reg(r) => st.regs[r].affine().filter(|a| a.term != Term::Unknown),
            Len::Unbounded => None,
        };
        let Some(len) = len.filter(|len| len.constant().is_none_or(|n| n >= 0)) else {
            continue;
        };
        let (source, width) = match *contents {
            Contents::CopyOf(from) => (caller_address(st, from.reg, from.pointers, from.offset), 8),
            Contents::Constant { width, .. } => (None, width),
        };
        let w = i64::from(width);
        let units = len
            .constant()
            .filter(|n| (0..=STACK_SIZE).contains(n))
            .map(|n| (0..n / w).map(move |j| w * j));
        let unit = |j: i64| -> Option<Value> {
            match contents {
                Contents::Constant { values, .. } => Some(Value::one_of(values.clone())),
                Contents::CopyOf(_) => Some(st.load(source?.plus(j)?, 8)),
            }
        };
        match to.base {
            Base::Frame if to.term == Term::None => {
                for j in units.into_iter().flatten() {
                    let (Some(v), Some(offset)) = (unit(j), to.k.checked_add(j)) else {
                        break;
                    };
                    out.slots.push((Slot { offset, width }, v));
                }
            }
            Base::Arg { .. } => match (contents, source) {
                (Contents::Constant { width, values }, _) => out.runs.push(Run {
                    start: to,
                    len,
                    held: Held::Constant {
                        width: *width,
                        values: values.clone(),
                    },
                }),
                (Contents::CopyOf(_), Some(from))
                    if from.base == Base::Frame
                        || st.store.iter().any(|run| run.start.base == from.base) =>
                {
                    for j in units.into_iter().flatten() {
                        let held = unit(j).and_then(|v| held_by(&v, 8));
                        if let (Some(held), Some(start)) = (held, to.plus(j)) {
                            out.runs.push(Run {
                                start,
                                len: Affine::number(8),
                                held,
                            });
                        }
                    }
                }
                (Contents::CopyOf(_), Some(from)) if matches!(from.base, Base::Arg { .. }) => {
                    out.runs.push(Run {
                        start: to,
                        len,
                        held: Held::Copy(from),
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
    out
}

/// What a function's runs in `runs` close to on return, in its own terms: each from a known offset
/// of memory reached from a register, of its most general length the zone proves: taken from a
/// register on entry where the run covers it (a length below zero being no bytes); else fixed;
/// else the least the zone proves. A run of constants holds whole units, which a register's
/// length need not be, so its length is fixed, by whole units.
fn closed_runs(runs: &Runs, zone: &Zone) -> Vec<(ArgMemory, Held)> {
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
                _ => None,
            };
            let whole = |n: i64| unit.map_or(n, |w| n / w * w);
            let register = unit
                .is_none()
                .then(|| {
                    Reg::inputs().find(|&r| proves(zone, Affine::of(Base::entry(r)), run.len, 0))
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
fn arg_start(a: Affine) -> Option<ArgStart> {
    match (a.base, a.term) {
        (Base::Arg { reg, pointers }, Term::None) => Some(ArgStart {
            reg,
            pointers,
            offset: a.k,
        }),
        _ => None,
    }
}

impl State {
    /// What the function returns with from this state (`effects::Exit`): what memory it is given
    /// holds, closed (`closed_runs`), the constants `r0` may be, and the registers whose value on
    /// entry the zone proves at most zero.
    fn exit(&self) -> Exit {
        let runs = closed_runs(&self.store, &self.zone)
            .into_iter()
            .filter_map(|(m, held)| match held {
                Held::Constant { width, values } => Some((m, Contents::Constant { width, values })),
                Held::Copy(from) => Some((m, Contents::CopyOf(arg_start(from)?))),
                Held::Against(_) => None,
            });
        let zero = Affine::number(0);
        let no_bytes =
            Reg::inputs().filter(|&r| proves(&self.zone, Affine::of(Base::entry(r)), zero, 0));
        Exit {
            store: effects::merged_runs(runs.collect::<Vec<_>>()),
            r0: self.regs[R0].consts.clone(),
            no_bytes: no_bytes.collect(),
        }
    }

    /// The memory the function has compared on every path to this state, closed (`closed_runs`):
    /// each run, and what it is compared with.
    fn compared_memory(&self) -> Vec<ArgMemory> {
        closed_runs(&self.compared, &self.zone)
            .into_iter()
            .filter_map(|(m, held)| {
                let Held::Against(other) = held else {
                    return None;
                };
                let other = arg_start(other)?.memory(m.len);
                Some([m, other])
            })
            .flatten()
            .collect()
    }
}

/// The value instruction `at` computes into `r`, named by nothing else (`Def::Computed`).
fn computed(at: usize, r: Reg) -> Option<Ident> {
    let sym = Sym {
        at: Def::Computed(at as u32),
        loc: Loc::Reg(r),
        earlier: false,
    };
    Some(Ident::Affine(Affine::sym(sym)))
}

/// The states after the call at index `at` from `st` before it, where `call` is what it calls and
/// `callee` that callee's effects: one for each way the callee returns (`effects::Returns`), by
/// the constants its result is, then where it is none of them, each with what memory holds then
/// (`returned_with`), and the result its constant, or none of them (`Value::excluded`); as a
/// jump's edges, they are kept apart where the states allow (`States::add`). What the callee may
/// write is forgotten first (`call_forgets`). The VM hands a syscall r1 to r5 by value and sets
/// only r0. After an internal call, r0 to r5 are what the callee left; r6 to r9 and r10 are
/// restored (sbpf interpreter: `push_frame` and `EXIT`). r0 is the value the call computed, but
/// where it is the result's constant.
fn called(at: usize, st: &State, call: Option<&Call>, callee: &Effects) -> PerState<State> {
    let empty = PartialStore::new();
    let mut constants = ConstSet::new();
    let (result, cases): (Option<ResultAt>, Vec<(Option<i64>, &PartialStore)>) =
        match callee.must().returns() {
            None => (None, vec![(None, &empty)]),
            Some(Returns::Always(store)) => (None, vec![(None, store)]),
            Some(Returns::By {
                result,
                cases,
                otherwise,
            }) => {
                let each = cases.iter().map(|(&c, store)| (Some(c), store));
                constants = cases.keys().copied().collect();
                let rest = otherwise.iter().map(|store| (None, store));
                (Some(*result), each.chain(rest).collect())
            }
        };
    let mut forgotten = st.clone();
    call_forgets(&mut forgotten, callee, st);
    match call {
        Some(Call::Syscall { .. }) => {}
        _ => Reg::changed_by_internal_call().for_each(|r| forgotten.regs[r] = Value::default()),
    }
    forgotten.regs[R0] = Value {
        ident: computed(at, R0),
        ..Value::default()
    };
    cases
        .into_iter()
        .map(|(constant, store)| {
            let mut out = forgotten.clone();
            let returned = match store.is_empty() {
                true => Returned::default(),
                false => returned_with(store, st),
            };
            for (slot, v) in returned.slots {
                let a = Affine::of(Base::Frame)
                    .plus(slot.offset)
                    .expect("in the frame");
                out.store(Some(a), slot.width, v);
            }
            let runs = Arc::make_mut(&mut out.store);
            for run in returned.runs {
                insert_run(runs, run, &out.zone);
            }
            let excluded = Some(constants.clone()).filter(|set| !set.is_empty());
            let held = match constant {
                Some(c) => Value::number(c),
                None => Value {
                    excluded,
                    ..Value::default()
                },
            };
            match result {
                Some(ResultAt::R0) if constant.is_some() => out.regs[R0] = held,
                Some(ResultAt::R0) => out.regs[R0].excluded = held.excluded,
                Some(ResultAt::Memory(m)) => {
                    let to = m
                        .offset
                        .exact()
                        .and_then(|k| caller_address(st, m.reg, m.pointers, k));
                    if let (Some(to), Len::Fixed(n @ (1 | 2 | 4 | 8))) = (to, m.len) {
                        out.learn(to, n as u8, &held);
                    }
                }
                None => {}
            }
            out
        })
        .collect()
}

/// The states after instruction `i`, at index `at`, from `st` before it: one, but after a call
/// (`called`). If `i` is a call, `call` is what it calls, and `callee` that callee's effects. A
/// register an instruction sets to a value with no other identity holds the value it computed
/// (`computed`).
fn transfer(
    at: usize,
    i: &Instr,
    st: &State,
    code: &Code,
    call: Option<&Call>,
    callee: &Effects,
) -> PerState<State> {
    if matches!(i.opc, sbpf::OP_CALL | sbpf::OP_CALLX) {
        return called(at, st, call, callee);
    }
    let model_alu = code.model_alu;
    let mut out = st.clone();
    let computed = |r: Reg| computed(at, r);
    // Registers an instruction names but that do not exist hold nothing known.
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
    // `d` is meaningful where `writable` (r0 to r9) or `fp` (r10, the frame pointer) holds.
    let (d, writable, fp) = match Reg::new(i.dst) {
        Some(R10) => (R10, false, true),
        Some(r) => (r, true, false),
        None => (R0, false, false),
    };
    match i.opc {
        sbpf::OP_LDDW if writable => out.regs[d] = Value::number(i.imm64),
        sbpf::OP_MOV64_IMM if writable => out.regs[d] = Value::number(i64::from(i.imm)),
        sbpf::OP_MOV32_IMM if writable => out.regs[d] = Value::number(i64::from(i.imm as u32)),
        sbpf::OP_MOV64_REG if writable => out.regs[d] = value(i.src),
        sbpf::OP_MOV32_REG if writable => {
            out.regs[d] = match value(i.src).consts {
                Some(set) => Value::one_of(set.iter().map(|&c| i64::from(c as u32)).collect()),
                None => Value::default(),
            }
        }
        sbpf::OP_EXIT | sbpf::OP_RETURN | sbpf::OP_JA => {}
        // 64-bit add/sub; the 32-bit immediate is sign-extended (sbpf interpreter: `i.imm as
        // u64` with a sign-extended imm).
        sbpf::OP_ADD64_IMM if writable && model_alu => {
            out.regs[d] = st.regs[d].plus(i64::from(i.imm))
        }
        // r10 too: with dynamic stack frames (SBPF V1 and V2 only, SIMD-0166), a function moves its
        // own frame pointer. Source: sbpf `program.rs`, `manual_stack_frame_bump`.
        sbpf::OP_ADD64_IMM if fp && model_alu => {
            out.regs[R10] = st.regs[R10].plus(i64::from(i.imm))
        }
        sbpf::OP_SUB64_IMM if writable && model_alu => {
            out.regs[d] = st.regs[d].plus(-i64::from(i.imm))
        }
        // Not modelled (V2): stack offsets after this would be wrong, so drop the frame pointer.
        sbpf::OP_ADD64_IMM if fp => out.regs[R10] = Value::default(),
        sbpf::OP_ADD64_REG if writable && model_alu => {
            out.regs[d] = added(&st.regs[d], &value(i.src))
        }
        // A comparison of two values loaded (see `State::compare`).
        opc if sbpf::is_cond_jump(opc) => {
            if opc & 0x08 != 0 {
                out.compare(&value(i.dst), &value(i.src));
            }
        }
        opc if code.is_cond_jump(opc) => {}
        // Other arithmetic (ALU and ALU64 classes; V2 uses them for memory instructions, and is not
        // modelled): a difference of affine values, and a number times a constant, by
        // multiplication or a shift left, are followed; an xor of two values loaded compares them,
        // as an unrolled comparison does, and is zero where they are equal (`equal_when_zero`), as
        // an or of such values is where all are.
        opc if writable && model_alu && matches!(opc & 0x07, 0x04 | 0x07) => {
            if opc == OP_XOR64_REG {
                out.compare(&st.regs[d], &value(i.src));
            }
            let other = match opc {
                OP_XOR64_IMM => Value::number(i64::from(i.imm)),
                _ => value(i.src),
            };
            let equal_when_zero = match opc {
                OP_XOR64_REG | OP_XOR64_IMM => xored(&st.regs[d], &other),
                OP_OR64_REG => ored(&st.regs[d], &other),
                _ => Equalities::default(),
            };
            let factor = match opc {
                OP_MUL64_IMM => Some(i64::from(i.imm)),
                OP_LSH64_IMM => (0..63).contains(&i.imm).then(|| 1_i64 << i.imm),
                _ => None,
            };
            out.regs[d] = match (opc, factor) {
                (OP_SUB64_REG, _) => Value {
                    ident: st.regs[d]
                        .affine()
                        .zip(value(i.src).affine())
                        .and_then(|(a, b)| Affine::subtracted(a, b))
                        .map(Ident::Affine),
                    ..Value::default()
                },
                (_, Some(factor)) => Value {
                    ident: st.regs[d]
                        .affine()
                        .and_then(|a| a.scaled(factor))
                        .map(Ident::Affine),
                    consts: st.regs[d]
                        .consts
                        .as_ref()
                        .map(|set| set.iter().map(|&c| c.wrapping_mul(factor)).collect()),
                    ..Value::default()
                },
                _ => Value {
                    equal_when_zero,
                    ..Value::default()
                },
            };
        }
        opc if sbpf::is_store(opc) => match store_size(opc).filter(|_| model_alu) {
            Some(size) => {
                let stored = if sbpf::stores_register(opc) {
                    value(i.src)
                } else {
                    Value::number(i64::from(i.imm))
                };
                let at = value(i.dst)
                    .address()
                    .and_then(|a| a.plus(i64::from(i.off)));
                out.store(at, size, stored);
            }
            None => out.store = Runs::default(),
        },
        opc if writable
            && model_alu
            && let Some(size) = load_size(opc) =>
        {
            let at = value(i.src)
                .address()
                .and_then(|a| a.plus(i64::from(i.off)));
            out.regs[d] = at.map_or(Value::default(), |a| st.load(a, size));
        }
        _ if writable => out.regs[d] = Value::default(),
        _ => {}
    }
    // Every class but stores and jumps sets its destination.
    let sets_register = model_alu && matches!(i.opc & 0x07, 0x00 | 0x01 | 0x04 | 0x07);
    if writable && sets_register && out.regs[d].ident.is_none() {
        out.regs[d].ident = computed(d);
    }
    smallvec::smallvec![out]
}

/// The values equal where `a ^ b` is zero: `a` and `b`, where one is loaded and the other a value
/// named, as an unrolled comparison of memory with memory or a constant has them.
fn xored(a: &Value, b: &Value) -> Equalities {
    match (a.ident, b.ident) {
        (Some(x), Some(y))
            if names_one(x)
                && names_one(y)
                && (matches!(x, Ident::Loaded(..)) || matches!(y, Ident::Loaded(..))) =>
        {
            [(x, y)].into_iter().collect()
        }
        _ => Equalities::default(),
    }
}

/// The values equal where `a | b` is zero: those where `a` is and those where `b` is, where both
/// have some.
fn ored(a: &Value, b: &Value) -> Equalities {
    let (x, y) = (&a.equal_when_zero, &b.equal_when_zero);
    if x.is_empty() || y.is_empty() {
        return Equalities::default();
    }
    x.iter().chain(y.iter()).copied().collect()
}

/// `sub64` with a register.
const OP_SUB64_REG: u8 = 0x1f;

/// `mul64` by an immediate.
const OP_MUL64_IMM: u8 = 0x27;

/// `lsh64` by an immediate.
const OP_LSH64_IMM: u8 = 0x67;

/// How a conditional jump's first operand compares with its second on an edge out of it.
#[derive(Clone, Copy)]
enum Comparison {
    Above,
    AtLeast,
    Below,
    AtMost,
    Equal,
}

/// `st`, on the edge out of conditional jump `i` it takes (`taken`) or falls through: with the
/// comparison it makes, or the one its falling through means, added to the bounds, where both
/// operands are affine (see `symbolic`) and the comparison gives one; and where it proves its
/// operands equal, with what that says (`State::equal`), and, where one is zero, what the other's
/// being zero does (`Value::equal_when_zero`). Signed comparisons give bounds as they are; an
/// unsigned one only under a constant no less than zero, which it bounds the other operand by from
/// both sides. Comparisons of 32 bits are not followed. None where these contradict one another:
/// no execution takes the edge.
fn refined<'a>(st: &'a State, i: &Instr, taken: bool) -> Option<Cow<'a, State>> {
    if !sbpf::is_cond_jump(i.opc) {
        return Some(Cow::Borrowed(st));
    }
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
    let (left, right) = match i.opc & 0x08 != 0 {
        true => (value(i.dst), value(i.src)),
        false => (value(i.dst), Value::number(i64::from(i.imm))),
    };
    // The comparison on this edge, and whether it is signed.
    use Comparison::*;
    let (comparison, signed) = match (i.opc & 0xf0, taken) {
        (0x10, true) | (0x50, false) => (Equal, true),
        (0x20, true) | (0xb0, false) => (Above, false),
        (0x30, true) | (0xa0, false) => (AtLeast, false),
        (0xa0, true) | (0x30, false) => (Below, false),
        (0xb0, true) | (0x20, false) => (AtMost, false),
        (0x60, true) | (0xd0, false) => (Above, true),
        (0x70, true) | (0xc0, false) => (AtLeast, true),
        (0xc0, true) | (0x70, false) => (Below, true),
        (0xd0, true) | (0x60, false) => (AtMost, true),
        _ => return Some(Cow::Borrowed(st)),
    };
    let mut out = Cow::Borrowed(st);
    if let Equal = comparison {
        let zero = |v: &Value| {
            v.consts
                .as_ref()
                .is_some_and(|c| c.len() == 1 && c.contains(&0))
        };
        let holding: Vec<Reg> = [i.dst]
            .into_iter()
            .chain((i.opc & 0x08 != 0).then_some(i.src))
            .filter_map(Reg::new)
            .collect();
        let mut equal = vec![(left.clone(), right.clone(), holding)];
        for (v, other) in [(&left, &right), (&right, &left)] {
            if zero(other) {
                let pairs = v.equal_when_zero.iter();
                equal.extend(pairs.map(|&(a, b)| (Value::of(a), Value::of(b), Vec::new())));
            }
        }
        let known = out.to_mut();
        for (a, b, holding) in equal {
            known.equal(&a, &b, &holding)?;
        }
    }
    let (Some(a), Some(b)) = (left.affine(), right.affine()) else {
        return Some(out);
    };
    // As `x - y ≤ c` bounds on affine forms.
    let mut bounds: Vec<(Affine, Affine, i64)> = Vec::new();
    match (comparison, signed) {
        (Equal, _) => bounds.extend([(a, b, 0), (b, a, 0)]),
        (Above, true) => bounds.push((b, a, -1)),
        (AtLeast, true) => bounds.push((b, a, 0)),
        (Below, true) => bounds.push((a, b, -1)),
        (AtMost, true) => bounds.push((a, b, 0)),
        (comparison, false) => {
            // Under a constant c ≥ 0, unsigned: from 0 up, below or up to c.
            let constant = |x: Affine| x.constant().is_some_and(|k| k >= 0);
            let (low, high, below) = match comparison {
                Below if constant(b) => (a, b, true),
                AtMost if constant(b) => (a, b, false),
                Above if constant(a) => (b, a, true),
                AtLeast if constant(a) => (b, a, false),
                _ => return Some(out),
            };
            bounds.push((low, high, if below { -1 } else { 0 }));
            bounds.push((Affine::number(0), low, 0));
        }
    }
    let mut zone = out.zone.clone();
    for (x, y, c) in bounds {
        let Some((p, n, k)) = Affine::difference(x, y) else {
            continue;
        };
        let Some(c) = c.checked_sub(k) else {
            continue;
        };
        let holds = match (p, n) {
            (Var::Zero, Var::Zero) => c >= 0,
            (p, n) => zone.add(p, n, c),
        };
        holds.then_some(())?;
    }
    if !zone.same(&out.zone) {
        out.to_mut().zone = zone;
    }
    Some(out)
}

pub struct FnInfo {
    pub reached: BTreeSet<usize>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// (call instruction, callee entry, registers at the call), once per state reaching the call
    pub call_args: Vec<(usize, usize, Regs<Val>)>,
    /// Register values just before selected instructions, still in terms of this function's
    /// parameters (resolved across callers in `analyze_range`).
    pub raw: RawSnapshots,
    /// What memory it is given holds at its exits, by the result it returns where that tells them
    /// apart (see `effects::Returns`); none where it has none.
    pub returns: Option<Returns>,
    /// The memory it compares on some path to an exit, or to a call that does not return
    /// (`State::compared_memory`).
    pub compared: BTreeSet<ArgMemory>,
    /// The effects its own body shows (see `effects::body_effects`).
    pub body_effects: Effects,
}

/// What an instruction shows on each set of paths reaching it, one per state there (see
/// `MAX_STATES`), equal ones once. Inline for the usual single state.
pub type PerState<T> = SmallVec<[T; 1]>;

/// What an instruction shows where one state reaches it, for tests.
#[cfg(test)]
pub fn one<T: std::fmt::Debug>(states: &PerState<T>) -> &T {
    assert_eq!(states.len(), 1, "one state expected: {states:?}");
    &states[0]
}

/// Add `x` to `seen` unless it is there already.
fn push_new<T: PartialEq>(seen: &mut PerState<T>, x: T) {
    if !seen.contains(&x) {
        seen.push(x);
    }
}

/// What a call is given on one set of paths, before resolving parameters, so that `Val::Entry(r)`
/// ("this function's own r on entry") stays visible: what effects are translated through.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RawCall {
    /// The registers.
    pub regs: Regs<Val>,
    /// The known 8-byte slots of the calling function's frame, wherever the callee reads them.
    pub slots: Slots,
}

impl RawCall {
    /// What the 8-byte stack slot at `place` holds, if known.
    pub fn slot(&self, place: Place) -> Option<Val> {
        self.slots.get(&place.frame_at()?).cloned()
    }
}

/// The value register `r` is given.
impl std::ops::Index<Reg> for RawCall {
    type Output = Val;

    fn index(&self, r: Reg) -> &Val {
        &self.regs[r]
    }
}

/// Values recorded within one function, before resolving parameters: per instruction, one per
/// state reaching it (see `PerState`).
#[derive(Debug, Default)]
pub struct RawSnapshots {
    /// Every call: what it is given.
    pub calls: BTreeMap<usize, PerState<RawCall>>,
    /// Every conditional jump: its two operands (dst; src register or immediate).
    pub jumps: BTreeMap<usize, PerState<[Val; 2]>>,
    /// 64-bit xor (register or immediate): its two operands.
    pub xors: BTreeMap<usize, PerState<[Val; 2]>>,
    /// Every store: address (base + offset), stored value, size in bytes.
    pub stores: BTreeMap<usize, PerState<(Val, Val, u8)>>,
    /// Value of every `lddw`: relocations already applied by the caller.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, PerState<Val>>,
}

/// What a call is given on one set of paths, in a reachable function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AtCall {
    /// What the call is given before parameters are resolved.
    pub raw: RawCall,
    /// The registers, parameters resolved: a set of constants, or None.
    pub regs: Regs<Option<ConstSet>>,
}

impl AtCall {
    /// What the 8-byte stack slot at `place` holds, if known.
    pub fn slot(&self, place: Place) -> Option<Val> {
        self.raw.slot(place)
    }

    /// The 32-byte key in the stack slots from frame offset `k`: four 8-byte slots, each holding
    /// one known constant.
    pub fn key_on_stack(&self, k: i64) -> Option<[u8; 32]> {
        let mut key = [0u8; 32];
        for (i, word) in key.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let slot = self.slot(Place::Frame(Offset::at(k + 8 * i as i64)))?;
            word.copy_from_slice(&slot.single()?.to_le_bytes());
        }
        Some(key)
    }
}

/// Values recorded within one reachable function, parameters resolved: per instruction, one per
/// state reaching it (see `PerState`); a set of constants, or None where that state gives a
/// non-constant value.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FnSnapshots {
    /// Every call: what it is given.
    pub calls: BTreeMap<usize, PerState<AtCall>>,
    pub jumps: BTreeMap<usize, PerState<[Option<ConstSet>; 2]>>,
    pub xors: BTreeMap<usize, PerState<[Option<ConstSet>; 2]>>,
    pub stores: BTreeMap<usize, PerState<Store>>,
    /// Value of every `lddw` in the function.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, PerState<Option<ConstSet>>>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// The effects this function's own body shows (see `effects::body_effects`): the argument
    /// pairs it compares, and what its stores write. Those of the calls it makes are added in
    /// `RangeResult::effects`.
    pub body_effects: Effects,
}

impl FnSnapshots {
    /// How many loops contain instruction `idx`: its loop nesting depth.
    pub fn loops_around(&self, idx: usize) -> usize {
        self.loops
            .values()
            .filter(|body| body.contains(&idx))
            .count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    pub addr: Option<ConstSet>,
    pub value: Option<ConstSet>,
    pub size: u8,
    pub place: Option<(Place, Val)>,
}

const OP_XOR64_IMM: u8 = 0xa7;
const OP_XOR64_REG: u8 = 0xaf;

/// `or64` with a register.
const OP_OR64_REG: u8 = 0x4f;

/// Size in bytes of a plain load from memory (LDX, BPF_MEM mode), or None.  0x61 w, 0x69 h, 0x71 b,
/// 0x79 dw.
fn load_size(opc: u8) -> Option<u8> {
    match opc {
        0x61 => Some(4),
        0x69 => Some(2),
        0x71 => Some(1),
        0x79 => Some(8),
        _ => None,
    }
}

/// Size in bytes of a plain store (BPF_MEM mode), or None for any other opcode.  ST (immediate
/// value): 0x62 w, 0x6a h, 0x72 b, 0x7a dw; STX (register value): 0x63, 0x6b, 0x73, 0x7b. Atomic
/// and other modes are not stores here.
fn store_size(opc: u8) -> Option<u8> {
    match opc {
        0x62 | 0x63 => Some(4),
        0x6a | 0x6b => Some(2),
        0x72 | 0x73 => Some(1),
        0x7a | 0x7b => Some(8),
        _ => None,
    }
}

/// Record the values `raw` keeps for instruction `idx`, from the state `st` just before it
/// executes, closed (`Value::closed`).
fn record(code: &Code, calls: &Calls, idx: usize, st: &State, raw: &mut RawSnapshots) {
    let i = &code.instrs[idx];
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
    let closed = |v: Value| v.closed(&st.zone);
    let src_operand = || {
        if i.opc & 0x08 != 0 {
            value(i.src)
        } else {
            Value::number(i64::from(i.imm))
        }
    };
    if calls.contains_key(&idx) {
        // r10 is not passed: the callee gets a frame of its own. All the known slots are kept:
        // what the callee reads through the addresses it is given is not known until its effects
        // are.
        let mut regs = Regs::default();
        for r in Reg::all() {
            regs[r] = st.regs[r].closed(&st.zone);
        }
        let call = RawCall {
            regs: regs.with(R10, Val::Unknown),
            slots: st
                .frame
                .iter()
                .filter(|(k, _)| k.width == 8)
                .map(|(k, v)| (k.offset, closed(v.clone())))
                .collect(),
        };
        push_new(raw.calls.entry(idx).or_default(), call);
    } else if i.opc == sbpf::OP_LDDW && i.len == 2 {
        raw.lddws.insert(idx, i.imm64);
    } else if sbpf::is_cond_jump(i.opc) {
        let operands = [closed(value(i.dst)), closed(src_operand())];
        push_new(raw.jumps.entry(idx).or_default(), operands);
    } else if code.is_cond_jump(i.opc) {
        // 32-bit compares: not recorded, as the rules compare 64-bit values.
    } else if !code.model_alu {
        // Store and xor encodings differ in V2; record nothing rather than guess.
    } else if matches!(i.opc, OP_XOR64_IMM | OP_XOR64_REG) {
        let operands = [closed(value(i.dst)), closed(src_operand())];
        push_new(raw.xors.entry(idx).or_default(), operands);
    } else if let Some(size) = store_size(i.opc) {
        let addr = closed(value(i.dst).plus(i64::from(i.off)));
        let stored = if sbpf::stores_register(i.opc) {
            value(i.src)
        } else {
            Value::number(i64::from(i.imm))
        };
        push_new(
            raw.stores.entry(idx).or_default(),
            (addr, closed(stored), size),
        );
    } else if load_size(i.opc).is_some() {
        let address = closed(value(i.src).plus(i64::from(i.off)));
        push_new(raw.mem_loads.entry(idx).or_default(), address);
    }
}

/// The state on entry to a function: r1 to r5 as given, r10 the frame pointer, each the value it
/// is.
fn entry_state() -> State {
    let mut regs: Regs<Value> = Regs::default();
    for r in Reg::inputs() {
        regs[r] = Value::of(Ident::Affine(Affine::of(Base::entry(r))));
    }
    regs[R10] = Value::of(Ident::Affine(Affine::of(Base::Frame)));
    State {
        regs,
        frame: OrdMap::new(),
        store: Runs::default(),
        compared: Runs::default(),
        zone: Zone::default(),
    }
}

/// The function entered at `entry`'s blocks, a call in `branching` ending one (see
/// `blocks::blocks`), and the states on entry to each, to a fixpoint: each of a block's states on
/// exit, after `step` through its instructions, added to its successors' (see `States::add`), on
/// a conditional jump's two edges with what each means, none where nothing takes it (`refined`);
/// blocks taken in reverse postorder. Merged by widening where a backward edge enters, so that
/// every cycle ends; joined elsewhere, whatever order the paths arrive in.
fn block_states(
    code: &Code,
    stops: &Stops,
    branching: &dyn Fn(usize) -> bool,
    entry: usize,
    step: &dyn Fn(usize, &State) -> PerState<State>,
) -> (blocks::Blocks, Vec<States>) {
    let cfg = blocks::blocks(code, stops, branching, entry);
    let mut state: Vec<States> = vec![States::default(); cfg.blocks.len()];
    state[0].add(&entry_state(), Merge::Join, 0);
    let mut work = BTreeSet::from([0]);
    while let Some(b) = work.pop_first() {
        let block = &cfg.blocks[b];
        let last = &code.instrs[*block.instrs.last().expect("a block has an instruction")];
        // A jump to the next instruction has one successor block, and means nothing on it.
        let branches = code.is_cond_jump(last.opc) && block.succs.len() == 2;
        for start in state[b].0.clone() {
            let outs = block
                .instrs
                .iter()
                .fold(PerState::from_elem(start, 1), |sts, &idx| {
                    sts.iter().flat_map(|st| step(idx, st)).collect()
                });
            // A conditional jump's successors: the target first, then the next instruction.
            for (e, &n) in block.succs.iter().enumerate() {
                let how = if cfg.blocks[n].entered_backward {
                    Merge::Widen
                } else {
                    Merge::Join
                };
                for out in &outs {
                    let on_edge = match branches {
                        true => refined(out, last, e == 0),
                        false => Some(Cow::Borrowed(out)),
                    };
                    if let Some(on_edge) = on_edge
                        && state[n].add(&on_edge, how, n as u32)
                    {
                        work.insert(n);
                    }
                }
            }
        }
    }
    (cfg, state)
}

/// Analyse the function entered at `entry`, execution not going on after the calls in `stops`.
/// `internal` gives what an internal callee writes through its arguments, where known.
pub fn analyze_function<'a>(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    entry: usize,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
) -> FnInfo {
    let step = |idx: usize, st: &State| {
        let call = calls.get(&idx);
        transfer(
            idx,
            &code.instrs[idx],
            st,
            code,
            call,
            effects_at(call, internal),
        )
    };
    // A call returning by cases ends a block, as its states are kept apart as a jump's edges are.
    let branching = |idx: usize| {
        let returns = calls
            .get(&idx)
            .map(|c| effects_at(Some(c), internal).must().returns());
        matches!(returns, Some(Some(Returns::By { .. })))
    };
    let (cfg, state) = block_states(code, stops, &branching, entry, &step);

    let mut info = FnInfo {
        reached: BTreeSet::new(),
        loops: BTreeMap::new(),
        call_args: Vec::new(),
        raw: Default::default(),
        returns: None,
        compared: BTreeSet::new(),
        body_effects: Effects::new(),
    };
    // Each block once more from each of its entry states, recording the state before each
    // instruction.
    let mut exits = Vec::new();
    for (b, block) in cfg.blocks.iter().enumerate() {
        let instrs = &block.instrs;
        for start in state[b].0.iter() {
            let mut sts = PerState::from_elem(start.clone(), 1);
            for (n, &idx) in instrs.iter().enumerate() {
                for st in &sts {
                    record(code, calls, idx, st, &mut info.raw);
                    if let Some(Call::Internal(t)) = calls.get(&idx) {
                        let mut regs = Regs::default();
                        for r in Reg::all() {
                            regs[r] = st.regs[r].closed(&st.zone);
                        }
                        info.call_args.push((idx, *t, regs));
                    }
                    let returns = matches!(code.instrs[idx].opc, sbpf::OP_EXIT | sbpf::OP_RETURN);
                    if returns {
                        exits.push(st.exit());
                    }
                    if returns || stops.contains(&idx) {
                        info.compared.extend(st.compared_memory());
                    }
                }
                if n + 1 < instrs.len() {
                    sts = sts.iter().flat_map(|st| step(idx, st)).collect();
                }
            }
        }
    }
    // By the result that tells exits apart, if one does (`effects::Returns::of_exits`).
    info.returns = Returns::of_exits(&exits);
    info.reached = cfg.reached;
    info.loops = loops::natural_loops(code, stops, entry, &info.reached);
    info.body_effects = effects::body_effects(&info.raw, &info.compared, code.model_alu);
    info
}

/// The effects of the call `call`: a syscall's (`effects::syscall_effects`), an internal callee's
/// from `internal`, and for a callee not analysed, an indirect or an unresolved call, that it may
/// write memory not told apart (`effects::unknown`).
fn effects_at<'a>(
    call: Option<&Call>,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    match call {
        Some(Call::Syscall { name, .. }) => effects::syscall_effects(name),
        Some(Call::Internal(t)) => internal(*t).unwrap_or(effects::unknown()),
        _ => effects::unknown(),
    }
}

#[derive(Debug)]
pub struct SiteResult {
    pub idx: usize,
    pub name: String,
    pub via_reloc: bool,
    /// Reachable from a root through direct calls. False also covers code we
    /// could not attribute to any function.
    pub reachable: bool,
    /// Possible r1 values at this call site; None = unknown on some path.
    pub selectors: Option<ConstSet>,
}

#[derive(Debug, Default)]
pub struct RangeResult {
    pub sites: Vec<SiteResult>,
    pub unresolved: BTreeMap<u32, usize>,
    pub indirect_calls: usize,
    pub functions: usize,
    /// Recorded values per reachable function (keyed by its entry instruction).
    pub snapshots: BTreeMap<usize, FnSnapshots>,
    /// What each function's callers see of it (keyed by its entry instruction).
    #[cfg(test)]
    pub summaries: Summaries,
    /// What each reachable function does with the memory its registers point to, where it does
    /// anything (keyed by its entry instruction; see `effects`).
    pub effects: BTreeMap<usize, Effects>,
}

/// `f` of what each state shows at each instruction, equal results once; an instruction where `f`
/// gives None for every state is left out.
fn each_state<T, U: PartialEq>(
    recorded: &BTreeMap<usize, PerState<T>>,
    f: impl Fn(&T) -> Option<U>,
) -> BTreeMap<usize, PerState<U>> {
    recorded
        .iter()
        .filter_map(|(&k, states)| {
            let mut out = PerState::new();
            for u in states.iter().filter_map(&f) {
                push_new(&mut out, u);
            }
            (!out.is_empty()).then_some((k, out))
        })
        .collect()
}

/// Unknown entry values are None; Some(set) is the union so far.
type EntryVals = Regs<Option<ConstSet>>;

fn resolve(v: &Val, ev: &EntryVals) -> Option<ConstSet> {
    match v {
        Val::Consts(s) => Some(s.clone()),
        Val::Entry(r, Pointers::NONE, Offset::ZERO) => ev[*r].clone(),
        // An argument plus an offset could resolve to the callers' constants plus the offset.
        // Left unresolved for now, so that existing results do not change.
        Val::Entry(..) => None,
        // A stack address is not a constant: it depends on where the frame is.
        Val::Stack(_) | Val::Loaded(..) | Val::Unknown => None,
    }
}

fn merge(a: &Option<ConstSet>, b: &Option<ConstSet>) -> Option<ConstSet> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let u: ConstSet = x | y;
            (u.len() <= MAX_SET).then_some(u)
        }
        _ => None,
    }
}

pub fn analyze_range(code: &Code, calls: &Calls, roots: &BTreeSet<usize>) -> RangeResult {
    let mut entries = roots.clone();
    entries.extend(calls.values().filter_map(|c| match c {
        Call::Internal(t) => Some(*t),
        _ => None,
    }));
    let graph = callgraph::of_code(code, calls, &entries);
    let (fns, summaries) = analyze_callees_first(code, calls, &graph);

    // Functions reachable from the roots through direct calls.
    let mut reachable_fns = BTreeSet::new();
    let mut stack: Vec<usize> = roots.iter().copied().collect();
    while let Some(f) = stack.pop() {
        if reachable_fns.insert(f) {
            stack.extend(fns[&f].call_args.iter().map(|(_, callee, _)| *callee));
        }
    }

    // Parameter values across functions, to a fixpoint. Roots stay unknown.
    let mut ev: BTreeMap<usize, EntryVals> = entries
        .iter()
        .map(|&e| {
            (
                e,
                if roots.contains(&e) {
                    Regs::default()
                } else {
                    Regs::filled(Some(ConstSet::new()))
                },
            )
        })
        .collect();
    loop {
        let mut updates: Vec<(usize, Reg, Option<ConstSet>)> = Vec::new();
        for (f, info) in &fns {
            for (_, callee, args) in &info.call_args {
                if roots.contains(callee) {
                    continue;
                }
                for r in Reg::inputs() {
                    updates.push((*callee, r, resolve(&args[r], &ev[f])));
                }
            }
        }
        let mut changed = false;
        for (callee, r, contrib) in updates {
            let cur = &mut ev.get_mut(&callee).unwrap()[r];
            let new = merge(cur, &contrib);
            if new != *cur {
                *cur = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let effects = summaries
        .iter()
        .filter(|(f, s)| reachable_fns.contains(*f) && !s.is_empty())
        .map(|(&f, s)| (f, s.clone()))
        .collect();
    let mut out = RangeResult {
        functions: fns.len(),
        effects,
        ..Default::default()
    };
    #[cfg(test)]
    {
        out.summaries = summaries;
    }
    // Snapshots of reachable functions, with parameters resolved through the values their callers
    // pass. An empty set (no caller contributes) is unknown.
    let res = |v: &Val, e: &EntryVals| resolve(v, e).filter(|s| !s.is_empty());
    for f in &reachable_fns {
        let (raw, e) = (&fns[f].raw, &ev[f]);
        let operands = |[a, b]: &[Val; 2]| Some([res(a, e), res(b, e)]);
        let snap = FnSnapshots {
            calls: each_state(&raw.calls, |c| {
                Some(AtCall {
                    raw: c.clone(),
                    regs: c.regs.map(|v| res(v, e)),
                })
            }),
            jumps: each_state(&raw.jumps, operands),
            xors: each_state(&raw.xors, operands),
            stores: each_state(&raw.stores, |(a, v, size)| {
                Some(Store {
                    addr: res(a, e),
                    value: res(v, e),
                    size: *size,
                    place: a.place().map(|p| (p, v.clone())),
                })
            }),
            lddws: raw.lddws.clone(),
            mem_loads: each_state(&raw.mem_loads, |a| Some(res(a, e))),
            loops: fns[f].loops.clone(),
            body_effects: fns[f].body_effects.clone(),
        };
        out.snapshots.insert(*f, snap);
    }
    for (&idx, call) in calls {
        match call {
            Call::Syscall { name, via_reloc } => {
                let mut selectors: Option<ConstSet> = Some(ConstSet::new());
                let (mut attributed, mut reachable) = (false, false);
                for (f, info) in &fns {
                    if let Some(states) = info.raw.calls.get(&idx) {
                        attributed = true;
                        reachable |= reachable_fns.contains(f);
                        for c in states {
                            selectors = merge(&selectors, &resolve(&c.regs[R1], &ev[f]));
                        }
                    }
                }
                // Unattributed code, or a parameter with no constant from any
                // caller (e.g. a cycle of functions passing it around): unknown.
                if !attributed || selectors.as_ref().is_some_and(|s| s.is_empty()) {
                    selectors = None;
                }
                out.sites.push(SiteResult {
                    idx,
                    name: name.clone(),
                    via_reloc: *via_reloc,
                    reachable,
                    selectors,
                });
            }
            Call::Unresolved(h) => *out.unresolved.entry(*h).or_default() += 1,
            Call::Indirect => out.indirect_calls += 1,
            _ => {}
        }
    }
    out.sites.sort_by_key(|s| s.idx);
    out
}

/// What each function's callers see of it, its effects, keyed by its entry instruction.
pub type Summaries = FxHashMap<usize, Effects>;

/// Analyse every function callee first, along `graph`, so that each call forgets only what its
/// callee writes and takes up its other effects (see `effects`), and execution goes on after it only
/// where the callee returns. Components of the call graph at the same level (one above the highest
/// component they call) do not depend on each other, and are analysed in parallel.
fn analyze_callees_first(
    code: &Code,
    calls: &Calls,
    graph: &CallGraph,
) -> (BTreeMap<usize, FnInfo>, Summaries) {
    let stops = graph.stops(calls);
    let (components, callees) = (&graph.components, &graph.callees);
    let mut component_of: FxHashMap<usize, usize> = FxHashMap::default();
    let mut level_of = vec![0; components.len()];
    let mut levels: Vec<Vec<usize>> = Vec::new();
    for (c, (members, _)) in components.iter().enumerate() {
        // Callees in earlier components only: the component's own members are not added yet.
        let level = members
            .iter()
            .flat_map(|m| &callees[m])
            .filter_map(|t| component_of.get(t))
            .map(|&d| level_of[d] + 1)
            .max()
            .unwrap_or(0);
        level_of[c] = level;
        component_of.extend(members.iter().map(|&m| (m, c)));
        if levels.len() <= level {
            levels.resize_with(level + 1, Vec::new);
        }
        levels[level].push(c);
    }
    let mut fns = BTreeMap::new();
    let mut summaries = Summaries::default();
    for level in levels {
        let done: Vec<Vec<(usize, FnInfo, Effects)>> = level
            .par_iter()
            .map(|&c| {
                let (members, cyclic) = &components[c];
                let returning = &graph.returning;
                analyze_component(code, calls, &stops, members, *cyclic, &summaries, returning)
            })
            .collect();
        for (e, info, summary) in done.into_iter().flatten() {
            fns.insert(e, info);
            summaries.insert(e, summary);
        }
    }
    (fns, summaries)
}

/// Analyse the functions of one component of the call graph, given the summaries of those it
/// calls, and summarise them (`summarize`), those in `returning` returning. A cycle starts from
/// doing nothing else, and is analysed again with what the last round found until its summaries
/// stop changing, each round's joined with the last's (`effects::grown`).
fn analyze_component(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    members: &[usize],
    cyclic: bool,
    done: &Summaries,
    returning: &FxHashSet<usize>,
) -> Vec<(usize, FnInfo, Effects)> {
    let analyze = |own: &Summaries| -> Vec<FnInfo> {
        let lookup = |t: usize| own.get(&t).or_else(|| done.get(&t));
        members
            .iter()
            .map(|&m| analyze_function(code, calls, stops, m, &lookup))
            .collect()
    };
    let returns = |m: usize| returning.contains(&m);
    let mut own: Summaries = members
        .iter()
        .map(|&m| {
            let returned =
                returns(m).then(|| MustEffect::Returns(Returns::Always(PartialStore::new())));
            (m, returned.into_iter().collect())
        })
        .collect();
    let mut round = 0;
    loop {
        round += 1;
        let infos = analyze(&own);
        let mut found = summarize(members, &infos, cyclic, calls, done, &returns);
        if !cyclic {
            return with_summaries(members, infos, &found);
        }
        let next: Summaries = if round == 1 {
            found
        } else {
            let widen = round > members.len();
            members
                .iter()
                .map(|m| {
                    let found = found.remove(m).unwrap_or_default();
                    (*m, effects::grown(&own[m], found, widen))
                })
                .collect()
        };
        if next == own {
            return with_summaries(members, infos, &next);
        }
        own = next;
    }
}

/// The summaries of the functions `members` of one component of the call graph, from what was
/// recorded in them (`infos`), given those of the functions it calls (`done`): their effects
/// (`effects::of_component`), and whether each returns (`returns`, settled by the call graph), with
/// what memory it is given holds then (`FnInfo::returns`).
fn summarize(
    members: &[usize],
    infos: &[FnInfo],
    cyclic: bool,
    calls: &Calls,
    done: &Summaries,
    returns: &dyn Fn(usize) -> bool,
) -> Summaries {
    let functions: Vec<effects::Function> = members
        .iter()
        .zip(infos)
        .map(|(&entry, info)| effects::Function {
            entry,
            body: &info.body_effects,
            calls: info
                .raw
                .calls
                .iter()
                .flat_map(|(&site, states)| states.iter().map(move |c| (site, c)))
                .collect(),
        })
        .collect();
    let mut found = effects::of_component(&functions, cyclic, calls, &|t| done.get(&t));
    members
        .iter()
        .zip(infos)
        .map(|(m, info)| {
            let mut effects = found.remove(m).unwrap_or_default();
            if returns(*m) {
                let returned = info.returns.clone();
                let returned = returned.unwrap_or_else(|| Returns::Always(PartialStore::new()));
                effects.insert(MustEffect::Returns(returned));
            }
            effects::settle(&mut effects);
            (*m, effects)
        })
        .collect()
}

/// Each of `members` with what was recorded in it and its summary.
fn with_summaries(
    members: &[usize],
    infos: Vec<FnInfo>,
    summaries: &Summaries,
) -> Vec<(usize, FnInfo, Effects)> {
    members
        .iter()
        .copied()
        .zip(infos)
        .map(|(m, info)| (m, info, summaries[&m].clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{ArgMemory, Effect, MayEffect};
    use crate::registers::*;
    use crate::sbpf::{Code, RelocCalls, classify_calls};
    use crate::syscalls::{hash_table, syscall_hash};

    const CURVE: &str = "sol_curve_group_op";

    fn instr(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (src << 4) | (dst & 0x0f);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }
    fn mov(dst: u8, imm: i32) -> [u8; 8] {
        instr(sbpf::OP_MOV64_IMM, dst, 0, 0, imm)
    }
    fn syscall(name: &str) -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 0, 0, syscall_hash(name) as i32)
    }
    /// Internal call (src = 1) from `slot` to `target`.
    fn call_to(slot: usize, target: usize) -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 1, 0, target as i32 - slot as i32 - 1)
    }
    fn exit() -> [u8; 8] {
        instr(sbpf::OP_EXIT, 0, 0, 0, 0)
    }

    fn run(prog: &[[u8; 8]], root_slots: &[usize]) -> RangeResult {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let roots = root_slots
            .iter()
            .map(|s| code.idx_at_slot(*s as i64).unwrap())
            .collect();
        analyze_range(&code, &calls, &roots)
    }

    fn selectors_of(r: &RangeResult) -> Vec<Option<Vec<i64>>> {
        r.sites
            .iter()
            .filter(|s| s.name == CURVE)
            .map(|s| s.selectors.as_ref().map(|x| x.iter().copied().collect()))
            .collect()
    }

    #[test]
    fn straight_line_constant() {
        let r = run(&[mov(1, 1), mov(2, 7), syscall(CURVE), exit()], &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
        assert!(r.sites.iter().all(|s| s.reachable));
    }

    #[test]
    fn branch_merges_both_constants() {
        // 0: if r2 == 0 goto 3; 1: r1 = 1; 2: goto 4; 3: r1 = 0; 4: call curve
        // The last mov in file order is r1 = 0; the old linear sweep reported
        // only {0}. Both paths must be reported.
        let prog = [
            instr(0x15, 2, 0, 2, 0), // jeq r2, 0: target 0 + 1 + 2 = 3
            mov(1, 1),
            instr(sbpf::OP_JA, 0, 0, 1, 0), // target 2 + 1 + 1 = 4
            mov(1, 0),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
    }

    #[test]
    fn value_from_unknown_source_is_unknown() {
        // r1 loaded from memory (ldxdw r1, [r2+0]) -> unknown, not the earlier mov
        let prog = [mov(1, 1), instr(0x79, 1, 2, 0, 0), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn selector_through_non_inlined_wrapper() {
        // root: r1 = 1; call W; r1 = 0; call W; exit
        // W (slot 5): call curve(r1); exit
        let prog = [
            mov(1, 1),
            call_to(1, 5),
            mov(1, 0),
            call_to(3, 5),
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
        assert!(r.sites[0].reachable);
    }

    #[test]
    fn wrapper_that_is_also_a_root_is_unknown() {
        // Same as above, but W is exported (a root): external callers may pass anything.
        let prog = [
            mov(1, 1),
            call_to(1, 5),
            mov(1, 0),
            call_to(3, 5),
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0, 5]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn a_syscall_changes_only_r0() {
        // r1 = 1; call sol_log_; call curve: the VM hands sol_log_ r1 by value, so r1 is still 1.
        let prog = [mov(1, 1), syscall("sol_log_"), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
    }

    #[test]
    fn an_internal_call_keeps_r6_to_r9() {
        // r6 = 1; call f; r1 = r6; call curve: the VM restores r6 on f's exit.
        let prog = [
            mov(6, 1),
            call_to(1, 5),
            instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),
            syscall(CURVE),
            exit(),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
    }

    #[test]
    fn a_value_passed_in_r6_is_resolved_through_the_caller() {
        // root: r6 = 7; call W; exit. W (slot 3): r1 = r6; call curve.
        let prog = [
            mov(6, 7),
            call_to(1, 3),
            exit(),
            instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![7])]);
    }

    #[test]
    fn an_internal_call_may_change_r0_to_r5() {
        // r1 = 1; call f; call curve: f may have changed r1. f (slot 4) only exits.
        let prog = [mov(1, 1), call_to(1, 4), syscall(CURVE), exit(), exit()];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn unreachable_site_is_flagged() {
        // root exits immediately; the curve call after it is never reached
        let prog = [mov(0, 0), exit(), mov(1, 1), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        let site = r.sites.iter().find(|s| s.name == CURVE).unwrap();
        assert!(!site.reachable);
        assert_eq!(site.selectors, None);
    }

    #[test]
    fn lddw_is_two_slots_and_jump_targets_count_them() {
        // slots 0-1: lddw r3, X; 2: if r2 == 0 goto 4; 3: r1 = 1; 4: r1 = 2; 5: call curve
        let mut lddw = Vec::new();
        lddw.extend_from_slice(&instr(sbpf::OP_LDDW, 3, 0, 0, 5));
        lddw.extend_from_slice(&[0u8; 8]);
        let mut text = lddw;
        for i in [
            instr(0x15, 2, 0, 1, 0),
            mov(1, 1),
            mov(1, 2),
            syscall(CURVE),
            exit(),
        ] {
            text.extend_from_slice(&i);
        }
        let code = Code::decode(&text, 0, 0);
        assert_eq!(code.instrs.len(), 6);
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &BTreeSet::from([0]));
        // jump from slot 2 skips slot 3 and lands on slot 4 (r1 = 2): both paths give 2
        assert_eq!(selectors_of(&r), vec![Some(vec![2])]);
    }

    #[test]
    fn unknown_hash_and_indirect_calls_are_counted() {
        let prog = [
            instr(
                sbpf::OP_CALL,
                0,
                0,
                0,
                syscall_hash("sol_future_syscall") as i32,
            ),
            instr(sbpf::OP_CALLX, 0, 2, 0, 0),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(r.unresolved.len(), 1);
        assert_eq!(r.indirect_calls, 1);
    }

    /// `lddw dst, v` as its two slots.
    fn lddw(dst: u8, v: i64) -> [[u8; 8]; 2] {
        let mut hi = [0u8; 8];
        hi[4..8].copy_from_slice(&((v >> 32) as i32).to_le_bytes());
        [instr(sbpf::OP_LDDW, dst, 0, 0, v as i32), hi]
    }

    /// r1 at a curve call appended after `prog`, with add/sub modelled or not.
    fn r1_with(prog: &[[u8; 8]], model_alu: bool) -> Option<Vec<i64>> {
        let mut text: Vec<u8> = prog.concat();
        text.extend_from_slice(&syscall(CURVE));
        text.extend_from_slice(&exit());
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = model_alu;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &BTreeSet::from([0]));
        r.sites[0]
            .selectors
            .as_ref()
            .map(|s| s.iter().copied().collect())
    }

    /// A typical synthetic address (section 4, offset 0x100): above 32 bits.
    const X: i64 = 0x4_0000_0100;

    #[test]
    fn add_immediate_to_constant() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
        assert_eq!(r1_with(&prog, true), Some(vec![X + 0x20]));
    }

    #[test]
    fn add_immediate_is_sign_extended() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8)];
        assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
    }

    #[test]
    fn sub_immediate_only_where_modelled() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_SUB64_IMM, 1, 0, 0, 8)];
        assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
        assert_eq!(r1_with(&prog, false), None);
    }

    #[test]
    fn add_register_gives_pairwise_sums() {
        // r3 is 0 or 32 depending on a branch; then r1 = X + r3.
        let [a, b] = lddw(1, X);
        let prog = [
            a, // slots 0-1: lddw r1, X
            b,
            instr(0x15, 2, 0, 2, 0),        // slot 2: if r2 == 0 goto 5
            mov(3, 32),                     // slot 3
            instr(sbpf::OP_JA, 0, 0, 1, 0), // slot 4: goto 6
            mov(3, 0),                      // slot 5
            instr(sbpf::OP_ADD64_REG, 1, 3, 0, 0), // slot 6: r1 += r3
        ];
        assert_eq!(r1_with(&prog, true), Some(vec![X, X + 32]));
    }

    #[test]
    fn add_to_parameter_is_unknown() {
        // r1 on entry is a parameter of the root function (Entry(1)), not a constant.
        let prog = [instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
        assert_eq!(r1_with(&prog, true), None);
    }

    #[test]
    fn sbpf_versions_with_v0_alu_semantics() {
        for v in [0, 1, 3, 4] {
            assert!(sbpf::models_alu(v), "e_flags {v}");
        }
        for v in [2, 5, 0x20] {
            assert!(!sbpf::models_alu(v), "e_flags {v}");
        }
    }

    #[test]
    fn sbpf_versions_with_32_bit_jumps() {
        let with: Vec<u32> = (0..6).filter(|&v| sbpf::has_jmp32(v)).collect();
        assert_eq!(with, [3, 4]);
    }

    /// r1 at the call in a program that reaches it only through a 32-bit jump.
    fn r1_behind_jmp32(jmp32: bool) -> Option<Val> {
        let prog = [
            mov(1, 7),
            instr(0x56, 1, 0, 1, 0), // if w1 != 0 goto 3
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        code.jmp32 = jmp32;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None);
        info.raw.calls.get(&3).map(|c| one(c).regs[R1].clone())
    }

    #[test]
    fn jumps_32_bit_are_followed_where_the_version_has_them() {
        assert_eq!(r1_behind_jmp32(true), Some(consts(7)));
        assert_eq!(r1_behind_jmp32(false), None);
    }

    const MEMCMP: &str = "sol_memcmp_";

    /// Analyse `prog` with roots at `root_slots`.
    fn snaps(prog: &[[u8; 8]], root_slots: &[usize], model_alu: bool) -> (Code, RangeResult) {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = model_alu;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let roots = root_slots
            .iter()
            .map(|s| code.idx_at_slot(*s as i64).unwrap())
            .collect();
        let r = analyze_range(&code, &calls, &roots);
        (code, r)
    }

    fn set(v: &[i64]) -> Option<ConstSet> {
        Some(v.iter().copied().collect())
    }

    fn at_slot(code: &Code, slot: usize) -> usize {
        code.idx_at_slot(slot as i64).unwrap()
    }

    #[test]
    fn call_records_r1_to_r3() {
        let [a, b] = lddw(2, X);
        // slots 0-1: lddw r2, X; 2: r3 = 32; 3: call sol_memcmp_; 4: exit
        let prog = [a, b, mov(3, 32), syscall(MEMCMP), exit()];
        let (code, r) = snaps(&prog, &[0], true);
        let calls = &r.snapshots[&0].calls;
        // r1 is a parameter of the exported root, so unknown.
        assert_eq!(
            one(&calls[&at_slot(&code, 3)]).regs,
            regs![R2 => set(&[X]), R3 => set(&[32])]
        );
    }

    #[test]
    fn parameter_resolved_through_caller() {
        // root: lddw r1, X; call W; exit.  W (slot 4): r3 = 32; call sol_memcmp_; exit
        let [a, b] = lddw(1, X);
        let prog = [
            a,
            b,
            call_to(2, 4),
            exit(),
            mov(3, 32),
            syscall(MEMCMP),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 4)];
        assert_eq!(one(&w.calls[&at_slot(&code, 5)]).regs[R1], set(&[X]));
    }

    #[test]
    fn conditional_jump_operands_immediate_and_register() {
        let [a, b] = lddw(2, X);
        // 0: if r1 == 7 goto 1; 1-2: lddw r2, X; 3: if r1 != r2 goto 4; 4: exit
        let prog = [
            instr(0x15, 1, 0, 0, 7),
            a,
            b,
            instr(0x5d, 1, 2, 0, 0),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let jumps = &r.snapshots[&0].jumps;
        assert_eq!(*one(&jumps[&at_slot(&code, 0)]), [None, set(&[7])]);
        assert_eq!(*one(&jumps[&at_slot(&code, 3)]), [None, set(&[X])]);
    }

    #[test]
    fn xor_operands() {
        let [a, b] = lddw(2, X);
        // 0-1: lddw r2, X; 2: r1 ^= r2; 3: exit
        let prog = [a, b, instr(OP_XOR64_REG, 1, 2, 0, 0), exit()];
        let (code, r) = snaps(&prog, &[0], true);
        assert_eq!(
            *one(&r.snapshots[&0].xors[&at_slot(&code, 2)]),
            [None, set(&[X])]
        );
    }

    #[test]
    fn stores_record_address_value_and_size() {
        let [a, b] = lddw(1, X);
        // 0-1: lddw r1, X; 2: r2 = 5; 3: *(u64 *)(r1 + 8) = r2; 4: *(u32 *)(r1 + 0) = 9; 5: exit
        let prog = [
            a,
            b,
            mov(2, 5),
            instr(0x7b, 1, 2, 8, 0),
            instr(0x62, 1, 0, 0, 9),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let stores = &r.snapshots[&0].stores;
        assert_eq!(
            *one(&stores[&at_slot(&code, 3)]),
            Store {
                addr: set(&[X + 8]),
                value: set(&[5]),
                size: 8,
                place: None,
            }
        );
        assert_eq!(
            *one(&stores[&at_slot(&code, 4)]),
            Store {
                addr: set(&[X]),
                value: set(&[9]),
                size: 4,
                place: None,
            }
        );
    }

    #[test]
    fn stores_and_xors_not_recorded_where_encodings_differ() {
        let [a, b] = lddw(1, X);
        let prog = [
            a,
            b,
            instr(0x7b, 1, 2, 8, 0),
            instr(OP_XOR64_REG, 1, 2, 0, 0),
            instr(0x15, 1, 0, 0, 7),
            exit(),
        ];
        let (_, r) = snaps(&prog, &[0], false);
        let s = &r.snapshots[&0];
        assert!(s.stores.is_empty() && s.xors.is_empty());
        assert_eq!(s.jumps.len(), 1, "jumps are still recorded");
    }

    #[test]
    fn unreachable_function_has_no_snapshots() {
        // root exits at once; slots 2-4 are never reached
        let prog = [mov(0, 0), exit(), mov(3, 32), syscall(MEMCMP), exit()];
        let (_, r) = snaps(&prog, &[0], true);
        assert_eq!(r.snapshots.keys().copied().collect::<Vec<_>>(), vec![0]);
        assert!(r.snapshots[&0].calls.is_empty());
    }

    // --- lddw values, load addresses, unresolved call arguments ---

    #[test]
    fn lddw_values_and_load_addresses() {
        let [a, b] = lddw(1, X);
        // 0-1: lddw r1, X; 2: r1 += 0x20; 3: r2 = *(u64 *)(r1 + 8); 4: exit
        let prog = [
            a,
            b,
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20),
            instr(0x79, 2, 1, 8, 0),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let s = &r.snapshots[&0];
        assert_eq!(s.lddws, BTreeMap::from([(at_slot(&code, 0), X)]));
        assert_eq!(*one(&s.mem_loads[&at_slot(&code, 3)]), set(&[X + 0x28]));
    }

    #[test]
    fn raw_call_arguments_keep_entry_values() {
        // W (slot 4) forwards its own r1..r3 to sol_memcmp_ after saving r2 in r8
        // and putting it back, as the toolchain's memcmp does.
        // root: lddw r2, X; r3 = 32; call W; exit
        let [a, b] = lddw(2, X);
        let prog = [
            a,
            b,                                     // slots 0-1
            mov(3, 32),                            // 2
            call_to(3, 5),                         // 3
            exit(),                                // 4
            instr(sbpf::OP_MOV64_REG, 8, 2, 0, 0), // 5: r8 = r2
            mov(2, 0),                             // 6: r2 clobbered
            instr(sbpf::OP_MOV64_REG, 2, 8, 0, 0), // 7: r2 = r8
            syscall(MEMCMP),                       // 8
            exit(),                                // 9
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 5)];
        assert_eq!(
            one(&w.calls[&at_slot(&code, 8)]).raw.regs,
            on_entry().with(R8, Val::Entry(R2, Pointers::NONE, Offset::at(0)))
        );
        // Resolved through the caller, r2 and r3 are the constants it passed.
        let site = &one(&w.calls[&at_slot(&code, 8)]).regs;
        assert_eq!([&site[R2], &site[R3]], [&set(&[X]), &set(&[32])]);
        // The caller's own call to W carries the values the rules read.
        let site = &one(&r.snapshots[&0].calls[&at_slot(&code, 3)]).regs;
        assert_eq!([&site[R2], &site[R3]], [&set(&[X]), &set(&[32])]);
    }

    #[test]
    fn rearranged_argument_is_not_an_entry_value() {
        // W changes r2 before the syscall: r2 = r2 + 8. No longer Entry(2).
        let prog = [
            call_to(0, 2),                         // 0: call W
            exit(),                                // 1
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8), // 2: r2 += 8
            syscall(MEMCMP),                       // 3
            exit(),                                // 4
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 2)];
        assert_eq!(
            one(&w.calls[&at_slot(&code, 3)]).raw.regs,
            on_entry().with(R2, Val::Entry(R2, Pointers::NONE, Offset::at(8)))
        );
    }

    /// Every register but r10 holding its value on entry.
    fn on_entry() -> Regs<Val> {
        let mut regs = Regs::default();
        for r in Reg::inputs() {
            regs[r] = Val::Entry(r, Pointers::NONE, Offset::at(0));
        }
        regs
    }

    /// The raw values of `reg` at the call that ends `prog`, analysed as one function: one per
    /// state reaching the call.
    fn raw_states_before_last(prog: &[[u8; 8]], reg: Reg) -> Vec<Val> {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None);
        let last = code.instrs.len() - 1;
        info.raw.calls[&last]
            .iter()
            .map(|c| c.regs[reg].clone())
            .collect()
    }

    /// The raw value of `reg` at the call that ends `prog`, where one state reaches it.
    fn raw_before_last(prog: &[[u8; 8]], reg: Reg) -> Val {
        match &raw_states_before_last(prog, reg)[..] {
            [v] => v.clone(),
            vs => panic!("one state expected: {vs:?}"),
        }
    }

    #[test]
    fn frame_pointer_gives_stack_addresses() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            mov(4, 16),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_REG, 2, 4, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::at(-64)));
        assert_eq!(raw_before_last(&prog, R2), Val::Stack(Offset::at(16)));
    }

    #[test]
    fn moving_the_frame_pointer_moves_stack_addresses() {
        let prog = [
            instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::at(-32)));
    }

    #[test]
    fn unmodelled_frame_pointer_move_loses_stack_addresses() {
        let prog = [
            instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
        ];
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = false;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None);
        assert_eq!(one(&info.raw.calls[&2]).regs[R1], Val::Unknown);
    }

    #[test]
    fn different_stack_addresses_stay_apart_on_their_paths() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
            instr(0x15, 2, 0, 1, 0),                // 1: if r2 == 0 goto 3
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8), // 2
            syscall(CURVE),                         // 3
        ];
        let mut r1 = raw_states_before_last(&prog, R1);
        r1.sort_by_key(|v| v.stack_at());
        assert_eq!(r1, [Val::Stack(Offset::at(-8)), Val::Stack(Offset::ZERO)]);
    }

    #[test]
    fn stores_to_the_stack_record_stack_addresses() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -32),
            instr(0x7b, 10, 2, -48, 0), // stxdw [r10 - 48], r2
            exit(),
        ];
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None);
        assert_eq!(
            *one(&info.raw.stores[&2]),
            (Val::Stack(Offset::at(-48)), Val::Stack(Offset::at(-32)), 8)
        );
    }

    #[test]
    fn stack_addresses_are_not_constants() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
            exit(),
        ];
        assert_eq!(selectors_of(&run(&prog, &[0])), vec![None]);
    }

    #[test]
    fn values_loaded_from_places_are_stored_as_loaded() {
        let prog = [
            instr(0x71, 1, 10, -72, 0), // r1 = *(u8 *)(r10 - 72): the frame
            instr(0x73, 10, 1, -15, 0), // *(u8 *)(r10 - 15) = r1
            instr(0x71, 2, 3, 4, 0),    // r2 = *(u8 *)(r3 + 4): memory an argument points to
            instr(0x73, 10, 2, -14, 0), // *(u8 *)(r10 - 14) = r2
            instr(0x27, 0, 0, 0, 3),    // r0 *= 3: not modelled, so unknown
            instr(0x71, 4, 0, 0, 0),    // r4 = *(u8 *)(r0 + 0)
            instr(0x73, 10, 4, -13, 0), // *(u8 *)(r10 - 13) = r4
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let stores = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None)
            .raw
            .stores;
        assert_eq!(
            *one(&stores[&1]),
            (
                Val::Stack(Offset::at(-15)),
                Val::Loaded(Place::Frame(Offset::at(-72)), 1),
                1
            )
        );
        assert_eq!(
            *one(&stores[&3]),
            (
                Val::Stack(Offset::at(-14)),
                Val::Loaded(Place::arg(R3, Offset::at(4)), 1),
                1
            )
        );
        assert_eq!(
            *one(&stores[&6]),
            (Val::Stack(Offset::at(-13)), Val::Unknown, 1)
        );
    }

    #[test]
    fn stores_take_register_or_immediate_by_class() {
        let prog = [
            mov(1, 7),
            instr(0x63, 10, 1, -8, 0),  // stxw [r10 - 8], r1
            instr(0x73, 10, 1, -9, 0),  // stxb [r10 - 9], r1
            instr(0x6a, 10, 0, -12, 5), // sth  [r10 - 12], 5
            instr(0x7a, 10, 0, -24, 6), // stdw [r10 - 24], 6
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let stores = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None)
            .raw
            .stores;
        let values: Vec<Val> = (1..=4).map(|i| one(&stores[&i]).1.clone()).collect();
        assert_eq!(values, [consts(7), consts(7), consts(5), consts(6)]);
    }

    /// r1..r3 at the call that ends `prog`, and the stack slots recorded there.
    fn at_last_call(prog: &[[u8; 8]]) -> (Regs<Val>, Slots) {
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let raw = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None).raw;
        let last = code.instrs.len() - 1;
        let call = one(&raw.calls[&last]).clone();
        (call.regs, call.slots)
    }

    const STXDW: u8 = 0x7b;
    const LDXDW: u8 = 0x79;

    #[test]
    fn slots_behind_a_recorded_pointer_are_recorded() {
        // *(r10 - 64) = 7; *(r10 - 8) = r10 - 64; r2 = r10 - 8; call: r2 is a pointer to a
        // pointer, and the slot it reaches is recorded too.
        let (regs, slots) = at_last_call(&[
            mov(1, 7),
            instr(STXDW, 10, 1, -64, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            instr(STXDW, 10, 1, -8, 0),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -8),
            mov(1, 0),
            syscall(CURVE),
        ]);
        assert_eq!(regs[R2], Val::Stack(Offset::at(-8)));
        assert_eq!(slots[&-8], Val::Stack(Offset::at(-64)));
        assert_eq!(slots[&-64], consts(7));
    }

    #[test]
    fn a_spilled_register_reloads_as_its_value() {
        let (regs, _) = at_last_call(&[
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            instr(STXDW, 10, 1, -8, 0), // spill r1 = r10 - 64
            mov(1, 0),
            instr(LDXDW, 2, 10, -8, 0), // reload into r2
            syscall(CURVE),
        ]);
        assert_eq!(regs[R2], Val::Stack(Offset::at(-64)));
    }

    #[test]
    fn a_narrower_store_forgets_the_slot_it_overlaps() {
        let (regs, _) = at_last_call(&[
            mov(1, 7),
            instr(STXDW, 10, 1, -8, 0),
            instr(0x72, 10, 0, -5, 9), // stb [r10 - 5], 9: inside the slot at -8
            instr(LDXDW, 2, 10, -8, 0),
            syscall(CURVE),
        ]);
        assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-8)), 8));
    }

    #[test]
    fn a_slot_known_on_one_path_only_is_not_known_after_they_meet() {
        let (regs, _) = at_last_call(&[
            mov(1, 7),                  // 0
            instr(0x45, 3, 0, 1, 1),    // 1: if r3 & 1 goto 3, bounding nothing
            instr(STXDW, 10, 1, -8, 0), // 2
            instr(LDXDW, 2, 10, -8, 0), // 3
            syscall(CURVE),             // 4
        ]);
        assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-8)), 8));
    }

    #[test]
    fn a_hash_forgets_only_its_output() {
        // Slots at -64 and -24, then sol_sha256 writing 32 bytes at r10 - 40: the slot at -24 is
        // inside the output, the one at -64 is not.
        let prog = [
            mov(1, 7),
            instr(STXDW, 10, 1, -64, 0),
            instr(STXDW, 10, 1, -24, 0),
            instr(sbpf::OP_MOV64_REG, 3, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -40),
            syscall("sol_sha256"),
            instr(LDXDW, 1, 10, -64, 0),
            instr(LDXDW, 2, 10, -24, 0),
            syscall(CURVE),
        ];
        let (regs, _) = at_last_call(&prog);
        assert_eq!(regs[R1], consts(7));
        assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-24)), 8));
    }

    #[test]
    fn a_call_with_unknown_writes_forgets_the_stack_it_is_passed() {
        // r1 = r10 - 32 is passed to a callee with no summary: the slot at -16 (above it) may be
        // written, the one at -48 (below it) may not.
        let prog = [
            mov(2, 7),
            instr(STXDW, 10, 2, -48, 0),
            instr(STXDW, 10, 2, -16, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            call_to(5, 9),
            instr(LDXDW, 1, 10, -48, 0),
            instr(LDXDW, 2, 10, -16, 0),
            syscall(CURVE),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let raw = analyze_function(&code, &calls, &Stops::default(), 0, &|_| None).raw;
        let site = &one(&raw.calls[&8]).regs;
        assert_eq!(
            [&site[R1], &site[R2]],
            [&consts(7), &Val::Loaded(Place::Frame(Offset::at(-16)), 8)]
        );
    }

    /// r2 at the curve call in: spill 7 at r10 - 16; call `callee` (at slot 12) with r1 = r10 - 72,
    /// r2 = r10 - 200, r3 = `len`; reload r2 from r10 - 16. With the summaries.
    fn spill_across(len: i32, callee: &[[u8; 8]]) -> (Val, RangeResult) {
        let mut prog = vec![
            mov(6, 7),
            instr(STXDW, 10, 6, -16, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -72),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -200),
            mov(3, len),
            call_to(7, 12),
            instr(LDXDW, 2, 10, -16, 0),
            mov(1, 0),
            syscall(CURVE),
            exit(),
        ];
        prog.extend_from_slice(callee);
        let (_, r) = snaps(&prog, &[0], true);
        (one(&r.snapshots[&0].calls[&10]).raw[R2].clone(), r)
    }

    fn memcpy_wrapper() -> [[u8; 8]; 2] {
        [syscall("sol_memcpy_"), exit()]
    }

    /// The effects of a function writing `len` bytes from `offset` in r1's memory, returning with
    /// the partial store of `runs`.
    fn writes_r1<const N: usize>(
        offset: i64,
        len: Len,
        runs: [(ArgMemory, Contents); N],
    ) -> Effects {
        let m = ArgMemory {
            reg: R1,
            pointers: Pointers::NONE,
            offset: Offset::at(offset),
            len,
        };
        [
            Effect::from(MayEffect::Writes(Memory::Arg(m))),
            Effect::from(MustEffect::Returns(Returns::Always(
                runs.into_iter().collect(),
            ))),
        ]
        .into()
    }

    /// `v` in the 8 bytes `offset` bytes into `reg`'s memory.
    fn constant(reg: Reg, offset: i64, v: i64) -> (ArgMemory, Contents) {
        (
            ArgMemory::word(reg, Pointers::NONE, offset),
            Contents::Constant {
                width: 8,
                values: [v].into(),
            },
        )
    }

    /// The partial store a function with `effects` returns with.
    fn returned_store(effects: &Effects) -> &PartialStore {
        match effects.must().returns() {
            Some(Returns::Always(store)) => store,
            returns => panic!("returning alike at every exit expected: {returns:?}"),
        }
    }

    #[test]
    fn a_copy_ending_below_a_slot_keeps_it() {
        // 56 bytes from r10 - 72 end at r10 - 16, where the spill starts.
        let (r2, r) = spill_across(56, &memcpy_wrapper());
        assert_eq!(r2, consts(7));
        // The wrapper returns with r1's memory over r3 bytes holding what r2's held.
        let copied = (r1_over_r3(), Contents::CopyOf(start(R2, 0)));
        assert_eq!(r.summaries[&12], writes_r1(0, Len::Reg(R3), [copied]));
    }

    #[test]
    fn a_copy_over_a_slot_sets_it_to_what_was_copied() {
        // 64 bytes from r10 - 200 to r10 - 72: the spill at r10 - 16 now holds what r10 - 144 did.
        let (r2, _) = spill_across(64, &memcpy_wrapper());
        assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-144)), 8));
    }

    /// r1's memory over r3 bytes.
    fn r1_over_r3() -> ArgMemory {
        ArgMemory {
            len: Len::Reg(R3),
            ..ArgMemory::word(R1, Pointers::NONE, 0)
        }
    }

    /// `offset` bytes into `reg`'s memory.
    fn start(reg: Reg, offset: i64) -> ArgStart {
        ArgStart {
            reg,
            pointers: Pointers::NONE,
            offset,
        }
    }

    /// The value r2 holds at the curve call at instruction `prog.len() + 1`, after `prog`, in a
    /// function given its registers.
    fn r2_after(prog: &[[u8; 8]]) -> Val {
        let mut prog = prog.to_vec();
        let curve = prog.len() + 1;
        prog.extend([mov(1, 0), syscall(CURVE), exit()]);
        let (_, r) = snaps(&prog, &[0], true);
        one(&r.snapshots[&0].calls[&curve]).raw[R2].clone()
    }

    #[test]
    fn a_load_reads_what_the_function_wrote_to_memory_it_is_given() {
        // *r1 = 5, then r2 = *r1.
        let wrote = [
            mov(6, 5),
            instr(STXDW, 1, 6, 0, 0),
            instr(LDXDW, 2, 1, 0, 0),
        ];
        assert_eq!(r2_after(&wrote), consts(5));
        // *(r1 + 8) = *r2, then r2 = *(r1 + 8): what r2's memory held.
        let copied = [
            instr(LDXDW, 6, 2, 0, 0),
            instr(STXDW, 1, 6, 8, 0),
            instr(LDXDW, 2, 1, 8, 0),
        ];
        assert_eq!(r2_after(&copied), loaded_arg(R2, 0));
        // A byte written into the 5 in between: the word is no longer known.
        let overwritten = [
            mov(6, 5),
            instr(STXDW, 1, 6, 0, 0),
            instr(0x72, 1, 0, 3, 0),
            instr(LDXDW, 2, 1, 0, 0),
        ];
        assert_eq!(r2_after(&overwritten), loaded_arg(R1, 0));
    }

    #[test]
    fn a_wrapper_given_the_length_returns_with_its_callees_copy() {
        // The callee at 12 calls the memcpy wrapper at 14 with its own r1, r2 and r3.
        let (_, r) = spill_across(
            0,
            &[call_to(12, 14), exit(), syscall("sol_memcpy_"), exit()],
        );
        let copied = PartialStore::unit(r1_over_r3(), Contents::CopyOf(start(R2, 0)));
        assert_eq!(returned_store(&r.summaries[&12]), &copied);
    }

    #[test]
    fn a_copy_from_the_frame_returns_with_what_the_frame_held() {
        // The callee at 12: 7 at r10 - 8, copied 8 bytes to r1.
        let (_, r) = spill_across(
            0,
            &[
                mov(6, 7),
                instr(STXDW, 10, 6, -8, 0),
                instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
                instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -8),
                mov(3, 8),
                syscall("sol_memcpy_"),
                exit(),
            ],
        );
        let held = PartialStore::from_iter([constant(R1, 0, 7)]);
        assert_eq!(returned_store(&r.summaries[&12]), &held);
    }

    #[test]
    fn a_copy_of_memory_written_first_takes_what_was_written() {
        // The callee at 12: *r2 = 5, then 8 bytes copied from r2 to r1.
        let (_, r) = spill_across(
            0,
            &[
                instr(0x7a, 2, 0, 0, 5),
                mov(3, 8),
                syscall("sol_memcpy_"),
                exit(),
            ],
        );
        let held = PartialStore::from_iter([constant(R1, 0, 5)]);
        assert_eq!(returned_store(&r.summaries[&12]), &held);
    }

    #[test]
    fn a_callee_writing_at_an_index_not_known_forgets_only_from_where_it_is_given() {
        // 7 spilled at r10 - 200, below r1 = r10 - 72; the callee at 9 writes at r1 + 8 * r2.
        let prog = [
            mov(6, 7),
            instr(STXDW, 10, 6, -200, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -72),
            call_to(4, 9),
            instr(LDXDW, 2, 10, -200, 0),
            mov(1, 0),
            syscall(CURVE),
            exit(),
            instr(0x27, 2, 0, 0, 8),
            instr(sbpf::OP_ADD64_REG, 1, 2, 0, 0),
            instr(0x7a, 1, 0, 0, 1),
            exit(),
        ];
        let (_, r) = snaps(&prog, &[0], true);
        let written = |e: &MayEffect| matches!(e, MayEffect::Writes(Memory::Arg(m)) if m.offset.lo().is_none());
        assert!(r.summaries[&9].may().any(written));
        assert_eq!(one(&r.snapshots[&0].calls[&7]).raw[R2], consts(7));
    }

    #[test]
    fn a_callee_writing_through_a_loaded_pointer_forgets_it() {
        // r1 = *r1; *r1 = 1: the pointer read could be into the caller's frame anywhere above r1.
        // The callee writes, and returns with, the 8 bytes behind the pointer r1 points to.
        let (r2, r) = spill_across(
            0,
            &[instr(LDXDW, 1, 1, 0, 0), instr(0x7a, 1, 0, 0, 1), exit()],
        );
        assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-16)), 8));
        let behind = ArgMemory::word(R1, Pointers::at(0), 0);
        let returned = PartialStore::unit(
            behind,
            Contents::Constant {
                width: 8,
                values: [1].into(),
            },
        );
        let expected = [
            Effect::from(MayEffect::Writes(Memory::Arg(behind))),
            Effect::from(MustEffect::Returns(Returns::Always(returned))),
        ];
        assert_eq!(r.summaries[&12], expected.into());
    }

    #[test]
    fn a_callee_writes_through_its_callees() {
        // The callee stores 8 bytes at r1 + 8, and passes r1 + 16 to a memcpy wrapper with
        // r3 = 8: two 8-byte writes, joined, at 8..24 from r1.
        let (_, r) = spill_across(
            0,
            &[
                instr(0x7a, 1, 0, 8, 1),
                instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 16),
                mov(3, 8),
                call_to(15, 17),
                exit(),
                syscall("sol_memcpy_"),
                exit(),
            ],
        );
        // On the only path, the stored 1 at r1 + 8, and what r2's first 8 bytes held at r1 + 16.
        let copied = (
            ArgMemory::word(R1, Pointers::NONE, 16),
            Contents::CopyOf(start(R2, 0)),
        );
        assert_eq!(
            r.summaries[&12],
            writes_r1(8, Len::Fixed(16), [constant(R1, 8, 1), copied])
        );
    }

    #[test]
    fn a_function_ending_in_a_call_that_never_returns_stops_there() {
        // f at 0: r1 = 5; call p, which panics. h at 2, right after: the curve call, then exit.
        let prog = [
            mov(1, 5),
            call_to(1, 5),
            syscall(CURVE),
            exit(),
            exit(),
            syscall("sol_panic_"),
        ];
        let (_, r) = snaps(&prog, &[0, 2], true);
        // The curve call is h's alone: f does not run on into it.
        assert!(r.snapshots[&0].calls.keys().all(|&site| site != 2));
        assert!(r.snapshots[&2].calls.contains_key(&2));
    }

    #[test]
    fn a_cycle_settles_on_the_writes_of_its_members() {
        // f at 12: *r1 = 1; unless r2 == 0, call g. g at 16: *(r1 + 8) = 2; unless r2 == 0, call
        // f. Both write 0..16 from r1.
        let (_, r) = spill_across(
            0,
            &[
                instr(0x7a, 1, 0, 0, 1),
                instr(0x15, 2, 0, 1, 0),
                call_to(14, 16),
                exit(),
                instr(0x7a, 1, 0, 8, 2),
                instr(0x15, 2, 0, 1, 0),
                call_to(18, 12),
                exit(),
            ],
        );
        // Neither constant is left on every exit: where r2 == 0 each returns with only its own,
        // and the other may write over it.
        let both = writes_r1(0, Len::Fixed(16), []);
        assert_eq!(r.summaries[&12], both);
        assert_eq!(r.summaries[&16], both);
    }

    /// The secp256k1 program ID's first and last 8 bytes, as little-endian words.
    const KEY_FIRST: i64 = 0xf0cc50f020fcc604_u64 as i64;
    const KEY_LAST: i64 = 0x2012e83028;

    /// A caller giving `getter` (at slot 7) r1 = r10 - 32, then reading the first 8 bytes back
    /// into r2 for a curve call at instruction 5.
    fn returned_through_r1(getter: &[[u8; 8]]) -> (Code, RangeResult) {
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            call_to(2, 7),
            instr(LDXDW, 2, 10, -32, 0),
            mov(1, 0),
            syscall(CURVE),
            exit(),
        ];
        prog.extend_from_slice(getter);
        snaps(&prog, &[0], true)
    }

    #[test]
    fn a_key_returned_through_a_pointer_is_on_the_callers_stack() {
        // As `fn id() -> Pubkey`: the key's words stored at *r1 from lddws (two of four here).
        let [a, b] = lddw(2, KEY_LAST);
        let [c, d] = lddw(2, KEY_FIRST);
        let getter = [
            a,
            b,
            instr(STXDW, 1, 2, 0x18, 0),
            c,
            d,
            instr(STXDW, 1, 2, 0, 0),
            exit(),
        ];
        let (code, r) = returned_through_r1(&getter);
        let store =
            PartialStore::from_iter([constant(R1, 0, KEY_FIRST), constant(R1, 0x18, KEY_LAST)]);
        assert_eq!(returned_store(&r.summaries[&at_slot(&code, 7)]), &store);
        assert_eq!(one(&r.snapshots[&0].calls[&5]).raw[R2], consts(KEY_FIRST));
    }

    #[test]
    fn a_value_held_on_one_path_only_is_not_kept() {
        // if r3 == 0 skip the store; *r1 = 5; exit.
        let getter = [instr(0x15, 3, 0, 1, 0), instr(0x7a, 1, 0, 0, 5), exit()];
        let (code, r) = returned_through_r1(&getter);
        let getter = &r.summaries[&at_slot(&code, 7)];
        let writes = getter.may().filter(|e| matches!(e, MayEffect::Writes(_)));
        assert_eq!(writes.count(), 1);
        assert!(returned_store(getter).is_empty());
        assert_eq!(
            one(&r.snapshots[&0].calls[&5]).raw[R2],
            Val::Loaded(Place::Frame(Offset::at(-32)), 8)
        );
    }

    #[test]
    fn constants_held_on_different_paths_are_a_case_each() {
        // if r3 == 0 { *r1 = 5 } else { *r1 = 6 }: two IDs, say, by a flag. The word written tells
        // the exits apart, and the caller reads back each in a state of its own.
        let getter = [
            instr(0x15, 3, 0, 2, 0),
            instr(0x7a, 1, 0, 0, 6),
            exit(),
            instr(0x7a, 1, 0, 0, 5),
            exit(),
        ];
        let (code, r) = returned_through_r1(&getter);
        let word = ArgMemory::word(R1, Pointers::NONE, 0);
        let holding = |v: i64| {
            PartialStore::unit(
                word,
                Contents::Constant {
                    width: 8,
                    values: [v].into(),
                },
            )
        };
        let returns = Returns::By {
            result: ResultAt::Memory(word),
            cases: [(5, holding(5)), (6, holding(6))].into(),
            otherwise: None,
        };
        let getter = &r.summaries[&at_slot(&code, 7)];
        assert_eq!(getter.must().returns(), Some(&returns));
        let held: Vec<Val> = r.snapshots[&0].calls[&5]
            .iter()
            .map(|c| c.raw[R2].clone())
            .collect();
        assert_eq!(held, [Val::Consts([5].into()), Val::Consts([6].into())]);
    }

    #[test]
    fn a_wrapper_returns_with_what_its_callee_returns_with() {
        // The getter at 7 calls the one at 9 with its own r1: *r1 = 5.
        let getter = [call_to(7, 9), exit(), instr(0x7a, 1, 0, 0, 5), exit()];
        let (code, r) = returned_through_r1(&getter);
        assert_eq!(
            returned_store(&r.summaries[&at_slot(&code, 7)]),
            &PartialStore::from_iter([constant(R1, 0, 5)])
        );
        assert_eq!(one(&r.snapshots[&0].calls[&5]).raw[R2], consts(5));
    }

    #[test]
    fn a_store_through_another_argument_forgets_what_was_held() {
        // *r1 = 5; *r2 = 6: r2 may point into r1's memory, so only the 6 is known to be left.
        let getter = [instr(0x7a, 1, 0, 0, 5), instr(0x7a, 2, 0, 0, 6), exit()];
        let (code, r) = returned_through_r1(&getter);
        assert_eq!(
            returned_store(&r.summaries[&at_slot(&code, 7)]),
            &PartialStore::from_iter([constant(R2, 0, 6)])
        );
    }

    /// `copy` (moving r1 and r2 to the stack or not, setting r3, calling a copy), then a curve call
    /// at the instruction after, with r1 = r10 - 32: the frame slots known there.
    fn slots_after(copy: &[[u8; 8]], callees: &[[u8; 8]]) -> (Code, RangeResult, Slots) {
        let mut prog = copy.to_vec();
        let curve = prog.len() + 2;
        prog.extend([
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            syscall(CURVE),
            exit(),
        ]);
        prog.extend_from_slice(callees);
        let (code, r) = snaps(&prog, &[0], true);
        let slots = one(&r.snapshots[&0].calls[&curve]).raw.slots.clone();
        (code, r, slots)
    }

    /// r1 = r10 + `offset`.
    fn r1_at(offset: i32) -> [[u8; 8]; 2] {
        [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, offset),
        ]
    }

    /// The 8 bytes `offset` bytes into `reg`'s memory, as loaded.
    fn loaded_arg(reg: Reg, offset: i64) -> Val {
        Val::Loaded(Place::arg(reg, Offset::at(offset)), 8)
    }

    #[test]
    fn a_copy_from_argument_memory_leaves_what_it_held_in_the_frame() {
        // memcpy(r10 - 32, r2, 32): the slots hold r2's first 32 bytes, as a key copied from an
        // account would.
        let [a, b] = r1_at(-32);
        let (_, _, slots) = slots_after(&[a, b, mov(3, 32), syscall("sol_memcpy_")], &[]);
        let copied: Vec<(i64, Val)> = (0..4)
            .map(|j| (-32 + 8 * j, loaded_arg(R2, 8 * j)))
            .collect();
        assert_eq!(slots.into_iter().collect::<Vec<_>>(), copied);
    }

    #[test]
    fn a_copy_in_the_frame_reads_what_was_there_before_the_call() {
        // 1 and 2 at r10 - 32 and r10 - 24, moved 8 bytes up by memmove(r10 - 24, r10 - 32, 16).
        let [a, b] = r1_at(-24);
        let (_, _, slots) = slots_after(
            &[
                mov(6, 1),
                instr(STXDW, 10, 6, -32, 0),
                mov(6, 2),
                instr(STXDW, 10, 6, -24, 0),
                a,
                b,
                instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
                instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -32),
                mov(3, 16),
                syscall("sol_memmove_"),
            ],
            &[],
        );
        let moved = [(-32, consts(1)), (-24, consts(1)), (-16, consts(2))];
        assert_eq!(slots.into_iter().collect::<Vec<_>>(), moved);
    }

    #[test]
    fn a_function_copying_its_argument_returns_with_the_copy() {
        // The callee at 5 copies 16 bytes from r2's memory to r1's; the caller passes r10 - 32 and
        // its own r2.
        let [a, b] = r1_at(-32);
        let (code, r, slots) = slots_after(
            &[a, b, call_to(2, 7)],
            &[mov(3, 16), syscall("sol_memcpy_"), exit()],
        );
        // One run of 16 bytes: the copy syscall's, with r3 = 16, kept word by word and merged.
        let r2 = ArgStart {
            reg: R2,
            pointers: Pointers::NONE,
            offset: 0,
        };
        let r1 = ArgMemory {
            len: Len::Fixed(16),
            ..ArgMemory::word(R1, Pointers::NONE, 0)
        };
        let store = PartialStore::unit(r1, Contents::CopyOf(r2));
        assert_eq!(returned_store(&r.summaries[&at_slot(&code, 7)]), &store);
        let in_the_frame = [(-32, loaded_arg(R2, 0)), (-24, loaded_arg(R2, 8))];
        assert_eq!(slots.into_iter().collect::<Vec<_>>(), in_the_frame);
    }

    #[test]
    fn a_cycle_writing_further_on_every_pass_writes_with_no_upper_bound() {
        // f at 12: *r1 = 1; r1 += 8; unless r2 == 0, call f: one more slot each round.
        let (r2, r) = spill_across(
            0,
            &[
                instr(0x7a, 1, 0, 0, 1),
                instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8),
                instr(0x15, 2, 0, 1, 0),
                call_to(15, 12),
                exit(),
            ],
        );
        // The 1 stays at r1 + 0: the call writes only from r1 + 8 up.
        assert_eq!(
            r.summaries[&12],
            writes_r1(0, Len::Unbounded, [constant(R1, 0, 1)])
        );
        assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-16)), 8));
    }

    #[test]
    fn loads_through_pointers_read_from_an_argument_name_the_memory_behind_them() {
        // r5 = *(r2 + 8); r4 = *(r5 + 16); r3 = *(r4 + 24): through two pointers, as far as a path
        // goes; r0 = *(r3 + 0) would take a third.
        let (regs, _) = at_last_call(&[
            instr(LDXDW, 5, 2, 8, 0),
            instr(LDXDW, 4, 5, 16, 0),
            instr(LDXDW, 3, 4, 24, 0),
            instr(LDXDW, 0, 3, 0, 0),
            syscall(CURVE),
        ]);
        let behind = |pointers: &[i64], offset: i64| {
            let pointers = pointers
                .iter()
                .try_fold(Pointers::NONE, |p, &at| p.then(at))
                .unwrap();
            let place = Place::Arg {
                reg: R2,
                pointers,
                offset: Offset::at(offset),
            };
            Val::Loaded(place, 8)
        };
        assert_eq!(regs[R5], Val::Loaded(Place::arg(R2, Offset::at(8)), 8));
        assert_eq!(regs[R4], behind(&[8], 16));
        assert_eq!(regs[R3], behind(&[8, 16], 24));
        assert_eq!(regs[R0], Val::Unknown);
        assert_eq!(format!("{:?}", regs[R3]), "Loaded(Arg(r2[8][16], 24), 8)");
    }

    #[test]
    fn a_pointer_too_far_into_memory_for_a_path_names_nothing() {
        // r5 = *(r2 + 0x8000): past what a path's 16-bit offsets hold, so a load through it is
        // not given a place, rather than a wrong one.
        let (regs, _) = at_last_call(&[
            instr(LDXDW, 5, 2, 0x7ff8, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8),
            instr(LDXDW, 4, 2, 0x7ff8, 0),
            instr(LDXDW, 3, 4, 0, 0),
            syscall(CURVE),
        ]);
        assert_eq!(regs[R4], Val::Loaded(Place::arg(R2, Offset::at(0x8000)), 8));
        assert_eq!(regs[R3], Val::Unknown);
        assert!(regs[R5].place().is_some());
    }

    #[test]
    fn a_call_records_every_known_slot_of_the_frame() {
        let (_, slots) = at_last_call(&[
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -64),
            instr(STXDW, 10, 2, -32, 0), // a slice's address
            instr(0x7a, 10, 0, -24, 32), // stdw [r10 - 24], 32: its length
            instr(0x7a, 10, 0, -72, 5),  // below r1, recorded too
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            syscall("sol_sha256"),
        ]);
        let known = [
            (-72, consts(5)),
            (-32, Val::Stack(Offset::at(-64))),
            (-24, consts(32)),
        ];
        assert_eq!(slots, known.into_iter().collect());
    }

    /// The value whose closed form is `v`: constants, or an address at a known offset.
    fn value(v: &Val) -> Value {
        let at = |base, o: &Offset| {
            Value::of(Ident::Affine(
                Affine::of(base).plus(o.exact().unwrap()).unwrap(),
            ))
        };
        match v {
            Val::Consts(set) => Value::one_of(set.clone()),
            Val::Stack(o) => at(Base::Frame, o),
            Val::Entry(reg, pointers, o) => at(
                Base::Arg {
                    reg: *reg,
                    pointers: *pointers,
                },
                o,
            ),
            Val::Unknown => Value::default(),
            v => panic!("no value for {v:?}"),
        }
    }

    /// A state with `regs` set (register, value), the rest unknown, and `slots` known.
    fn state(regs: &[(Reg, Val)], slots: &[(i64, Val)]) -> State {
        let mut st = State {
            regs: Regs::default(),
            frame: slots
                .iter()
                .map(|&(offset, ref v)| (Slot { offset, width: 8 }, value(v)))
                .collect(),
            store: Runs::default(),
            compared: Runs::default(),
            zone: Zone::default(),
        };
        for (reg, v) in regs {
            st.regs[*reg] = value(v);
        }
        st
    }

    /// What the rules see of register `r` in `st`.
    fn closed(st: &State, r: Reg) -> Val {
        st.regs[r].closed(&st.zone)
    }

    /// What the rules see of `st`'s frame slots.
    fn closed_slots(st: &State) -> Slots {
        st.frame
            .iter()
            .map(|(k, v)| (k.offset, v.closed(&st.zone)))
            .collect()
    }

    fn consts_of(values: &[i64]) -> Val {
        Val::Consts(values.iter().copied().collect())
    }

    /// The states before instruction `idx` of the function entered at 0 in `prog`, its calls
    /// classified as the scan does, no callee's effects known.
    fn states_before(prog: &[[u8; 8]], idx: usize) -> Vec<State> {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let none = |_: usize| None;
        let step = |i: usize, st: &State| {
            let call = calls.get(&i);
            transfer(i, &code.instrs[i], st, &code, call, effects_at(call, &none))
        };
        let (cfg, state) = block_states(&code, &Stops::default(), &|_| false, 0, &step);
        let mut out = Vec::new();
        for (b, block) in cfg.blocks.iter().enumerate() {
            if let Some(n) = block.instrs.iter().position(|&i| i == idx) {
                for st in &state[b].0 {
                    let before = block.instrs[..n]
                        .iter()
                        .fold(PerState::from_elem(st.clone(), 1), |sts, &i| {
                            sts.iter().flat_map(|st| step(i, st)).collect()
                        });
                    out.extend(before);
                }
            }
        }
        out
    }

    /// compiler-builtins' `memcpy(r1, r2, r3)`, as A3Rq has it: past 15 operations (words and
    /// tail bytes), `sol_memcpy_`; else 8 bytes at a time while whole words remain (`word`, 11),
    /// then a byte at a time to `r3` (`byte`, 21). It returns at 30.
    fn memcpy_loops() -> Vec<[u8; 8]> {
        vec![
            instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 0: r6 = r1
            instr(sbpf::OP_MOV64_REG, 4, 3, 0, 0), // 1: r4 = r3
            instr(0x77, 4, 0, 0, 3),               // 2: r4 >>= 3
            instr(sbpf::OP_MOV64_REG, 1, 4, 0, 0), // 3: r1 = r4
            instr(0x27, 1, 0, 0, -7),              // 4: r1 *= -7
            instr(sbpf::OP_ADD64_REG, 1, 3, 0, 0), // 5: r1 += r3
            instr(0x25, 1, 0, 24, 15),             // 6: if r1 > 15 goto 31
            mov(1, 0),                             // 7: r1 = 0
            mov(5, 8),                             // 8: r5 = 8
            instr(0x2d, 5, 3, 10, 0),              // 9: if r5 > r3 goto 20
            mov(5, 0),                             // 10: r5 = 0
            instr(sbpf::OP_MOV64_REG, 0, 6, 0, 0), // 11 word: r0 = r6
            instr(sbpf::OP_ADD64_REG, 0, 1, 0, 0), // 12: r0 += r1
            instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // 13: r7 = r2
            instr(sbpf::OP_ADD64_REG, 7, 1, 0, 0), // 14: r7 += r1
            instr(LDXDW, 7, 7, 0, 0),              // 15: r7 = *(u64 *)r7
            instr(STXDW, 0, 7, 0, 0),              // 16: *(u64 *)r0 = r7
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8), // 17: r1 += 8
            instr(sbpf::OP_ADD64_IMM, 5, 0, 0, 1), // 18: r5 += 1
            instr(0x2d, 4, 5, -9, 0),              // 19: if r4 > r5 goto 11
            instr(0x7d, 1, 3, 8, 0),               // 20: if r1 s>= r3 goto 29
            instr(sbpf::OP_MOV64_REG, 4, 6, 0, 0), // 21 byte: r4 = r6
            instr(sbpf::OP_ADD64_REG, 4, 1, 0, 0), // 22: r4 += r1
            instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 23: r5 = r2
            instr(sbpf::OP_ADD64_REG, 5, 1, 0, 0), // 24: r5 += r1
            instr(0x71, 5, 5, 0, 0),               // 25: r5 = *(u8 *)r5
            instr(0x73, 4, 5, 0, 0),               // 26: *(u8 *)r4 = r5
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1), // 27: r1 += 1
            instr(0x6d, 3, 1, -8, 0),              // 28: if r3 s> r1 goto 21
            instr(sbpf::OP_MOV64_REG, 0, 6, 0, 0), // 29: r0 = r6
            exit(),                                // 30
            instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0), // 31: r1 = r6
            syscall("sol_memcpy_"),                // 32
            instr(sbpf::OP_JA, 0, 0, -5, 0),       // 33: goto 29
        ]
    }

    /// The affine identity `st` has for register `r`.
    fn affine_of(st: &State, r: Reg) -> Affine {
        st.regs[r]
            .affine()
            .unwrap_or_else(|| panic!("{r:?} holds {:?}", st.regs[r]))
    }

    /// The one state before `idx`, as at a loop's head.
    fn one_state(prog: &[[u8; 8]], idx: usize) -> State {
        let mut states = states_before(prog, idx);
        assert_eq!(states.len(), 1, "one state before {idx}");
        states.remove(0)
    }

    /// The symbol `st` has joined at the start of the block at position `at` for register `r`.
    fn joined(at: u32, r: Reg) -> Sym {
        Sym {
            at: Def::Join(at),
            loc: Loc::Reg(r),
            earlier: false,
        }
    }

    /// The symbol a term names, and its factor.
    fn term_of(a: Affine) -> (Sym, i64) {
        match a.term {
            Term::Sym(s, f) => (s, f),
            term => panic!("{a:?} has term {term:?}"),
        }
    }

    #[test]
    fn a_copy_loop_stores_where_it_loads_at_one_index() {
        let prog = memcpy_loops();
        // At the word loop's head, r5 counts words from 0, and the index r1 is 8 bytes a word.
        let at_head = one_state(&prog, 11);
        let (counter, 1) = term_of(affine_of(&at_head, R5)) else {
            panic!("r5 at the head: {:?}", at_head.regs[R5])
        };
        let index = Affine::sym(counter).scaled(8).unwrap();
        assert_eq!(affine_of(&at_head, R1), index);
        assert!(at_head.zone.proves(Var::Zero, Var::Sym(counter), 0));
        // The load from r2 + index, and the store of what it loaded to r1 + index.
        let at = |base| Affine::added(Affine::of(base), index).unwrap();
        let load = one_state(&prog, 15);
        assert_eq!(affine_of(&load, R7), at(Base::entry(R2)));
        let store = one_state(&prog, 16);
        assert_eq!(affine_of(&store, R0), at(Base::entry(R1)));
        assert_eq!(
            store.regs[R7].ident,
            Some(Ident::Loaded(at(Base::entry(R2)), 8))
        );
        // What the loop has stored so far: r1's memory up to the index, a copy of r2's.
        let copied = Run {
            start: Affine::of(Base::entry(R1)),
            len: index,
            held: Held::Copy(Affine::of(Base::entry(R2))),
        };
        assert_eq!(*at_head.store, vec![copied]);
    }

    #[test]
    fn a_copy_loop_returns_with_the_bytes_up_to_the_length_copied() {
        // Through either loop or the syscall: r1's memory over r3 bytes holds what r2's held.
        let (_, r) = snaps(&memcpy_loops(), &[0], true);
        let copied = (r1_over_r3(), Contents::CopyOf(start(R2, 0)));
        assert_eq!(
            returned_store(&r.summaries[&0]),
            &[copied].into_iter().collect()
        );
    }

    #[test]
    fn a_state_coming_back_to_a_block_drops_what_names_its_symbols() {
        // A state reaching block 3 again: r2 is 1 past r1's value when it last came there.
        let here = joined(3, R1);
        let mut st = state(&[], &[]);
        st.regs[R2] = Value::of(Ident::Affine(Affine::sym(here).plus(1).unwrap()));
        st.regs[R4] = Value::number(7);
        st.zone.add(Var::Sym(here), Var::Zero, 9);
        let mut states = States::default();
        assert!(states.add(&st, Merge::Join, 3));
        let kept = &states.0[0];
        assert_eq!(kept.regs[R2], Value::default());
        assert_eq!(kept.regs[R4], Value::number(7));
        assert_eq!(kept.zone, Zone::default());
    }

    #[test]
    fn paths_disagreeing_on_a_location_give_it_a_symbol_bounded_by_both() {
        // r1 is 0 on one path, 8 on the other: at block 5, its symbol, 0 to 8.
        let zero = state(&[(R1, consts(0))], &[]);
        let eight = state(&[(R1, consts(8))], &[]);
        let mut both = zero.clone();
        assert!(both.merge(&eight, Merge::Join, 5));
        let sym = joined(5, R1);
        assert_eq!(both.regs[R1].ident, Some(Ident::Affine(Affine::sym(sym))));
        assert_eq!(both.zone.bound(Var::Sym(sym), Var::Zero), Some(8));
        assert_eq!(both.zone.bound(Var::Zero, Var::Sym(sym)), Some(0));
        assert_eq!(closed(&both, R1), consts_of(&[0, 8]));
        // A location both paths agree on keeps what it holds; joining again changes nothing.
        assert!(!both.clone().merge(&eight, Merge::Join, 5));
    }

    #[test]
    fn a_location_stepping_with_another_is_counted_by_its_symbol() {
        // r6 counts rounds, 0 then 1; r7 steps 8 bytes through r2's memory: r2 + 8·s.
        let first = state(
            &[
                (R6, consts(0)),
                (R7, Val::Entry(R2, Pointers::NONE, Offset::at(0))),
            ],
            &[],
        );
        let second = state(
            &[
                (R6, consts(1)),
                (R7, Val::Entry(R2, Pointers::NONE, Offset::at(8))),
            ],
            &[],
        );
        let mut both = first.clone();
        assert!(both.merge(&second, Merge::Join, 4));
        let counter = joined(4, R6);
        let expected = Affine {
            base: Base::entry(R2),
            term: Term::Sym(counter, 8),
            k: 0,
        };
        assert_eq!(affine_of(&both, R7), expected);
        assert_eq!(
            closed(&both, R7),
            Val::Entry(R2, Pointers::NONE, range(Some(0), Some(8)))
        );
    }

    #[test]
    fn a_value_computed_and_bounded_on_no_path_gets_no_symbol() {
        // r3 is what an instruction computed on each path, a different one: nothing at the join.
        let computed = |at| {
            let sym = Sym {
                at: Def::Computed(at),
                loc: Loc::Reg(R3),
                earlier: false,
            };
            Value::of(Ident::Affine(Affine::sym(sym)))
        };
        let mut one = state(&[], &[]);
        one.regs[R3] = computed(10);
        let mut other = state(&[], &[]);
        other.regs[R3] = computed(20);
        assert!(one.merge(&other, Merge::Join, 6));
        assert_eq!(one.regs[R3], Value::default());
    }

    #[test]
    fn a_jump_bounds_what_it_compares_on_each_edge() {
        // if r1 s< r3 on the taken edge: r1 - r3 ≤ -1; on the other, r3 - r1 ≤ 0.
        let st = entry_state();
        let decoded = |encoded: [u8; 8]| Code::decode(&encoded, 0, 0).instrs[0];
        let jslt = decoded(instr(0xcd, 1, 3, 4, 0));
        let taken = refined(&st, &jslt, true).expect("taken");
        assert!(taken.zone.proves(Var::Entry(R1), Var::Entry(R3), -1));
        let fallen = refined(&st, &jslt, false).expect("fallen through");
        assert!(fallen.zone.proves(Var::Entry(R3), Var::Entry(R1), 0));
        // Unsigned, below a constant: from 0 up to under it.
        let jlt = decoded(instr(0xa5, 1, 0, 4, 16));
        let below = refined(&st, &jlt, true).expect("taken");
        assert!(below.zone.proves(Var::Entry(R1), Var::Zero, 15));
        assert!(below.zone.proves(Var::Zero, Var::Entry(R1), 0));
        // Unsigned, above a constant: nothing, as it may be negative signed.
        assert!(refined(&st, &jlt, false).expect("fallen through").zone == st.zone);
    }

    #[test]
    fn joining_a_state_that_shares_everything_changes_nothing() {
        let mut cur = state(
            &[(R1, consts(7))],
            &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))],
        );
        let new = cur.clone();
        assert!(!cur.merge(&new, Merge::Join, 1));
    }

    #[test]
    fn equal_slots_in_separate_maps_change_nothing() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.merge(&new, Merge::Join, 1));
        assert_eq!(cur.frame.len(), 2);
    }

    /// `paths` paths from one function's entry, each setting r1 to r10 minus one of `minus` before
    /// they meet at a call: r1 at the call, one per state.
    fn r1_where_paths_meet(minus: &[i32]) -> Vec<Val> {
        // Each path: if r2 == k goto its block; then the blocks, each r1 = r10 - n and a jump to
        // the call (the last falls through).
        let n = minus.len();
        let block = |i: usize| n + 3 * i;
        let call = block(n) - 1;
        let mut prog: Vec<[u8; 8]> = (0..n)
            .map(|i| instr(0x15, 2, 0, (block(i) - i - 1) as i16, i as i32))
            .collect();
        for (i, &k) in minus.iter().enumerate() {
            prog.push(instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0));
            prog.push(instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -k));
            if i + 1 < n {
                prog.push(instr(sbpf::OP_JA, 0, 0, (call - block(i) - 3) as i16, 0));
            }
        }
        prog.extend([syscall(MEMCMP), exit()]);
        let (_, r) = snaps(&prog, &[0], true);
        r.snapshots[&0].calls[&call]
            .iter()
            .map(|c| c.raw[R1].clone())
            .collect()
    }

    #[test]
    fn paths_meeting_outside_a_loop_stay_apart() {
        // In every arrival order: three paths, three states, each with its own address.
        for order in [
            [8, 16, 24],
            [8, 24, 16],
            [16, 8, 24],
            [16, 24, 8],
            [24, 8, 16],
            [24, 16, 8],
        ] {
            let mut r1 = r1_where_paths_meet(&order);
            r1.sort_by_key(|v| v.stack_at());
            let each = [-24, -16, -8].map(|k| Val::Stack(Offset::at(k)));
            assert_eq!(r1, each, "{order:?}");
        }
    }

    #[test]
    fn paths_past_the_most_states_are_joined() {
        // Six paths, at most MAX_STATES states: some joined, each address in one of them.
        let minus = [8, 16, 24, 32, 40, 48];
        let r1 = r1_where_paths_meet(&minus);
        assert!(r1.len() <= MAX_STATES, "{r1:?}");
        for k in minus {
            let at = -i64::from(k);
            let held = |v: &Val| match v {
                Val::Stack(o) => {
                    o.lo().is_none_or(|lo| lo <= at) && o.hi().is_none_or(|hi| at <= hi)
                }
                _ => false,
            };
            assert!(r1.iter().any(held), "{k}: {r1:?}");
        }
    }

    #[test]
    fn registers_are_joined() {
        let mut cur = state(&[(R1, consts(1)), (R2, Val::Stack(Offset::at(-8)))], &[]);
        let new = state(&[(R1, consts(2)), (R2, Val::Stack(Offset::at(-16)))], &[]);
        assert!(cur.merge(&new, Merge::Join, 1));
        assert_eq!(closed(&cur, R1), consts_of(&[1, 2]));
        assert_eq!(closed(&cur, R2), Val::Stack(range(Some(-16), Some(-8))));
    }

    #[test]
    fn a_slot_known_on_this_path_only_is_dropped() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1))]);
        assert!(cur.merge(&new, Merge::Join, 1));
        assert_eq!(closed_slots(&cur), closed_slots(&new));
    }

    #[test]
    fn a_slot_known_on_the_other_path_only_is_not_added() {
        let mut cur = state(&[], &[(-8, consts(1))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.merge(&new, Merge::Join, 1));
        assert_eq!(closed_slots(&cur), [(-8, consts(1))].into_iter().collect());
    }

    #[test]
    fn differing_slots_are_joined() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))]);
        let new = state(&[], &[(-8, consts(2)), (-16, Val::Stack(Offset::at(-72)))]);
        assert!(cur.merge(&new, Merge::Join, 1));
        // Constants join into a set; two different stack addresses into one between them.
        let joined = [
            (-8, consts_of(&[1, 2])),
            (-16, Val::Stack(range(Some(-72), Some(-64)))),
        ];
        assert_eq!(closed_slots(&cur), joined.into_iter().collect());
    }

    #[test]
    fn joining_the_same_state_again_changes_nothing() {
        // After the first join, the slot holds {1, 2} and the register {3, 4}: joining the same
        // incoming state again leaves both as they are, so the fixpoint loop can stop.
        let mut cur = state(&[(R1, consts(3))], &[(-8, consts(1))]);
        let new = state(&[(R1, consts(4))], &[(-8, consts(2))]);
        assert!(cur.merge(&new, Merge::Join, 1));
        assert!(!cur.merge(&new, Merge::Join, 1));
        assert_eq!(closed(&cur, R1), consts_of(&[3, 4]));
        assert_eq!(
            closed_slots(&cur),
            [(-8, consts_of(&[1, 2]))].into_iter().collect()
        );
    }

    /// A store state's runs once `size` bytes at r1 + `at` are written.
    fn after_store(runs: Vec<Run>, at: i64, size: i64) -> Vec<Run> {
        let mut runs = Arc::new(runs);
        let address = Affine::of(Base::entry(R1)).plus(at).unwrap();
        forget_write(&mut runs, &Zone::default(), address, Some(size));
        Arc::unwrap_or_clone(runs)
    }

    /// A run of `len` bytes from r1 + `from`, holding `held`.
    fn run_at(from: i64, len: i64, held: Held) -> Run {
        Run {
            start: Affine::of(Base::entry(R1)).plus(from).unwrap(),
            len: Affine::number(len),
            held,
        }
    }

    #[test]
    fn a_write_trims_constants_by_whole_words_and_copies_by_bytes() {
        let five = || Held::Constant {
            width: 8,
            values: [5].into(),
        };
        let r2 = |k| Held::Copy(Affine::of(Base::entry(R2)).plus(k).unwrap());
        // 4 bytes at 12 into 32 bytes of constants: the words before and after stay.
        assert_eq!(
            after_store(vec![run_at(0, 32, five())], 12, 4),
            vec![run_at(0, 8, five()), run_at(16, 16, five())]
        );
        // The same into a copy: the bytes before and after stay, with their sources.
        assert_eq!(
            after_store(vec![run_at(0, 32, r2(0))], 12, 4),
            vec![run_at(0, 12, r2(0)), run_at(16, 16, r2(16))]
        );
        // A write wholly past a run leaves it.
        assert_eq!(
            after_store(vec![run_at(0, 8, five())], 8, 8),
            vec![run_at(0, 8, five())]
        );
    }

    #[test]
    fn a_write_through_another_base_forgets_every_run() {
        let mut runs = Arc::new(vec![run_at(
            0,
            8,
            Held::Constant {
                width: 8,
                values: [5].into(),
            },
        )]);
        let through_r2 = Affine::of(Base::entry(R2));
        forget_write(&mut runs, &Zone::default(), through_r2, Some(8));
        assert!(runs.is_empty());
    }

    #[test]
    fn a_run_starting_within_another_cuts_it_where_it_starts() {
        // r1 over 0 to t + 8 compared, then r1 + s, 1 byte, with s from t to t + 8: one run of
        // s + 1 bytes, as the bytes past s are not known to be within it.
        let (s, t) = (joined(2, R5), joined(2, R6));
        let mut zone = Zone::default();
        zone.add(Var::Zero, Var::Sym(t), 0);
        zone.add(Var::Sym(t), Var::Sym(s), 0);
        zone.add(Var::Sym(s), Var::Sym(t), 8);
        let against =
            |k: Affine| Held::Against(Affine::added(Affine::of(Base::entry(R2)), k).unwrap());
        let words = Run {
            start: Affine::of(Base::entry(R1)),
            len: Affine::sym(t).plus(8).unwrap(),
            held: against(Affine::number(0)),
        };
        let byte = Run {
            start: Affine::added(Affine::of(Base::entry(R1)), Affine::sym(s)).unwrap(),
            len: Affine::number(1),
            held: against(Affine::sym(s)),
        };
        let mut runs = vec![words.clone()];
        insert_run(&mut runs, byte.clone(), &zone);
        assert_eq!(
            runs,
            vec![Run {
                len: Affine::sym(s).plus(1).unwrap(),
                ..words.clone()
            }]
        );
        // Where it is proven within, the run stays as it was.
        zone.add(Var::Sym(s), Var::Sym(t), 7);
        let mut runs = vec![words.clone()];
        insert_run(&mut runs, byte, &zone);
        assert_eq!(runs, vec![words]);
    }

    /// The effects a one-function program's body shows.
    fn compares(prog: &[[u8; 8]]) -> Effects {
        let (_, r) = snaps(prog, &[0], true);
        r.snapshots[&0].body_effects.clone()
    }

    /// compiler-builtins' `memcmp(r1, r2, r3)`: 8 bytes at a time while at least 8 remain (0 to
    /// 26), then a byte at a time (27 to 40). The difference is returned at 41 to 43.
    fn memcmp_in_a_loop() -> Vec<[u8; 8]> {
        vec![
            mov(0, 0),                              // 0
            instr(sbpf::OP_MOV64_REG, 4, 3, 0, 0),  // 1: r4 = r3
            instr(sbpf::OP_ADD64_IMM, 4, 0, 0, 7),  // 2
            mov(6, 15),                             // 3
            mov(5, 0),                              // 4
            instr(0x2d, 6, 4, 0x17, 0),             // 5: if r6 > r4 goto 29
            mov(5, 0),                              // 6
            mov(4, 8),                              // 7
            instr(0x6d, 4, 3, 0x12, 0),             // 8: if r4 s> r3 goto 27
            instr(sbpf::OP_MOV64_REG, 5, 3, 0, 0),  // 9: r5 = r3
            instr(0xc7, 5, 0, 0, 0x3f),             // 10: r5 s>>= 63
            instr(0x77, 5, 0, 0, 0x3d),             // 11: r5 >>= 61
            instr(sbpf::OP_MOV64_REG, 0, 3, 0, 0),  // 12: r0 = r3
            instr(sbpf::OP_ADD64_REG, 0, 5, 0, 0),  // 13: r0 += r5
            instr(0xc7, 0, 0, 0, 3),                // 14: r0 s>>= 3, the words to compare
            mov(6, 0),                              // 15
            instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0),  // 16: r7 = r2
            instr(sbpf::OP_MOV64_REG, 8, 1, 0, 0),  // 17: r8 = r1
            instr(LDXDW, 9, 7, 0, 0),               // 18: r9 = *r7
            instr(LDXDW, 4, 8, 0, 0),               // 19: r4 = *r8
            instr(sbpf::OP_MOV64_REG, 5, 6, 0, 0),  // 20: r5 = r6
            instr(0x5d, 4, 9, 5, 0),                // 21: if r4 != r9 goto 27
            instr(sbpf::OP_ADD64_IMM, 7, 0, 0, 8),  // 22
            instr(sbpf::OP_ADD64_IMM, 8, 0, 0, 8),  // 23
            instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 1),  // 24
            instr(sbpf::OP_MOV64_REG, 5, 0, 0, 0),  // 25: r5 = r0
            instr(0x5d, 0, 6, -9, 0),               // 26: if r0 != r6 goto 18
            instr(0x67, 5, 0, 0, 3),                // 27: r5 <<= 3
            mov(0, 0),                              // 28
            instr(0x7d, 5, 3, 0xd, 0),              // 29: if r5 s>= r3 goto 43
            instr(sbpf::OP_ADD64_REG, 1, 5, 0, 0),  // 30: r1 += r5
            instr(sbpf::OP_ADD64_REG, 2, 5, 0, 0),  // 31: r2 += r5
            instr(0x1f, 3, 5, 0, 0),                // 32: r3 -= r5
            instr(sbpf::OP_JA, 0, 0, 4, 0),         // 33: goto 38
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1),  // 34
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 1),  // 35
            instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -1), // 36
            instr(0x15, 3, 0, 5, 0),                // 37: if r3 == 0 goto 43
            instr(0x71, 4, 2, 0, 0),                // 38: w4 = *(u8 *)r2
            instr(0x71, 5, 1, 0, 0),                // 39: w5 = *(u8 *)r1
            instr(0x1d, 5, 4, -7, 0),               // 40: if r5 == r4 goto 34
            instr(sbpf::OP_MOV64_REG, 0, 5, 0, 0),  // 41: r0 = r5
            instr(0x1f, 0, 4, 0, 0),                // 42: r0 -= r4
            exit(),                                 // 43
        ]
    }

    fn compared(regs: [Reg; 2], len: Len) -> Effects {
        regs.map(|reg| {
            MayEffect::Compares(Memory::Arg(ArgMemory {
                reg,
                pointers: Pointers::NONE,
                offset: Offset::ZERO,
                len,
            }))
        })
        .into()
    }

    #[test]
    fn a_comparison_in_a_loop_is_bounded_by_the_length() {
        // Through equal bytes, r3 bytes of each. Where the first words differ, the bytes are
        // compared from there: no path returns having compared those 8 only, as at least 8 remain.
        let expected = compared([R1, R2], Len::Reg(R3));
        assert_eq!(compares(&memcmp_in_a_loop()), expected);
    }

    #[test]
    fn a_comparison_wrapped_as_slice_inequality_is_recognised() {
        // `a != b` for byte slices (r1, r2) and (r3, r4). Different lengths or the same pointers
        // decide alone; otherwise memcmp(r1, r3, r2) (at 15).
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 0: r5 = r2
            mov(0, 1),                             // 1
            instr(0x5d, 5, 4, 9, 0),               // 2: if r5 != r4 goto 12
            mov(0, 0),                             // 3
            instr(0x1d, 1, 3, 7, 0),               // 4: if r1 == r3 goto 12
            instr(sbpf::OP_MOV64_REG, 2, 3, 0, 0), // 5: r2 = r3
            instr(sbpf::OP_MOV64_REG, 3, 5, 0, 0), // 6: r3 = r5
            call_to(7, 15),                        // 7
            instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0), // 8: r1 = r0
            mov(0, 1),                             // 9
            instr(0x55, 1, 0, 1, 0),               // 10: if r1 != 0 goto 12
            mov(0, 0),                             // 11
            instr(0x57, 0, 0, 0, 1),               // 12: r0 &= 1
            exit(),                                // 13
            exit(),                                // 14
        ];
        prog.extend(memcmp_in_a_loop());
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &[0].into());
        // memcmp's comparisons in the caller's terms: r2 bytes.
        let mut returning = compared([R1, R3], Len::Reg(R2));
        returning.insert(MustEffect::Returns(Returns::Always(PartialStore::new())));
        assert_eq!(r.effects[&0], returning);
    }

    #[test]
    fn an_id_returned_through_a_pointer_and_compared_in_a_loop_is_compared() {
        // `id()` (at 11) writes the secp256k1 program ID through r1; the caller compares a key not
        // known here with it as byte slices (`ne` at 24, memcmp at 39).
        use crate::precompile::{self, Rule};
        let chunks = [
            0xf0cc50f020fcc604_u64 as i64,
            0xf58c9f1c21d78455_u64 as i64,
            0x1e6a16bb8547c19e,
            0x2012e83028,
        ];
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 6, 10, 0, 0),  // 0: r6 = r10
            instr(sbpf::OP_ADD64_IMM, 6, 0, 0, -32), // 1
            instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),   // 2: r1 = r6
            call_to(3, 11),                          // 3: id()
            instr(LDXDW, 1, 7, 0, 0),                // 4: r1 = *r7, the key
            mov(2, 32),                              // 5
            instr(sbpf::OP_MOV64_REG, 3, 6, 0, 0),   // 6: r3 = the ID
            mov(4, 32),                              // 7
            call_to(8, 24),                          // 8: ne
            exit(),                                  // 9
            exit(),                                  // 10
        ];
        for (n, c) in chunks.iter().enumerate() {
            prog.extend(lddw(2, *c)); // 11 + 3n
            prog.push(instr(STXDW, 1, 2, 8 * n as i16, 0));
        }
        prog.push(exit()); // 23
        prog.extend([
            instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 24: r5 = r2
            mov(0, 1),
            instr(0x5d, 5, 4, 9, 0), // if r5 != r4 goto 36
            mov(0, 0),
            instr(0x1d, 1, 3, 7, 0), // if r1 == r3 goto 36
            instr(sbpf::OP_MOV64_REG, 2, 3, 0, 0),
            instr(sbpf::OP_MOV64_REG, 3, 5, 0, 0),
            call_to(31, 39), // memcmp
            instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0),
            mov(0, 1),
            instr(0x55, 1, 0, 1, 0),
            mov(0, 0),
            instr(0x57, 0, 0, 0, 1), // 36: r0 &= 1
            exit(),
            exit(),
        ]);
        prog.extend(memcmp_in_a_loop()); // 39
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &[0].into());
        let id = precompile::LocatedId {
            r: &precompile::REFS[1],
            addresses: BTreeSet::new(),
            chunks,
            in_file: false,
        };
        assert_eq!(id.r.name, precompile::RefName::Secp256k1Precompile);
        let facts = precompile::region_facts(&id, &r.snapshots, &calls, &r.effects, &[]);
        assert_eq!(facts.compared_sites, 1);
        assert_eq!(precompile::rule_for(&facts, 0), Rule::IdCompared);
    }

    #[test]
    fn a_loop_bounded_by_a_compared_pointer_compares_up_to_it() {
        // r7 = r1; loop: if *r7 != *r2 exit; r7 += 8; if r7 != r1 + 64 loop: on the path through
        // equal words, 64 bytes of each; where they differ, at least the first word.
        let prog = [
            instr(sbpf::OP_MOV64_REG, 7, 1, 0, 0),  // 0
            instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0),  // 1
            instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 64), // 2: r6 = r1 + 64
            instr(LDXDW, 4, 7, 0, 0),               // 3
            instr(LDXDW, 5, 2, 0, 0),               // 4
            instr(0x5d, 4, 5, 3, 0),                // 5: if r4 != r5 goto 9
            instr(sbpf::OP_ADD64_IMM, 7, 0, 0, 8),  // 6
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8),  // 7
            instr(0x5d, 7, 6, -6, 0),               // 8: if r7 != r6 goto 3
            exit(),                                 // 9
        ];
        let mut expected = compared([R1, R2], Len::Fixed(64));
        expected.add(compared([R1, R2], Len::Fixed(8)));
        assert_eq!(compares(&prog), expected);
    }

    #[test]
    fn a_loop_of_counted_rounds_compares_what_they_cover() {
        // if r3 > 100 exit; then a loop of 4 steps comparing *r1 and *r2: 32 bytes of each, the
        // pointers counted by the rounds, r3 bounding nothing; where they differ, at least the
        // first word.
        let prog = [
            instr(0x25, 3, 0, 9, 100),             // 0: if r3 > 100 goto 10
            mov(6, 0),                             // 1
            instr(LDXDW, 4, 1, 0, 0),              // 2
            instr(LDXDW, 5, 2, 0, 0),              // 3
            instr(0x5d, 4, 5, 5, 0),               // 4: if r4 != r5 goto 10
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8), // 5
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8), // 6
            instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 1), // 7
            instr(0x55, 6, 0, -7, 4),              // 8: if r6 != 4 goto 2
            exit(),                                // 9
            exit(),                                // 10
        ];
        let mut expected = compared([R1, R2], Len::Fixed(32));
        expected.add(compared([R1, R2], Len::Fixed(8)));
        assert_eq!(compares(&prog), expected);
    }

    /// The offset with these bounds, written as a range: `range(Some(0), Some(8))` is `0..=8`.
    fn range(lo: Option<i64>, hi: Option<i64>) -> Offset {
        Offset::between(lo, hi).expect("valid bounds")
    }

    /// The registers at the call after a loop moving r7 (from r2) by `step` while *r7 != 0.
    fn after_a_loop_moving_r7(step: i32) -> Vec<Val> {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0),    // 0: r7 = r2
            instr(LDXDW, 4, 7, 0, 0),                 // 1: r4 = *r7
            instr(sbpf::OP_ADD64_IMM, 7, 0, 0, step), // 2
            instr(0x55, 4, 0, -3, 0),                 // 3: if r4 != 0 goto 1
            instr(sbpf::OP_MOV64_REG, 1, 7, 0, 0),    // 4: r1 = r7
            syscall(CURVE),                           // 5
        ];
        raw_states_before_last(&prog, R1)
    }

    #[test]
    fn a_pointer_moved_up_in_a_loop_is_at_least_its_start() {
        // After one round, and after any number of them.
        let r1 = after_a_loop_moving_r7(8);
        let any = Val::Entry(R2, Pointers::NONE, range(Some(8), None));
        assert_eq!(r1, [Val::Entry(R2, Pointers::NONE, Offset::at(8)), any]);
    }

    #[test]
    fn a_pointer_moved_down_in_a_loop_is_at_most_its_start() {
        let r1 = after_a_loop_moving_r7(-8);
        let any = Val::Entry(R2, Pointers::NONE, range(None, Some(-8)));
        assert_eq!(r1, [Val::Entry(R2, Pointers::NONE, Offset::at(-8)), any]);
    }

    #[test]
    fn a_buffer_filled_in_a_loop_keeps_the_slots_below_it() {
        // *(r10 - 80) = 7 and *(r10 - 8) = 7; zero 8 bytes at a time from r10 - 64 up while r2 != 0;
        // then r2 = *(r10 - 80), r3 = *(r10 - 8).
        let prog = [
            mov(6, 7),                               // 0
            instr(STXDW, 10, 6, -80, 0),             // 1
            instr(STXDW, 10, 6, -8, 0),              // 2
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),  // 3
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64), // 4
            instr(0x7a, 1, 0, 0, 0),                 // 5: *r1 = 0
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8),   // 6
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -1),  // 7
            instr(0x55, 2, 0, -4, 0),                // 8: if r2 != 0 goto 5
            instr(LDXDW, 2, 10, -80, 0),             // 9
            instr(LDXDW, 3, 10, -8, 0),              // 10
            syscall(CURVE),                          // 11
        ];
        // On every set of paths out of the loop, the slot below it; the one above, after its first
        // round, which wrote only r10 - 64, and not after any number of rounds.
        assert!(
            raw_states_before_last(&prog, R2)
                .iter()
                .all(|v| *v == consts(7))
        );
        let r3 = raw_states_before_last(&prog, R3);
        assert_eq!(
            r3,
            [consts(7), Val::Loaded(Place::Frame(Offset::at(-8)), 8)]
        );
    }

    #[test]
    fn a_buffer_filled_in_a_loop_through_an_argument_is_a_known_write() {
        // memset-like: *(u8 *)r1 = 0, r1 += 1, r2 -= 1, while r2 != 0. Its caller (the wrapper at
        // 12, passing its own r1 + 16) writes from 16 up through its r1.
        let (_, r) = spill_across(
            0,
            &[
                instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 16), // 12
                call_to(13, 15),                        // 13
                exit(),                                 // 14
                instr(0x72, 1, 0, 0, 0),                // 15: *(u8 *)r1 = 0
                instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1),  // 16
                instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -1), // 17
                instr(0x55, 2, 0, -4, 0),               // 18: if r2 != 0 goto 15
                exit(),                                 // 19
            ],
        );
        let from = |offset| writes_r1(offset, Len::Unbounded, []);
        assert_eq!(r.summaries[&15], from(0));
        assert_eq!(r.summaries[&12], from(16));
    }

    #[test]
    fn a_store_somewhere_on_the_stack_forgets_every_slot() {
        // *(r10 - 8) = 7; r1 = r10 - 64 + r2 (an index); *r1 = 0; then r2 = *(r10 - 8).
        let prog = [
            mov(6, 7),
            instr(STXDW, 10, 6, -8, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            instr(sbpf::OP_ADD64_REG, 1, 2, 0, 0),
            instr(0x72, 1, 0, 0, 0), // *(u8 *)r1 = 0
            instr(LDXDW, 2, 10, -8, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::ANY));
        assert_eq!(
            raw_before_last(&prog, R2),
            Val::Loaded(Place::Frame(Offset::at(-8)), 8)
        );
    }

    #[test]
    fn a_number_computed_from_an_argument_indexes_an_address() {
        // r1 = r3; r1 s>>= 3; r1 *= 5: a number computed, five times what the shift gave, not
        // bounded. r2 = r1 + r4: r4 may be an address, indexed by that number.
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 3, 0, 0),
            instr(0xc7, 1, 0, 0, 3),
            instr(0x27, 1, 0, 0, 5),
            instr(sbpf::OP_MOV64_REG, 2, 1, 0, 0),
            instr(0x0f, 2, 4, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, R1), Val::Unknown);
        assert_eq!(
            raw_before_last(&prog, R2),
            Val::Entry(R4, Pointers::NONE, Offset::ANY)
        );
    }

    #[test]
    fn memory_behind_r6_and_r7_on_entry_is_compared() {
        // r1 = *r6; r2 = *r7; if r1 != r2 goto exit: a convention passing values in r6 and r7.
        let prog = [
            instr(LDXDW, 1, 6, 0, 0),
            instr(LDXDW, 2, 7, 0, 0),
            instr(0x5d, 1, 2, 0, 0),
            exit(),
        ];
        assert_eq!(compares(&prog), compared([R6, R7], Len::Fixed(8)));
    }

    #[test]
    fn xored_pairs_are_a_comparison() {
        // r3 = *r1 ^ *r2; r4 = *(r1 + 8) ^ *(r2 + 8); r3 |= r4; if r3 != 0 goto exit
        let prog = [
            instr(LDXDW, 3, 1, 0, 0),
            instr(LDXDW, 4, 2, 0, 0),
            instr(OP_XOR64_REG, 3, 4, 0, 0),
            instr(LDXDW, 4, 1, 8, 0),
            instr(LDXDW, 5, 2, 8, 0),
            instr(OP_XOR64_REG, 4, 5, 0, 0),
            instr(0x4f, 3, 4, 0, 0),
            instr(0x55, 3, 0, 0, 0),
            exit(),
        ];
        assert_eq!(compares(&prog), compared([R1, R2], Len::Fixed(16)));
    }

    /// Words of r2's memory compared with r3's, one jump each, at the offsets `at`, in that order;
    /// any difference ends the function.
    fn words_compared(at: &[i16]) -> Vec<[u8; 8]> {
        let n = at.len() as i16;
        let mut prog: Vec<[u8; 8]> = at
            .iter()
            .enumerate()
            .flat_map(|(i, &k)| {
                let left = 3 * (n - i as i16) - 3;
                [
                    instr(LDXDW, 4, 2, k, 0),
                    instr(LDXDW, 5, 3, k, 0),
                    instr(0x5d, 4, 5, left, 0),
                ]
            })
            .collect();
        prog.push(exit());
        prog
    }

    /// Comparisons of r2's memory with r3's, from each of `from` (offset, length).
    fn compared_from(from: &[(i64, i64)]) -> Effects {
        from.iter()
            .flat_map(|&(offset, len)| {
                [R2, R3].map(|reg| {
                    MayEffect::Compares(Memory::Arg(ArgMemory {
                        reg,
                        pointers: Pointers::NONE,
                        offset: Offset::at(offset),
                        len: Len::Fixed(len),
                    }))
                })
            })
            .collect()
    }

    #[test]
    fn words_compared_in_any_order_are_one_run() {
        // 0, 16, 8, 24: one run of 32 bytes on the path through equal words. At the exits where a
        // word differs, what was compared by then: 8 bytes from 0; those and 8 from 16; 24 from 0.
        let expected = compared_from(&[(0, 32), (0, 8), (16, 8), (0, 24)]);
        assert_eq!(compares(&words_compared(&[0, 16, 8, 24])), expected);
    }

    #[test]
    fn words_compared_with_a_gap_are_two_runs() {
        // 0, 8 and 24: 16 bytes from 0, and 8 from 24; where the first word differs, 8 from 0.
        let expected = compared_from(&[(0, 16), (24, 8), (0, 8)]);
        assert_eq!(compares(&words_compared(&[0, 8, 24])), expected);
    }

    #[test]
    fn words_at_different_offsets_are_not_compared_as_runs_of_one_another() {
        // r2 + 0 against r3 + 8, then r2 + 8 against r3 + 16: one run, r2's from 0 against r3's
        // from 8, which closes as memory from r2 and from r3 + 8.
        let prog = [
            instr(LDXDW, 4, 2, 0, 0),
            instr(LDXDW, 5, 3, 8, 0),
            instr(0x5d, 4, 5, 4, 0),
            instr(LDXDW, 4, 2, 8, 0),
            instr(LDXDW, 5, 3, 16, 0),
            instr(0x5d, 4, 5, 0, 0),
            exit(),
        ];
        let at = |reg, k, n| {
            MayEffect::Compares(Memory::Arg(ArgMemory {
                offset: Offset::at(k),
                len: Len::Fixed(n),
                ..ArgMemory::word(reg, Pointers::NONE, 0)
            }))
        };
        let expected = [at(R2, 0, 16), at(R3, 8, 16)].into();
        assert_eq!(compares(&prog), expected);
    }

    #[test]
    fn a_step_whose_quotient_overflows_derives_nothing() {
        // On one path 0 and 0; on the other -1 and i64::MIN: i64::MIN / -1 does not fit.
        let offsets = [Affine::number(0), Affine::number(i64::MIN)];
        let from = [Affine::number(0), Affine::number(-1)];
        assert_eq!(derived(offsets, from), None);
        // Factors of one symbol likewise.
        let s = joined(1, R1);
        let times = |f| Affine {
            term: Term::Sym(s, f),
            ..Affine::number(0)
        };
        assert_eq!(derived([times(i64::MIN); 2], [times(-1); 2]), None);
        // An exact step still derives: 8 bytes a round.
        let steps = [Affine::number(0), Affine::number(8)];
        let rounds = [Affine::number(0), Affine::number(1)];
        assert_eq!(derived(steps, rounds), Some((8, 0)));
    }

    /// The address `offset` bytes into memory register `r` points to on entry.
    fn entry_at(r: Reg, offset: i64) -> Affine {
        Affine::of(Base::entry(r)).plus(offset).unwrap()
    }

    #[test]
    fn a_word_found_equal_to_a_constant_holds_it() {
        // if *r1 != KEY_FIRST goto 6; r4 = *r1: KEY_FIRST, and r2 with it.
        let [a, b] = lddw(3, KEY_FIRST);
        let prog = [
            instr(LDXDW, 2, 1, 0, 0),
            a,
            b,
            instr(0x5d, 2, 3, 2, 0),
            instr(LDXDW, 4, 1, 0, 0),
            exit(),
            exit(),
        ];
        let st = one_state(&prog, 4);
        assert_eq!(closed(&st, R4), consts(KEY_FIRST));
        assert_eq!(closed(&st, R2), consts(KEY_FIRST));
    }

    #[test]
    fn an_unrolled_comparison_with_a_constant_proves_each_word() {
        // r2 = (*r1 ^ KEY_FIRST) | (*(r1 + 8) ^ KEY_LAST); if r2 != 0 goto 13; then the words.
        let [a, b] = lddw(3, KEY_FIRST);
        let [c, d] = lddw(5, KEY_LAST);
        let prog = [
            instr(LDXDW, 2, 1, 0, 0),
            a,
            b,
            instr(OP_XOR64_REG, 2, 3, 0, 0),
            instr(LDXDW, 4, 1, 8, 0),
            c,
            d,
            instr(OP_XOR64_REG, 4, 5, 0, 0),
            instr(OP_OR64_REG, 2, 4, 0, 0),
            instr(0x55, 2, 0, 3, 0),
            instr(LDXDW, 6, 1, 0, 0),
            instr(LDXDW, 7, 1, 8, 0),
            exit(),
            exit(),
        ];
        let st = one_state(&prog, 10);
        assert_eq!(closed(&st, R6), consts(KEY_FIRST));
        assert_eq!(closed(&st, R7), consts(KEY_LAST));
    }

    #[test]
    fn memory_found_equal_to_other_memory_is_a_copy_of_it() {
        // if *r1 != *r2 goto 4: r1's 8 bytes hold what r2's did, and a load reads that.
        let prog = [
            instr(LDXDW, 3, 1, 0, 0),
            instr(LDXDW, 4, 2, 0, 0),
            instr(0x5d, 3, 4, 1, 0),
            exit(),
            exit(),
        ];
        let st = one_state(&prog, 3);
        let loaded = st.load(entry_at(R1, 0), 8);
        assert_eq!(loaded.ident, Some(Ident::Loaded(entry_at(R2, 0), 8)));
    }

    #[test]
    fn an_edge_no_execution_takes_is_pruned() {
        // r1 = 5; if r1 != 6 goto 4: nothing falls through.
        let prog = [
            mov(1, 5),
            instr(0x55, 1, 0, 2, 6),
            mov(2, 1),
            exit(),
            exit(),
        ];
        assert!(states_before(&prog, 2).is_empty());
        assert_eq!(states_before(&prog, 4).len(), 1);
    }

    /// A caller giving the callee at slot 9 r1 = r10 - 32 and r3 = its own r3, then, where the
    /// callee's result (`r0`, or else the byte at r10 - 32) is 0, reading the 8 bytes from
    /// `read_at` into r2 for a curve call at slot 6.
    fn branching_on_the_result(
        in_r0: bool,
        read_at: i16,
        callee: &[[u8; 8]],
    ) -> (Code, RangeResult) {
        let result = match in_r0 {
            true => instr(sbpf::OP_MOV64_REG, 3, 0, 0, 0),
            false => instr(0x71, 3, 10, -32, 0),
        };
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            call_to(2, 9),
            result,
            instr(0x55, 3, 0, 3, 0),
            instr(LDXDW, 2, 10, read_at, 0),
            syscall(CURVE),
            exit(),
            exit(),
        ];
        prog.extend_from_slice(callee);
        snaps(&prog, &[0], true)
    }

    #[test]
    fn a_callee_returning_0_where_it_writes_a_key_has_a_case_for_it() {
        // if r3 != 0 { r0 = 1 } else { *r1 = KEY_FIRST; r0 = 0 }: the caller, going on where r0
        // is 0, reads the key back.
        let [a, b] = lddw(2, KEY_FIRST);
        let callee = [
            instr(0x55, 3, 0, 5, 0),
            a,
            b,
            instr(STXDW, 1, 2, 0, 0),
            mov(0, 0),
            exit(),
            mov(0, 1),
            exit(),
        ];
        let (code, r) = branching_on_the_result(true, -32, &callee);
        let word = ArgMemory::word(R1, Pointers::NONE, 0);
        let key = PartialStore::unit(
            word,
            Contents::Constant {
                width: 8,
                values: [KEY_FIRST].into(),
            },
        );
        let returns = Returns::By {
            result: ResultAt::R0,
            cases: [(0, key), (1, PartialStore::new())].into(),
            otherwise: None,
        };
        assert_eq!(
            r.summaries[&at_slot(&code, 9)].must().returns(),
            Some(&returns)
        );
        assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
    }

    #[test]
    fn a_byte_written_where_the_result_is_returned_tells_the_cases_apart() {
        // As `Result<Pubkey, E>` through r1: a byte 0 and the key 8 bytes on, or a byte 1.
        let [a, b] = lddw(2, KEY_FIRST);
        let callee = [
            instr(0x55, 3, 0, 6, 0),
            mov(4, 0),
            instr(0x73, 1, 4, 0, 0),
            a,
            b,
            instr(STXDW, 1, 2, 8, 0),
            exit(),
            mov(4, 1),
            instr(0x73, 1, 4, 0, 0),
            exit(),
        ];
        let (code, r) = branching_on_the_result(false, -24, &callee);
        let byte = ArgMemory {
            len: Len::Fixed(1),
            ..ArgMemory::word(R1, Pointers::NONE, 0)
        };
        let returns = r.summaries[&at_slot(&code, 9)].must().returns();
        let Some(Returns::By {
            result,
            cases,
            otherwise: None,
        }) = returns
        else {
            panic!("cases expected: {returns:?}");
        };
        assert_eq!(*result, ResultAt::Memory(byte));
        assert_eq!(cases.keys().copied().collect::<Vec<_>>(), [0, 1]);
        assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
    }

    #[test]
    fn a_wrapper_returns_by_the_cases_of_its_callee() {
        // A wrapper calling the callee returning 0 with the key, and returning what it returns.
        let [a, b] = lddw(2, KEY_FIRST);
        let callee = [
            call_to(9, 11),
            exit(),
            instr(0x55, 3, 0, 5, 0),
            a,
            b,
            instr(STXDW, 1, 2, 0, 0),
            mov(0, 0),
            exit(),
            mov(0, 1),
            exit(),
        ];
        let (code, r) = branching_on_the_result(true, -32, &callee);
        let wrapper = r.summaries[&at_slot(&code, 9)].must().returns();
        assert!(
            matches!(
                wrapper,
                Some(Returns::By {
                    result: ResultAt::R0,
                    ..
                })
            ),
            "{wrapper:?}"
        );
        assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
    }

    #[test]
    fn memory_found_equal_by_sol_memcmp_holds_what_it_was_compared_with() {
        // *(r10 - 64) = KEY_FIRST; sol_memcmp_(r1, r10 - 64, 8, r10 - 8); where the 4 bytes at
        // r10 - 8 are 0, r1's first 8 bytes are the key; where they are not, nothing is read.
        let [a, b] = lddw(2, KEY_FIRST);
        let prog = [
            a,
            b,
            instr(STXDW, 10, 2, -64, 0),
            instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -64),
            mov(3, 8),
            instr(sbpf::OP_MOV64_REG, 4, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 4, 0, 0, -8),
            syscall(MEMCMP),
            instr(0x61, 5, 10, -8, 0),
            instr(0x55, 5, 0, 3, 0),
            instr(LDXDW, 2, 6, 0, 0),
            syscall(CURVE),
            exit(),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let read = &r.snapshots[&0].calls[&at_slot(&code, 13)];
        assert_eq!(one(read).raw[R2], consts(KEY_FIRST));
    }
}
