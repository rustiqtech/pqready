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
    effects::{self, ArgMemory, ArgStart, Contents, Effect, Effects, Len, Memory, PartialStore},
    join::{Join, Merge},
    loops,
    offset::Offset,
    pointers::Pointers,
    registers::{R0, R1, R10, Reg, Regs},
    sbpf::{self, Call, Calls, Code, Instr, Stops},
    symbolic::{Affine, Base, Ident, Loc, Sym, Var},
    zone::Zone,
};
use imbl::{OrdMap, ordmap::DiffItem};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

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

    /// The place on either of two paths: the same base, the offsets merged as `how` says.
    fn merged(self, other: Place, how: Merge) -> Option<Place> {
        let offset = self.base_offset().merged(&other.base_offset(), how);
        match self {
            Place::Frame(_) if self.same_base(other) => Some(Place::Frame(offset)),
            Place::Arg { reg, pointers, .. } if self.same_base(other) => Some(Place::Arg {
                reg,
                pointers,
                offset,
            }),
            _ => None,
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
    /// A register on entry to the current function, plus an offset.
    Entry(Reg, Offset),
    /// An address in the function's own stack frame: r10 on entry, plus an offset.
    Stack(Offset),
    /// A number computed from a register's value on entry by arithmetic not followed here
    /// (shifts, multiplication and so on), as a loop bound is from a length.
    From(Reg),
    /// The value read from this place: 1, 2, 4 or 8 bytes.
    Loaded(Place, u8),
}

impl Val {
    /// The place this value points to, when it is used as an address.
    pub fn place(&self) -> Option<Place> {
        match self {
            Val::Stack(o) => Some(Place::Frame(*o)),
            Val::Entry(r, o) => Some(Place::arg(*r, *o)),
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

    /// The register on entry this value is computed from, as an address or a number.
    pub fn derived_from(&self) -> Option<Reg> {
        match self {
            Val::Entry(r, _) | Val::From(r) => Some(*r),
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

/// `v + delta`: every constant shifts, an address moves within its memory, and a number computed
/// from a register stays one.
fn offset(v: &Val, delta: i64) -> Val {
    match v {
        Val::Consts(set) => Val::Consts(set.iter().map(|&c| c.wrapping_add(delta)).collect()),
        Val::Stack(o) => Val::Stack(*o + delta),
        Val::Entry(r, o) => Val::Entry(*r, *o + delta),
        Val::From(r) => Val::From(*r),
        _ => Val::Unknown,
    }
}

/// The result of arithmetic not followed as values (shifts, multiplication and so on) on `a` and
/// `b`: a number computed from one register on entry when one operand is and the other is too,
/// or is constant.
fn derived(a: &Val, b: &Val) -> Val {
    let source = |v: &Val| match v {
        Val::Consts(_) => Some(None),
        v => v.derived_from().map(Some),
    };
    match (source(a), source(b)) {
        (Some(Some(r)), Some(Some(s))) if r == s => Val::From(r),
        (Some(Some(r)), Some(None)) | (Some(None), Some(Some(r))) => Val::From(r),
        _ => Val::Unknown,
    }
}

fn consts(c: i64) -> Val {
    Val::Consts(ConstSet::from([c]))
}

/// The value on either of two paths, offsets merged as `how` says.
fn merged_val(a: &Val, b: &Val, how: Merge) -> Val {
    match (a, b) {
        (Val::Consts(x), Val::Consts(y)) => {
            let u: ConstSet = x | y;
            if u.len() > MAX_SET {
                Val::Unknown
            } else {
                Val::Consts(u)
            }
        }
        _ if a == b => a.clone(),
        (Val::Stack(x), Val::Stack(y)) => Val::Stack(x.merged(y, how)),
        (Val::Entry(r, x), Val::Entry(s, y)) if r == s => Val::Entry(*r, x.merged(y, how)),
        // Read from the same memory, as a load in a loop reads a little further each time.
        (Val::Loaded(p, m), Val::Loaded(q, n)) if m == n => p
            .merged(*q, how)
            .map_or(Val::Unknown, |place| Val::Loaded(place, *m)),
        // A number computed from r on one path, r itself or another such number on the other.
        (Val::Entry(r, _) | Val::From(r), Val::Entry(s, _) | Val::From(s)) if r == s => {
            Val::From(*r)
        }
        _ => Val::Unknown,
    }
}

/// The known 8-byte slots of a function's own stack frame: frame offset and value. Persistent, so
/// that keeping a copy at every call shares what the copies have in common.
pub type Slots = OrdMap<i64, Val>;

/// The abstract state before an instruction: r0..=r10, the values of the 8-byte stack slots that
/// are known there (frame offset and value), and what the memory the function is given holds, as
/// far as is known (`store`: a partial store, in terms of its registers on entry), which loads read
/// and the function returns with (`FnInfo::store_on_return`). Its runs are through one register
/// and pointers at most: a write through one forgets every run through another (`effects::forget`),
/// so a callee's runs land in its caller as far apart as they are in the callee.
///
/// Beside what each register and frame slot is, the state follows which value it holds
/// (`symbolic::Ident`), and how the numbers those name compare (`zone`): the facts a loop's
/// stores and loads, and its bounds, are read from (see `State::merge_facts`, `refined`).
#[derive(Clone, Debug, PartialEq)]
struct State {
    regs: Regs<Val>,
    slots: Slots,
    store: PartialStore,
    idents: Regs<Option<Ident>>,
    slot_idents: SlotIdents,
    zone: Zone,
}

/// Which value each known frame slot holds (see `symbolic`).
type SlotIdents = OrdMap<i64, Ident>;

impl State {
    /// This state, coming into the block at position `at`: the symbols joined there are from the
    /// visit before (`Sym::earlier`), as the block is reached again.
    fn entering(&self, at: u32) -> Cow<'_, State> {
        let joined_here = |s: Option<Sym>| s.is_some_and(|s| s.at == at);
        let names_here = Reg::all().any(|r| joined_here(self.idents[r].and_then(Ident::sym)))
            || self.slot_idents.values().any(|id| joined_here(id.sym()))
            || self
                .zone
                .bounds_any(|v| matches!(v, Var::Sym(s) if s.at == at));
        if !names_here {
            return Cow::Borrowed(self);
        }
        let earlier = |v: Var| match v {
            Var::Sym(s) if s.at == at => Var::Sym(Sym { earlier: true, ..s }),
            v => v,
        };
        let mut idents = self.idents.clone();
        for r in Reg::all() {
            idents[r] = idents[r].map(|id| id.earlier_at(at));
        }
        Cow::Owned(State {
            idents,
            slot_idents: self
                .slot_idents
                .iter()
                .map(|(&k, id)| (k, id.earlier_at(at)))
                .collect(),
            zone: self.zone.renamed(earlier),
            ..self.clone()
        })
    }

    /// This state, kept apart at a block, with nothing left of the visit before: identities naming
    /// its symbols forgotten, and the bounds on them.
    fn without_earlier(mut self) -> State {
        for r in Reg::all() {
            if self.idents[r].is_some_and(Ident::is_earlier) {
                self.idents[r] = None;
            }
        }
        let earlier: Vec<i64> = self
            .slot_idents
            .iter()
            .filter(|(_, id)| id.is_earlier())
            .map(|(&k, _)| k)
            .collect();
        for k in earlier {
            self.slot_idents.remove(&k);
        }
        self.zone = self
            .zone
            .projected(|v| !matches!(v, Var::Sym(s) if s.earlier));
        self
    }

    /// `other`'s identities and bounds joined into this state's at the block at position `at`, as
    /// paths join there; whether they changed. A location both hold the same identity in keeps it
    /// (a loaded value is known by where it was loaded from, as `Val::Loaded` is). One they differ
    /// in, counted from the same base, gets the symbol of its value there (`φ`): equal, on each
    /// path, to the identity it had there, which each path's bounds take in. The bounds then keep
    /// only the numbers still named, and are joined, or at a loop's head widened (`how`). A frame
    /// slot past 32-bit offsets gets no symbol.
    fn merge_facts(&mut self, other: &State, how: Merge, at: u32) -> bool {
        let slots_same =
            self.slot_idents.ptr_eq(&other.slot_idents) || self.slot_idents == other.slot_idents;
        if self.idents == other.idents && slots_same && self.zone.same(&other.zone) {
            return false;
        }
        let mut equations: [Vec<(Sym, Affine)>; 2] = [Vec::new(), Vec::new()];
        let mut phi = |loc: Loc, a: Option<Ident>, b: Option<Ident>| -> Option<Ident> {
            match (a, b) {
                (Some(x), Some(y)) if x == y && !x.is_earlier() => Some(x),
                (Some(Ident::Affine(x)), Some(Ident::Affine(y))) if x.base == y.base => {
                    let sym = Sym {
                        at,
                        loc,
                        earlier: false,
                    };
                    equations[0].push((sym, x));
                    equations[1].push((sym, y));
                    Some(Ident::Affine(Affine {
                        base: x.base,
                        sym: Some(sym),
                        k: 0,
                    }))
                }
                _ => None,
            }
        };
        let mut idents = Regs::default();
        for r in Reg::all() {
            idents[r] = phi(Loc::Reg(r), self.idents[r], other.idents[r]);
        }
        // Only the slots whose identities differ; those both share are kept as they are.
        let mut slot_idents = self.slot_idents.clone();
        for item in self.slot_idents.diff(&other.slot_idents) {
            match item {
                DiffItem::Add(..) => {}
                DiffItem::Remove(&k, _) => {
                    slot_idents.remove(&k);
                }
                DiffItem::Update {
                    old: (&k, &a),
                    new: (_, &b),
                } => match i32::try_from(k)
                    .ok()
                    .and_then(|k| phi(Loc::Slot(k), Some(a), Some(b)))
                {
                    Some(merged) => {
                        slot_idents.insert(k, merged);
                    }
                    None => {
                        slot_idents.remove(&k);
                    }
                },
            }
        }
        let named: Vec<Sym> = Reg::all()
            .filter_map(|r| idents[r].and_then(Ident::sym))
            .chain(slot_idents.values().filter_map(|id| id.sym()))
            .collect();
        let bounded = |zone: &Zone, equations: &[(Sym, Affine)]| {
            let mut zone = zone.clone();
            for &(sym, value) in equations {
                // The symbol is its value's offset from the base both paths share.
                if value.sym != Some(sym) {
                    zone.define(Var::Sym(sym), value.sym_var(), value.k);
                }
            }
            zone.projected(|v| !matches!(v, Var::Sym(s) if s.earlier || !named.contains(&s)))
        };
        let (mine, theirs) = (
            bounded(&self.zone, &equations[0]),
            bounded(&other.zone, &equations[1]),
        );
        let zone = match how {
            Merge::Join => mine.join(&theirs),
            Merge::Widen => mine.widened(&mine.join(&theirs)),
        };
        let changed = idents != self.idents || slot_idents != self.slot_idents || zone != self.zone;
        self.idents = idents;
        self.slot_idents = slot_idents;
        self.zone = zone;
        changed
    }
}

impl Join for Val {
    fn merge_into(&mut self, other: &Val, how: Merge) -> bool {
        if self == other {
            return false;
        }
        let merged = merged_val(self, other, how);
        let changed = merged != *self;
        *self = merged;
        changed
    }
}

impl Join for State {
    /// Whether this state is all `new` is: joining it in changes no register, slot or run.
    /// Identities and bounds are not compared (see `merge_into`).
    fn covers(&self, new: &State) -> bool {
        let regs = Reg::all().all(|r| {
            self.regs[r] == new.regs[r]
                || merged_val(&self.regs[r], &new.regs[r], Merge::Join) == self.regs[r]
        });
        let slots = || {
            self.slots.diff(&new.slots).all(|item| match item {
                DiffItem::Add(..) => true,
                DiffItem::Remove(..) => false,
                // As `merge_slots` joins them: a slot whose values join to nothing known goes.
                DiffItem::Update {
                    old: (_, a),
                    new: (_, b),
                } => match merged_val(a, b, Merge::Join) {
                    Val::Unknown => false,
                    merged => merged == *a,
                },
            })
        };
        regs && slots() && effects::met(&self.store, &new.store) == self.store
    }

    /// Registers merged, only the slots known, with a known value, on both paths kept, and the
    /// strongest partial store both paths imply (`effects::met`), as a function's returns are
    /// joined: it only weakens, to no more than `MAX_SET` constants a word, so it needs no
    /// widening. Identities and bounds are joined apart, where the block is known
    /// (`State::merge_facts`): whether a state covers another is decided by what they are.
    fn merge_into(&mut self, new: &State, how: Merge) -> bool {
        let mut changed = false;
        for r in Reg::all() {
            changed |= self.regs[r].merge_into(&new.regs[r], how);
        }
        changed |= merge_slots(&mut self.slots, &new.slots, how);
        let store = effects::met(&self.store, &new.store);
        if store != self.store {
            self.store = store;
            changed = true;
        }
        changed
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
    /// unless a state already covers what it is, its identities and bounds then joined into that
    /// one's (`State::merge_facts`), and dropping those it covers, theirs joined into its own.
    /// Past `MAX_STATES`, joined into the state it differs from in the fewest registers.
    fn add(&mut self, new: &State, how: Merge, at: u32) -> bool {
        let new = new.entering(at);
        if self.0.is_empty() {
            self.0.push(new.into_owned().without_earlier());
            return true;
        }
        if how == Merge::Widen || MAX_STATES == 1 {
            let what = self.0[0].merge_into(&new, how);
            return self.0[0].merge_facts(&new, how, at) | what;
        }
        if let Some(s) = self.0.iter_mut().find(|s| s.covers(&new)) {
            return s.merge_facts(&new, Merge::Join, at);
        }
        let (covered, kept): (Vec<State>, Vec<State>) =
            self.0.drain(..).partition(|s| new.covers(s));
        self.0.extend(kept);
        let mut new = new.into_owned();
        if covered.is_empty() {
            new = new.without_earlier();
        }
        for s in &covered {
            new.merge_facts(s, Merge::Join, at);
        }
        if self.0.len() < MAX_STATES {
            self.0.push(new);
        } else {
            let differing = |s: &State| Reg::all().filter(|&r| s.regs[r] != new.regs[r]).count();
            let nearest = self
                .0
                .iter_mut()
                .min_by_key(|s| differing(s))
                .expect("past MAX_STATES");
            nearest.merge_into(&new, Merge::Join);
            nearest.merge_facts(&new, Merge::Join, at);
        }
        true
    }
}

/// Keep in `cur` only the slots known, with a known value, in both, merged as `how` says. Returns
/// whether `cur` changed.
fn merge_slots<K: Ord + Clone>(cur: &mut OrdMap<K, Val>, new: &OrdMap<K, Val>, how: Merge) -> bool {
    // Only the entries that differ; subtrees both maps share are skipped.
    let mut drop = Vec::new();
    let mut widen = Vec::new();
    for item in cur.diff(new) {
        match item {
            // Known on `new`'s path only: stays unknown here.
            DiffItem::Add(..) => {}
            DiffItem::Remove(k, _) => drop.push(k.clone()),
            DiffItem::Update {
                old: (k, a),
                new: (_, b),
            } => match merged_val(a, b, how) {
                Val::Unknown => drop.push(k.clone()),
                j if j != *a => widen.push((k.clone(), j)),
                _ => {}
            },
        }
    }
    let changed = !drop.is_empty() || !widen.is_empty();
    for k in drop {
        cur.remove(&k);
    }
    for (k, v) in widen {
        cur.insert(k, v);
    }
    changed
}

/// Forget the stack slots a write of `len` bytes (None: unbounded) from frame offset `start` may
/// overlap (see `Offset::bytes`): what they are, or which value they hold.
fn forget_from<V: Clone>(slots: &mut OrdMap<i64, V>, start: Offset, len: Option<i64>) {
    use std::ops::Bound::{Excluded, Included, Unbounded};
    let (lo, end) = start.bytes(len);
    // A slot at `k` covers `k..k + 8`, so it overlaps when it starts less than 8 bytes before
    // `lo`, and before the end.
    let from = lo.map_or(Unbounded, |lo| Included(lo.saturating_sub(7)));
    let to = end.map_or(Unbounded, Excluded);
    if let (Included(a), Excluded(b)) = (from, to)
        && a >= b
    {
        return;
    }
    let overlapping: Vec<i64> = slots.range((from, to)).map(|(&k, _)| k).collect();
    for k in overlapping {
        slots.remove(&k);
    }
}

/// Forget what a call may write, from its callee's `effects` (see `Effect::written`) with the
/// call's registers `regs`: the stack slots in the memory written, and what the partial store
/// holds there (`effects::forget`), as a store there does. A callee has its own frame, so it
/// reaches the caller's only through what it is given, from there up: where it may write memory
/// not told apart, or behind a pointer, everything from each stack address it is given, and the
/// whole partial store; through a register at offsets with no lower bound, everything from where
/// the register points. A write through an address neither on the stack nor in argument memory may
/// be into any argument's memory.
fn call_forgets(
    slots: &mut Slots,
    slot_idents: &mut SlotIdents,
    store: &mut PartialStore,
    effects: &Effects,
    regs: &Regs<Val>,
) {
    let written = || {
        effects.iter().filter_map(|e| match e.written()? {
            Memory::Arg(m) if m.pointers.is_none() => Some(Some(m)),
            _ => Some(None),
        })
    };
    if written().any(|m| m.is_none()) {
        for r in Reg::inputs() {
            if let Val::Stack(o) = regs[r] {
                forget_from(slots, o, None);
                forget_from(slot_idents, o, None);
            }
        }
        store.clear();
        return;
    }
    for m in written().flatten() {
        let len = match m.len {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => regs[r].single(),
            Len::Unbounded => None,
        }
        .filter(|&n| n >= 0);
        let offset = match m.offset.lo() {
            Some(_) => m.offset,
            None => Offset::between(Some(0), m.offset.hi()).unwrap_or(m.offset),
        };
        match regs[m.reg] {
            Val::Stack(o) => {
                forget_from(slots, o + offset, len);
                forget_from(slot_idents, o + offset, len);
            }
            Val::Entry(r, o) => {
                effects::forget(store, Some((r, Pointers::NONE)), (o + offset).bytes(len));
            }
            _ => store.clear(),
        }
    }
}

/// The state after instruction `i`, from `st` before it. If `i` is a call, `call` is what it calls,
/// and `callee` that callee's effects.
fn transfer(i: &Instr, st: &State, code: &Code, call: Option<&Call>, callee: &Effects) -> State {
    let model_alu = code.model_alu;
    let s = &st.regs;
    let mut out = st.clone();
    let (o, slots, store) = (&mut out.regs, &mut out.slots, &mut out.store);
    let (ids, slot_ids) = (&mut out.idents, &mut out.slot_idents);
    // Registers an instruction names but that do not exist read as unknown.
    let get = |n: u8| Reg::new(n).map_or(Val::Unknown, |r| s[r].clone());
    let ident = |n: u8| Reg::new(n).and_then(|r| st.idents[r]);
    let affine = |n: u8| match ident(n) {
        Some(Ident::Affine(a)) => Some(a),
        _ => None,
    };
    let number = |k: i64| Some(Ident::Affine(Affine::number(k)));
    // `d` is meaningful where `writable` (r0 to r9) or `fp` (r10, the frame pointer) holds.
    let (d, writable, fp) = match Reg::new(i.dst) {
        Some(R10) => (R10, false, true),
        Some(r) => (r, true, false),
        None => (R0, false, false),
    };
    match i.opc {
        sbpf::OP_LDDW if writable => {
            o[d] = consts(i.imm64);
            ids[d] = number(i.imm64);
        }
        sbpf::OP_MOV64_IMM if writable => {
            o[d] = consts(i64::from(i.imm));
            ids[d] = number(i64::from(i.imm));
        }
        sbpf::OP_MOV32_IMM if writable => {
            o[d] = consts(i64::from(i.imm as u32));
            ids[d] = number(i64::from(i.imm as u32));
        }
        sbpf::OP_MOV64_REG if writable => {
            o[d] = get(i.src);
            ids[d] = ident(i.src);
        }
        sbpf::OP_MOV32_REG if writable => {
            o[d] = match get(i.src) {
                Val::Consts(set) => Val::Consts(set.iter().map(|c| i64::from(*c as u32)).collect()),
                v if model_alu => derived(&v, &Val::Consts(ConstSet::new())),
                _ => Val::Unknown,
            };
            ids[d] = None;
        }
        sbpf::OP_CALL | sbpf::OP_CALLX => {
            let returned = match effects::store_on_return(callee) {
                Some(returned) if !returned.is_empty() => {
                    let at = RawCall {
                        regs: s.clone(),
                        slots: st.slots.clone(),
                    };
                    returned_with(returned, &at, st)
                }
                _ => Returned::default(),
            };
            call_forgets(slots, slot_ids, store, callee, s);
            for (addr, value) in returned.words {
                write(slots, slot_ids, store, &addr, 8, || value, None);
            }
            for (m, contents) in returned.runs {
                effects::insert_run(store, m, contents);
            }
            // The VM hands a syscall r1 to r5 by value and sets only r0. After an internal call,
            // r0 to r5 are what the callee left; r6 to r9 and r10 are restored (sbpf
            // interpreter: `push_frame` and `EXIT`).
            match call {
                Some(Call::Syscall { .. }) => {
                    o[R0] = Val::Unknown;
                    ids[R0] = None;
                }
                _ => Reg::changed_by_internal_call().for_each(|r| {
                    o[r] = Val::Unknown;
                    ids[r] = None;
                }),
            }
        }
        sbpf::OP_EXIT | sbpf::OP_RETURN | sbpf::OP_JA => {}
        // 64-bit add/sub; the 32-bit immediate is sign-extended (sbpf interpreter: `i.imm as
        // u64` with a sign-extended imm).
        sbpf::OP_ADD64_IMM if writable && model_alu => {
            o[d] = offset(&s[d], i64::from(i.imm));
            ids[d] = affine(i.dst)
                .and_then(|a| a.plus(i64::from(i.imm)))
                .map(Ident::Affine);
        }
        // r10 too: with dynamic stack frames (SBPF V1 and V2 only, SIMD-0166), a function moves its own
        // frame pointer. Source: sbpf `program.rs`, `manual_stack_frame_bump`.
        sbpf::OP_ADD64_IMM if fp && model_alu => {
            o[R10] = offset(&s[R10], i64::from(i.imm));
            ids[R10] = affine(i.dst)
                .and_then(|a| a.plus(i64::from(i.imm)))
                .map(Ident::Affine);
        }
        sbpf::OP_SUB64_IMM if writable && model_alu => {
            o[d] = offset(&s[d], -i64::from(i.imm));
            ids[d] = affine(i.dst)
                .and_then(|a| a.plus(-i64::from(i.imm)))
                .map(Ident::Affine);
        }
        // Not modelled (V2): stack offsets after this would be wrong, so drop the frame pointer.
        sbpf::OP_ADD64_IMM if fp => {
            o[R10] = Val::Unknown;
            ids[R10] = None;
        }
        sbpf::OP_ADD64_REG if writable && model_alu => {
            o[d] = add_sets(&s[d], &get(i.src));
            ids[d] = affine(i.dst)
                .zip(affine(i.src))
                .and_then(|(a, b)| Affine::added(a, b))
                .map(Ident::Affine);
        }
        opc if code.is_cond_jump(opc) => {}
        // Other arithmetic (ALU and ALU64 classes; V2 uses them for memory instructions, and is not
        // modelled): a number computed from a register on entry stays one.
        opc if writable && model_alu && matches!(opc & 0x07, 0x04 | 0x07) => {
            let src = if opc & 0x08 != 0 {
                get(i.src)
            } else {
                consts(i64::from(i.imm))
            };
            o[d] = derived(&s[d], &src);
            ids[d] = match opc {
                OP_SUB64_REG => affine(i.dst)
                    .zip(affine(i.src))
                    .and_then(|(a, b)| Affine::subtracted(a, b))
                    .map(Ident::Affine),
                _ => None,
            };
        }
        opc if sbpf::is_store(opc) => match store_size(opc).filter(|_| model_alu) {
            Some(size) => {
                let value = || {
                    if sbpf::stores_register(opc) {
                        get(i.src)
                    } else {
                        consts(i64::from(i.imm))
                    }
                };
                let value_ident = if sbpf::stores_register(opc) {
                    ident(i.src)
                } else {
                    number(i64::from(i.imm))
                };
                let addr = offset(&get(i.dst), i64::from(i.off));
                write(slots, slot_ids, store, &addr, size, value, value_ident);
            }
            None => store.clear(),
        },
        opc if writable
            && model_alu
            && let Some(size) = load_size(opc) =>
        {
            let place = get(i.src).place().map(|p| p.offset(i64::from(i.off)));
            o[d] = place.map_or(Val::Unknown, |p| load(slots, store, p, size));
            // A frame slot holding a known value gives it; anything else is known by where it was
            // loaded from.
            let address = affine(i.src).and_then(|a| a.plus(i64::from(i.off)));
            ids[d] = address.map(|a| {
                let in_slot = match a {
                    Affine {
                        base: Base::Frame,
                        sym: None,
                        k,
                    } if size == 8 => slot_ids.get(&k).copied(),
                    _ => None,
                };
                in_slot.unwrap_or(Ident::Loaded(a, size))
            });
        }
        _ if writable => {
            o[d] = Val::Unknown;
            ids[d] = None;
        }
        _ => {}
    }
    out
}

/// `sub64` with a register.
const OP_SUB64_REG: u8 = 0x1f;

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
/// operands are affine (see `symbolic`) and the comparison gives one. Signed comparisons give
/// bounds as they are; an unsigned one only under a constant no less than zero, which it bounds
/// the other operand by from both sides. Comparisons of 32 bits are not followed. Where the bounds
/// contradict one another, no execution takes the edge; as edges are not pruned here, nothing is
/// known on it.
fn refined<'a>(st: &'a State, i: &Instr, taken: bool) -> Cow<'a, State> {
    if !sbpf::is_cond_jump(i.opc) {
        return Cow::Borrowed(st);
    }
    let ident = |n: u8| Reg::new(n).and_then(|r| st.idents[r]);
    let b = if i.opc & 0x08 != 0 {
        ident(i.src)
    } else {
        Some(Ident::Affine(Affine::number(i64::from(i.imm))))
    };
    let (Some(Ident::Affine(a)), Some(Ident::Affine(b))) = (ident(i.dst), b) else {
        return Cow::Borrowed(st);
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
        _ => return Cow::Borrowed(st),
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
            let constant = |x: Affine| x.base == Base::Zero && x.sym.is_none() && x.k >= 0;
            let (low, high, below) = match comparison {
                Below if constant(b) => (a, b, true),
                AtMost if constant(b) => (a, b, false),
                Above if constant(a) => (b, a, true),
                AtLeast if constant(a) => (b, a, false),
                _ => return Cow::Borrowed(st),
            };
            bounds.push((low, high, if below { -1 } else { 0 }));
            bounds.push((Affine::number(0), low, 0));
        }
    }
    let mut zone = st.zone.clone();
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
        if !holds {
            zone = Zone::default();
            break;
        }
    }
    if zone.same(&st.zone) {
        return Cow::Borrowed(st);
    }
    Cow::Owned(State { zone, ..st.clone() })
}

/// A store of `size` bytes at `addr`, of `value`, which holds `ident`: to the stack, it sets an
/// 8-byte slot, and which value it holds, or forgets those a narrower store overlaps; to argument memory, it forgets what the partial store holds
/// there (`effects::forget`) and sets an 8-byte run (`contents_of`); anywhere else, it may be into
/// any argument's memory.
fn write(
    slots: &mut Slots,
    slot_idents: &mut SlotIdents,
    store: &mut PartialStore,
    addr: &Val,
    size: u8,
    value: impl FnOnce() -> Val,
    ident: Option<Ident>,
) {
    match *addr {
        Val::Stack(o) => {
            forget_from(slots, o, Some(i64::from(size)));
            forget_from(slot_idents, o, Some(i64::from(size)));
            if let (8, Some(k)) = (size, o.exact()) {
                slots.insert(k, value());
                if let Some(ident) = ident {
                    slot_idents.insert(k, ident);
                }
            }
        }
        Val::Entry(r, o) => {
            effects::forget(
                store,
                Some((r, Pointers::NONE)),
                o.bytes(Some(i64::from(size))),
            );
            if let (8, Some(k)) = (size, o.exact())
                && let Some(contents) = contents_of(&value())
            {
                effects::insert_run(store, ArgMemory::word(r, Pointers::NONE, k), contents);
            }
        }
        _ => store.clear(),
    }
}

/// What 8 bytes holding `v` hold, as a run of a partial store: one of a set of constants, or what 8
/// bytes of memory the function is given held, as loaded.
fn contents_of(v: &Val) -> Option<Contents> {
    match v {
        Val::Consts(c) => Some(Contents::Constant(c.clone())),
        Val::Loaded(
            Place::Arg {
                reg,
                pointers,
                offset,
            },
            8,
        ) => Some(Contents::CopyOf(ArgStart {
            reg: *reg,
            pointers: *pointers,
            offset: offset.exact()?,
        })),
        _ => None,
    }
}

/// A load of `size` bytes at `place`: what is known to be there, in a stack slot, such as a spilled
/// register, or in the partial store (`effects::held`); or else the place it was read from.
fn load(slots: &Slots, store: &PartialStore, place: Place, size: u8) -> Val {
    let known = match place {
        Place::Frame(_) => place
            .frame_at()
            .filter(|_| size == 8)
            .and_then(|k| slots.get(&k))
            .cloned(),
        Place::Arg {
            reg,
            pointers,
            offset,
        } => offset.exact().and_then(|k| {
            let at = ArgStart {
                reg,
                pointers,
                offset: k,
            };
            Some(match effects::held(store, at, i64::from(size))? {
                Contents::Constant(c) => Val::Consts(c),
                Contents::CopyOf(from) => Val::Loaded(
                    Place::Arg {
                        reg: from.reg,
                        pointers: from.pointers,
                        offset: Offset::at(from.offset),
                    },
                    size,
                ),
            })
        }),
    };
    known.unwrap_or(Val::Loaded(place, size))
}

/// Bytes of the VM's stack: 64 frames of 4 KiB (sbpf `Config::stack_size`).
const STACK_SIZE: i64 = 64 * 4096;

/// What a callee returning with a partial store leaves the caller: words of its frame, by address,
/// and runs of its own partial store.
#[derive(Default)]
struct Returned {
    words: Vec<(Val, Val)>,
    runs: Vec<(ArgMemory, Contents)>,
}

/// What a callee returning with partial store `returned` leaves after call `at`, in the caller's
/// terms, read from `before`, the state just before the call. Each run translates as the callee's
/// effects do: where it is as written memory (`effects::place_at`), its length as theirs
/// (`Len::through_call`), and a copy's source as read memory. In the caller's frame, word by word
/// and of a known length: constants, or what a load of the memory copied reads (`load`); words past
/// the VM's stack (`STACK_SIZE`) cannot be. In the memory the caller is given, runs of its partial
/// store: constants, a copy of its own frame word by word, or a copy of memory it is given, through
/// what its partial store holds there (`effects::copied`). Elsewhere, nothing: what it may write is
/// forgotten.
fn returned_with(returned: &PartialStore, at: &RawCall, before: &State) -> Returned {
    let mut out = Returned::default();
    let read = |place: Place| load(&before.slots, &before.store, place, 8);
    for (&m, contents) in returned {
        let Some(to) = effects::place_at(at, m) else {
            continue;
        };
        let len = m.len.through_call(at);
        let words = match len {
            Len::Fixed(n) if (0..=STACK_SIZE).contains(&n) => Some((0..n / 8).map(|j| 8 * j)),
            _ => None,
        };
        let source = match *contents {
            Contents::CopyOf(from) => effects::place_at(at, from.memory(m.len)),
            Contents::Constant(_) => None,
        };
        match (to, contents) {
            (Place::Frame(o), _) => {
                for word in words.into_iter().flatten() {
                    let value = match (contents, source) {
                        (Contents::Constant(c), _) => Val::Consts(c.clone()),
                        (_, Some(from)) => read(from.offset(word)),
                        (_, None) => break,
                    };
                    out.words.push((Val::Stack(o + Offset::at(word)), value));
                }
            }
            (
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                _,
            ) => {
                let Some(k) = offset.exact() else {
                    continue;
                };
                let to = ArgStart {
                    reg,
                    pointers,
                    offset: k,
                };
                match (contents, source) {
                    (Contents::Constant(_), _) if len != Len::Unbounded => {
                        out.runs.push((to.memory(len), contents.clone()));
                    }
                    (Contents::CopyOf(_), Some(Place::Frame(o))) => {
                        for word in words.into_iter().flatten() {
                            let value = read(Place::Frame(o + Offset::at(word)));
                            if let (Some(c), Some(to)) = (contents_of(&value), to.moved(word)) {
                                out.runs.push((to.memory(Len::Fixed(8)), c));
                            }
                        }
                    }
                    (
                        Contents::CopyOf(_),
                        Some(Place::Arg {
                            reg,
                            pointers,
                            offset,
                        }),
                    ) => {
                        if let Some(k) = offset.exact() {
                            let from = ArgStart {
                                reg,
                                pointers,
                                offset: k,
                            };
                            out.runs
                                .extend(effects::copied(&before.store, from, to, len));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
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
    /// What memory it is given holds at every exit (see `effects::PartialStore`).
    pub store_on_return: PartialStore,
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

/// Record the values `raw` keeps for instruction `idx`, from the state `s` just before it executes.
fn record(code: &Code, calls: &Calls, idx: usize, st: &State, raw: &mut RawSnapshots) {
    let i = &code.instrs[idx];
    let s = &st.regs;
    let reg = |n: u8| Reg::new(n).map_or(Val::Unknown, |r| s[r].clone());
    let src_operand = || {
        if i.opc & 0x08 != 0 {
            reg(i.src)
        } else {
            consts(i64::from(i.imm))
        }
    };
    if calls.contains_key(&idx) {
        // r10 is not passed: the callee gets a frame of its own. All the known slots are kept:
        // what the callee reads through the addresses it is given is not known until its effects
        // are.
        let call = RawCall {
            regs: s.clone().with(R10, Val::Unknown),
            slots: st.slots.clone(),
        };
        push_new(raw.calls.entry(idx).or_default(), call);
    } else if i.opc == sbpf::OP_LDDW && i.len == 2 {
        raw.lddws.insert(idx, i.imm64);
    } else if sbpf::is_cond_jump(i.opc) {
        push_new(
            raw.jumps.entry(idx).or_default(),
            [reg(i.dst), src_operand()],
        );
    } else if code.is_cond_jump(i.opc) {
        // 32-bit compares: not recorded, as the rules compare 64-bit values.
    } else if !code.model_alu {
        // Store and xor encodings differ in V2; record nothing rather than guess.
    } else if matches!(i.opc, OP_XOR64_IMM | OP_XOR64_REG) {
        push_new(
            raw.xors.entry(idx).or_default(),
            [reg(i.dst), src_operand()],
        );
    } else if let Some(size) = store_size(i.opc) {
        let addr = offset(&reg(i.dst), i64::from(i.off));
        let value = if sbpf::stores_register(i.opc) {
            reg(i.src)
        } else {
            consts(i64::from(i.imm))
        };
        push_new(raw.stores.entry(idx).or_default(), (addr, value, size));
    } else if load_size(i.opc).is_some() {
        let address = offset(&reg(i.src), i64::from(i.off));
        push_new(raw.mem_loads.entry(idx).or_default(), address);
    }
}

/// The state on entry to the function entered at `entry`: r1 to r5 as given, r10 the frame
/// pointer, each the value it is.
fn entry_state() -> State {
    let mut regs = Regs::default();
    let mut idents = Regs::default();
    for r in Reg::inputs() {
        regs[r] = Val::Entry(r, Offset::ZERO);
        idents[r] = Some(Ident::Affine(Affine::of(Base::Entry(r))));
    }
    regs[R10] = Val::Stack(Offset::ZERO);
    idents[R10] = Some(Ident::Affine(Affine::of(Base::Frame)));
    State {
        regs,
        slots: OrdMap::new(),
        store: PartialStore::new(),
        idents,
        slot_idents: SlotIdents::new(),
        zone: Zone::default(),
    }
}

/// The function entered at `entry`'s blocks, and the states on entry to each, to a fixpoint: each
/// of a block's states on exit, after `step` through its instructions, added to its successors'
/// (see `States::add`), on a conditional jump's two edges with what each means (`refined`); blocks
/// taken in reverse postorder. Merged by widening where a backward edge enters, so that every
/// cycle ends; joined elsewhere, whatever order the paths arrive in.
fn block_states(
    code: &Code,
    stops: &Stops,
    entry: usize,
    step: &dyn Fn(usize, &State) -> State,
) -> (blocks::Blocks, Vec<States>) {
    let cfg = blocks::blocks(code, stops, entry);
    let mut state: Vec<States> = vec![States::default(); cfg.blocks.len()];
    state[0].add(&entry_state(), Merge::Join, 0);
    let mut work = BTreeSet::from([0]);
    while let Some(b) = work.pop_first() {
        let block = &cfg.blocks[b];
        let last = &code.instrs[*block.instrs.last().expect("a block has an instruction")];
        // A jump to the next instruction has one successor block, and means nothing on it.
        let branches = code.is_cond_jump(last.opc) && block.succs.len() == 2;
        for start in state[b].0.clone() {
            let out = block.instrs.iter().fold(start, |st, &idx| step(idx, &st));
            // A conditional jump's successors: the target first, then the next instruction.
            for (e, &n) in block.succs.iter().enumerate() {
                let how = if cfg.blocks[n].entered_backward {
                    Merge::Widen
                } else {
                    Merge::Join
                };
                let on_edge = if branches {
                    refined(&out, last, e == 0)
                } else {
                    Cow::Borrowed(&out)
                };
                if state[n].add(&on_edge, how, n as u32) {
                    work.insert(n);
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
            &code.instrs[idx],
            st,
            code,
            call,
            effects_at(call, internal),
        )
    };
    let (cfg, state) = block_states(code, stops, entry, &step);

    let mut info = FnInfo {
        reached: BTreeSet::new(),
        loops: BTreeMap::new(),
        call_args: Vec::new(),
        raw: Default::default(),
        store_on_return: PartialStore::new(),
        body_effects: Effects::new(),
    };
    // Each block once more from each of its entry states, recording the state before each
    // instruction.
    let mut exits = Vec::new();
    for (b, block) in cfg.blocks.iter().enumerate() {
        let instrs = &block.instrs;
        for mut st in state[b].0.iter().cloned() {
            for (n, &idx) in instrs.iter().enumerate() {
                record(code, calls, idx, &st, &mut info.raw);
                if let Some(Call::Internal(t)) = calls.get(&idx) {
                    info.call_args.push((idx, *t, st.regs.clone()));
                }
                if matches!(code.instrs[idx].opc, sbpf::OP_EXIT | sbpf::OP_RETURN) {
                    exits.push(st.store.clone());
                }
                if n + 1 < instrs.len() {
                    st = step(idx, &st);
                }
            }
        }
    }
    // Kept only where every exit, on every set of paths, says the same (`effects::met`).
    let mut exits = exits.into_iter();
    if let Some(first) = exits.next() {
        info.store_on_return = exits.fold(first, |kept, here| effects::met(&kept, &here));
    }
    info.reached = cfg.reached;
    info.loops = loops::natural_loops(code, stops, entry, &info.reached);
    info.body_effects = effects::body_effects(&info.raw, &info.loops, code.model_alu);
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
        Val::Entry(r, Offset::ZERO) => ev[*r].clone(),
        // An argument plus an offset could resolve to the callers' constants plus the offset.
        // Left unresolved for now, so that existing results do not change.
        Val::Entry(_, _) => None,
        // A stack address is not a constant: it depends on where the frame is. A number computed
        // from an argument is used only as a loop bound.
        Val::Stack(_) | Val::From(_) | Val::Loaded(..) | Val::Unknown => None,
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
            let returned = returns(m).then(|| Effect::Returns(PartialStore::new()));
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
/// what memory it is given holds then (`FnInfo::store_on_return`).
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
                effects.insert(Effect::Returns(info.store_on_return.clone()));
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

/// All pairwise sums of two constant sets (unknown past `MAX_SET`); an address plus one constant;
/// an address plus any other number, somewhere in the same memory (`Offset::Any`); or a number
/// computed from a register on entry (see `derived`).
fn add_sets(a: &Val, b: &Val) -> Val {
    let address = |v: &Val| matches!(v, Val::Stack(_) | Val::Entry(..));
    match (a, b) {
        (base, Val::Consts(c)) | (Val::Consts(c), base) if address(base) && c.len() == 1 => {
            c.first().map_or(Val::Unknown, |&d| offset(base, d))
        }
        (Val::Consts(x), Val::Consts(y)) if x.len() * y.len() <= MAX_SET => Val::Consts(
            x.iter()
                .flat_map(|&p| y.iter().map(move |&q| p.wrapping_add(q)))
                .collect(),
        ),
        (Val::Consts(_), Val::Consts(_)) => Val::Unknown,
        // An index added to an address: in an indexed loop, say. An argument added to a stack
        // address is such an index; of two arguments, either may be the address.
        (Val::Stack(_), n) | (n, Val::Stack(_)) if !matches!(n, Val::Stack(_)) => {
            Val::Stack(Offset::ANY)
        }
        (Val::Entry(r, _), n) | (n, Val::Entry(r, _)) if !address(n) => Val::Entry(*r, Offset::ANY),
        _ => derived(a, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{ArgMemory, Effect};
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
            on_entry().with(R8, Val::Entry(R2, Offset::at(0)))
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
            on_entry().with(R2, Val::Entry(R2, Offset::at(8)))
        );
    }

    /// Every register but r10 holding its value on entry.
    fn on_entry() -> Regs<Val> {
        let mut regs = Regs::default();
        for r in Reg::inputs() {
            regs[r] = Val::Entry(r, Offset::at(0));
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
            instr(0x15, 3, 0, 1, 0),    // 1: if r3 == 0 goto 3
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
            Effect::Writes(Memory::Arg(m)),
            Effect::Returns(runs.into_iter().collect()),
        ]
        .into()
    }

    /// `v` in the 8 bytes `offset` bytes into `reg`'s memory.
    fn constant(reg: Reg, offset: i64, v: i64) -> (ArgMemory, Contents) {
        (
            ArgMemory::word(reg, Pointers::NONE, offset),
            Contents::Constant([v].into()),
        )
    }

    /// The partial store a function with `effects` returns with.
    fn returned_store(effects: &Effects) -> &PartialStore {
        effects::store_on_return(effects).expect("returns")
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
        let written =
            |e: &Effect| matches!(e, Effect::Writes(Memory::Arg(m)) if m.offset.lo().is_none());
        assert!(r.summaries[&9].iter().any(written));
        assert_eq!(one(&r.snapshots[&0].calls[&7]).raw[R2], consts(7));
    }

    #[test]
    fn a_callee_writing_through_a_loaded_pointer_forgets_it() {
        // r1 = *r1; *r1 = 1: the pointer read could be into the caller's frame anywhere above r1.
        let (r2, r) = spill_across(
            0,
            &[instr(LDXDW, 1, 1, 0, 0), instr(0x7a, 1, 0, 0, 1), exit()],
        );
        assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-16)), 8));
        assert_eq!(&r.summaries[&12], effects::unknown());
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
        let writes = getter.iter().filter(|e| matches!(e, Effect::Writes(_)));
        assert_eq!(writes.count(), 1);
        assert!(returned_store(getter).is_empty());
        assert_eq!(
            one(&r.snapshots[&0].calls[&5]).raw[R2],
            Val::Loaded(Place::Frame(Offset::at(-32)), 8)
        );
    }

    #[test]
    fn constants_held_on_different_paths_are_one_of_either() {
        // if r3 == 0 { *r1 = 5 } else { *r1 = 6 }: two IDs, say, by a flag.
        let getter = [
            instr(0x15, 3, 0, 2, 0),
            instr(0x7a, 1, 0, 0, 6),
            exit(),
            instr(0x7a, 1, 0, 0, 5),
            exit(),
        ];
        let (code, r) = returned_through_r1(&getter);
        let either = Contents::Constant([5, 6].into());
        let store = PartialStore::unit(ArgMemory::word(R1, Pointers::NONE, 0), either);
        assert_eq!(returned_store(&r.summaries[&at_slot(&code, 7)]), &store);
        let held = one(&r.snapshots[&0].calls[&5]).raw[R2].clone();
        assert_eq!(held, Val::Consts([5, 6].into()));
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

    /// A state with `regs` set (register, value), the rest unknown, and `slots` known.
    fn state(regs: &[(Reg, Val)], slots: &[(i64, Val)]) -> State {
        let mut r = Regs::default();
        for (reg, v) in regs {
            r[*reg] = v.clone();
        }
        State {
            regs: r,
            slots: slots.iter().cloned().collect(),
            store: PartialStore::new(),
            idents: Regs::default(),
            slot_idents: SlotIdents::new(),
            zone: Zone::default(),
        }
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
            transfer(&code.instrs[i], st, &code, call, effects_at(call, &none))
        };
        let (cfg, state) = block_states(&code, &Stops::default(), 0, &step);
        let mut out = Vec::new();
        for (b, block) in cfg.blocks.iter().enumerate() {
            if let Some(n) = block.instrs.iter().position(|&i| i == idx) {
                for st in &state[b].0 {
                    let before = block.instrs[..n]
                        .iter()
                        .fold(st.clone(), |st, &i| step(i, &st));
                    out.push(before);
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
        match st.idents[r] {
            Some(Ident::Affine(a)) => a,
            other => panic!("{r:?} holds {other:?}"),
        }
    }

    /// The one state before `idx`, as at a loop's head.
    fn one_state(prog: &[[u8; 8]], idx: usize) -> State {
        let mut states = states_before(prog, idx);
        assert_eq!(states.len(), 1, "one state before {idx}");
        states.remove(0)
    }

    #[test]
    fn a_copy_loop_stores_where_it_loads_at_one_index() {
        let prog = memcpy_loops();
        // At the word loop's head, r1 is its symbol, at least 0.
        let head = affine_of(&one_state(&prog, 11), R1);
        let Some(index) = head.sym else {
            panic!("r1 at the head: {head:?}")
        };
        assert_eq!((head.base, head.k), (Base::Zero, 0));
        let at_head = one_state(&prog, 11);
        assert!(at_head.zone.proves(Var::Zero, Var::Sym(index), 0));
        // The load from r2 + index, and the store of what it loaded to r1 + index.
        let at = |base| Affine {
            base,
            sym: Some(index),
            k: 0,
        };
        let load = one_state(&prog, 15);
        assert_eq!(affine_of(&load, R7), at(Base::Entry(R2)));
        let store = one_state(&prog, 16);
        assert_eq!(affine_of(&store, R0), at(Base::Entry(R1)));
        assert_eq!(
            store.idents[R7],
            Some(Ident::Loaded(at(Base::Entry(R2)), 8))
        );
        // So in the byte loop: its own symbol, both entries (no words, or after them) joined.
        let byte = one_state(&prog, 21);
        let tail = affine_of(&byte, R1);
        assert!(
            tail.sym.is_some_and(|s| s != index),
            "r1 at the byte loop: {tail:?}"
        );
        let at_tail = |base| Affine {
            base,
            sym: tail.sym,
            k: 0,
        };
        assert_eq!(
            affine_of(&one_state(&prog, 25), R5),
            at_tail(Base::Entry(R2))
        );
        assert_eq!(
            affine_of(&one_state(&prog, 26), R4),
            at_tail(Base::Entry(R1))
        );
    }

    #[test]
    fn a_copy_loop_returns_with_its_index_no_less_than_the_length() {
        // On every path through the loops, r1 ≥ r3 at the return: the bytes up to r3 are copied.
        let numbered: Vec<State> = states_before(&memcpy_loops(), 30)
            .into_iter()
            .filter(|st| matches!(st.idents[R1], Some(Ident::Affine(a)) if a.base == Base::Zero))
            .collect();
        assert!(!numbered.is_empty());
        for st in numbered {
            let r1 = affine_of(&st, R1);
            let Some((x, y, k)) = Affine::difference(Affine::of(Base::Entry(R3)), r1) else {
                panic!("r3 - {r1:?}")
            };
            // r3 - r1 = x - y + k ≤ 0.
            assert!(st.zone.proves(x, y, -k), "r3 ≤ {r1:?} in {:?}", st.zone);
        }
    }

    #[test]
    fn a_state_coming_back_to_a_block_drops_what_names_its_symbols() {
        // A state reaching block 3 again: r2 is 1 past r1's value when it last came there.
        let here = Sym {
            at: 3,
            loc: Loc::Reg(R1),
            earlier: false,
        };
        let mut st = state(&[], &[]);
        let past = Affine {
            sym: Some(here),
            ..Affine::number(1)
        };
        st.idents[R2] = Some(Ident::Affine(past));
        st.idents[R4] = Some(Ident::Affine(Affine::number(7)));
        st.zone.add(Var::Sym(here), Var::Zero, 9);
        let mut states = States::default();
        assert!(states.add(&st, Merge::Join, 3));
        let kept = &states.0[0];
        assert_eq!(kept.idents[R2], None);
        assert_eq!(kept.idents[R4], Some(Ident::Affine(Affine::number(7))));
        assert_eq!(kept.zone, Zone::default());
    }

    #[test]
    fn paths_disagreeing_on_a_location_give_it_a_symbol_bounded_by_both() {
        // r1 is 0 on one path, 8 on the other: at block 5, its symbol, 0 to 8.
        let mut zero = state(&[], &[]);
        zero.idents[R1] = Some(Ident::Affine(Affine::number(0)));
        let mut eight = zero.clone();
        eight.idents[R1] = Some(Ident::Affine(Affine::number(8)));
        let mut joined = zero.clone();
        assert!(joined.merge_facts(&eight, Merge::Join, 5));
        let sym = Sym {
            at: 5,
            loc: Loc::Reg(R1),
            earlier: false,
        };
        assert_eq!(
            joined.idents[R1],
            Some(Ident::Affine(Affine {
                sym: Some(sym),
                ..Affine::number(0)
            }))
        );
        assert_eq!(joined.zone.bound(Var::Sym(sym), Var::Zero), Some(8));
        assert_eq!(joined.zone.bound(Var::Zero, Var::Sym(sym)), Some(0));
        // A location both paths agree on keeps what it holds; joining again changes nothing.
        assert!(!joined.clone().merge_facts(&joined, Merge::Join, 5));
    }

    #[test]
    fn a_jump_bounds_what_it_compares_on_each_edge() {
        // if r1 s< r3 on the taken edge: r1 - r3 ≤ -1; on the other, r3 - r1 ≤ 0.
        let st = entry_state();
        let decoded = |encoded: [u8; 8]| Code::decode(&encoded, 0, 0).instrs[0];
        let jslt = decoded(instr(0xcd, 1, 3, 4, 0));
        let taken = refined(&st, &jslt, true);
        assert!(taken.zone.proves(Var::Entry(R1), Var::Entry(R3), -1));
        let fallen = refined(&st, &jslt, false);
        assert!(fallen.zone.proves(Var::Entry(R3), Var::Entry(R1), 0));
        // Unsigned, below a constant: from 0 up to under it.
        let jlt = decoded(instr(0xa5, 1, 0, 4, 16));
        let below = refined(&st, &jlt, true);
        assert!(below.zone.proves(Var::Entry(R1), Var::Zero, 15));
        assert!(below.zone.proves(Var::Zero, Var::Entry(R1), 0));
        // Unsigned, above a constant: nothing, as it may be negative signed.
        assert!(refined(&st, &jlt, false).zone == st.zone);
    }

    #[test]
    fn joining_a_state_that_shares_everything_changes_nothing() {
        let mut cur = state(
            &[(R1, consts(7))],
            &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))],
        );
        let new = State {
            regs: cur.regs.clone(),
            slots: cur.slots.clone(),
            store: cur.store.clone(),
            idents: cur.idents.clone(),
            slot_idents: cur.slot_idents.clone(),
            zone: cur.zone.clone(),
        };
        assert!(!cur.merge_into(&new, Merge::Join));
    }

    #[test]
    fn equal_slots_in_separate_maps_change_nothing() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.merge_into(&new, Merge::Join));
        assert_eq!(cur.slots.len(), 2);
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
        assert!(cur.merge_into(&new, Merge::Join));
        assert_eq!(cur.regs[R1], consts_of(&[1, 2]));
        assert_eq!(cur.regs[R2], Val::Stack(range(Some(-16), Some(-8))));
    }

    #[test]
    fn a_slot_known_on_this_path_only_is_dropped() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1))]);
        assert!(cur.merge_into(&new, Merge::Join));
        assert_eq!(cur.slots, state(&[], &[(-8, consts(1))]).slots);
    }

    #[test]
    fn a_slot_known_on_the_other_path_only_is_not_added() {
        let mut cur = state(&[], &[(-8, consts(1))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.merge_into(&new, Merge::Join));
        assert_eq!(cur.slots, state(&[], &[(-8, consts(1))]).slots);
    }

    #[test]
    fn differing_slots_are_joined_or_dropped() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))]);
        let new = state(&[], &[(-8, consts(2)), (-16, Val::Stack(Offset::at(-72)))]);
        assert!(cur.merge_into(&new, Merge::Join));
        // Constants join into a set; two different stack addresses into one between them.
        assert_eq!(
            cur.slots,
            state(
                &[],
                &[
                    (-8, consts_of(&[1, 2])),
                    (-16, Val::Stack(range(Some(-72), Some(-64))))
                ]
            )
            .slots
        );
    }

    #[test]
    fn joining_the_same_state_again_changes_nothing() {
        // After the first join, the slot holds {1, 2} and the register {3, 4}: joining the same
        // incoming state again leaves both as they are, so the fixpoint loop can stop.
        let mut cur = state(&[(R1, consts(3))], &[(-8, consts(1))]);
        let new = state(&[(R1, consts(4))], &[(-8, consts(2))]);
        assert!(cur.merge_into(&new, Merge::Join));
        assert!(!cur.merge_into(&new, Merge::Join));
        assert_eq!(cur.regs[R1], consts_of(&[3, 4]));
        assert_eq!(cur.slots, state(&[], &[(-8, consts_of(&[1, 2]))]).slots);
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
            Effect::Compares(Memory::Arg(ArgMemory {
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
        assert_eq!(
            compares(&memcmp_in_a_loop()),
            compared([R1, R2], Len::Reg(R3))
        );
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
        let mut returning = compared([R1, R3], Len::Reg(R2));
        returning.insert(Effect::Returns(PartialStore::new()));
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
    fn a_loop_bounded_only_by_a_compared_pointer_is_not_a_comparison() {
        // r7 = r1; loop: if *r7 != *r2 exit; r7 += 8; if r7 != r1 + 64 (computed from r1) loop.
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
        assert!(compares(&prog).is_empty());
    }

    #[test]
    fn a_length_tested_outside_the_loop_does_not_bound_it() {
        // if r3 > 100 exit; then a loop of 4 steps comparing *r1 and *r2.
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
        assert!(compares(&prog).is_empty());
    }

    /// The offset with these bounds, written as a range: `range(Some(0), Some(8))` is `0..=8`.
    fn range(lo: Option<i64>, hi: Option<i64>) -> Offset {
        Offset::between(lo, hi).expect("valid bounds")
    }

    /// The registers at the call after a loop moving r7 (from r2) by `step` while *r7 != 0.
    fn after_a_loop_moving_r7(step: i32) -> Val {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0),    // 0: r7 = r2
            instr(LDXDW, 4, 7, 0, 0),                 // 1: r4 = *r7
            instr(sbpf::OP_ADD64_IMM, 7, 0, 0, step), // 2
            instr(0x55, 4, 0, -3, 0),                 // 3: if r4 != 0 goto 1
            instr(sbpf::OP_MOV64_REG, 1, 7, 0, 0),    // 4: r1 = r7
            syscall(CURVE),                           // 5
        ];
        raw_before_last(&prog, R1)
    }

    #[test]
    fn a_pointer_moved_up_in_a_loop_is_at_least_its_start() {
        assert_eq!(
            after_a_loop_moving_r7(8),
            Val::Entry(R2, range(Some(8), None))
        );
    }

    #[test]
    fn a_pointer_moved_down_in_a_loop_is_at_most_its_start() {
        assert_eq!(
            after_a_loop_moving_r7(-8),
            Val::Entry(R2, range(None, Some(-8)))
        );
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
        assert_eq!(raw_before_last(&prog, R2), consts(7));
        assert_eq!(
            raw_before_last(&prog, R3),
            Val::Loaded(Place::Frame(Offset::at(-8)), 8)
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
    fn arithmetic_on_an_argument_is_derived_from_it() {
        // r1 = r3; r1 s>>= 3; r1 *= 5: a number from r3. r2 = r1 + r4: r4 may be an address,
        // indexed by that number.
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 3, 0, 0),
            instr(0xc7, 1, 0, 0, 3),
            instr(0x27, 1, 0, 0, 5),
            instr(sbpf::OP_MOV64_REG, 2, 1, 0, 0),
            instr(0x0f, 2, 4, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, R1), Val::From(R3));
        assert_eq!(raw_before_last(&prog, R2), Val::Entry(R4, Offset::ANY));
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
}
