//! A function's state before an instruction (`State`): what its registers and frame slots hold,
//! what it knows of the memory it is given, and the zone; and the few states kept apart at a
//! block's entry (`States`).

use crate::{
    domain::{
        const_set::ConstSet,
        facts::{Fact, entails, signed_alike, unsigned_ranges},
        join::Merge,
        offset::Offset,
        runs::{
            Held, Run, Runs, arg_start, closed_runs, forget_write, held_at, held_by, insert_run,
            trimmed,
        },
        symbolic::{Affine, Base, Block, Def, Ident, Loc, Sym, Term, Var},
        value::{
            Equalities, MAX_SET, Value, joined_excluded, joined_within, names_one, offset_in,
            part_of,
        },
        zone::Zone,
    },
    effects::{
        memory::ArgMemory,
        returns::Exit,
        store::{Contents, Word, merged_runs},
    },
    interpret::joined::{JoinedAffine, derived, joined_runs, unbounded_computed},
    sbpf::{
        self, Instr,
        registers::{R0, Reg, Regs},
    },
};
use imbl::{OrdMap, ordmap::DiffItem};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::borrow::Cow;
use std::sync::Arc;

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
pub(crate) fn push_new<T: PartialEq>(seen: &mut PerState<T>, x: T) {
    if !seen.contains(&x) {
        seen.push(x);
    }
}

/// The abstract state before an instruction: what each register and known frame slot holds
/// (`Value`); runs of bytes in memory the function is given, what it holds as far as is
/// known (`store`), which loads read and the function returns with, closed
/// (`State::exit`), and those it has compared on every path here (`compared`); what the
/// allocator's cursor holds, where the analysis takes an allocator and the function has read or
/// written it since its entry or its last call (`cursor`, see `heap`); and how the numbers
/// identities name compare (`zone`).
///
/// A write through one base forgets every run through another (`forget_write`), as the bases may
/// be one memory; what an equality proves is no write, and keeps them (`State::learn`), so the
/// store's runs may be through several bases, each saying what its memory holds.
///
/// The registers are shared, as the runs are: a state is cloned and moved at every step, and most
/// steps write one register or none.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    pub(crate) regs: Arc<Regs<Value>>,
    pub(crate) frame: Frame,
    pub(super) store: Runs,
    pub(super) compared: Runs,
    pub(crate) cursor: Option<Value>,
    pub(crate) zone: Zone,
}

/// Bytes of a function's own stack frame, from frame offset `offset`, as a load or store of `width`
/// bytes (1, 2, 4 or 8) names them: what a frame slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Slot {
    pub(crate) offset: i64,
    pub(crate) width: u8,
}

/// What the known slots of a function's own frame hold, none overlapping another. Each value is
/// shared, between the states holding it and the calls given it (`RawCall`): a state is a slot
/// write away from the one before it, and a map of values held in place would copy as many of
/// its neighbours with each write as a node holds.
pub(crate) type Frame = OrdMap<Slot, Arc<Value>>;

/// The slot of `width` bytes at frame address `a`, where its offset is known.
pub(super) fn slot_at(a: Affine, width: u8) -> Option<Slot> {
    match a {
        Affine {
            base: Base::Frame,
            term: Term::None,
            k,
        } => Some(Slot { offset: k, width }),
        _ => None,
    }
}

impl State {
    /// The registers, to write: copied first where another state shares them.
    /// What register number `n` of an instruction holds: nothing known of one that does not exist.
    pub(crate) fn operand(&self, n: u8) -> Value {
        Reg::new(n).map_or(Value::default(), |r| self.regs[r].clone())
    }

    /// The value store instruction `i` stores: its source register's, or its immediate.
    pub(crate) fn stored(&self, i: &Instr) -> Value {
        match sbpf::stores_register(i.opc) {
            true => self.operand(i.src),
            false => Value::number(i64::from(i.imm)),
        }
    }

    pub(super) fn regs_mut(&mut self) -> &mut Regs<Value> {
        Arc::make_mut(&mut self.regs)
    }

    /// The value in the 8-byte frame slot at address `a`, if it is one at a known offset.
    pub(super) fn slot(&self, a: Affine) -> Option<&Value> {
        self.frame.get(&slot_at(a, 8)?).map(|v| &**v)
    }

    /// What the frame says `size` bytes at address `a` hold: the slot of that width there, such
    /// as a spilled register, or the constants of the part of a slot they are in (`part_of`).
    pub(super) fn in_frame(&self, a: Affine, size: u8) -> Option<Value> {
        let at = slot_at(a, size)?;
        if let Some(v) = self.frame.get(&at) {
            return Some((**v).clone());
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
    /// (`in_frame`), or in a run (`held_at`); or else the value loaded from there, but from a block
    /// handed out, whose writes are not followed (`forget_fresh_write`), a value named by nothing.
    pub(super) fn load(&self, a: Affine, size: u8) -> Value {
        let known = match a.base {
            Base::Frame => self.in_frame(a, size),
            Base::Arg { .. } => held_at(&self.store, &self.zone, a, size),
            _ => None,
        };
        known.unwrap_or_else(|| match a.base {
            Base::Fresh(_) => Value::default(),
            _ => Value::of(Ident::Loaded(a, size)),
        })
    }

    /// A store of `size` bytes of `value` at address `a`, if known: to the frame, it forgets the
    /// slots it overlaps and, at a known offset, sets its own to what a load of it reads
    /// (`Value::truncated`); to memory the function is given, it forgets what the runs say there
    /// (`forget_write`), and goes on from a run it continues or starts one (`insert_run`); into a
    /// block handed out, only what may be in such a block (`forget_fresh_write`); anywhere else,
    /// it may be into any argument's memory.
    pub(super) fn store(&mut self, a: Option<Affine>, size: u8, value: Value) {
        match a {
            Some(a) if a.base == Base::Frame => {
                forget_from(
                    &mut self.frame,
                    offset_in(a, &self.zone),
                    Some(i64::from(size)),
                );
                if let Some(slot) = slot_at(a, size) {
                    self.frame.insert(slot, Arc::new(value.truncated(size)));
                }
            }
            Some(a) if matches!(a.base, Base::Arg { .. }) => {
                forget_write(&mut self.store, &self.zone, a, Some(i64::from(size)));
                self.add_run(a, size, &value);
            }
            Some(a) if matches!(a.base, Base::Fresh(_)) => self.forget_fresh_write(),
            _ => self.store = Runs::default(),
        }
    }

    /// What this state knows once a block handed out is written: the runs through memory a
    /// register points to on entry, which the function reached before any block it was handed, and
    /// none other. Memory reached through a pointer read from memory may be such a block, once its
    /// address is stored, as may the memory a run copies from or was compared with.
    pub(super) fn forget_fresh_write(&mut self) {
        let older = |a: Affine| matches!(a.base, Base::Arg { pointers, .. } if pointers.is_none());
        let kept = |run: &Run| older(run.start) && run.held.address().is_none_or(older);
        if self.store.iter().all(kept) {
            return;
        }
        let runs = self.store.iter().filter(|run| kept(run)).cloned().collect();
        self.store = Arc::new(runs);
    }

    /// This state once the allocator hands out the block starting at `value`, at instruction
    /// `site`, `value` held in register `holding`: the block it handed out there before is no
    /// longer the one last handed out (`reallocated`), and each register and frame slot holding
    /// `value` holds the new block's start (`Base::Fresh`), but the cursor, whose number the zone
    /// still compares.
    pub(super) fn handed_out(&mut self, site: usize, value: &Value, holding: Option<Reg>) {
        let site = site as u32;
        self.reallocated(site);
        let block = Block::stored_at(site);
        // The block's start is the number stored, which the zone keeps comparing as it did.
        if let Some(a) = value.affine() {
            let fresh = Affine::of(Base::Fresh(block));
            let both = self
                .assume(&Fact::less_eq(fresh, a, 0))
                .and(self.assume(&Fact::less_eq(a, fresh, 0)));
            debug_assert!(both.is_some(), "a fresh number is any number");
        }
        let start = Value {
            ident: Some(Ident::Affine(Affine::of(Base::Fresh(block)))),
            within: value.bounds(),
            ..Value::default()
        };
        let is = value
            .ident
            .filter(|&i| names_one(i) && matches!(i, Ident::Affine(_)));
        let same = |w: &Value| is.is_some() && w.ident == is;
        for r in Reg::all() {
            if Some(r) == holding || same(&self.regs[r]) {
                self.regs_mut()[r] = start.clone();
            }
        }
        let slots: Vec<Slot> = self
            .frame
            .iter()
            .filter(|(k, v)| k.width == 8 && same(v))
            .map(|(&k, _)| k)
            .collect();
        for k in slots {
            self.frame.insert(k, Arc::new(start.clone()));
        }
    }

    /// This state once the blocks handed out at instruction `site` are no longer the ones last
    /// handed out there, as the instruction runs again: no location holds their starts by
    /// identity, a run's word that may be one may be any number within its bounds, no run is
    /// through one, and the zone bounds them no more.
    pub(super) fn reallocated(&mut self, site: u32) {
        let at_site = |v: Var| matches!(v, Var::Fresh(b) if b.site == site);
        if self.zone.bounds_any(at_site) {
            self.zone = self.zone.projected(|v| !at_site(v));
        }
        let handed_here = |b: Option<Block>| b.is_some_and(|b| b.site == site);
        let here = |a: Affine| matches!(a.base, Base::Fresh(b) if b.site == site);
        let names = |i: Ident| match i {
            Ident::Affine(a) | Ident::Loaded(a, _) => here(a),
        };
        let stale = |v: &Value| {
            v.ident.is_some_and(names)
                || v.equal_when_zero.iter().any(|&(a, b)| names(a) || names(b))
        };
        let forgotten = |v: &Value| Value {
            ident: v.ident.filter(|&i| !names(i)),
            equal_when_zero: v
                .equal_when_zero
                .iter()
                .filter(|&&(a, b)| !names(a) && !names(b))
                .copied()
                .collect(),
            ..v.clone()
        };
        for r in Reg::all() {
            if stale(&self.regs[r]) {
                let v = forgotten(&self.regs[r]);
                self.regs_mut()[r] = v;
            }
        }
        let slots: Vec<Slot> = self
            .frame
            .iter()
            .filter(|(_, v)| stale(v))
            .map(|(&k, _)| k)
            .collect();
        for k in slots {
            let v = forgotten(&self.frame[&k]);
            self.frame.insert(k, Arc::new(v));
        }
        if self.cursor.as_ref().is_some_and(stale) {
            self.cursor = self.cursor.as_ref().map(forgotten);
        }
        let through = |run: &Run| here(run.start) || run.held.address().is_some_and(here);
        let word_here = |run: &Run| matches!(&run.held, Held::Word(w) if handed_here(w.fresh));
        for runs in [&mut self.store, &mut self.compared] {
            if !runs.iter().any(|run| through(run) || word_here(run)) {
                continue;
            }
            let kept = runs
                .iter()
                .filter(|run| !through(run))
                .filter_map(|run| match &run.held {
                    // The block it names is an older one now: some number within its bounds.
                    Held::Word(w) if handed_here(w.fresh) => {
                        let numbers = w.numbers.map_or(w.bounds, |n| n.hull(w.bounds));
                        let word = Word {
                            numbers: Some(numbers),
                            fresh: None,
                            ..w.clone()
                        };
                        (!numbers.is_all()).then(|| Run {
                            held: Held::Word(word),
                            ..run.clone()
                        })
                    }
                    _ => Some(run.clone()),
                })
                .collect();
            *runs = Arc::new(kept);
        }
    }

    /// The run of `size` bytes at address `a` holding `value`, where a run can say what it holds
    /// (`held_by`), added to the store (`insert_run`).
    pub(super) fn add_run(&mut self, a: Affine, size: u8, value: &Value) {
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
    pub(super) fn learn(&mut self, a: Affine, size: u8, value: &Value) {
        match a.base {
            Base::Frame => {
                if let Some(slot) = slot_at(a, size) {
                    forget_from(&mut self.frame, Offset::at(a.k), Some(i64::from(size)));
                    self.frame.insert(slot, Arc::new(value.clone()));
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
            Base::Zero | Base::Fresh(_) => {}
        }
    }

    /// Whether a load of `size` bytes at address `a` reads the value loaded from there, as the
    /// state follows it: no write it follows has changed those bytes since.
    pub(super) fn holds_as_loaded(&self, a: Affine, size: u8) -> bool {
        self.load(a, size).ident == Some(Ident::Loaded(a, size))
    }

    /// Whether this state entails `fact` (`facts::entails`).
    pub(crate) fn entails(&self, fact: &Fact) -> bool {
        entails(&self.zone, fact)
    }

    /// This state where `fact` holds, as on an edge out of a comparison (`facts::of_comparison`);
    /// None where it cannot: the zone bounds a difference (`Zone::add`), equal values each take the
    /// other's constants (`equal`), numbers within a range narrow to it (`bounded`), and of two
    /// values one below the other read unsigned, each's range narrows by the other's, and, where
    /// neither is then past `i64::MAX`, the zone bounds their difference as for a signed
    /// comparison.
    pub(super) fn assume(&mut self, fact: &Fact) -> Option<()> {
        match fact {
            &Fact::LessEq { a, b, k } => {
                let Some((x, y, d)) = Affine::difference(a, b) else {
                    return Some(());
                };
                let Some(c) = k.checked_sub(d) else {
                    return Some(());
                };
                let holds = match (x, y) {
                    (Var::Zero, Var::Zero) => c >= 0,
                    (x, y) => self.zone.add(x, y, c),
                };
                holds.then_some(())
            }
            Fact::Equal { a, b, holding } => self.equal(a, b, holding),
            Fact::Within {
                value,
                holding,
                lo,
                hi,
            } => self.bounded(value, holding, *lo, *hi),
            Fact::UnsignedLess {
                low,
                high,
                strict,
                holding,
            } => {
                // Each side's range narrowed by the other's; where neither is then past
                // `i64::MAX`, the comparison is the signed one, which the zone takes in.
                let ranges = unsigned_ranges(low, high, *strict)?;
                for ((v, reg), (lo, hi)) in [low, high].into_iter().zip(holding).zip(ranges) {
                    let held: Vec<Reg> = reg.iter().copied().collect();
                    self.bounded(v, &held, lo, hi)?;
                }
                let affine = low.affine().zip(high.affine());
                match affine {
                    Some((a, b)) if ranges.iter().all(|&r| signed_alike(r)) => {
                        self.assume(&Fact::less_eq(a, b, -i64::from(*strict)))
                    }
                    _ => Some(()),
                }
            }
        }
    }

    /// This state where `a` and `b`, held in registers `holding`, are equal, as on an edge out of a
    /// comparison; None where no execution has them equal, their constants being apart, or those of
    /// one excluded by the other. Each takes the other's constants, as does every location holding
    /// the same value by an affine identity, which names one value throughout, the cursor among
    /// them; a value loaded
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
            // Constants its numbers rule out are not kept (`Value::within`).
            let narrowed = |v: &mut Value| -> Option<()> {
                let kept: ConstSet = v
                    .consts
                    .as_ref()
                    .map_or_else(|| set.clone(), |own| own & set)
                    .into_iter()
                    .filter(|&c| !v.within.avoids(c as u64, c as u64))
                    .collect();
                (!kept.is_empty()).then_some(())?;
                v.consts = Some(kept);
                Some(())
            };
            for r in Reg::all() {
                if same(&self.regs[r]) || holding.contains(&r) {
                    narrowed(&mut self.regs_mut()[r])?;
                }
            }
            let slots: Vec<Slot> = self
                .frame
                .iter()
                .filter(|(_, v)| same(v))
                .map(|(&k, _)| k)
                .collect();
            for k in slots {
                narrowed(Arc::make_mut(
                    self.frame.get_mut(&k).expect("a slot just found"),
                ))?;
            }
            if let Some(cursor) = self.cursor.as_mut().filter(|c| same(c)) {
                narrowed(cursor)?;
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

    /// This state where `v`, held in registers `holding`, is from `lo` up to `hi` read unsigned, as
    /// on an edge out of an unsigned comparison with a constant; None where it cannot be. Each
    /// location holding it by an affine identity, which names one value throughout, takes the
    /// bounds too, as for constants (`equal`), but a location whose constants are known, which
    /// say more; and the zone bounds that identity so, where none of the numbers it may then be is
    /// past `i64::MAX`, as a signed comparison would.
    fn bounded(&mut self, v: &Value, holding: &[Reg], lo: u64, hi: u64) -> Option<()> {
        if v.consts.is_some() {
            return Some(());
        }
        if let Some(a) = v.affine().filter(|&a| names_one(Ident::Affine(a)))
            && let Some(within) = v.within.meet_range(lo, hi)
            && let (lowest, highest) = within.bounds()
            && lowest <= highest
            && let (Ok(lowest), Ok(highest)) = (i64::try_from(lowest), i64::try_from(highest))
        {
            self.assume(&Fact::less_eq(Affine::number(lowest), a, 0))?;
            self.assume(&Fact::less_eq(a, Affine::number(highest), 0))?;
        }
        let is = v
            .ident
            .filter(|&i| names_one(i) && matches!(i, Ident::Affine(_)));
        let same = |w: &Value| is.is_some() && w.ident == is;
        let narrowed = |w: &mut Value| -> Option<()> {
            if w.consts.is_none() {
                w.within = w.within.meet_range(lo, hi)?;
            }
            Some(())
        };
        for r in Reg::all() {
            if holding.contains(&r) || same(&self.regs[r]) {
                narrowed(&mut self.regs_mut()[r])?;
            }
        }
        let slots: Vec<Slot> = self
            .frame
            .iter()
            .filter(|(_, w)| same(w))
            .map(|(&k, _)| k)
            .collect();
        for k in slots {
            narrowed(Arc::make_mut(
                self.frame.get_mut(&k).expect("a slot just found"),
            ))?;
        }
        if let Some(cursor) = self.cursor.as_mut().filter(|c| same(c)) {
            narrowed(cursor)?;
        }
        Some(())
    }

    /// A comparison of `a` with `b`: where both are loaded, `size` bytes each, from memory reached
    /// through different bases, a run of each compared with the other (see `compared`).
    pub(super) fn compare(&mut self, a: &Value, b: &Value) {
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
    pub(super) fn entering(&self, at: u32) -> Cow<'_, State> {
        let here = |s: Option<Sym>| s.is_some_and(|s| s.joined_at(at));
        let value_here = |v: &Value| v.named().any(|s| here(Some(s)));
        let names_here = Reg::all().any(|r| value_here(&self.regs[r]))
            || self.frame.values().any(|v| value_here(v))
            || self.cursor.as_ref().is_some_and(value_here)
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
            within: v.within,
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
        // Only the slots naming a symbol joined here change: the rest stay shared with this state.
        let mut frame = self.frame.clone();
        for (&k, v) in self.frame.iter().filter(|(_, v)| value_here(v)) {
            frame.insert(k, Arc::new(earlier(v)));
        }
        Cow::Owned(State {
            regs: Arc::new(self.regs.map(earlier)),
            frame,
            store: runs(&self.store),
            compared: runs(&self.compared),
            cursor: self.cursor.as_ref().map(earlier),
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
    pub(super) fn without_earlier(mut self) -> State {
        let fresh = |v: &mut Value| {
            if v.ident.is_some_and(Ident::is_earlier) {
                v.ident = None;
            }
            if v.named().any(|s| s.earlier) {
                v.equal_when_zero = Equalities::default();
            }
        };
        let stale =
            |v: &Value| v.ident.is_some_and(Ident::is_earlier) || v.named().any(|s| s.earlier);
        for r in Reg::all() {
            if stale(&self.regs[r]) {
                fresh(&mut self.regs_mut()[r]);
            }
        }
        let earlier: Vec<Slot> = self
            .frame
            .iter()
            .filter(|(_, v)| v.named().any(|s| s.earlier))
            .map(|(&k, _)| k)
            .collect();
        for k in earlier {
            if let Some(v) = self.frame.get_mut(&k) {
                fresh(Arc::make_mut(v));
            }
        }
        if let Some(cursor) = self.cursor.as_mut() {
            fresh(cursor);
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
    /// `MAX_SET`), or the numbers either may be (`joined_within`); the identity both hold, but one
    /// from the visit before; or, where they differ, counted from the same base, a symbol (`φ`).
    /// Where on both paths it is a location already given a symbol here times a factor plus a
    /// constant (`derived`), as a pointer stepping with a counter is, it is that symbol times the
    /// factor plus the constant; otherwise a symbol of its own, equal on each path to its value
    /// there past the base, which each path's bounds take in. A value an instruction computed that
    /// nothing bounds on its path gets none (`unbounded_computed`). Frame slots known on one path
    /// only go. Runs keep what both paths say (`joined_runs`). The bounds then keep only the
    /// numbers still named, and are joined, or at a loop's head widened (`how`). A frame slot past
    /// 32-bit offsets gets no symbol. The cursor is a location as a register is, known where both
    /// paths know it.
    pub(super) fn merge(&mut self, other: &State, how: Merge, at: u32) -> bool {
        if self == other {
            return false;
        }
        let zones = [&self.zone, &other.zone];
        // Each location both paths know, but frame slots they share: its values on both.
        let mut locations: Vec<(Option<Loc>, Option<Slot>, &Value, &Value)> = Reg::all()
            .map(|r| (Some(Loc::Reg(r)), None, &self.regs[r], &other.regs[r]))
            .collect();
        if let (Some(a), Some(b)) = (&self.cursor, &other.cursor) {
            locations.push((Some(Loc::Cursor), None, a, b));
        }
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
        let mut cursor = None;
        for (i, &(loc, slot, a, b)) in locations.iter().enumerate() {
            let consts = match (&a.consts, &b.consts) {
                (Some(x), Some(y)) => Some(x | y).filter(|u| u.len() <= MAX_SET),
                _ => None,
            };
            let excluded = joined_excluded(a, b, &consts);
            let within = joined_within(a, b, &consts, how);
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
                within,
                equal_when_zero,
            };
            match (loc, slot) {
                (Some(Loc::Reg(r)), _) => regs[r] = value,
                (Some(Loc::Cursor), _) => cursor = Some(value),
                // A slot joined into what it held already stays shared.
                (_, Some(k)) if value.is_known() => {
                    if frame.get(&k).is_none_or(|v| **v != value) {
                        frame.insert(k, Arc::new(value));
                    }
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
            .chain(frame.values().flat_map(|v| v.named()))
            .chain(cursor.iter().flat_map(Value::named))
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
            regs: Arc::new(regs),
            frame,
            store,
            compared,
            cursor,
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
    pub(super) fn covers(&self, other: &State, at: u32) -> bool {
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
            let within = mine.consts.is_some() || mine.within.covers(theirs.bounds());
            let pairs =
                mine.equal_when_zero.is_empty() || mine.equal_when_zero == theirs.equal_when_zero;
            consts
                && excluded
                && within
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
        let cursor_kept = match (&self.cursor, &other.cursor) {
            (None, _) => true,
            (Some(mine), Some(theirs)) => keeps(mine, theirs),
            (Some(_), None) => false,
        };
        Reg::all().all(|r| keeps(&self.regs[r], &other.regs[r]))
            && cursor_kept
            && frame_kept()
            && !self.clone().merge(other, Merge::Join, at)
    }
}

impl State {
    /// What the function returns with from this state (`effects::Exit`): what memory it is given
    /// holds, closed (`closed_runs`), what it yields, `r0`, as its callers read it (`Word::of`),
    /// the constants `r0` may be, and the registers whose value on entry the zone proves at most
    /// zero.
    pub(super) fn exit(&self) -> Exit {
        let runs = closed_runs(&self.store, &self.zone)
            .into_iter()
            .filter_map(|(m, held)| match held {
                Held::Constant { width, values } => Some((m, Contents::Constant { width, values })),
                Held::Word(word) => Some((m, Contents::Word(word))),
                Held::Copy(from) => Some((m, Contents::CopyOf(arg_start(from)?))),
                Held::Against(_) => None,
            });
        let zero = Affine::number(0);
        let no_bytes = Reg::inputs().filter(|&r| {
            entails(
                &self.zone,
                &Fact::less_eq(Affine::of(Base::entry(r)), zero, 0),
            )
        });
        Exit {
            store: merged_runs(runs.collect::<Vec<_>>()),
            yields: Word::of(&self.regs[R0]),
            r0: self.regs[R0].consts.clone(),
            no_bytes: no_bytes.collect(),
        }
    }

    /// The memory the function has compared on every path to this state, closed (`closed_runs`):
    /// each run, and what it is compared with.
    pub(super) fn compared_memory(&self) -> Vec<ArgMemory> {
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

/// How many states a block keeps on entry, each from a different set of paths, before joining
/// them. With 1, one state is joined from every path.
pub(super) const MAX_STATES: usize = 4;

/// The states on entry to a block, each from a different set of paths; none covers another. Where
/// a backward edge enters, one: widening it ends the cycle.
#[derive(Clone, Debug, Default)]
pub(super) struct States(pub(super) SmallVec<[State; 1]>);

impl States {
    /// Add `new`, the state on one more path into the block at position `at`, merged as `how`
    /// says; whether the states changed. Widened into the one state there; otherwise kept apart
    /// unless a state already covers it, dropping those it covers. Past `MAX_STATES`, the two
    /// states nearest each other are joined (`nearest_pair`).
    pub(super) fn add(&mut self, new: &State, how: Merge, at: u32) -> bool {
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
        self.0.push(new);
        if self.0.len() > MAX_STATES {
            let (i, j) = nearest_pair(&self.0);
            let other = self.0.remove(j);
            self.0[i].merge(&other, Merge::Join, at);
        }
        true
    }
}

/// The two of `states` to join where there are too many, by position, the second after the first:
/// those whose allocator's cursor holds zero alike, where two do, as an allocator's first
/// allocation and those after it are told apart by that, which its proof needs (`heap::proof`);
/// then with the fewest registers holding a constant each other than the other's, as a flag a
/// later jump tests does, so that which path set it is lost last; then differing in the fewest
/// registers.
fn nearest_pair(states: &[State]) -> (usize, usize) {
    let first = |s: &State| {
        s.cursor
            .as_ref()
            .map(|c| c.consts == Some(ConstSet::from([0])))
    };
    let distance = |a: &State, b: &State| {
        let conflicting = Reg::all()
            .filter(|&r| match (&a.regs[r].consts, &b.regs[r].consts) {
                (Some(x), Some(y)) => x != y,
                _ => false,
            })
            .count();
        let differing = Reg::all().filter(|&r| a.regs[r] != b.regs[r]).count();
        (first(a) != first(b), conflicting, differing)
    };
    let pairs = (0..states.len()).flat_map(|i| (i + 1..states.len()).map(move |j| (i, j)));
    pairs
        .min_by_key(|&(i, j)| distance(&states[i], &states[j]))
        .expect("two states at least")
}

/// Forget the stack slots a write of `len` bytes (None: unbounded) from frame offset `start` may
/// overlap (see `Offset::bytes`).
pub(super) fn forget_from(frame: &mut Frame, start: Offset, len: Option<i64>) {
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
