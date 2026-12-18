//! A function's effects as its callers see them: those its own body shows (`body_effects`), and
//! those its calls pass up, put together over a component of the call graph (`of_component`),
//! widened where a cycle closes, and settled.

use crate::{
    domain::{closed::Val, offset::Offset, pointers::Pointers},
    effects::{
        Effects, MayEffect, WRITES_UNKNOWN,
        memory::{ArgMemory, Len, Memory, located},
        store::Contents,
        unknown, writes_over,
    },
    interpret::call::RawCall,
    sbpf::{Call, Calls, Stops, registers::Reg},
    semantics::{Semantics, addressing::Addressing},
};
#[cfg(test)]
use crate::{flow::callgraph, observe::snapshots::FnSnapshots};
#[cfg(test)]
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};

/// A function, as its effects are worked out: what its own body shows (`body_effects`), and each
/// call it makes, once per state reaching it: the call instruction and what the callee is given.
pub struct Function<'a> {
    pub entry: usize,
    pub body: &'a Effects,
    pub calls: Vec<(usize, &'a RawCall)>,
}

/// The effects of the functions of one component of the call graph (see `callgraph::walk`),
/// given those of the functions it calls (`done`) and of the syscalls (`semantics`): each one's own
/// body's, and its calls' on any path, translated through what each call is given
/// (`MayEffect::through_call`), but writes of a call in `stops` (`own_and_passed`), the memory
/// written settled (`settle_writes`). The functions of a cycle are worked out again until none
/// changes, each pass adding to what the last found (`grown`).
pub fn of_component<'a>(
    functions: &[Function],
    cyclic: bool,
    calls: &Calls,
    stops: &Stops,
    semantics: &'a Semantics,
    done: &dyn Fn(usize) -> Option<&'a Effects>,
) -> BTreeMap<usize, Effects> {
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for pass in 1.. {
        let mut changed = false;
        for f in functions {
            let callee = |t: usize| found.get(&t).or_else(|| done(t));
            let mut effects = own_and_passed(f, calls, stops, semantics, &callee);
            if cyclic && let Some(last) = found.get(&f.entry) {
                effects = grown(last, effects, pass > functions.len());
            }
            if found.get(&f.entry) != Some(&effects) {
                found.insert(f.entry, effects);
                changed = true;
            }
        }
        if !cyclic || !changed {
            break;
        }
    }
    found
}

/// Every function's effects, worked out callee first as `interpret` does, from snapshots, with
/// Agave's syscalls, every call returning: for tests that make up their functions.
#[cfg(test)]
pub fn summaries(
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
) -> BTreeMap<usize, Effects> {
    let entries: BTreeSet<usize> = snapshots.keys().copied().collect();
    let callees: FxHashMap<usize, Vec<usize>> = snapshots
        .iter()
        .map(|(&e, fs)| {
            let called: BTreeSet<usize> = fs
                .calls
                .keys()
                .filter_map(|site| match calls.get(site) {
                    Some(Call::Internal(t)) if entries.contains(t) => Some(*t),
                    _ => None,
                })
                .collect();
            (e, called.into_iter().collect())
        })
        .collect();
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for (members, cyclic) in callgraph::components(&entries, &callees) {
        let functions: Vec<Function> = members
            .iter()
            .map(|&entry| {
                let fs = &snapshots[&entry];
                Function {
                    entry,
                    body: &fs.body_effects,
                    calls: fs
                        .calls
                        .iter()
                        .flat_map(|(&site, states)| states.iter().map(move |c| (site, &c.raw)))
                        .collect(),
                }
            })
            .collect();
        let semantics = Semantics::agave_default();
        let stops = Stops::default();
        let component = of_component(&functions, cyclic, calls, &stops, &semantics, &|t| {
            found.get(&t)
        });
        found.extend(component);
    }
    found
}

/// `last`, the effects found on the last pass or round, with `found`'s added: as many passes as a
/// cycle has functions take every effect around it once, and past those (`widen`) a cycle can
/// move a pointer or write further every time, so each function keeps one effect per kind, memory
/// and length, widening offsets (`widen_into`), and the hull of what it writes through each base,
/// widened (`widen_writes`). That ends the passes: the registers, `MAX_POINTERS` and the lengths
/// seen are finite. The partial store returned with, what both imply (`settle`), only weakens, to
/// no more than `MAX_SET` constants a word; what is yielded, still moving, goes (`widen_yields`).
pub fn grown(last: &Effects, found: Effects, widen: bool) -> Effects {
    let mut next = last.clone();
    if widen {
        widen_into(&mut next, found);
        settle(&mut next);
        widen_writes(last, &mut next);
        next.must.widen_yields(&last.must);
    } else {
        next.add(found);
        settle(&mut next);
    }
    next
}

/// `effects` added to `summary`: each may effect widening the one there it differs from only in
/// offsets, if any, the one already there first, so that an offset moving on every pass loses that
/// bound; the must effects met with those there.
pub(super) fn widen_into(summary: &mut Effects, effects: Effects) {
    for e in effects.may {
        let widened = summary
            .may
            .iter()
            .find_map(|s| Some((s.clone(), s.widened(&e)?)));
        if let Some((s, j)) = widened {
            summary.may.remove(&s);
            summary.may.insert(j);
        } else {
            summary.may.insert(e);
        }
    }
    for e in effects.must.iter() {
        summary.must.add(e);
    }
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, by `semantics`, or an
/// internal function's from `summaries`.
pub fn at_call<'a>(
    semantics: &'a Semantics,
    calls: &Calls,
    summaries: &'a BTreeMap<usize, Effects>,
    site: usize,
) -> &'a Effects {
    callee_effects(calls, site, semantics, &|t| summaries.get(&t))
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, by `semantics`, or an
/// internal function's from `callee`; for any other call, that it may write memory not told apart.
pub(super) fn callee_effects<'a>(
    calls: &Calls,
    site: usize,
    semantics: &'a Semantics,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    static NONE: Effects = Effects::new();
    match calls.get(&site) {
        Some(Call::Syscall { name, .. }) => semantics.syscall_effects(name),
        Some(Call::Internal(i)) => callee(*i).unwrap_or(&NONE),
        _ => unknown(),
    }
}

/// A function's effects: its body's, and its calls' on any path, in its own terms; `semantics`
/// gives syscalls', and `callee` internal callees'. A call in `stops` passes up no writes: its
/// callee never returns but ends the program, which the VM stops with an error, so nothing after
/// the call sees what it wrote.
pub(super) fn own_and_passed<'a>(
    f: &Function,
    calls: &Calls,
    stops: &Stops,
    semantics: &'a Semantics,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> Effects {
    let mut effects = f.body.clone();
    for &(site, c) in &f.calls {
        let passed = callee_effects(calls, site, semantics, callee);
        let returns = !stops.contains(&site);
        let seen = |e: &MayEffect| returns || !matches!(e, MayEffect::Writes(_));
        let addressing = semantics.addressing;
        effects.extend(
            passed
                .may()
                .filter_map(|e| e.through_call(c, addressing))
                .filter(seen),
        );
    }
    settle(&mut effects);
    effects
}

/// What a write covers: from its lowest byte to its highest, through one register and pointers;
/// None for no bound that way.
pub(super) type Covered = (Option<i64>, Option<i64>);

/// The bytes written memory `m` covers, through its register and pointers.
pub(super) fn covered(m: ArgMemory) -> ((Reg, Pointers), Covered) {
    let fixed = match m.len {
        Len::Fixed(n) => Some(n),
        _ => None,
    };
    ((m.reg, m.pointers), m.offset.bytes(fixed))
}

/// Written memory covering `bytes` through `base`.
pub(super) fn covering((reg, pointers): (Reg, Pointers), bytes: Covered) -> ArgMemory {
    let (offset, len) = match bytes {
        (Some(lo), Some(end)) => (Offset::at(lo), Len::Fixed(end - lo)),
        (Some(lo), None) => (Offset::at(lo), Len::Unbounded),
        (None, Some(end)) => (
            Offset::between(None, Some(end)).unwrap_or(Offset::ANY),
            Len::Fixed(0),
        ),
        (None, None) => (Offset::ANY, Len::Unbounded),
    };
    ArgMemory {
        reg,
        pointers,
        offset,
        len,
    }
}

/// `effects` settled: the memory they may write (`settle_writes`), and what memory holds at every
/// return, less what they may change: nothing where they may write memory not told apart, and no
/// copy of memory they may write (`writes_over`), as what was loaded there may be what was
/// written. Memory reached through different registers is taken to be apart, as loads take it
/// (see `interpret`). Memory written outside the stack leaves what holds, as a write is forgotten
/// where the function makes it: a copy of memory that may be there is kept, for each call to
/// tell from where the memory copied starts (`transfer::returned_with`).
pub fn settle(effects: &mut Effects) {
    settle_writes(&mut effects.may);
    let Some(returns) = effects.must.returns.as_mut() else {
        return;
    };
    for memory in returns.stores_mut() {
        if effects.may.contains(&WRITES_UNKNOWN) {
            memory.clear();
        }
        let changed: Vec<ArgMemory> = memory
            .iter()
            .filter(|(m, c)| match **c {
                Contents::Constant { .. } | Contents::Word(_) => false,
                Contents::CopyOf(from) => writes_over(&effects.may, from.memory(m.len)),
            })
            .map(|(m, _)| *m)
            .collect();
        for m in changed {
            memory.remove(&m);
        }
    }
}

/// `effects` with the memory they write settled: only memory not told apart where they write
/// that; otherwise memory outside the stack, where they write that, and through each register and
/// pointers, the bytes covered (`covered`), those overlapping or adjacent joined. A length taken
/// from a register stays a write of its own.
pub(super) fn settle_writes(effects: &mut BTreeSet<MayEffect>) {
    let written: Vec<Memory> = effects
        .iter()
        .filter_map(|e| match e {
            MayEffect::Writes(m) => Some(*m),
            _ => None,
        })
        .collect();
    effects.retain(|e| !matches!(e, MayEffect::Writes(_)));
    if written.contains(&Memory::Unknown) {
        effects.insert(WRITES_UNKNOWN);
        return;
    }
    if written.contains(&Memory::OffStack) {
        effects.insert(MayEffect::Writes(Memory::OffStack));
    }
    let mut by_base: BTreeMap<(Reg, Pointers), Vec<Covered>> = BTreeMap::new();
    let mut lengths_in_registers = Vec::new();
    for m in written {
        let Memory::Arg(m) = m else { continue };
        if let Len::Reg(_) = m.len {
            lengths_in_registers.push(m);
            continue;
        }
        let (base, bytes) = covered(m);
        by_base.entry(base).or_default().push(bytes);
    }
    // Those not in what a write with no upper bound covers.
    for m in lengths_in_registers {
        let start = m.offset.bytes(None).0;
        let covered_above = by_base.get(&(m.reg, m.pointers)).is_some_and(|spans| {
            spans.iter().any(|&(lo, end)| {
                end.is_none() && lo.is_none_or(|lo| start.is_some_and(|s| lo <= s))
            })
        });
        if !covered_above {
            effects.insert(MayEffect::Writes(Memory::Arg(m)));
        }
    }
    for (base, mut spans) in by_base {
        // From the lowest start (None first), each joined into the last when they touch.
        spans.sort();
        let mut joined: Vec<Covered> = Vec::new();
        for (lo, end) in spans {
            match joined.last_mut() {
                Some((_, last_end)) if last_end.is_none_or(|e| lo.is_none_or(|l| l <= e)) => {
                    *last_end = last_end.zip(end).map(|(a, b)| a.max(b));
                }
                _ => joined.push((lo, end)),
            }
        }
        effects.extend(
            joined
                .into_iter()
                .map(|bytes| MayEffect::Writes(Memory::Arg(covering(base, bytes)))),
        );
    }
}

/// `next`'s writes, widened by `last`'s: through each register and pointers that wrote before,
/// where the bytes covered grow, their hull, with no bound on each side it grew.
pub(super) fn widen_writes(last: &Effects, next: &mut Effects) {
    let hulls = |effects: &Effects| {
        let mut hull: BTreeMap<(Reg, Pointers), Covered> = BTreeMap::new();
        for e in effects.may() {
            if let MayEffect::Writes(Memory::Arg(m)) = e
                && !matches!(m.len, Len::Reg(_))
            {
                let (base, (lo, end)) = covered(*m);
                hull.entry(base)
                    .and_modify(|(l, e)| {
                        *l = l.zip(lo).map(|(a, b)| a.min(b));
                        *e = e.zip(end).map(|(a, b)| a.max(b));
                    })
                    .or_insert((lo, end));
            }
        }
        hull
    };
    let (before, now) = (hulls(last), hulls(next));
    for (base, (lo, end)) in now {
        let Some(&(was_lo, was_end)) = before.get(&base) else {
            continue;
        };
        if (lo, end) == (was_lo, was_end) {
            continue;
        }
        let widened = (lo.filter(|_| lo == was_lo), end.filter(|_| end == was_end));
        next.may.retain(|e| {
            !matches!(e, MayEffect::Writes(Memory::Arg(m))
                if (m.reg, m.pointers) == base && !matches!(m.len, Len::Reg(_)))
        });
        next.may
            .insert(MayEffect::Writes(Memory::Arg(covering(base, widened))));
    }
}

/// The effects a function's own body shows: the memory it compares (`compared`, as the
/// interpreter finds it: words or runs of bytes loaded from two memories and compared, closed at
/// its returns); and what its stores write (`written`, see `written_by_store`), or memory not told
/// apart where `stores_seen` is false and its stores are not recorded.
pub fn body_effects(
    compared: &BTreeSet<ArgMemory>,
    written: &BTreeSet<MayEffect>,
    stores_seen: bool,
) -> Effects {
    let mut effects: Effects = compared
        .iter()
        .map(|&m| MayEffect::Compares(Memory::Arg(m)))
        .collect();
    if stores_seen {
        effects.extend(written.iter().cloned());
    } else {
        effects.insert(WRITES_UNKNOWN);
    }
    effects
}

/// What a store of `size` bytes `offset` bytes on from address `addr` writes: memory the function
/// reaches from its registers, none in its own frame, at a constant address or in a block handed
/// out during it, which its callers did not reach before the call, memory outside the stack
/// through an address known to be there as `addressing` takes it moved, and memory not told apart
/// through any other address (`located`).
pub fn written_by_store(
    addr: &Val,
    offset: i64,
    size: u8,
    addressing: Addressing,
) -> Option<MayEffect> {
    if matches!(addr, Val::Stack(_) | Val::Consts(_) | Val::Fresh(_)) {
        return None;
    }
    let len = Len::Fixed(i64::from(size));
    let offset = Offset::at(offset);
    Some(MayEffect::Writes(located(
        addr,
        Pointers::NONE,
        offset,
        len,
        addressing,
    )))
}
