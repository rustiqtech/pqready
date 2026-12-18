//! A function's effects as its callers see them: those its own body shows (`body_effects`); those
//! its calls pass up, put together over a component of the call graph by the interpreter
//! (`interpret::summaries`); widened where a cycle closes (`grown`), and settled (`settle`).

use crate::{
    domain::{
        closed::Val,
        memory::{ArgMemory, Len, Memory, located},
        pointers::Pointers,
        store::Contents,
    },
    effects::{Effects, MayEffect, WRITES_UNKNOWN, writes_over},
    lattice::offset::Offset,
    model::addressing::Addressing,
    sbpf::registers::Reg,
};
use std::collections::{BTreeMap, BTreeSet};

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

/// `effects` settled: the memory they may write (`settle_writes`), and what memory holds and what
/// is yielded at every return, less what they may change: no memory where they may write memory
/// not told apart, and no copy of memory they may write (`writes_over`), in memory or yielded, as
/// what was loaded there may be what was written. Memory reached through different registers is taken to be apart, as loads take it
/// (see `interpret`). Memory written outside the stack leaves what holds, as a write is forgotten
/// where the function makes it: a copy of memory that may be there is kept, for each call to
/// tell from where the memory copied starts (`transfer::returned_with`).
pub fn settle(effects: &mut Effects) {
    settle_writes(&mut effects.may);
    let Some(returns) = effects.must.returns.as_mut() else {
        return;
    };
    let unknown = effects.may.contains(&WRITES_UNKNOWN);
    // A copy of memory the function may write.
    let stale = |c: &Contents, len: Len| match *c {
        Contents::Constant { .. } | Contents::Word(_) => false,
        Contents::CopyOf(from) => unknown || writes_over(&effects.may, from.memory(len)),
    };
    for (_, outcome) in returns.outcomes_mut() {
        if unknown {
            outcome.store.clear();
        }
        let changed: Vec<ArgMemory> = outcome
            .store
            .iter()
            .filter(|(m, c)| stale(c, m.len))
            .map(|(m, _)| *m)
            .collect();
        for m in changed {
            outcome.store.remove(&m);
        }
        if outcome
            .yields
            .as_ref()
            .is_some_and(|c| stale(c, Len::Fixed(8)))
        {
            outcome.yields = None;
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
