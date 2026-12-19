//! A function's effects as its callers see them: those its own body shows (`body_effects`); those
//! its calls pass up, put together over a component of the call graph by the interpreter
//! (`interpret::summaries`); widened where a cycle closes (`grown`), and settled (`settle`).

use crate::{
    domain::{
        closed::Val,
        memory::{ArgMemory, Len, Memory, located},
        pointers::Pointers,
    },
    effects::{Effects, MayEffect, WRITES_UNKNOWN},
    lattice::offset::Offset,
    model::addressing::Addressing,
    sbpf::registers::Reg,
};
use std::collections::{BTreeMap, BTreeSet};

/// `last`, the effects found on the last pass or round, with `found`'s added: as many passes as a
/// cycle has functions take every effect around it once, and past those (`widen`) a cycle can
/// move a pointer or write further every time, so each function keeps one effect per kind, memory
/// and length, widening offsets (`widen_into`), and the hull of what it writes through each base,
/// widened (`widen_writes`), and paths that go on growing are widened where they part from
/// those found before (`Pointers::widened`). That ends the passes: the registers and lengths seen
/// are finite, and so are the paths once widened, as each widening names more memory with fewer
/// pointers. The partial store returned with, what both imply, only weakens, to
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
/// bound; or else the one there whose memory its own is reached past through pointers that went on
/// growing, the nearest such (`MayEffect::widened_path`), so that a path growing on every pass
/// stops; the must effects met with those there.
pub(super) fn widen_into(summary: &mut Effects, effects: Effects) {
    for e in effects.may {
        let in_offsets = summary
            .may
            .iter()
            .find_map(|s| Some((s.clone(), s.widened(&e)?)));
        let grown = || {
            let near = summary.may.iter().filter_map(|s| {
                let widened = s.widened_path(&e)?;
                Some((s.nearness(&e), s.clone(), widened))
            });
            near.max_by_key(|(n, ..)| *n).map(|(_, s, j)| (s, j))
        };
        if let Some((s, j)) = in_offsets.or_else(grown) {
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

/// `effects` settled: the memory they may write (`settle_writes`). What memory holds and what is
/// yielded at each return stay as the function found them: a write the function makes is
/// forgotten where it makes it, as far as it may reach, memory reached through different registers
/// taken to be apart as loads take it (see `interpret`), so what holds at a return holds whatever
/// it wrote before. A copy is of what the memory held when the function read it,
/// which is what it held on entry only where nothing the function may write reaches it: each call
/// tells that from where the memory copied is (`interpret::transfer::copy_source`).
pub fn settle(effects: &mut Effects) {
    settle_writes(&mut effects.may);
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
    // Writes through pointers that went on growing past those written through before: through the
    // pointers both start with and any beyond, the nearest such, anywhere in the memory named.
    for &(reg, pointers) in now.keys().filter(|base| !before.contains_key(base)) {
        let widened = before
            .keys()
            .filter(|(r, _)| *r == reg)
            .filter_map(|&(_, last)| Some((last.shared(pointers), pointers.widened(last)?)))
            .max_by_key(|(n, _)| *n);
        if let Some((_, widened)) = widened {
            next.may.retain(|e| {
                !matches!(e, MayEffect::Writes(Memory::Arg(m))
                    if (m.reg, m.pointers) == (reg, pointers))
            });
            let anywhere = covering((reg, widened), (None, None));
            next.may.insert(MayEffect::Writes(Memory::Arg(anywhere)));
        }
    }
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
