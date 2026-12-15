//! What a function may write through the pointers it is passed, so that a call forgets only the
//! caller's stack slots the callee can write, rather than everything from each stack address it
//! passes.
//!
//! A callee has its own frame, so it reaches the caller's only through what it is passed. Its
//! summary lists the writes made through its arguments at known offsets, by its own stores and by
//! the calls it makes. A write through any other address (one loaded from memory, or unknown)
//! could reach anything, so the summary is then `Unknown`, and a call to it forgets everything from
//! each stack address passed, as all calls did before summaries.
//!
//! Summaries are computed callee first, along the call graph's strongly connected components (see
//! `constprop::analyze_range`).

use crate::{
    constprop::{Offset, RawSnapshots, Val},
    effects::HashFunction,
    registers::{R1, R3, R4, Reg},
    sbpf::{Call, Calls},
};
use rustc_hash::FxHashMap;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::LazyLock,
};

/// More writes than this after merging, and the summary becomes `Unknown`. This also bounds the
/// rounds a recursive function needs.
pub const MAX_WRITES: usize = 32;

/// How many bytes a write covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WriteLen {
    Fixed(i64),
    /// As many as a register holds on entry, as for `memcpy`'s r3.
    Reg(Reg),
    /// Everything from the start up.
    Unbounded,
}

/// A write through what register `reg` holds on entry, from `offset` bytes after where it points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Write {
    pub reg: Reg,
    pub offset: i64,
    pub len: WriteLen,
}

/// What a function leaves in memory it is given, on every path to its exit: the 8-byte constant at
/// each (register, offset), as a function returning a key through a pointer writes it.
pub type Values = BTreeMap<(Reg, i64), i64>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Writes {
    /// The writes, and the values among them every path leaves.
    Known(BTreeSet<Write>, Values),
    Unknown,
}

impl Default for Writes {
    fn default() -> Self {
        Writes::Known(BTreeSet::new(), Values::new())
    }
}

/// What a call writes, looked up by callee entry.
pub type Summaries = FxHashMap<usize, Writes>;

static UNKNOWN: Writes = Writes::Unknown;
static NONE: Writes = Writes::Known(BTreeSet::new(), Values::new());
static HASH_OUTPUT: LazyLock<Writes> = LazyLock::new(|| {
    Writes::Known(
        BTreeSet::from([Write {
            reg: R3,
            offset: 0,
            len: WriteLen::Fixed(32),
        }]),
        Values::new(),
    )
});
static MEM_DESTINATION: LazyLock<Writes> = LazyLock::new(|| {
    Writes::Known(
        BTreeSet::from([Write {
            reg: R1,
            offset: 0,
            len: WriteLen::Reg(R3),
        }]),
        Values::new(),
    )
});
static MEMCMP_RESULT: LazyLock<Writes> = LazyLock::new(|| {
    Writes::Known(
        BTreeSet::from([Write {
            reg: R4,
            offset: 0,
            len: WriteLen::Fixed(4),
        }]),
        Values::new(),
    )
});

/// What a syscall writes through its arguments. Syscalls not listed are `Unknown`.
pub fn syscall_writes(name: &str) -> &'static Writes {
    match name {
        n if HashFunction::of_syscall(n).is_some() => &HASH_OUTPUT,
        "sol_memcpy_" | "sol_memmove_" | "sol_memset_" => &MEM_DESTINATION,
        "sol_memcmp_" => &MEMCMP_RESULT,
        "sol_log_"
        | "sol_log_64_"
        | "sol_log_pubkey"
        | "sol_log_compute_units_"
        | "sol_log_data"
        | "sol_panic_"
        | "abort" => &NONE,
        _ => &UNKNOWN,
    }
}

/// What the call at a site writes: a syscall's from the table above, an internal callee's from
/// `internal` (None, as for a callee not analysed, is `Unknown`), and an indirect or unresolved
/// call's is `Unknown`.
pub fn writes_at<'a>(
    call: Option<&Call>,
    internal: &dyn Fn(usize) -> Option<&'a Writes>,
) -> &'a Writes {
    match call {
        Some(Call::Syscall { name, .. }) => syscall_writes(name),
        Some(Call::Internal(t)) => internal(*t).unwrap_or(&UNKNOWN),
        _ => &UNKNOWN,
    }
}

/// The writes a function makes through its own arguments, from what its body stores and the writes
/// of the calls it makes, with `values`, what every path leaves there (see
/// `constprop::FnInfo::exit_values`). `stores_seen` is false where stores are not recorded (see
pub fn summarize<'a>(
    raw: &RawSnapshots,
    values: &Values,
    calls: &Calls,
    internal: &dyn Fn(usize) -> Option<&'a Writes>,
    stores_seen: bool,
) -> Writes {
    if !stores_seen {
        return Writes::Unknown;
    }
    let mut found = BTreeSet::new();
    for (addr, _, size) in raw.stores.values().flatten() {
        let len = WriteLen::Fixed(i64::from(*size));
        match through_argument(addr, 0, len) {
            Through::Argument(w) => {
                found.insert(w);
            }
            Through::Own => {}
            Through::Elsewhere => return Writes::Unknown,
        }
    }
    for (site, states) in &raw.calls {
        let Writes::Known(ws, _) = writes_at(calls.get(site), internal) else {
            return Writes::Unknown;
        };
        // Every write the callee makes, on every set of paths reaching the call.
        for regs in states.iter().map(|c| &c.regs) {
            for w in ws {
                let len = match w.len {
                    WriteLen::Reg(r) => match &regs[r] {
                        Val::Entry(i, Offset::ZERO) => WriteLen::Reg(*i),
                        v => v
                            .single()
                            .filter(|&n| n >= 0)
                            .map_or(WriteLen::Unbounded, WriteLen::Fixed),
                    },
                    len => len,
                };
                match through_argument(&regs[w.reg], w.offset, len) {
                    Through::Argument(w) => {
                        found.insert(w);
                    }
                    Through::Own => {}
                    Through::Elsewhere => return Writes::Unknown,
                }
            }
        }
    }
    match merged(found) {
        Some(ws) if values.len() <= MAX_WRITES => Writes::Known(ws, values.clone()),
        _ => Writes::Unknown,
    }
}

enum Through {
    /// Through one of the function's own arguments.
    Argument(Write),
    /// Into the function's own frame, or to a constant address: not the caller's frame.
    Own,
    Elsewhere,
}

/// Classify a write of `len` bytes at `offset` from address `addr`.
fn through_argument(addr: &Val, offset: i64, len: WriteLen) -> Through {
    match addr {
        // From a known offset, with the write's own length.
        Val::Entry(reg, o) if let Some(k) = o.exact() => Through::Argument(Write {
            reg: *reg,
            offset: k.wrapping_add(offset),
            len,
        }),
        // From a range of offsets, as a loop filling a buffer writes: from the lowest to the
        // highest plus a fixed length, else unbounded. With no lowest, possibly below where the
        // register points.
        Val::Entry(reg, o) => {
            let fixed = match len {
                WriteLen::Fixed(n) => Some(n),
                _ => None,
            };
            match (*o + offset).bytes(fixed) {
                (None, _) => Through::Elsewhere,
                (Some(lo), end) => Through::Argument(Write {
                    reg: *reg,
                    offset: lo,
                    len: end.map_or(WriteLen::Unbounded, |end| WriteLen::Fixed(end - lo)),
                }),
            }
        }
        Val::Stack(_) | Val::Consts(_) => Through::Own,
        // Through a number computed from a register.
        Val::From(_) => Through::Elsewhere,
        Val::Loaded(..) | Val::Unknown => Through::Elsewhere,
    }
}

/// `found` with overlapping and adjacent fixed-length writes through the same register joined, and
/// everything an unbounded write covers dropped; None past `MAX_WRITES`.
fn merged(found: BTreeSet<Write>) -> Option<BTreeSet<Write>> {
    let mut by_reg: BTreeMap<Reg, Vec<Write>> = BTreeMap::new();
    for w in found {
        by_reg.entry(w.reg).or_default().push(w);
    }
    let mut out = BTreeSet::new();
    for (reg, ws) in by_reg {
        let unbounded_from = ws
            .iter()
            .filter(|w| w.len == WriteLen::Unbounded)
            .map(|w| w.offset)
            .min();
        let covered = |w: &Write| unbounded_from.is_some_and(|u| w.offset >= u);
        // Fixed writes in offset order (the set's order), each joined into the previous when they
        // touch.
        let mut run: Option<(i64, i64)> = None;
        for w in ws.iter().filter(|w| !covered(w)) {
            match w.len {
                WriteLen::Fixed(n) => {
                    let end = w.offset.saturating_add(n.max(0));
                    run = match run {
                        Some((s, e)) if w.offset <= e => Some((s, e.max(end))),
                        Some((s, e)) => {
                            out.insert(fixed(reg, s, e));
                            Some((w.offset, end))
                        }
                        None => Some((w.offset, end)),
                    };
                }
                _ => {
                    out.insert(*w);
                }
            }
        }
        if let Some((s, e)) = run {
            out.insert(fixed(reg, s, e));
        }
        if let Some(u) = unbounded_from {
            out.insert(Write {
                reg,
                offset: u,
                len: WriteLen::Unbounded,
            });
        }
    }
    (out.len() <= MAX_WRITES).then_some(out)
}

fn fixed(reg: Reg, start: i64, end: i64) -> Write {
    Write {
        reg,
        offset: start,
        len: WriteLen::Fixed(end - start),
    }
}

/// Strongly connected components of a call graph, callees before their callers (Tarjan's order),
/// each with whether it calls itself (a cycle, even of one function).
pub fn components(
    nodes: &BTreeSet<usize>,
    callees: &FxHashMap<usize, Vec<usize>>,
) -> Vec<(Vec<usize>, bool)> {
    let mut index: FxHashMap<usize, (usize, usize)> = FxHashMap::default(); // (index, low link)
    let mut on_stack: FxHashMap<usize, bool> = FxHashMap::default();
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let no_callees = Vec::new();
    let callees_of = |v: usize| callees.get(&v).unwrap_or(&no_callees);
    for &root in nodes {
        if index.contains_key(&root) {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(root, 0)];
        let n = index.len();
        index.insert(root, (n, n));
        stack.push(root);
        on_stack.insert(root, true);
        while let Some((v, pos)) = work.last_mut() {
            let v = *v;
            if let Some(&w) = callees_of(v).get(*pos) {
                *pos += 1;
                if !index.contains_key(&w) {
                    let n = index.len();
                    index.insert(w, (n, n));
                    stack.push(w);
                    on_stack.insert(w, true);
                    work.push((w, 0));
                } else if on_stack.get(&w) == Some(&true) {
                    let wi = index[&w].0;
                    let e = index.get_mut(&v).unwrap();
                    e.1 = e.1.min(wi);
                }
                continue;
            }
            work.pop();
            let (vi, vl) = index[&v];
            if let Some(&(u, _)) = work.last() {
                let e = index.get_mut(&u).unwrap();
                e.1 = e.1.min(vl);
            }
            if vi == vl {
                let mut members = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack.insert(w, false);
                    members.push(w);
                    if w == v {
                        break;
                    }
                }
                let cyclic = members.len() > 1 || callees_of(v).contains(&v);
                members.sort_unstable();
                out.push((members, cyclic));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registers::*;

    fn w(reg: Reg, offset: i64, len: WriteLen) -> Write {
        Write { reg, offset, len }
    }

    #[test]
    fn touching_fixed_writes_are_joined() {
        let found = [
            w(R1, 0, WriteLen::Fixed(8)),
            w(R1, 8, WriteLen::Fixed(8)),
            w(R1, 12, WriteLen::Fixed(8)),
            w(R1, 32, WriteLen::Fixed(1)),
            w(R2, 0, WriteLen::Fixed(4)),
        ];
        assert_eq!(
            merged(found.into()),
            Some(
                [
                    w(R1, 0, WriteLen::Fixed(20)),
                    w(R1, 32, WriteLen::Fixed(1)),
                    w(R2, 0, WriteLen::Fixed(4)),
                ]
                .into()
            )
        );
    }

    #[test]
    fn an_unbounded_write_covers_what_is_above_it() {
        let found = [
            w(R1, 0, WriteLen::Fixed(8)),
            w(R1, 16, WriteLen::Unbounded),
            w(R1, 24, WriteLen::Fixed(8)),
            w(R1, 40, WriteLen::Reg(R3)),
        ];
        assert_eq!(
            merged(found.into()),
            Some([w(R1, 0, WriteLen::Fixed(8)), w(R1, 16, WriteLen::Unbounded)].into())
        );
    }

    #[test]
    fn too_many_writes_are_unknown() {
        let found = (0..=MAX_WRITES as i64).map(|k| w(R1, 16 * k, WriteLen::Fixed(8)));
        assert_eq!(merged(found.collect()), None);
    }

    #[test]
    fn components_come_callee_first() {
        // 0 -> 1 -> 2 -> 1 (a cycle), 0 -> 3, 3 -> 3 (calls itself), 4 alone.
        let callees: FxHashMap<usize, Vec<usize>> =
            [(0, vec![1, 3]), (1, vec![2]), (2, vec![1]), (3, vec![3])]
                .into_iter()
                .collect();
        let got = components(&(0..=4).collect(), &callees);
        assert_eq!(
            got,
            [
                (vec![1, 2], true),
                (vec![3], true),
                (vec![0], false),
                (vec![4], false),
            ]
        );
    }
}
