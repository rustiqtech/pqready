use crate::{
    constprop::{ConstSet, FnSnapshots, Offset, Place, RawSnapshots, Val},
    regions::{self, DataRegion},
    registers::{R1, R2, R3, Reg, Regs},
    sbpf::{Call, Calls},
};
use std::collections::{BTreeMap, BTreeSet};

pub struct Target {
    pub syscalls: &'static [&'static str],
    /// Whether r1..r5 at a call are this function's own arguments, in an order the syscall accepts.
    pub forwards: fn(&Regs<Val>) -> bool,
}

/// `sol_memcmp_(a, b, n, result)`: comparison is symmetric, so a and b may be swapped.
pub const MEMCMP: Target = Target {
    syscalls: &["sol_memcmp_"],
    forwards: |r| {
        r[R3] == Val::Entry(R3, Offset::ZERO)
            && ((r[R1] == Val::Entry(R1, Offset::ZERO) && r[R2] == Val::Entry(R2, Offset::ZERO))
                || (r[R1] == Val::Entry(R2, Offset::ZERO) && r[R2] == Val::Entry(R1, Offset::ZERO)))
    },
};

/// `sol_<hash>(slices, slice_count, result)`: arguments passed in order.
pub const HASH: Target = Target {
    syscalls: &["sol_sha256", "sol_keccak256", "sol_blake3"],
    forwards: |r| {
        [R1, R2, R3]
            .into_iter()
            .all(|reg| r[reg] == Val::Entry(reg, Offset::ZERO))
    },
};

/// Memory a function reaches through a register it is given: from where the register points on
/// entry, after `derefs` pointer loads, `offset` bytes on, `len` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArgMemory {
    pub reg: Reg,
    pub derefs: u8,
    pub offset: i64,
    pub len: Len,
}

/// The argument memory a function compares.
pub type ComparedArgs = BTreeSet<ArgMemory>;

/// The 32-byte keys argument memory `m` can hold at call `site`, where the analysis knows its
/// bytes: four known 8-byte stack slots, or 32 bytes of the program's data at an address the
/// register may hold (`regs`, resolved there). With one pointer load, the register is a stack
/// address whose slot holds such a pointer.
pub fn keys_at(
    fs: &FnSnapshots,
    site: usize,
    regs: &Regs<Option<ConstSet>>,
    m: ArgMemory,
    regions: &[DataRegion],
) -> BTreeSet<[u8; 32]> {
    let stack = fs
        .raw_calls
        .get(&site)
        .and_then(|args| args[m.reg].stack_at());
    // Where the memory starts, before `offset`: frame offsets, or data addresses.
    let (frame, data): (Option<i64>, ConstSet) = match (m.derefs, stack) {
        (0, Some(k)) => (Some(k), ConstSet::new()),
        (0, None) => (None, regs[m.reg].clone().unwrap_or_default()),
        (1, Some(k)) => match fs.slot_at_call(site, Place::Frame(Offset::at(k))) {
            Some(Val::Consts(s)) => (None, s),
            Some(v) => (v.stack_at(), ConstSet::new()),
            None => (None, ConstSet::new()),
        },
        _ => (None, ConstSet::new()),
    };
    let on_stack = frame.and_then(|k| fs.key_on_stack(site, k.checked_add(m.offset)?));
    let in_data = data.into_iter().filter_map(|a| {
        let a = u64::try_from(a.checked_add(m.offset)?).ok()?;
        regions::entry_at(regions, a)
    });
    on_stack.into_iter().chain(in_data).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Len {
    /// Fixed in the body: 8 bytes per unrolled pair.
    Fixed(i64),
    /// Taken from a register on entry, as r3 for sol_memcmp_.
    Reg(Reg),
}

/// Every argument pair a function's own body compares: in unrolled 8-byte steps from offset 0, or
/// in a loop (see `loop_compared_args`). `loops` are the function's natural loops.
pub fn compared_args(raw: &RawSnapshots, loops: &BTreeMap<usize, BTreeSet<usize>>) -> ComparedArgs {
    let mut out = unrolled_compared_args(raw);
    out.extend(loop_compared_args(raw, loops));
    out
}

/// Argument pairs compared in a loop, as `memcmp` compiled into a program does: in one loop's
/// body, a jump comparing values loaded through two arguments, and jumps on numbers computed from
/// one other argument, the loop's bound and so the length. With more than one such other
/// argument, the length is not known, and the pair is left out.
fn loop_compared_args(
    raw: &RawSnapshots,
    loops: &BTreeMap<usize, BTreeSet<usize>>,
) -> ComparedArgs {
    let mut out = ComparedArgs::new();
    for body in loops.values() {
        let jumps: Vec<&[Val; 2]> = raw
            .jumps
            .iter()
            .filter(|(idx, _)| body.contains(idx))
            .map(|(_, operands)| operands)
            .collect();
        let pairs: BTreeSet<(Reg, Reg)> = jumps
            .iter()
            .filter_map(|operands| match operands {
                [Val::Loaded(Place::Arg(i, _)), Val::Loaded(Place::Arg(j, _))] if i != j => {
                    Some((*i.min(j), *i.max(j)))
                }
                _ => None,
            })
            .collect();
        for (i, j) in pairs {
            let bounds: BTreeSet<Reg> = jumps
                .iter()
                .flat_map(|operands| operands.iter())
                .filter_map(Val::derived_from)
                .filter(|&k| k != i && k != j)
                .collect();
            if let (1, Some(&k)) = (bounds.len(), bounds.first()) {
                out.extend([i, j].map(|reg| ArgMemory {
                    reg,
                    derefs: 0,
                    offset: 0,
                    len: Len::Reg(k),
                }));
            }
        }
    }
    out
}

/// Argument pairs compared in unrolled 8-byte steps from offset 0.
fn unrolled_compared_args(raw: &RawSnapshots) -> ComparedArgs {
    let mut offsets: BTreeMap<(Reg, Reg), BTreeSet<i64>> = BTreeMap::new();
    for [a, b] in raw.jumps.values().chain(raw.xors.values()) {
        if let (Val::Loaded(Place::Arg(i, x)), Val::Loaded(Place::Arg(j, y))) = (a, b)
            && let (Some(x), Some(y)) = (x.exact(), y.exact())
            && i != j
            && x == y
        {
            offsets.entry((*i.min(j), *i.max(j))).or_default().insert(x);
        }
    }
    offsets
        .into_iter()
        .filter_map(|(regs, offs)| {
            let n = offs.len() as i64;
            offs.iter()
                .copied()
                .eq((0..n).map(|k| 8 * k))
                .then_some((regs, 8 * n))
        })
        .flat_map(|((a, b), len)| {
            [a, b].map(|reg| ArgMemory {
                reg,
                derefs: 0,
                offset: 0,
                len: Len::Fixed(len),
            })
        })
        .collect()
}

/// The functions in this code region that forward their arguments to one of `target`'s syscalls,
/// directly or through another such function: entry instruction index, and the syscall each one
/// reaches.
pub fn wrappers(
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
    target: &Target,
) -> BTreeMap<usize, String> {
    let mut wrappers: BTreeMap<usize, String> = BTreeMap::new();
    loop {
        let found: Vec<(usize, String)> = snapshots
            .iter()
            .filter(|(e, _)| !wrappers.contains_key(*e))
            .filter_map(|(e, fs)| {
                forwarded_syscall(fs, calls, &wrappers, target).map(|name| (*e, name))
            })
            .collect();
        if found.is_empty() {
            return wrappers;
        }
        wrappers.extend(found);
    }
}

/// The syscall reached by the first call in `fs` that goes to one of `target`'s syscalls, directly
/// or through one of `wrappers`, with this function's own arguments as `target` requires.
fn forwarded_syscall(
    fs: &FnSnapshots,
    calls: &Calls,
    wrappers: &BTreeMap<usize, String>,
    target: &Target,
) -> Option<String> {
    fs.raw_calls.iter().find_map(|(site, regs)| {
        let reached = match calls.get(site) {
            Some(Call::Syscall { name, .. }) if target.syscalls.contains(&name.as_str()) => name,
            Some(Call::Internal(i)) => wrappers.get(i)?,
            _ => return None,
        };
        (target.forwards)(regs).then(|| reached.clone())
    })
}

/// The comparison a syscall makes: `sol_memcmp_` compares r1 and r2 over r3 bytes.
pub fn syscall_compared_args(name: &str) -> ComparedArgs {
    if !MEMCMP.syscalls.contains(&name) {
        return BTreeSet::new();
    }
    [R1, R2]
        .map(|reg| ArgMemory {
            reg,
            derefs: 0,
            offset: 0,
            len: Len::Reg(R3),
        })
        .into()
}

/// What each function in this code region compares: its own body's comparison and every argument it
/// passes, or whose pointee it passes, to a register that `sol_memcmp_` or another function
/// compares.
pub fn comparators(
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
) -> BTreeMap<usize, ComparedArgs> {
    let mut found: BTreeMap<usize, ComparedArgs> = BTreeMap::new();
    // Sets only grow, and are bounded (10 registers, MAX_DEREFS, the lengths seen), so the passes
    // terminate.
    loop {
        let mut changed = false;
        for (e, fs) in snapshots {
            let callee_args = |site: &usize| match calls.get(site) {
                Some(Call::Syscall { name, .. }) => syscall_compared_args(name),
                Some(Call::Internal(i)) => found.get(i).cloned().unwrap_or_default(),
                _ => ComparedArgs::new(),
            };
            let args: ComparedArgs = fs
                .compares_args
                .iter()
                .copied()
                .chain(fs.raw_calls.iter().flat_map(|(site, regs)| {
                    callee_args(site)
                        .into_iter()
                        .filter_map(move |c| passed_compared_arg(regs, c))
                }))
                .collect();
            if !args.is_empty() && found.get(e) != Some(&args) {
                found.insert(*e, args);
                changed = true;
            }
        }
        if !changed {
            return found;
        }
    }
}

/// The most pointer loads allowed on the way to compared memory.
pub const MAX_DEREFS: u8 = 1;

/// The callee's fact `c` in terms of the calling function's own arguments: register `c.reg` holds
/// one of the caller's arguments, or what it points to, and the length is fixed, a constant at the
/// call, or another of the caller's arguments.
fn passed_compared_arg(regs: &Regs<Val>, c: ArgMemory) -> Option<ArgMemory> {
    // The caller's register and pointer loads reaching the callee's, and the offset to add: a
    // pointer moved before the call moves the memory, unless the callee loads through it first.
    let (reg, load, moved) = match regs[c.reg] {
        Val::Entry(i, o) if c.derefs == 0 => (i, 0, o.exact()?),
        Val::Entry(i, Offset::ZERO) => (i, 0, 0),
        Val::Loaded(Place::Arg(i, Offset::ZERO)) => (i, 1, 0),
        _ => return None,
    };
    let derefs = c.derefs + load;
    if derefs > MAX_DEREFS {
        return None;
    }
    let offset = c.offset.checked_add(moved)?;
    let len = match c.len {
        Len::Fixed(n) => Len::Fixed(n),
        Len::Reg(r) => match &regs[r] {
            Val::Entry(i, Offset::ZERO) => Len::Reg(*i),
            v => Len::Fixed(v.single()?),
        },
    };
    Some(ArgMemory {
        reg,
        derefs,
        offset,
        len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::ConstSet;
    use crate::constprop::Offset;
    use crate::registers::*;
    use Val::Entry;
    use std::collections::BTreeSet;

    /// r1 to r5 as on entry: a call forwarding all of them.
    fn forwards() -> Regs<Val> {
        regs![R1 => Entry(R1, Offset::at(0)), R2 => Entry(R2, Offset::at(0)), R3 => Entry(R3, Offset::at(0)), R4 => Entry(R4, Offset::at(0)), R5 => Entry(R5, Offset::at(0))]
    }

    fn memcmp() -> Call {
        Call::Syscall {
            name: "sol_memcmp_".into(),
            via_reloc: true,
        }
    }
    fn consts(v: i64) -> Val {
        Val::Consts(ConstSet::from([v]))
    }

    /// A function: its entry and, per call site, (site, callee, r1..r3).
    type Function<'a> = (usize, &'a [(usize, Call, Regs<Val>)]);

    fn region(fns: &[Function]) -> (BTreeMap<usize, FnSnapshots>, Calls) {
        let mut snapshots = BTreeMap::new();
        let mut calls = Calls::default();
        for (entry, sites) in fns {
            let mut f = FnSnapshots::default();
            for (site, callee, regs) in sites.iter().cloned() {
                f.raw_calls.insert(site, regs);
                calls.insert(site, callee);
            }
            snapshots.insert(*entry, f);
        }
        (snapshots, calls)
    }

    fn wrapper_set(fns: &[Function]) -> BTreeSet<usize> {
        let (s, c) = region(fns);
        wrappers(&s, &c, &MEMCMP).into_keys().collect()
    }

    #[test]
    fn direct_forwarding_to_the_syscall() {
        assert_eq!(
            wrapper_set(&[(10, &[(14, memcmp(), forwards())])]),
            [10].into()
        );
    }

    #[test]
    fn r1_and_r2_may_be_swapped() {
        assert_eq!(
            wrapper_set(&[(
                10,
                &[(
                    14,
                    memcmp(),
                    regs![
                        R1 => Entry(R2, Offset::at(0)),
                        R2 => Entry(R1, Offset::at(0)),
                        R3 => Entry(R3, Offset::at(0)),
                        R4 => Entry(R4, Offset::at(0)),
                        R5 => Entry(R5, Offset::at(0))
                    ]
                )]
            )]),
            [10].into()
        );
    }

    #[test]
    fn wrapper_of_a_wrapper_at_a_lower_index() {
        // 0 calls 10 calls 20 calls sol_memcmp_: the map is visited 0, 10, 20,
        // so each outer wrapper is checked before the one it calls is known.
        let found = wrapper_set(&[
            (0, &[(3, Call::Internal(10), forwards())]),
            (
                10,
                &[(
                    13,
                    Call::Internal(20),
                    regs![
                        R1 => Entry(R2, Offset::at(0)),
                        R2 => Entry(R1, Offset::at(0)),
                        R3 => Entry(R3, Offset::at(0)),
                        R4 => Entry(R4, Offset::at(0)),
                        R5 => Entry(R5, Offset::at(0))
                    ],
                )],
            ),
            (20, &[(24, memcmp(), forwards())]),
        ]);
        assert_eq!(found, [0, 10, 20].into());
    }

    fn syscall(name: &str) -> Call {
        Call::Syscall {
            name: name.into(),
            via_reloc: true,
        }
    }

    #[test]
    fn hash_wrappers_pass_arguments_in_order() {
        let (s, c) = region(&[
            (0, &[(3, syscall("sol_keccak256"), forwards())]),
            (
                10,
                &[(
                    13,
                    syscall("sol_sha256"),
                    regs![
                        R1 => Entry(R2, Offset::at(0)),
                        R2 => Entry(R1, Offset::at(0)),
                        R3 => Entry(R3, Offset::at(0)),
                        R4 => Entry(R4, Offset::at(0)),
                        R5 => Entry(R5, Offset::at(0))
                    ],
                )],
            ),
        ]);
        let found = wrappers(&s, &c, &HASH);
        assert_eq!(found, [(0, "sol_keccak256".to_string())].into());
    }

    #[test]
    fn targets_do_not_mix() {
        let (s, c) = region(&[
            (0, &[(3, memcmp(), forwards())]),
            (10, &[(13, syscall("sol_blake3"), forwards())]),
        ]);
        let memcmp_wrappers: Vec<usize> = wrappers(&s, &c, &MEMCMP).into_keys().collect();
        let hash_wrappers: Vec<usize> = wrappers(&s, &c, &HASH).into_keys().collect();
        assert_eq!((memcmp_wrappers, hash_wrappers), (vec![0], vec![10]));
    }

    #[test]
    fn wrappers_name_the_syscall_they_reach() {
        let (s, c) = region(&[
            (0, &[(3, Call::Internal(10), forwards())]),
            (10, &[(14, memcmp(), forwards())]),
        ]);
        let found = wrappers(&s, &c, &MEMCMP);
        assert_eq!(found.get(&0).map(String::as_str), Some("sol_memcmp_"));
        assert_eq!(found.get(&10).map(String::as_str), Some("sol_memcmp_"));
    }

    #[test]
    fn caller_passing_constants_is_not_a_wrapper() {
        // 0 is the rules' typical caller: memcmp(key, &ID, 32) through wrapper 10.
        let found = wrapper_set(&[
            (
                0,
                &[(
                    3,
                    Call::Internal(10),
                    regs![
                        R1 => Entry(R1, Offset::at(0)),
                        R2 => consts(0x1000),
                        R3 => consts(32),
                        R4 => Entry(R4, Offset::at(0)),
                        R5 => Entry(R5, Offset::at(0))],
                )],
            ),
            (10, &[(14, memcmp(), forwards())]),
        ]);
        assert_eq!(found, [10].into());
    }

    #[test]
    fn changed_or_missing_arguments_do_not_forward() {
        for regs in [
            regs![
                R1 => Entry(R1, Offset::at(0)),
                R3 => Entry(R3, Offset::at(0)),
                R4 => Entry(R4, Offset::at(0)),
                R5 => Entry(R5, Offset::at(0))
            ], // r2 changed (rule_wrapper_rearranged)
            regs![
                R1 => Entry(R1, Offset::at(0)),
                R2 => Entry(R2, Offset::at(0)),
                R3 => consts(32),
                R4 => Entry(R4, Offset::at(0)),
                R5 => Entry(R5, Offset::at(0))
            ], // fixed length
            regs![
                R1 => Entry(R1, Offset::at(0)),
                R2 => Entry(R1, Offset::at(0)),
                R3 => Entry(R3, Offset::at(0)),
                R4 => Entry(R4, Offset::at(0)),
                R5 => Entry(R5, Offset::at(0))
            ], // same pointer twice
            regs![
                R1 => Entry(R3, Offset::at(0)),
                R2 => Entry(R2, Offset::at(0)),
                R3 => Entry(R1, Offset::at(0)),
                R4 => Entry(R4, Offset::at(0)),
                R5 => Entry(R5, Offset::at(0))
            ], // length moved
        ] {
            assert!(
                wrapper_set(&[(10, &[(14, memcmp(), regs.clone())])]).is_empty(),
                "{regs:?}"
            );
        }
    }

    #[test]
    fn other_callees_do_not_count() {
        let memcpy = Call::Syscall {
            name: "sol_memcpy_".into(),
            via_reloc: true,
        };
        assert!(wrapper_set(&[(10, &[(14, memcpy, forwards())])]).is_empty());
        // Forwarding to a function that is not a wrapper (it only logs).
        let found = wrapper_set(&[
            (0, &[(3, Call::Internal(10), forwards())]),
            (
                10,
                &[(
                    14,
                    Call::Syscall {
                        name: "sol_log_".into(),
                        via_reloc: true,
                    },
                    forwards(),
                )],
            ),
        ]);
        assert!(found.is_empty());
        for c in [Call::Indirect, Call::Unknown, Call::Unresolved(0x1234)] {
            assert!(wrapper_set(&[(10, &[(14, c, forwards())])]).is_empty());
        }
    }

    #[test]
    fn one_forwarding_site_is_enough() {
        // A memcmp with a short inline path and a forwarding call, like the
        // toolchain's memcmp (Zynko..., instruction 78726).
        let found = wrapper_set(&[(
            10,
            &[
                (
                    12,
                    memcmp(),
                    regs![R1 => Entry(R1, Offset::at(0)), R3 => Entry(R3, Offset::at(0)), R4 => Entry(R4, Offset::at(0)), R5 => Entry(R5, Offset::at(0))],
                ),
                (18, memcmp(), forwards()),
            ],
        )]);
        assert_eq!(found, [10].into());
    }

    #[test]
    fn call_site_missing_from_calls_is_ignored() {
        let (s, mut c) = region(&[(10, &[(14, memcmp(), forwards())])]);
        c.clear();
        assert!(wrappers(&s, &c, &MEMCMP).is_empty());
    }

    #[test]
    fn recursion_terminates() {
        // 10 forwards to itself only: never a wrapper, and the loop ends.
        assert!(wrapper_set(&[(10, &[(14, Call::Internal(10), forwards())])]).is_empty());
    }

    /// A fact: argument `reg`, after `derefs` pointer loads, compared over `len`.
    fn fact(reg: Reg, derefs: u8, len: Len) -> ArgMemory {
        ArgMemory {
            reg,
            derefs,
            offset: 0,
            len,
        }
    }

    /// The comparisons found in a region whose function at `body_entry` compares r2 and r3 over 32
    /// bytes in its own body.
    fn comparators_with_body(fns: &[Function], body_entry: usize) -> BTreeMap<usize, ComparedArgs> {
        let (mut s, c) = region(fns);
        s.entry(body_entry).or_default().compares_args =
            [fact(R2, 0, Len::Fixed(32)), fact(R3, 0, Len::Fixed(32))].into();
        comparators(&s, &c)
    }

    #[test]
    fn a_pointer_moved_before_the_call_moves_the_memory() {
        // memcmp(r1, r2 + 8, r3): r2's memory from 8 on.
        let moved = forwards().with(R2, Entry(R2, Offset::at(8)));
        let (s, c) = region(&[(10, &[(14, memcmp(), moved)])]);
        let at_8 = ArgMemory {
            offset: 8,
            ..fact(R2, 0, Len::Reg(R3))
        };
        assert_eq!(
            comparators(&s, &c)[&10],
            [fact(R1, 0, Len::Reg(R3)), at_8].into()
        );
    }

    #[test]
    fn a_pointer_moved_before_a_load_is_not_followed() {
        // The callee loads through its r1 first: r1 + 8 in the caller would need the pointer's
        // own offset as well as the memory's, which a fact cannot hold.
        let (mut s, c) = region(&[
            (
                10,
                &[(
                    14,
                    Call::Internal(20),
                    forwards().with(R1, Entry(R1, Offset::at(8))),
                )],
            ),
            (20, &[]),
        ]);
        s.entry(20).or_default().compares_args = [fact(R1, 1, Len::Fixed(32))].into();
        let found = comparators(&s, &c);
        assert!(found.contains_key(&20));
        assert!(found.get(&10).is_none_or(|f| f.is_empty()));
    }

    #[test]
    fn memcmp_wrapper_compares_r1_and_r2_over_r3() {
        let (s, c) = region(&[(10, &[(14, memcmp(), forwards())])]);
        assert_eq!(
            comparators(&s, &c)[&10],
            [fact(R1, 0, Len::Reg(R3)), fact(R2, 0, Len::Reg(R3))].into()
        );
    }

    #[test]
    fn memcmp_with_a_constant_length_is_a_fixed_comparison() {
        let regs =
            regs![R1 => Entry(R1, Offset::at(0)), R2 => Entry(R2, Offset::at(0)), R3 => consts(32)];
        let (s, c) = region(&[(10, &[(14, memcmp(), regs)])]);
        assert!(
            comparators(&s, &c)[&10]
                .iter()
                .all(|a| a.len == Len::Fixed(32))
        );
    }

    #[test]
    fn a_body_comparison_compares_both_registers() {
        assert_eq!(
            comparators_with_body(&[], 10)[&10],
            [fact(R2, 0, Len::Fixed(32)), fact(R3, 0, Len::Fixed(32))].into()
        );
    }

    #[test]
    fn wrapper_compares_the_arguments_it_passes() {
        // 20 passes its r3 and r1 to 10's compared registers r2 and r3.
        let regs = regs![R2 => Entry(R3, Offset::at(0)), R3 => Entry(R1, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(
            found[&20],
            [fact(R1, 0, Len::Fixed(32)), fact(R3, 0, Len::Fixed(32))].into()
        );
    }

    #[test]
    fn one_argument_compared_with_something_of_the_function_s_own() {
        // 20 passes its r4 to 10's r3, and a buffer of its own to 10's r2: only r4 is compared.
        let regs = regs![R2 => Val::Stack(Offset::at(-64)), R3 => Entry(R4, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(found[&20], [fact(R4, 0, Len::Fixed(32))].into());
    }

    #[test]
    fn a_wrapper_of_a_wrapper_at_a_lower_index() {
        // 0 calls 20 calls 10: found on the second pass.
        let to_20 = regs![R2 => Entry(R1, Offset::at(0)), R3 => Entry(R2, Offset::at(0))];
        let to_10 = regs![R2 => Entry(R2, Offset::at(0)), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (0, &[(3, Call::Internal(20), to_20)]),
                (20, &[(24, Call::Internal(10), to_10)]),
            ],
            10,
        );
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), [0, 10, 20]);
        assert_eq!(
            found[&0],
            [fact(R1, 0, Len::Fixed(32)), fact(R2, 0, Len::Fixed(32))].into()
        );
    }

    #[test]
    fn facts_from_a_later_pass_are_added_to_a_function_already_found() {
        // 0 calls memcmp with its r1 (found on the first pass), and 20 with its r2. 20 calls 10
        // further down, so it is found later in the same pass, and 0 gains r2 on the next one.
        let memcmp_r1 = regs![R1 => Entry(R1, Offset::at(0)), R3 => consts(32)];
        let to_20 = regs![R2 => Entry(R2, Offset::at(0))];
        let to_10 = regs![R2 => Entry(R2, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (
                    0,
                    &[(3, memcmp(), memcmp_r1), (5, Call::Internal(20), to_20)],
                ),
                (20, &[(24, Call::Internal(10), to_10)]),
            ],
            10,
        );
        assert_eq!(
            found[&0],
            [fact(R1, 0, Len::Fixed(32)), fact(R2, 0, Len::Fixed(32))].into()
        );
    }

    /// What register `r` points to on entry.
    fn pointee(r: Reg) -> Val {
        Val::Loaded(Place::Arg(r, Offset::at(0)))
    }

    #[test]
    fn passing_what_an_argument_points_to_adds_a_pointer_load() {
        // 20 passes *r2 to 10's r2, and its own r3 to 10's r3.
        let regs = regs![R2 => pointee(R2), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(
            found[&20],
            [fact(R2, 1, Len::Fixed(32)), fact(R3, 0, Len::Fixed(32))].into()
        );
    }

    #[test]
    fn more_pointer_loads_than_the_limit_are_not_compared() {
        // 30 passes what its arguments point to into 20, which already loads once.
        let to_10 = regs![R2 => pointee(R1), R3 => pointee(R2)];
        let to_20 = regs![R1 => pointee(R1), R2 => pointee(R2)];
        let found = comparators_with_body(
            &[
                (20, &[(24, Call::Internal(10), to_10)]),
                (30, &[(34, Call::Internal(20), to_20)]),
            ],
            10,
        );
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), [10, 20]);
    }

    #[test]
    fn only_the_function_s_own_arguments_are_compared() {
        // 20 passes a constant and a stack buffer; 30 passes a constant and its own r1.
        let none = regs![R2 => consts(5), R3 => Val::Stack(Offset::at(-64))];
        let one = regs![R2 => consts(5), R3 => Entry(R1, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (20, &[(24, Call::Internal(10), none)]),
                (30, &[(34, Call::Internal(10), one)]),
            ],
            10,
        );
        assert!(!found.contains_key(&20));
        assert_eq!(found[&30], [fact(R1, 0, Len::Fixed(32))].into());
    }

    /// Raw snapshots whose jumps compare these operand pairs.
    fn raw_jumps(pairs: &[(Val, Val)]) -> RawSnapshots {
        let mut r = RawSnapshots::default();
        for (k, (a, b)) in pairs.iter().cloned().enumerate() {
            r.jumps.insert(k, [a, b]);
        }
        r
    }

    fn arg(r: Reg, off: i64) -> Val {
        Val::Loaded(Place::Arg(r, Offset::at(off)))
    }

    #[test]
    fn offsets_with_a_gap_are_not_a_comparison() {
        let r = raw_jumps(&[
            (arg(R2, 0), arg(R3, 0)),
            (arg(R2, 8), arg(R3, 8)),
            (arg(R2, 24), arg(R3, 24)),
        ]);
        assert!(compared_args(&r, &BTreeMap::new()).is_empty());
    }

    #[test]
    fn different_offsets_are_not_a_comparison() {
        let r = raw_jumps(&[(arg(R2, 0), arg(R3, 8)), (arg(R2, 8), arg(R3, 16))]);
        assert!(compared_args(&r, &BTreeMap::new()).is_empty());
    }

    #[test]
    fn unrolled_comparison_of_two_arguments() {
        let r = raw_jumps(&[
            (arg(R2, 0), arg(R3, 0)),
            (arg(R2, 8), arg(R3, 8)),
            (arg(R2, 16), arg(R3, 16)),
            (arg(R2, 24), arg(R3, 24)),
        ]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [R2, R3]
                .map(|reg| ArgMemory {
                    reg,
                    derefs: 0,
                    offset: 0,
                    len: Len::Fixed(32)
                })
                .into()
        );
    }

    #[test]
    fn every_compared_pair_counts() {
        // r1 with r2 over 32 bytes, and r3 with r4 over 16: all four arguments are compared.
        let r = raw_jumps(&[
            (arg(R1, 0), arg(R2, 0)),
            (arg(R1, 8), arg(R2, 8)),
            (arg(R1, 16), arg(R2, 16)),
            (arg(R1, 24), arg(R2, 24)),
            (arg(R3, 0), arg(R4, 0)),
            (arg(R3, 8), arg(R4, 8)),
        ]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [
                fact(R1, 0, Len::Fixed(32)),
                fact(R2, 0, Len::Fixed(32)),
                fact(R3, 0, Len::Fixed(16)),
                fact(R4, 0, Len::Fixed(16)),
            ]
            .into()
        );
    }

    #[test]
    fn compared_registers_are_ordered_lower_first() {
        let r = raw_jumps(&[(arg(R3, 0), arg(R2, 0)), (arg(R3, 8), arg(R2, 8))]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [R2, R3]
                .map(|reg| ArgMemory {
                    reg,
                    derefs: 0,
                    offset: 0,
                    len: Len::Fixed(16)
                })
                .into()
        );
    }
}
