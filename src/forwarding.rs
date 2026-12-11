use crate::{
    constprop::{FnSnapshots, Place, RawSnapshots, Val},
    sbpf::{Call, Calls},
};
use std::collections::{BTreeMap, BTreeSet};

pub struct Target {
    pub syscalls: &'static [&'static str],
    /// Whether r1..r3 at a call are this function's own arguments, in an order the syscall accepts.
    pub forwards: fn(&[Val; 5]) -> bool,
}

/// `sol_memcmp_(a, b, n, result)`: comparison is symmetric, so a and b may be swapped.
pub const MEMCMP: Target = Target {
    syscalls: &["sol_memcmp_"],
    forwards: |r| {
        r[2] == Val::Entry(3, 0)
            && ((r[0] == Val::Entry(1, 0) && r[1] == Val::Entry(2, 0))
                || (r[0] == Val::Entry(2, 0) && r[1] == Val::Entry(1, 0)))
    },
};

/// `sol_<hash>(slices, slice_count, result)`: arguments passed in order.
pub const HASH: Target = Target {
    syscalls: &["sol_sha256", "sol_keccak256", "sol_blake3"],
    forwards: |r| r[..3] == [Val::Entry(1, 0), Val::Entry(2, 0), Val::Entry(3, 0)],
};

/// A function that compares memory through two of its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Comparator {
    /// The argument registers holding the two pointers, lower first.
    pub regs: (u8, u8),
    pub len: Len,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Len {
    /// Fixed in the body: 8 bytes per unrolled pair.
    Fixed(i64),
    /// Taken from an argument register, as r3 for sol_memcmp_.
    Reg(u8),
}

/// The argument pair a function compares in unrolled 8-byte steps from offset 0, if any.
pub fn compared_args(raw: &RawSnapshots) -> Option<Comparator> {
    let mut offsets: BTreeMap<(u8, u8), BTreeSet<i64>> = BTreeMap::new();
    for [a, b] in raw.jumps.values().chain(raw.xors.values()) {
        if let (Val::Loaded(Place::Arg(i, x)), Val::Loaded(Place::Arg(j, y))) = (a, b)
            && i != j
            && x == y
        {
            offsets
                .entry((*i.min(j), *i.max(j)))
                .or_default()
                .insert(*x);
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
        .max_by_key(|&(_, len)| len)
        .map(|(regs, len)| Comparator {
            regs,
            len: Len::Fixed(len),
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::ConstSet;
    use Val::{Entry, Unknown};
    use std::collections::BTreeSet;

    const FORWARDS: [Val; 5] = [
        Entry(1, 0),
        Entry(2, 0),
        Entry(3, 0),
        Entry(4, 0),
        Entry(5, 0),
    ];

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
    type Function<'a> = (usize, &'a [(usize, Call, [Val; 5])]);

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
            wrapper_set(&[(10, &[(14, memcmp(), FORWARDS)])]),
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
                    [
                        Entry(2, 0),
                        Entry(1, 0),
                        Entry(3, 0),
                        Entry(4, 0),
                        Entry(5, 0)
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
            (0, &[(3, Call::Internal(10), FORWARDS)]),
            (
                10,
                &[(
                    13,
                    Call::Internal(20),
                    [
                        Entry(2, 0),
                        Entry(1, 0),
                        Entry(3, 0),
                        Entry(4, 0),
                        Entry(5, 0),
                    ],
                )],
            ),
            (20, &[(24, memcmp(), FORWARDS)]),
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
            (0, &[(3, syscall("sol_keccak256"), FORWARDS)]),
            (
                10,
                &[(
                    13,
                    syscall("sol_sha256"),
                    [
                        Entry(2, 0),
                        Entry(1, 0),
                        Entry(3, 0),
                        Entry(4, 0),
                        Entry(5, 0),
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
            (0, &[(3, memcmp(), FORWARDS)]),
            (10, &[(13, syscall("sol_blake3"), FORWARDS)]),
        ]);
        let memcmp_wrappers: Vec<usize> = wrappers(&s, &c, &MEMCMP).into_keys().collect();
        let hash_wrappers: Vec<usize> = wrappers(&s, &c, &HASH).into_keys().collect();
        assert_eq!((memcmp_wrappers, hash_wrappers), (vec![0], vec![10]));
    }

    #[test]
    fn wrappers_name_the_syscall_they_reach() {
        let (s, c) = region(&[
            (0, &[(3, Call::Internal(10), FORWARDS)]),
            (10, &[(14, memcmp(), FORWARDS)]),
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
                    [
                        Entry(1, 0),
                        consts(0x1000),
                        consts(32),
                        Entry(4, 0),
                        Entry(5, 0),
                    ],
                )],
            ),
            (10, &[(14, memcmp(), FORWARDS)]),
        ]);
        assert_eq!(found, [10].into());
    }

    #[test]
    fn changed_or_missing_arguments_do_not_forward() {
        for regs in [
            [Entry(1, 0), Unknown, Entry(3, 0), Entry(4, 0), Entry(5, 0)], // r2 changed (rule_wrapper_rearranged)
            [
                Entry(1, 0),
                Entry(2, 0),
                consts(32),
                Entry(4, 0),
                Entry(5, 0),
            ], // fixed length
            [
                Entry(1, 0),
                Entry(1, 0),
                Entry(3, 0),
                Entry(4, 0),
                Entry(5, 0),
            ], // same pointer twice
            [
                Entry(3, 0),
                Entry(2, 0),
                Entry(1, 0),
                Entry(4, 0),
                Entry(5, 0),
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
        assert!(wrapper_set(&[(10, &[(14, memcpy, FORWARDS)])]).is_empty());
        // Forwarding to a function that is not a wrapper (it only logs).
        let found = wrapper_set(&[
            (0, &[(3, Call::Internal(10), FORWARDS)]),
            (
                10,
                &[(
                    14,
                    Call::Syscall {
                        name: "sol_log_".into(),
                        via_reloc: true,
                    },
                    FORWARDS,
                )],
            ),
        ]);
        assert!(found.is_empty());
        for c in [Call::Indirect, Call::Unknown, Call::Unresolved(0x1234)] {
            assert!(wrapper_set(&[(10, &[(14, c, FORWARDS)])]).is_empty());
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
                    [Entry(1, 0), Unknown, Entry(3, 0), Entry(4, 0), Entry(5, 0)],
                ),
                (18, memcmp(), FORWARDS),
            ],
        )]);
        assert_eq!(found, [10].into());
    }

    #[test]
    fn call_site_missing_from_calls_is_ignored() {
        let (s, mut c) = region(&[(10, &[(14, memcmp(), FORWARDS)])]);
        c.clear();
        assert!(wrappers(&s, &c, &MEMCMP).is_empty());
    }

    #[test]
    fn recursion_terminates() {
        // 10 forwards to itself only: never a wrapper, and the loop ends.
        assert!(wrapper_set(&[(10, &[(14, Call::Internal(10), FORWARDS)])]).is_empty());
    }

    /// Raw snapshots whose jumps compare these operand pairs.
    fn raw_jumps(pairs: &[(Val, Val)]) -> RawSnapshots {
        let mut r = RawSnapshots::default();
        for (k, (a, b)) in pairs.iter().cloned().enumerate() {
            r.jumps.insert(k, [a, b]);
        }
        r
    }

    fn arg(i: u8, off: i64) -> Val {
        Val::Loaded(Place::Arg(i, off))
    }

    #[test]
    fn offsets_with_a_gap_are_not_a_comparison() {
        let r = raw_jumps(&[
            (arg(2, 0), arg(3, 0)),
            (arg(2, 8), arg(3, 8)),
            (arg(2, 24), arg(3, 24)),
        ]);
        assert_eq!(compared_args(&r), None);
    }

    #[test]
    fn different_offsets_are_not_a_comparison() {
        let r = raw_jumps(&[(arg(2, 0), arg(3, 8)), (arg(2, 8), arg(3, 16))]);
        assert_eq!(compared_args(&r), None);
    }

    #[test]
    fn unrolled_comparison_of_two_arguments() {
        let r = raw_jumps(&[
            (arg(2, 0), arg(3, 0)),
            (arg(2, 8), arg(3, 8)),
            (arg(2, 16), arg(3, 16)),
            (arg(2, 24), arg(3, 24)),
        ]);
        assert_eq!(
            compared_args(&r),
            Some(Comparator {
                regs: (2, 3),
                len: Len::Fixed(32)
            })
        );
    }

    #[test]
    fn compared_registers_are_ordered_lower_first() {
        let r = raw_jumps(&[(arg(3, 0), arg(2, 0)), (arg(3, 8), arg(2, 8))]);
        assert_eq!(compared_args(&r).map(|c| c.regs), Some((2, 3)));
    }
}
