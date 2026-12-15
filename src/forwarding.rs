//! Wrappers: functions that pass their own arguments straight to a syscall, directly or through
//! another wrapper, so that a call to one can be taken as a call to the syscall.

use crate::{
    constprop::{FnSnapshots, Offset, Val},
    registers::{R1, R2, R3, Regs},
    sbpf::{Call, Calls},
};
use std::collections::BTreeMap;

pub struct Target {
    pub syscalls: &'static [&'static str],
    /// Whether r1..r5 at a call are this function's own arguments, in an order the syscall accepts.
    pub forwards: fn(&Regs<Val>) -> bool,
}

/// `sol_<hash>(slices, slice_count, result)`: arguments passed in order.
pub const HASH: Target = Target {
    syscalls: &["sol_sha256", "sol_keccak256", "sol_blake3"],
    forwards: |r| {
        [R1, R2, R3]
            .into_iter()
            .all(|reg| r[reg] == Val::Entry(reg, Offset::ZERO))
    },
};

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
/// or through one of `wrappers`, with this function's own arguments as `target` requires on every
/// path.
fn forwarded_syscall(
    fs: &FnSnapshots,
    calls: &Calls,
    wrappers: &BTreeMap<usize, String>,
    target: &Target,
) -> Option<String> {
    fs.calls.iter().find_map(|(site, states)| {
        let reached = match calls.get(site) {
            Some(Call::Syscall { name, .. }) if target.syscalls.contains(&name.as_str()) => name,
            Some(Call::Internal(i)) => wrappers.get(i)?,
            _ => return None,
        };
        states
            .iter()
            .all(|c| (target.forwards)(&c.raw))
            .then(|| reached.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::Offset;
    use crate::constprop::{AtCall, ConstSet};
    use crate::registers::*;
    use Val::Entry;
    use std::collections::BTreeSet;

    /// A second target for these tests. `sol_memcmp_(a, b, n, result)`: comparison is symmetric, so
    /// a and b may be swapped.
    const MEMCMP: Target = Target {
        syscalls: &["sol_memcmp_"],
        forwards: |r| {
            r[R3] == Val::Entry(R3, Offset::ZERO)
                && ((r[R1] == Val::Entry(R1, Offset::ZERO)
                    && r[R2] == Val::Entry(R2, Offset::ZERO))
                    || (r[R1] == Val::Entry(R2, Offset::ZERO)
                        && r[R2] == Val::Entry(R1, Offset::ZERO)))
        },
    };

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
                let call = AtCall {
                    raw: regs,
                    ..AtCall::default()
                };
                f.calls.insert(site, [call].into());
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
}
