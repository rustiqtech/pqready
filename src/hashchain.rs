//! Hash chains: a hash call in a loop whose only input of its length is the call's own output.
//! Walking such chains is how Winternitz one-time signatures, and the schemes built on them, are
//! verified. A Merkle proof also feeds a hash back, but together with a sibling of the same length.

use crate::{
    constprop::{AtCall, FnSnapshots, Place, Val},
    forwarding,
    registers::{R1, R2, R3},
    sbpf::{Call, Calls, Code},
};
use pqready_schema::Confidence;
use std::collections::{BTreeMap, BTreeSet};

/// Output length of every hash in `forwarding::HASH`.
const HASH_LEN: i64 = 32;
/// More slices than this are not one step's input.
const MAX_SLICES: i64 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainStep {
    /// Virtual address of the call.
    pub address: u64,
    /// The hash syscall reached, directly or through a wrapper.
    pub syscall: String,
    /// How many loops contain the call.
    pub depth: usize,
}

pub fn chain_steps(
    code: &Code,
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
    wrappers: &BTreeMap<usize, String>,
) -> Vec<ChainStep> {
    let mut steps = Vec::new();
    for fs in snapshots.values() {
        for (&site, states) in &fs.calls {
            let syscall = match calls.get(&site) {
                Some(Call::Syscall { name, .. })
                    if forwarding::HASH.syscalls.contains(&name.as_str()) =>
                {
                    name
                }
                Some(Call::Internal(i)) => match wrappers.get(i) {
                    Some(name) => name,
                    None => continue,
                },
                _ => continue,
            };
            // The innermost loop around the call: the smallest body containing it.
            let Some(body) = fs
                .loops
                .values()
                .filter(|b| b.contains(&site))
                .min_by_key(|b| b.len())
            else {
                continue;
            };
            if states.iter().any(|c| feeds_back_alone(fs, c, body)) {
                steps.push(ChainStep {
                    address: code.vaddr_base + 8 * code.instrs[site].slot as u64,
                    syscall: syscall.clone(),
                    depth: fs.loops_around(site),
                });
            }
        }
    }
    steps
}

/// Whether a hash call given `c`, r1 = slice array, r2 = slice count and r3 = output, has exactly
/// one slice that receives its output, directly or copied within `body`, and no other slice of
/// that slice's length. Every slice's length must be known, or a Merkle sibling could not be ruled
/// out.
fn feeds_back_alone(fs: &FnSnapshots, c: &AtCall, body: &BTreeSet<usize>) -> bool {
    let (slices, count, output) = (&c.raw[R1], &c.raw[R2], &c.raw[R3]);
    let (Some(array), Some(n), Some(out)) = (slices.place(), count.single(), output.place()) else {
        return false;
    };
    if !(1..=MAX_SLICES).contains(&n) {
        return false;
    }
    let mut lens = Vec::new();
    let mut feedback = Vec::new();
    for i in 0..n {
        let Some(len) = c.slot(array.offset(16 * i + 8)).and_then(|v| v.single()) else {
            return false;
        };
        let start = c.slot(array.offset(16 * i)).and_then(|v| v.place());
        let receives = start.is_some_and(|a| {
            a.within(out, HASH_LEN) || out.within(a, len) || copied_into(fs, body, out, a, len)
        });
        lens.push(len);
        if receives {
            feedback.push(len);
        }
    }
    matches!(feedback[..], [l] if lens.iter().filter(|&&x| x == l).count() == 1)
}

/// Whether a store in `body` copies a byte of the output into the slice's `len` bytes.
fn copied_into(
    fs: &FnSnapshots,
    body: &BTreeSet<usize>,
    out: Place,
    slice: Place,
    len: i64,
) -> bool {
    fs.stores
        .iter()
        .filter(|(idx, _)| body.contains(idx))
        .flat_map(|(_, states)| states)
        .filter_map(|s| s.place.as_ref())
        .any(|(to, value)| {
            to.within(slice, len)
                && matches!(value, Val::Loaded(from, _) if from.within(out, HASH_LEN))
        })
}

/// Confirmed for chains walked inside another loop, or at two or more places (an outer loop
/// unrolled); Review for a single loop of iterated hashing, which has other uses.
pub fn confidence(steps: &[ChainStep]) -> Option<Confidence> {
    match steps {
        [] => None,
        [one] if one.depth < 2 => Some(Confidence::Review),
        _ => Some(Confidence::Confirmed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::{ConstSet, Val::Entry};
    use crate::constprop::{Offset, PerState, Store};
    use crate::registers::*;
    use Val::{Loaded, Stack, Unknown};
    use std::collections::BTreeSet;

    fn consts(c: i64) -> Val {
        Val::Consts(ConstSet::from([c]))
    }

    fn keccak() -> Call {
        Call::Syscall {
            name: "sol_keccak256".into(),
            via_reloc: true,
        }
    }

    /// One function: a call at instruction 5 inside `loop_bodies`, with r1..r5 = `regs`, and the
    /// 8-byte stack slots `slots` (frame offset, value) known at the call.
    fn region(
        callee: Call,
        regs: Regs<Val>,
        slots: &[(i64, Val)],
        loop_bodies: &[&[usize]],
    ) -> (Code, BTreeMap<usize, FnSnapshots>, Calls) {
        let mut fs = FnSnapshots::default();
        let call = AtCall {
            raw: regs,
            slots: slots.iter().cloned().collect(),
            ..AtCall::default()
        };
        fs.calls.insert(5, [call].into());
        for body in loop_bodies {
            fs.loops
                .insert(body[0], body.iter().copied().collect::<BTreeSet<_>>());
        }
        let code = Code::decode(&[0u8; 8 * 8], 0, 0x1000);
        (code, [(0, fs)].into(), [(5, callee)].into_iter().collect())
    }

    fn steps(
        callee: Call,
        regs: Regs<Val>,
        slots: &[(i64, Val)],
        loop_bodies: &[&[usize]],
        wrappers: &BTreeMap<usize, String>,
    ) -> Vec<ChainStep> {
        let (code, s, c) = region(callee, regs, slots, loop_bodies);
        chain_steps(&code, &s, &c, wrappers)
    }

    /// r1 = slices at -48, r2 = `n`, r3 = output at -32.
    fn args(n: i64) -> Regs<Val> {
        regs![R1 => Stack(Offset::at(-48)), R2 => consts(n), R3 => Stack(Offset::at(-32))]
    }

    const IN_A_LOOP: &[&[usize]] = &[&[3, 4, 5, 6]];

    #[test]
    fn hashing_its_own_output_in_a_loop_is_a_step() {
        let found = steps(
            keccak(),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
            &BTreeMap::new(),
        );
        assert_eq!(
            found,
            [ChainStep {
                address: 0x1028,
                syscall: "sol_keccak256".into(),
                depth: 1
            }]
        );
    }

    #[test]
    fn short_tweaks_beside_the_fed_back_value_are_allowed() {
        let found = steps(
            keccak(),
            regs![R1 => Stack(Offset::at(-80)), R2 => consts(2), R3 => Stack(Offset::at(-32))],
            &[
                (-80, Stack(Offset::at(-96))), // a 1-byte position tweak
                (-72, consts(1)),
                (-64, Stack(Offset::at(-32))),
                (-56, consts(32)),
            ],
            IN_A_LOOP,
            &BTreeMap::new(),
        );
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn a_merkle_step_is_not_a_chain_step() {
        // The current node and a sibling from the proof, both 32 bytes.
        let found = steps(
            keccak(),
            regs![R1 => Stack(Offset::at(-64)), R2 => consts(2), R3 => Stack(Offset::at(-32))],
            &[
                (-64, Stack(Offset::at(-32))),
                (-56, consts(32)),
                (-48, Unknown),
                (-40, consts(32)),
            ],
            IN_A_LOOP,
            &BTreeMap::new(),
        );
        assert!(found.is_empty());
    }

    #[test]
    fn outside_a_loop_is_not_a_step() {
        let found = steps(
            keccak(),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            &[],
            &BTreeMap::new(),
        );
        assert!(found.is_empty());
    }

    #[test]
    fn unknown_slots_are_not_a_step() {
        for slots in [
            vec![(-48, Stack(Offset::at(-32))), (-40, Unknown)],
            vec![(-48, Stack(Offset::at(-32)))],
        ] {
            let found = steps(keccak(), args(1), &slots, IN_A_LOOP, &BTreeMap::new());
            assert!(found.is_empty(), "{slots:?}");
        }
    }

    #[test]
    fn hashing_other_data_is_not_a_step() {
        let found = steps(
            keccak(),
            args(1),
            &[(-48, Stack(Offset::at(-96))), (-40, consts(32))],
            IN_A_LOOP,
            &BTreeMap::new(),
        );
        assert!(found.is_empty());
    }

    #[test]
    fn a_hash_wrapper_counts_with_the_syscall_it_reaches() {
        let wrappers = [(20, "sol_sha256".to_string())].into();
        let found = steps(
            Call::Internal(20),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
            &wrappers,
        );
        assert_eq!(found[0].syscall, "sol_sha256");
        let other = steps(
            Call::Internal(30),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
            &wrappers,
        );
        assert!(other.is_empty());
    }

    #[test]
    fn confidence_by_nesting_and_count() {
        let step = |depth| ChainStep {
            address: 0,
            syscall: String::new(),
            depth,
        };
        assert_eq!(confidence(&[]), None);
        assert_eq!(confidence(&[step(1)]), Some(Confidence::Review));
        assert_eq!(confidence(&[step(2)]), Some(Confidence::Confirmed));
        assert_eq!(confidence(&[step(1), step(1)]), Some(Confidence::Confirmed));
    }

    /// A store, `size` bytes, of `value` to a place the function names, as the analysis records it:
    /// the address and the value resolve to no constant (a stack or argument address, a loaded value).
    fn store_to(to: Place, value: Val, size: u8) -> PerState<Store> {
        let store = Store {
            addr: None,
            value: None,
            size,
            place: Some((to, value)),
        };
        [store].into()
    }

    /// r1 = slices at -96 holding one 48-byte slice at -48 (`[-48, 0)`), r3 = output at -80
    /// (`[-80, -48)`): disjoint, so feedback can only be copied.
    fn copy_case(copy_at: usize, from: i64) -> Vec<ChainStep> {
        let (code, mut s, c) = region(
            keccak(),
            regs![R1 => Stack(Offset::at(-96)), R2 => consts(1), R3 => Stack(Offset::at(-80))],
            &[(-96, Stack(Offset::at(-48))), (-88, consts(48))],
            IN_A_LOOP,
        );
        // A byte of the output, loaded and stored into the slice.
        s.get_mut(&0).unwrap().stores.insert(
            copy_at,
            store_to(
                Place::Frame(Offset::at(-15)),
                Loaded(Place::Frame(Offset::at(from)), 1),
                1,
            ),
        );
        chain_steps(&code, &s, &c, &BTreeMap::new())
    }

    #[test]
    fn output_copied_into_the_slice_is_feedback() {
        assert_eq!(copy_case(4, -72).len(), 1);
    }

    #[test]
    fn a_copy_outside_the_loop_is_not_feedback() {
        assert!(copy_case(8, -72).is_empty());
    }

    #[test]
    fn a_copy_from_outside_the_output_is_not_feedback() {
        assert!(copy_case(4, -100).is_empty());
    }

    #[test]
    fn output_copied_into_an_argument_buffer_is_feedback() {
        // As in solana-winternitz: the 48-byte chain buffer is the second argument's memory,
        // and 23 digest bytes are copied to offset 25 onwards.
        let (code, mut s, c) = region(
            keccak(),
            regs![R1 => Stack(Offset::at(-96)), R2 => consts(1), R3 => Stack(Offset::at(-80))],
            &[(-96, Entry(R2, Offset::at(0))), (-88, consts(48))],
            IN_A_LOOP,
        );
        let fs = s.get_mut(&0).unwrap();
        fs.stores.insert(
            4,
            store_to(
                Place::arg(R2, Offset::at(40)),
                Loaded(Place::Frame(Offset::at(-65)), 8),
                8,
            ),
        );
        assert_eq!(chain_steps(&code, &s, &c, &BTreeMap::new()).len(), 1);

        // The same copy into another argument's memory is not feedback.
        let fs = s.get_mut(&0).unwrap();
        fs.stores.insert(
            4,
            store_to(
                Place::arg(R3, Offset::at(40)),
                Loaded(Place::Frame(Offset::at(-65)), 8),
                8,
            ),
        );
        assert!(chain_steps(&code, &s, &c, &BTreeMap::new()).is_empty());
    }
}
