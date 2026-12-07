//! Hash chains: a hash call in a loop whose only input of its length is the call's own output.
//! Walking such chains is how Winternitz one-time signatures, and the schemes built on them, are
//! verified. A Merkle proof also feeds a hash back, but together with a sibling of the same length.

use crate::{
    constprop::{FnSnapshots, Place, Val},
    forwarding,
    sbpf::{Call, Code},
};
use pqready_schema::Confidence;
use std::collections::{BTreeMap, BTreeSet, HashMap};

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
    calls: &HashMap<usize, Call>,
    wrappers: &BTreeMap<usize, String>,
) -> Vec<ChainStep> {
    let mut steps = Vec::new();
    for fs in snapshots.values() {
        for (&site, regs) in &fs.raw_calls {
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
            if feeds_back_alone(fs, body, regs) {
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

/// Whether a hash call with r1 = slice array, r2 = slice count and r3 = output has exactly one
/// slice that receives its output, directly or copied within `body`, and no other slice of that
/// slice's length. Every slice's length must be known, or a Merkle sibling could not be ruled out.
fn feeds_back_alone(fs: &FnSnapshots, body: &BTreeSet<usize>, regs: &[Val; 3]) -> bool {
    let [slices, count, output] = regs.clone().map(|v| through_spill(fs, v));
    let (Some(array), Some(n), Some(out)) = (slices.place(), single(&count), output.place()) else {
        return false;
    };
    if !(1..=MAX_SLICES).contains(&n) {
        return false;
    }
    let mut lens = Vec::new();
    let mut feedback = Vec::new();
    for i in 0..n {
        let Some(len) = slot(fs, array.offset(16 * i + 8)).as_ref().and_then(single) else {
            return false;
        };
        let start = slot(fs, array.offset(16 * i)).and_then(|v| v.place());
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
    fs.place_stores.iter().any(|(idx, (to, value, _))| {
        body.contains(idx)
            && to.within(slice, len)
            && matches!(value, Val::Loaded(from) if from.within(out, HASH_LEN))
    })
}

/// A value reloaded from a stack slot is the value every store to that slot writes, if they
/// agree: how a spilled argument is recovered.
fn through_spill(fs: &FnSnapshots, v: Val) -> Val {
    match v {
        Val::Loaded(p @ Place::Frame(_)) => slot(fs, p).unwrap_or(Val::Unknown),
        v => v,
    }
}

/// The value that every 8-byte store in `fs` to `place` writes, if they agree.
fn slot(fs: &FnSnapshots, place: Place) -> Option<Val> {
    let mut values = fs
        .place_stores
        .values()
        .filter(|(p, _, size)| *p == place && *size == 8)
        .map(|(_, v, _)| v);
    let first = values.next()?;
    values.all(|v| v == first).then(|| first.clone())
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

fn single(v: &Val) -> Option<i64> {
    match v {
        Val::Consts(s) if s.len() == 1 => s.first().copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::{ConstSet, Val::Entry};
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

    /// One function: a call at instruction 5 inside `loop_bodies`, with r1..r3 = `regs`, after
    /// 8-byte stores of `slots` (stack offset, value).
    fn region(
        callee: Call,
        regs: [Val; 3],
        slots: &[(i64, Val)],
        loop_bodies: &[&[usize]],
    ) -> (Code, BTreeMap<usize, FnSnapshots>, HashMap<usize, Call>) {
        let mut fs = FnSnapshots::default();
        fs.raw_calls.insert(5, regs);
        for (k, (offset, value)) in slots.iter().enumerate() {
            fs.place_stores
                .insert(100 + k, (Place::Frame(*offset), value.clone(), 8));
        }
        for body in loop_bodies {
            fs.loops
                .insert(body[0], body.iter().copied().collect::<BTreeSet<_>>());
        }
        let code = Code::decode(&[0u8; 8 * 8], 0, 0x1000);
        (code, [(0, fs)].into(), [(5, callee)].into())
    }

    fn steps(
        callee: Call,
        regs: [Val; 3],
        slots: &[(i64, Val)],
        loop_bodies: &[&[usize]],
        wrappers: &BTreeMap<usize, String>,
    ) -> Vec<ChainStep> {
        let (code, s, c) = region(callee, regs, slots, loop_bodies);
        chain_steps(&code, &s, &c, wrappers)
    }

    /// r1 = slices at -48, r2 = `n`, r3 = output at -32.
    fn args(n: i64) -> [Val; 3] {
        [Stack(-48), consts(n), Stack(-32)]
    }

    const IN_A_LOOP: &[&[usize]] = &[&[3, 4, 5, 6]];

    #[test]
    fn hashing_its_own_output_in_a_loop_is_a_step() {
        let found = steps(
            keccak(),
            args(1),
            &[(-48, Stack(-32)), (-40, consts(32))],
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
            [Stack(-80), consts(2), Stack(-32)],
            &[
                (-80, Stack(-96)), // a 1-byte position tweak
                (-72, consts(1)),
                (-64, Stack(-32)),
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
            [Stack(-64), consts(2), Stack(-32)],
            &[
                (-64, Stack(-32)),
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
            &[(-48, Stack(-32)), (-40, consts(32))],
            &[],
            &BTreeMap::new(),
        );
        assert!(found.is_empty());
    }

    #[test]
    fn unknown_or_disagreeing_slots_are_not_a_step() {
        for slots in [
            vec![(-48, Stack(-32)), (-40, Unknown)],
            vec![(-48, Stack(-32)), (-40, consts(32)), (-40, consts(64))],
            vec![(-48, Stack(-32))],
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
            &[(-48, Stack(-96)), (-40, consts(32))],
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
            &[(-48, Stack(-32)), (-40, consts(32))],
            IN_A_LOOP,
            &wrappers,
        );
        assert_eq!(found[0].syscall, "sol_sha256");
        let other = steps(
            Call::Internal(30),
            args(1),
            &[(-48, Stack(-32)), (-40, consts(32))],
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

    /// r1 = slices at -96 holding one 48-byte slice at -48 (`[-48, 0)`), r3 = output at -80
    /// (`[-80, -48)`): disjoint, so feedback can only be copied.
    fn copy_case(copy_at: usize, from: i64) -> Vec<ChainStep> {
        let (code, mut s, c) = region(
            keccak(),
            [Stack(-96), consts(1), Stack(-80)],
            &[(-96, Stack(-48)), (-88, consts(48))],
            IN_A_LOOP,
        );
        // A byte of the output, loaded and stored into the slice.
        s.get_mut(&0)
            .unwrap()
            .place_stores
            .insert(copy_at, (Place::Frame(-15), Loaded(Place::Frame(from)), 1));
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
    fn a_spilled_slice_array_is_recovered_through_its_slot() {
        let found = steps(
            keccak(),
            [Loaded(Place::Frame(-104)), consts(1), Stack(-32)],
            &[(-104, Stack(-48)), (-48, Stack(-32)), (-40, consts(32))],
            IN_A_LOOP,
            &BTreeMap::new(),
        );
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn output_copied_into_an_argument_buffer_is_feedback() {
        // As in solana-winternitz: the 48-byte chain buffer is the second argument's memory,
        // and 23 digest bytes are copied to offset 25 onwards.
        let (code, mut s, c) = region(
            keccak(),
            [Stack(-96), consts(1), Stack(-80)],
            &[(-96, Entry(2, 0)), (-88, consts(48))],
            IN_A_LOOP,
        );
        let fs = s.get_mut(&0).unwrap();
        fs.place_stores
            .insert(4, (Place::Arg(2, 40), Loaded(Place::Frame(-65)), 8));
        assert_eq!(chain_steps(&code, &s, &c, &BTreeMap::new()).len(), 1);

        // The same copy into another argument's memory is not feedback.
        let fs = s.get_mut(&0).unwrap();
        fs.place_stores
            .insert(4, (Place::Arg(3, 40), Loaded(Place::Frame(-65)), 8));
        assert!(chain_steps(&code, &s, &c, &BTreeMap::new()).is_empty());
    }
}
