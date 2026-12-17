//! Hash chains: a hash in a loop whose only input of its length is the hash's own output, kept
//! from one hash to the next. Walking such chains is how Winternitz one-time signatures, and the
//! schemes built on them, are verified. A Merkle proof also feeds a hash back, but together with a
//! sibling of the same length.
//!
//! Hashes are found as effects (`effects::MayEffect::Hashes`): the hash syscalls', and those of
//! functions passing their own arguments on to one.

use pqready_schema::Confidence;
use sbpf_analysis::{
    domain::closed::{Place, Val},
    effects::{
        self, Digest, HashFunction,
        memory::{Memory, place_at},
    },
    observe::snapshots::{AtCall, FnSnapshots, RangeSnapshots},
};
use std::collections::{BTreeMap, BTreeSet};

/// More slices than this are not one step's input.
const MAX_SLICES: i64 = 8;
/// Fewer leading bytes of the output than this, fed back, are not a chain step: 16 is the shortest
/// hash value hash-based signatures use (n = 16 in SPHINCS+-128).
const MIN_FED_BACK: i64 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainStep {
    /// Virtual address of the call.
    pub address: u64,
    /// The hash function computed, by the syscall or a function passing its arguments on to one.
    pub function: HashFunction,
    /// How many loops contain the call.
    pub depth: usize,
}

/// The calls in `range` walking hash chains, one per call site: where a function's code is shared
/// with another's, the most loops it is in.
pub fn chain_steps(range: &RangeSnapshots) -> Vec<ChainStep> {
    let code = range.code;
    let mut steps: BTreeMap<u64, ChainStep> = BTreeMap::new();
    for fs in range.snapshots.values() {
        for (&site, states) in &fs.calls {
            // The innermost loop around the call: the smallest body containing it.
            let Some(body) = fs
                .loops
                .values()
                .filter(|b| b.contains(&site))
                .min_by_key(|b| b.len())
            else {
                continue;
            };
            let Some(function) = effects::hashed(range.effects_at(site))
                .find(|&d| states.iter().any(|c| feeds_back_alone(fs, c, body, d)))
                .map(|d| d.function)
            else {
                continue;
            };
            let address = code.vaddr_base + 8 * code.instrs[site].slot as u64;
            let depth = fs.loops_around(site);
            let step = steps.entry(address).or_insert(ChainStep {
                address,
                function,
                depth,
            });
            step.depth = step.depth.max(depth);
        }
    }
    steps.into_values().collect()
}

/// Whether digest `d`, a callee's, at call `c`: slices described at the call, a known number of
/// them, into a known output; exactly one slice receives the output (`fed_back`), and no other
/// slice has that slice's length. Every slice's length must be known, or a Merkle sibling could not
/// be ruled out.
fn feeds_back_alone(fs: &FnSnapshots, c: &AtCall, body: &BTreeSet<usize>, d: Digest) -> bool {
    let (Memory::Arg(slices), Memory::Arg(output)) = (d.slices, d.output) else {
        return false;
    };
    let (Some(array), Some(n), Some(out)) = (
        place_at(&c.raw, slices),
        slices.len.at(&c.raw),
        place_at(&c.raw, output),
    ) else {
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
        lens.push(len);
        if start.is_some_and(|s| fed_back(fs, body, out, s, len) >= MIN_FED_BACK) {
            feedback.push(len);
        }
    }
    matches!(feedback[..], [l] if lens.iter().filter(|&&x| x == l).count() == 1)
}

/// How many bytes of the output at `out`, from its first on, the slice of `len` bytes at `slice`
/// receives in loop `body`, all moved by the same distance: the output written into the slice, or
/// copied there by stores in `body`, up to the first byte another store in `body` writes.
fn fed_back(fs: &FnSnapshots, body: &BTreeSet<usize>, out: Place, slice: Place, len: i64) -> i64 {
    let stores: Vec<(Place, &Val, i64)> = fs
        .stores
        .iter()
        .filter(|(idx, _)| body.contains(idx))
        .flat_map(|(_, states)| states)
        .filter_map(|s| {
            let (to, value) = s.place.as_ref()?;
            Some((*to, value, i64::from(s.size)))
        })
        .collect();
    // Where a store copies output bytes into the slice: how far the slice's bytes are from the
    // output's, and the output bytes copied.
    let copied = |to: Place, value: &Val| -> Option<(i64, i64, i64)> {
        let Val::Loaded(from, size) = value else {
            return None;
        };
        let k = from.distance_from(out)?;
        Some((to.distance_from(slice)? - k, k, i64::from(*size)))
    };
    // Per distance, the output bytes the slice receives at that distance, as bits.
    let mut moved: BTreeMap<i64, u64> = BTreeMap::new();
    if let Some(at) = out.distance_from(slice) {
        *moved.entry(at).or_default() |= bits(0, HashFunction::DIGEST_LEN);
    }
    for &(to, value, _) in &stores {
        if let Some((at, k, size)) = copied(to, value) {
            *moved.entry(at).or_default() |= bits(k, size);
        }
    }
    moved
        .into_iter()
        .filter(|&(at, _)| at >= 0)
        .map(|(at, received)| {
            // The output bytes, by where they are moved to, that other stores write over.
            let overwritten = stores
                .iter()
                .filter(|&&(to, value, _)| {
                    copied(to, value).is_none_or(|(moved_by, _, _)| moved_by != at)
                })
                .filter_map(|&(to, _, size)| Some(bits(to.distance_from(slice)? - at, size)))
                .fold(0, |all, b| all | b);
            i64::from((received & !overwritten).trailing_ones()).min(len - at)
        })
        .max()
        .unwrap_or(0)
}

/// Bits `k` to `k + n` of the output's bytes, those within it.
fn bits(k: i64, n: i64) -> u64 {
    (k.max(0)..(k + n).min(HashFunction::DIGEST_LEN)).fold(0, |b, i| b | 1 << i)
}

/// Confirmed for chains walked inside another loop, or at two or more call sites (an outer loop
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
    use Val::{Loaded, Stack, Unknown};
    use sbpf_analysis::sbpf::registers::*;
    use sbpf_analysis::{
        domain::{
            closed::{
                Place, RawCall,
                Val::{self, Entry},
            },
            const_set::ConstSet,
            offset::Offset,
            pointers::Pointers,
        },
        effects::{Effects, HashFunction},
        interpret::state::PerState,
        observe::snapshots::{AtCall, FnSnapshots, Store},
        sbpf::{Call, Calls, Code},
        semantics::Semantics,
    };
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
            raw: RawCall {
                regs,
                slots: slots.iter().cloned().collect(),
            },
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

    /// The chain steps among functions `snapshots` of `code`, whose calls are `calls`, with
    /// `effects`, and Agave's syscalls.
    fn found(
        code: &Code,
        snapshots: BTreeMap<usize, FnSnapshots>,
        calls: &Calls,
        effects: BTreeMap<usize, Effects>,
    ) -> Vec<ChainStep> {
        let semantics = Semantics::agave_default();
        chain_steps(&RangeSnapshots {
            code,
            calls,
            semantics: &semantics,
            snapshots,
            effects,
        })
    }

    fn steps(
        callee: Call,
        regs: Regs<Val>,
        slots: &[(i64, Val)],
        loop_bodies: &[&[usize]],
        summaries: &BTreeMap<usize, Effects>,
    ) -> Vec<ChainStep> {
        let (code, s, c) = region(callee, regs, slots, loop_bodies);
        found(&code, s, &c, summaries.clone())
    }

    /// r1 = slices at -48, r2 = `n`, r3 = output at -32.
    fn args(n: i64) -> Regs<Val> {
        regs![R1 => Stack(Offset::at(-48)), R2 => consts(n), R3 => Stack(Offset::at(-32))]
    }

    const IN_A_LOOP: &[&[usize]] = &[&[1, 2, 3, 4, 5, 6]];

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
                function: HashFunction::Keccak256,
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
    fn a_function_hashing_its_arguments_counts_as_the_hash() {
        // 20 hashes as sol_sha256 does, with its own r1..r3; 30 does nothing.
        let sha256 = Semantics::agave_default()
            .syscall_effects("sol_sha256")
            .clone();
        let summaries = [(20, sha256)].into();
        let found = steps(
            Call::Internal(20),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
            &summaries,
        );
        assert_eq!(found[0].function, HashFunction::Sha256);
        let other = steps(
            Call::Internal(30),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
            &summaries,
        );
        assert!(other.is_empty());
    }

    #[test]
    fn a_call_in_code_two_functions_share_is_one_step() {
        // Function 0's call, also in function 10's code, inside one more loop there.
        let (code, mut s, c) = region(
            keccak(),
            args(1),
            &[(-48, Stack(Offset::at(-32))), (-40, consts(32))],
            IN_A_LOOP,
        );
        let mut shared = s[&0].clone();
        shared.loops.insert(0, (0..8).collect());
        s.insert(10, shared);
        let found = found(&code, s, &c, BTreeMap::new());
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].depth, 2);
    }

    #[test]
    fn confidence_by_nesting_and_count() {
        let step = |depth| ChainStep {
            address: 0,
            function: HashFunction::Sha256,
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

    /// Instructions in the loop, before the call, and outside it.
    const IN_THE_LOOP: [usize; 4] = [1, 2, 3, 4];
    const AFTER_THE_LOOP: [usize; 4] = [8, 9, 10, 11];

    /// r1 = slices at -96 holding one 48-byte slice at -48 (`[-48, 0)`), r3 = output at -80
    /// (`[-80, -48)`): disjoint, so feedback can only be copied. `words` 8-byte words from `from`
    /// on are copied into the slice from its byte 8 on, by stores at instructions `at`; then
    /// `stores` too.
    fn copy_case(at: [usize; 4], from: i64, words: usize, stores: &[(usize, i64, Val)]) -> usize {
        let (code, mut s, c) = region(
            keccak(),
            regs![R1 => Stack(Offset::at(-96)), R2 => consts(1), R3 => Stack(Offset::at(-80))],
            &[(-96, Stack(Offset::at(-48))), (-88, consts(48))],
            IN_A_LOOP,
        );
        let fs = s.get_mut(&0).unwrap();
        for (j, &idx) in at.iter().take(words).enumerate() {
            let j = j as i64;
            let to = Place::Frame(Offset::at(-40 + 8 * j));
            let value = Loaded(Place::Frame(Offset::at(from + 8 * j)), 8);
            fs.stores.insert(idx, store_to(to, value, 8));
        }
        for (idx, to, value) in stores {
            fs.stores.insert(
                *idx,
                store_to(Place::Frame(Offset::at(*to)), value.clone(), 8),
            );
        }
        found(&code, s, &c, BTreeMap::new()).len()
    }

    #[test]
    fn the_output_copied_into_the_slice_is_feedback() {
        assert_eq!(copy_case(IN_THE_LOOP, -80, 4, &[]), 1);
    }

    #[test]
    fn a_copy_after_the_loop_is_not_feedback() {
        assert_eq!(copy_case(AFTER_THE_LOOP, -80, 4, &[]), 0);
    }

    #[test]
    fn a_copy_from_outside_the_output_is_not_feedback() {
        assert_eq!(copy_case(IN_THE_LOOP, -120, 4, &[]), 0);
    }

    #[test]
    fn fewer_bytes_than_a_hash_value_are_not_feedback() {
        assert_eq!(copy_case(IN_THE_LOOP, -80, 1, &[]), 0);
    }

    #[test]
    fn output_bytes_from_past_its_first_are_not_feedback() {
        // The output's bytes 8 on: its last 24, and 8 bytes past it.
        assert_eq!(copy_case(IN_THE_LOOP, -72, 4, &[]), 0);
    }

    #[test]
    fn feedback_overwritten_in_the_loop_is_not_feedback() {
        // Something else stored over the copy's first word, as a next public key would be.
        assert_eq!(copy_case(IN_THE_LOOP, -80, 4, &[(6, -40, Unknown)]), 0);
    }

    #[test]
    fn feedback_is_up_to_the_first_byte_overwritten_in_the_loop() {
        // A chain index over the output's last 8 bytes, as a hash with a position tweak does: 24
        // bytes fed back. Over bytes 8 to 16: only 8.
        assert_eq!(copy_case(IN_THE_LOOP, -80, 4, &[(6, -16, Unknown)]), 1);
        assert_eq!(copy_case(IN_THE_LOOP, -80, 4, &[(6, -32, Unknown)]), 0);
    }

    #[test]
    fn a_tweak_beside_the_feedback_is_allowed() {
        // A counter stored in the slice's first 8 bytes, before the copy.
        assert_eq!(copy_case(IN_THE_LOOP, -80, 4, &[(6, -48, consts(1))]), 1);
    }

    #[test]
    fn output_copied_into_an_argument_buffer_is_feedback() {
        // As in solana-winternitz: the 48-byte chain buffer is the second argument's memory, and
        // 23 digest bytes are copied to offset 25 onwards, in 8-byte words from digest bytes 0, 8
        // and 15.
        let copies = |reg| {
            let (code, mut s, c) = region(
                keccak(),
                regs![R1 => Stack(Offset::at(-96)), R2 => consts(1), R3 => Stack(Offset::at(-80))],
                &[
                    (-96, Entry(R2, Pointers::NONE, Offset::at(0))),
                    (-88, consts(48)),
                ],
                IN_A_LOOP,
            );
            let fs = s.get_mut(&0).unwrap();
            for (idx, k) in [(1, 0), (2, 8), (3, 15)] {
                let to = Place::arg(reg, Offset::at(25 + k));
                let value = Loaded(Place::Frame(Offset::at(-80 + k)), 8);
                fs.stores.insert(idx, store_to(to, value, 8));
            }
            found(&code, s, &c, BTreeMap::new()).len()
        };
        assert_eq!(copies(R2), 1);
        // The same copies into another argument's memory are not feedback.
        assert_eq!(copies(R3), 0);
    }
}
