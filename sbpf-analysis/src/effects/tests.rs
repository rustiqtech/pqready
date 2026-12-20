use super::*;
use crate::sbpf::registers::*;
use crate::{
    domain::{
        closed::{Place, Val},
        memory::{ArgStart, Found, Len},
        pointers::{Pointers, Step},
        store::{Contents, PartialStore, Word, merged_runs, met},
    },
    effects::syscalls,
    effects::{
        returns::{Exit, Outcome, ResultAt},
        summaries::{grown, settle, settle_writes},
    },
    lattice::{const_set::ConstSet, offset::Offset, wrapped::Wrapped},
    observe::snapshots::{AtCall, FnSnapshots},
    program::code::{Call, Calls},
    semantics::Semantics,
};
use Val::Entry;
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// A syscall's effects, by Agave's semantics.
fn syscall_effects(name: &str) -> &'static Effects {
    static RUNTIME: LazyLock<Semantics> = LazyLock::new(crate::testing::runtime);
    RUNTIME.syscall_effects(name)
}

impl Returns {
    /// What memory holds at every return, where it is the same whatever the result.
    fn always_store(&self) -> &PartialStore {
        match self {
            Returns::Always(outcome) => &outcome.store,
            returns => panic!("returning alike at every exit expected: {returns:?}"),
        }
    }
}

/// r1 to r5 as on entry: a call forwarding all of them.
/// Every function's effects other than writes, which these tests are not about, where it has
/// any, in the test runtime (`testing::summaries`, `testing::runtime`).
fn summaries(s: &BTreeMap<usize, FnSnapshots>, c: &Calls) -> BTreeMap<usize, Effects> {
    crate::testing::summaries(s, c, &crate::testing::runtime())
        .into_iter()
        .map(|(f, mut effects)| {
            effects.may.retain(|e| !matches!(e, MayEffect::Writes(_)));
            (f, effects)
        })
        .filter(|(_, effects)| !effects.is_empty())
        .collect()
}

fn forwards() -> Regs<Val> {
    regs![R1 => Entry(R1, Pointers::NONE, Offset::at(0)), R2 => Entry(R2, Pointers::NONE, Offset::at(0)), R3 => Entry(R3, Pointers::NONE, Offset::at(0)), R4 => Entry(R4, Pointers::NONE, Offset::at(0)), R5 => Entry(R5, Pointers::NONE, Offset::at(0))]
}

fn memcmp() -> Call {
    Call::Syscall {
        name: "compare".into(),
        via_reloc: true,
    }
}
fn consts(v: i64) -> Val {
    Val::Consts(ConstSet::from([v]))
}

/// A function: its entry and, per call site, (site, callee, r1..r3).
/// A call: its site, its callee, and what it is given.
type Site = (usize, Call, Regs<Val>);

type Function<'a> = (usize, &'a [Site]);

fn region(fns: &[Function]) -> (BTreeMap<usize, FnSnapshots>, Calls) {
    let mut snapshots = BTreeMap::new();
    let mut calls = Calls::default();
    for (entry, sites) in fns {
        let mut f = FnSnapshots::default();
        for (site, callee, regs) in sites.iter().cloned() {
            let call = AtCall {
                raw: RawCall::with_slots(regs, []),
                ..AtCall::default()
            };
            f.calls.insert(site, [call].into());
            calls.insert(site, callee);
        }
        snapshots.insert(*entry, f);
    }
    (snapshots, calls)
}

/// A fact: argument `reg`, or the pointer at its start where `behind`, compared over `len`.
fn fact(reg: Reg, behind: bool, len: Len) -> ArgMemory {
    ArgMemory {
        reg,
        pointers: if behind {
            Pointers::at(0)
        } else {
            Pointers::NONE
        },
        offset: Offset::ZERO,
        len,
    }
}

/// Comparisons of these facts, as effects.
fn compares(facts: impl IntoIterator<Item = ArgMemory>) -> Effects {
    facts
        .into_iter()
        .map(|m| MayEffect::Compares(Memory::Arg(m)))
        .collect()
}

/// The effects found in a region whose function at `body_entry` compares r2 and r3 over 32
/// bytes in its own body.
fn comparators_with_body(fns: &[Function], body_entry: usize) -> BTreeMap<usize, Effects> {
    let (mut s, c) = region(fns);
    s.entry(body_entry).or_default().body_effects = compares([
        fact(R2, false, Len::Fixed(32)),
        fact(R3, false, Len::Fixed(32)),
    ]);
    summaries(&s, &c)
}

#[test]
fn a_pointer_moved_before_the_call_moves_the_memory() {
    // memcmp(r1, r2 + 8, r3): r2's memory from 8 on.
    let moved = forwards().with(R2, Entry(R2, Pointers::NONE, Offset::at(8)));
    let (s, c) = region(&[(10, &[(14, memcmp(), moved)])]);
    let at_8 = ArgMemory {
        offset: Offset::at(8),
        ..fact(R2, false, Len::Reg(R3))
    };
    assert_eq!(
        summaries(&s, &c)[&10],
        compares([fact(R1, false, Len::Reg(R3)), at_8])
    );
}

#[test]
fn a_pointer_moved_before_a_load_moves_where_the_pointer_is() {
    // The callee compares the memory behind the pointer at the start of its r1; given r1 + 8,
    // that pointer is 8 bytes into the caller's r1.
    let (mut s, c) = region(&[
        (
            10,
            &[(
                14,
                Call::Internal(20),
                forwards().with(R1, Entry(R1, Pointers::NONE, Offset::at(8))),
            )],
        ),
        (20, &[]),
    ]);
    s.entry(20).or_default().body_effects = compares([fact(R1, true, Len::Fixed(32))]);
    let behind_8 = ArgMemory {
        pointers: Pointers::at(8),
        ..fact(R1, true, Len::Fixed(32))
    };
    assert_eq!(summaries(&s, &c)[&10], compares([behind_8]));
}

/// `fact` at `offset`.
fn fact_at(reg: Reg, offset: Offset) -> ArgMemory {
    ArgMemory {
        offset,
        ..fact(reg, false, Len::Fixed(32))
    }
}

#[test]
fn a_pointer_moved_by_a_range_moves_the_memory_by_it() {
    // 20 passes its r1 plus 0 to 8 bytes to 10's r2.
    let moved = Offset::between(Some(0), Some(8)).unwrap();
    let regs = regs![R2 => Entry(R1, Pointers::NONE, moved), R3 => Entry(R3, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
    assert_eq!(
        found[&20],
        compares([fact_at(R1, moved), fact(R3, false, Len::Fixed(32))])
    );
}

#[test]
fn recursion_moving_a_pointer_widens_its_offset() {
    // 10 compares r2 and r3, and calls itself with r2 8 bytes on: from 0, every offset up.
    let regs = regs![R2 => Entry(R2, Pointers::NONE, Offset::at(8)), R3 => Entry(R3, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(&[(10, &[(14, Call::Internal(10), regs)])], 10);
    let from_0 = Offset::between(Some(0), None).unwrap();
    assert_eq!(
        found[&10],
        compares([fact_at(R2, from_0), fact(R3, false, Len::Fixed(32))])
    );
}

#[test]
fn offsets_stay_apart_outside_a_cycle() {
    // 20 compares r2 and r3 itself, and passes them 32 bytes on to 10, which compares them.
    let regs = regs![R2 => Entry(R2, Pointers::NONE, Offset::at(32)), R3 => Entry(R3, Pointers::NONE, Offset::at(32))];
    let (mut s, c) = region(&[(20, &[(24, Call::Internal(10), regs)]), (10, &[])]);
    let both = compares([
        fact(R2, false, Len::Fixed(32)),
        fact(R3, false, Len::Fixed(32)),
    ]);
    s.entry(10).or_default().body_effects = both.clone();
    s.entry(20).or_default().body_effects = both;
    let at_32 = Offset::at(32);
    assert_eq!(
        summaries(&s, &c)[&20],
        compares([
            fact(R2, false, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32)),
            fact_at(R2, at_32),
            fact_at(R3, at_32),
        ])
    );
}

#[test]
fn memcmp_wrapper_compares_r1_and_r2_over_r3() {
    let (s, c) = region(&[(10, &[(14, memcmp(), forwards())])]);
    assert_eq!(
        summaries(&s, &c)[&10],
        compares([fact(R1, false, Len::Reg(R3)), fact(R2, false, Len::Reg(R3))])
    );
}

fn sha256() -> Call {
    Call::Syscall {
        name: "hash".into(),
        via_reloc: true,
    }
}

#[test]
fn a_hash_passes_up_through_a_function_moving_its_registers() {
    // hash(r2, r3, r1): the output first, as a Rust function returning a digest takes it.
    let regs = regs![R1 => Entry(R2, Pointers::NONE, Offset::at(0)), R2 => Entry(R3, Pointers::NONE, Offset::at(0)), R3 => Entry(R1, Pointers::NONE, Offset::at(0))];
    let (s, c) = region(&[(10, &[(14, sha256(), regs)])]);
    let digest = Digest {
        function: "hash",
        slices: Memory::Arg(fact(R2, false, Len::Reg(R3))),
        output: Memory::Arg(fact(R1, false, Len::Fixed(32))),
    };
    assert_eq!(summaries(&s, &c)[&10], [MayEffect::Hashes(digest)].into());
}

#[test]
fn a_hash_of_slices_described_in_the_callers_frame_stays_at_the_call() {
    // The descriptors are the caller's own: nothing its callers give it is hashed, but the
    // digest is still written into its r3's memory.
    let regs = forwards().with(R1, Val::Stack(Offset::at(-48)));
    let (s, c) = region(&[(10, &[(14, sha256(), regs)])]);
    let output = MayEffect::Writes(Memory::Arg(fact(R3, false, Len::Fixed(32))));
    assert_eq!(
        crate::testing::summaries(&s, &c, &crate::testing::runtime())[&10],
        [output].into()
    );
}

/// The effects of function 10, calling `callee` at 14 with `regs` and `slots`.
fn written_by_a_call(callee: Call, regs: Regs<Val>, slots: &[(i64, Val)]) -> Effects {
    let (mut s, c) = region(&[(10, &[(14, callee, regs)])]);
    let fs = s.get_mut(&10).unwrap();
    let call = &mut fs.calls.get_mut(&14).unwrap()[0];
    call.raw = RawCall::with_slots(call.raw.regs.clone(), slots.iter().cloned());
    crate::testing::summaries(&s, &c, &crate::testing::runtime())
        .remove(&10)
        .unwrap_or_default()
}

fn memcpy() -> Call {
    Call::Syscall {
        name: "copy".into(),
        via_reloc: true,
    }
}

#[test]
fn a_copy_into_an_argument_is_its_write() {
    // memcpy(r2 + 8, .., 16).
    let regs = regs![R1 => Entry(R2, Pointers::NONE, Offset::at(8)), R3 => consts(16)];
    let at_8 = ArgMemory {
        offset: Offset::at(8),
        ..fact(R2, false, Len::Fixed(16))
    };
    assert_eq!(
        written_by_a_call(memcpy(), regs, &[]),
        [MayEffect::Writes(Memory::Arg(at_8))].into()
    );
}

#[test]
fn a_copy_into_the_callers_own_frame_is_not_its_write() {
    let regs = regs![R1 => Val::Stack(Offset::at(-64)), R3 => consts(16)];
    assert!(written_by_a_call(memcpy(), regs, &[]).is_empty());
}

#[test]
fn a_copy_of_a_length_not_known_writes_everything_from_its_start() {
    let regs = regs![R1 => Entry(R2, Pointers::NONE, Offset::at(0)), R3 => Val::Unknown];
    assert_eq!(
        written_by_a_call(memcpy(), regs, &[]),
        [MayEffect::Writes(Memory::Arg(fact(
            R2,
            false,
            Len::Unbounded
        )))]
        .into()
    );
}

#[test]
fn a_copy_moved_by_a_range_writes_from_its_lowest_start_to_its_highest_end() {
    // memcpy(r2 + 0..=8, .., 16): bytes 0 to 24.
    let moved = Offset::between(Some(0), Some(8)).unwrap();
    let regs = regs![R1 => Entry(R2, Pointers::NONE, moved), R3 => consts(16)];
    assert_eq!(
        written_by_a_call(memcpy(), regs, &[]),
        [MayEffect::Writes(Memory::Arg(fact(
            R2,
            false,
            Len::Fixed(24)
        )))]
        .into()
    );
}

#[test]
fn a_copy_through_a_pointer_read_from_an_argument_is_written_behind_it() {
    // memcpy(*(r2 + 8), .., 16).
    let pointer = Val::Loaded(Place::arg(R2, Offset::at(8)), 8);
    let regs = regs![R1 => pointer, R3 => consts(16)];
    let behind = ArgMemory {
        pointers: Pointers::at(8),
        ..fact(R2, false, Len::Fixed(16))
    };
    assert_eq!(
        written_by_a_call(memcpy(), regs, &[]),
        [MayEffect::Writes(Memory::Arg(behind))].into()
    );
}

#[test]
fn a_copy_through_an_address_not_known_writes_memory_not_told_apart() {
    let regs = regs![R1 => Val::Unknown, R3 => consts(16)];
    assert_eq!(
        written_by_a_call(memcpy(), regs, &[]),
        [WRITES_UNKNOWN].into()
    );
}

#[test]
fn a_write_behind_a_pointer_in_the_callers_frame_reads_the_pointer_there() {
    // The callee writes behind the pointer at the start of its r1's memory; the caller gives
    // it r10 - 16, whose slot holds r2 + 8, or something not known.
    let callee = ArgMemory {
        pointers: Pointers::at(0),
        ..fact(R1, false, Len::Fixed(8))
    };
    let (mut s, c) = region(&[
        (
            10,
            &[(
                14,
                Call::Internal(20),
                regs![R1 => Val::Stack(Offset::at(-16))],
            )],
        ),
        (20, &[]),
    ]);
    s.get_mut(&20).unwrap().body_effects = [MayEffect::Writes(Memory::Arg(callee))].into();
    let with_slot = |slot: Val| {
        let mut s = s.clone();
        let call = &mut s.get_mut(&10).unwrap().calls.get_mut(&14).unwrap()[0];
        call.raw = RawCall::with_slots(call.raw.regs.clone(), [(-16, slot)]);
        crate::testing::summaries(&s, &c, &crate::testing::runtime())
            .remove(&10)
            .unwrap_or_default()
    };
    let at_8 = ArgMemory {
        offset: Offset::at(8),
        ..fact(R2, false, Len::Fixed(8))
    };
    assert_eq!(
        with_slot(Entry(R2, Pointers::NONE, Offset::at(8))),
        [MayEffect::Writes(Memory::Arg(at_8))].into()
    );
    assert_eq!(with_slot(Val::Unknown), [WRITES_UNKNOWN].into());
}

/// Writes of `len` bytes from `offset` through r1.
fn r1_writes(writes: &[(i64, Len)]) -> Effects {
    writes
        .iter()
        .map(|&(offset, len)| {
            MayEffect::Writes(Memory::Arg(ArgMemory {
                offset: Offset::at(offset),
                ..fact(R1, false, len)
            }))
        })
        .collect()
}

/// `r1_writes`, settled.
fn settled(writes: &[(i64, Len)]) -> Effects {
    let mut effects = r1_writes(writes);
    settle_writes(&mut effects.may);
    effects
}

#[test]
fn touching_fixed_writes_are_joined() {
    assert_eq!(
        settled(&[
            (0, Len::Fixed(8)),
            (8, Len::Fixed(8)),
            (12, Len::Fixed(8)),
            (32, Len::Fixed(1)),
        ]),
        r1_writes(&[(0, Len::Fixed(20)), (32, Len::Fixed(1))])
    );
}

#[test]
fn an_unbounded_write_covers_what_is_above_it() {
    assert_eq!(
        settled(&[
            (0, Len::Fixed(8)),
            (16, Len::Unbounded),
            (24, Len::Fixed(8)),
            (40, Len::Reg(R3)),
        ]),
        r1_writes(&[(0, Len::Fixed(8)), (16, Len::Unbounded)])
    );
}

/// A run of `len` bytes, `offset` bytes into `reg`'s memory, holding `contents`.
fn run(reg: Reg, offset: i64, len: Len, contents: Contents) -> (ArgMemory, Contents) {
    let memory = ArgMemory {
        len,
        ..ArgMemory::word(reg, Pointers::NONE, offset)
    };
    (memory, contents)
}

/// Each 8 bytes one of `values`.
fn constant<const N: usize>(values: [i64; N]) -> Contents {
    Contents::Constant {
        width: 8,
        values: values.into(),
    }
}

/// A copy of what `reg`'s memory held `offset` bytes on, on entry.
fn copy_of(reg: Reg, offset: i64) -> Contents {
    Contents::CopyOf(ArgStart {
        reg,
        pointers: Pointers::NONE,
        offset,
    })
}

/// `effects`, returning with the partial store of `runs`, settled.
fn returning<const N: usize>(mut effects: Effects, runs: [(ArgMemory, Contents); N]) -> Effects {
    effects.insert(MustEffect::Returns(Returns::Always(Outcome::holding(
        runs.into_iter().collect(),
    ))));
    settle(&mut effects);
    effects
}

#[test]
fn rounds_joined_add_effects_and_keep_what_both_imply() {
    let word = |offset, values| {
        run(
            R1,
            offset,
            Len::Fixed(8),
            Contents::Constant { width: 8, values },
        )
    };
    let last = returning(
        r1_writes(&[(0, Len::Fixed(8))]),
        [word(0, [1].into()), word(8, [2].into())],
    );
    let found = returning(
        r1_writes(&[(8, Len::Fixed(8))]),
        [word(0, [1].into()), word(8, [3].into())],
    );
    let joined = [word(0, [1].into()), word(8, [2, 3].into())];
    assert_eq!(
        grown(&last, found, false),
        returning(r1_writes(&[(0, Len::Fixed(16))]), joined)
    );
}

#[test]
fn what_a_function_yields_still_moving_past_the_first_passes_is_not_known() {
    let yielding = |n| -> Effects {
        let outcome = Outcome {
            yields: Some(Contents::Word(Word::numbers(Wrapped::from_to(0, n)))),
            store: PartialStore::new(),
        };
        [MustEffect::Returns(Returns::Always(outcome))].into()
    };
    // Before widening, what both may yield; past it, the same, or nothing known.
    assert_eq!(grown(&yielding(1), yielding(2), false), yielding(2));
    assert_eq!(grown(&yielding(1), yielding(1), true), yielding(1));
    let widened = grown(&yielding(1), yielding(2), true);
    assert_eq!(
        widened.must().returns().map(|r| r.always().yields),
        Some(None)
    );
}

#[test]
fn what_holds_at_a_return_is_kept_however_the_function_writes() {
    // r1[16] holds what r1[0] held when read, and r1[24] holds 5, where the function writes
    // r1[0..32) and memory not told apart: each write is forgotten where it is made, and whether
    // the copy is of what r1[0] held on entry is each call's to tell.
    let mut effects = r1_writes(&[(0, Len::Fixed(32))]);
    effects.insert(WRITES_UNKNOWN);
    let copy = run(R1, 16, Len::Fixed(8), copy_of(R1, 0));
    let five = run(
        R1,
        24,
        Len::Fixed(8),
        Contents::Constant {
            width: 8,
            values: [5].into(),
        },
    );
    let returned = returning(effects, [copy.clone(), five.clone()]);
    assert_eq!(
        returned.must().returns().map(Returns::always_store),
        Some(&PartialStore::from_iter([copy, five]))
    );
}

#[test]
fn a_second_return_is_met_with_the_first() {
    // One exit returns with 5 and 6 in r1's first two words, another with 5 in the first only:
    // one `Returns`, with what both imply.
    let five = run(
        R1,
        0,
        Len::Fixed(8),
        Contents::Constant {
            width: 8,
            values: [5].into(),
        },
    );
    let six = run(
        R1,
        8,
        Len::Fixed(8),
        Contents::Constant {
            width: 8,
            values: [6].into(),
        },
    );
    let mut effects = Effects::new();
    effects.insert(MustEffect::Returns(Returns::Always(Outcome::holding(
        [five.clone(), six].into_iter().collect(),
    ))));
    effects.insert(MustEffect::Returns(Returns::Always(Outcome::holding(
        [five.clone()].into_iter().collect(),
    ))));
    let returned = PartialStore::unit(five.0, five.1);
    assert_eq!(
        effects.must().returns().map(Returns::always_store),
        Some(&returned)
    );
    assert_eq!(effects.may().count(), 0);
}

#[test]
fn may_effects_add_up_and_must_effects_meet() {
    let compares = |reg| MayEffect::Compares(Memory::Arg(fact(reg, false, Len::Fixed(8))));
    let five = run(
        R1,
        0,
        Len::Fixed(8),
        Contents::Constant {
            width: 8,
            values: [5].into(),
        },
    );
    let mut one: Effects = [compares(R1)].into();
    one.insert(MustEffect::Returns(Returns::Always(Outcome::holding(
        [five.clone()].into_iter().collect(),
    ))));
    let mut other: Effects = [compares(R2)].into();
    other.insert(MustEffect::Returns(Returns::Always(Outcome::default())));
    one.add(other);
    assert_eq!(
        one.may().cloned().collect::<Vec<_>>(),
        [compares(R1), compares(R2)]
    );
    assert_eq!(
        one.must().returns().map(Returns::always_store),
        Some(&PartialStore::new())
    );
    // A function that never returns adds nothing to what every return says.
    let mut returning: Effects = [compares(R1)].into();
    returning.insert(MustEffect::Returns(Returns::Always(Outcome::holding(
        [five.clone()].into_iter().collect(),
    ))));
    returning.add([compares(R3)].into());
    assert_eq!(
        returning.must().returns().map(Returns::always_store),
        Some(&PartialStore::unit(five.0, five.1))
    );
}

#[test]
fn a_copy_returns_with_what_its_source_held_at_its_destination_and_a_fill_with_nothing() {
    let copied = PartialStore::from_iter([run(R1, 0, Len::Reg(R3), copy_of(R2, 0))]);
    let store = |e: Effects| e.must().returns().map(|r| r.always_store().clone());
    assert_eq!(store(syscalls::copying(R1, R2, R3)), Some(copied));
    assert_eq!(store(syscalls::filling(R1, R3)), Some(PartialStore::new()));
}

#[test]
fn runs_going_on_from_one_another_are_one() {
    let word = |offset, contents| run(R1, offset, Len::Fixed(8), contents);
    let merged = merged_runs([
        word(0, constant([5])),
        word(8, constant([5])),
        word(16, copy_of(R2, 8)),
        word(24, copy_of(R2, 16)),
        // At another distance from r2: a run of its own.
        word(32, copy_of(R2, 0)),
    ]);
    let runs = [
        run(R1, 0, Len::Fixed(16), constant([5])),
        run(R1, 16, Len::Fixed(16), copy_of(R2, 8)),
        word(32, copy_of(R2, 0)),
    ];
    assert_eq!(merged, PartialStore::from_iter(runs));
}

#[test]
fn paths_meet_on_the_bytes_both_cover() {
    let store = |runs: &[(ArgMemory, Contents)]| -> PartialStore { runs.iter().cloned().collect() };
    let fixed = |offset, len, contents| run(R1, offset, Len::Fixed(len), contents);
    // A copy over 32 bytes, and one over 8 of them at the same distance.
    let a = store(&[fixed(0, 32, copy_of(R2, 0))]);
    let b = store(&[fixed(8, 8, copy_of(R2, 8)), fixed(16, 8, constant([1]))]);
    assert_eq!(met(&a, &b), store(&[fixed(8, 8, copy_of(R2, 8))]));
    // Zeros at the same alignment meet; 4 bytes off, they do not.
    let zeros = store(&[fixed(0, 16, constant([0]))]);
    let aligned = store(&[fixed(8, 16, constant([0]))]);
    assert_eq!(met(&zeros, &aligned), store(&[fixed(8, 8, constant([0]))]));
    let off = store(&[fixed(4, 16, constant([0]))]);
    assert!(met(&zeros, &off).is_empty());
    // Different constants: one of either's, up to `MAX_SET`.
    let ones = store(&[fixed(0, 8, constant([1]))]);
    let twos = store(&[fixed(0, 8, constant([2]))]);
    assert_eq!(met(&ones, &twos), store(&[fixed(0, 8, constant([1, 2]))]));
    let many = store(&[fixed(
        0,
        8,
        Contents::Constant {
            width: 8,
            values: (2..18).collect(),
        },
    )]);
    assert!(met(&ones, &many).is_empty());
    // A length taken from a register meets only the same run.
    let over_r3 = store(&[run(R1, 0, Len::Reg(R3), copy_of(R2, 0))]);
    assert_eq!(met(&over_r3, &over_r3), over_r3);
    assert!(met(&over_r3, &store(&[fixed(0, 8, copy_of(R2, 0))])).is_empty());
}

#[test]
fn past_the_first_rounds_writes_growing_lose_their_bound() {
    let last = r1_writes(&[(0, Len::Fixed(8))]);
    let found = r1_writes(&[(0, Len::Fixed(16))]);
    assert_eq!(
        grown(&last, found.clone(), false),
        r1_writes(&[(0, Len::Fixed(16))])
    );
    assert_eq!(grown(&last, found, true), r1_writes(&[(0, Len::Unbounded)]));
}

#[test]
fn writing_memory_not_told_apart_takes_in_every_other_write() {
    let mut effects: Effects = [
        MayEffect::Writes(Memory::Arg(fact(R1, false, Len::Fixed(8)))),
        WRITES_UNKNOWN,
    ]
    .into();
    settle_writes(&mut effects.may);
    assert_eq!(effects, [WRITES_UNKNOWN].into());
}

#[test]
fn every_shape_of_syscall_returns_but_stopping() {
    assert!(syscalls::stopping().is_empty());
    let id = fact(R1, false, Len::Fixed(32));
    for returns in [
        syscalls::returning(),
        syscalls::copying(R1, R2, R3),
        syscalls::filling(R1, R3),
        syscalls::comparing(R1, R2, R3, R4),
        syscalls::hashing("hash", R1, R2, R3, 32),
        syscalls::invoking(id, Number::Reg(R5)),
    ] {
        assert!(returns.must().returns().is_some(), "{returns:?}");
    }
    assert!(unknown().must().returns().is_some());
}

#[test]
fn an_invocation_is_passed_up_until_its_id_and_signers_are_both_known() {
    let invocation = Invocation {
        id: Id::Passed(fact(R1, false, Len::Fixed(32))),
        signers: Number::Reg(R5),
    };
    let given = |r| Entry(r, Pointers::NONE, Offset::ZERO);
    let at = |regs| RawCall::with_slots(regs, []);
    // The caller passes on its own r2 as the ID's memory and its r3 as the number: both its
    // arguments still.
    let passing = at(regs![R1 => given(R2), R5 => given(R3)]);
    assert_eq!(
        invocation.through_call(7, &passing),
        Some(Invocation {
            id: Id::Passed(fact(R2, false, Len::Fixed(32))),
            signers: Number::Reg(R3),
        })
    );
    // The ID in the caller's frame is read at the call; the number, still its argument, goes up.
    let frame = Val::Stack(Offset::at(-32));
    let own_id = at(regs![R1 => frame.clone(), R5 => given(R3)]);
    assert_eq!(
        invocation.through_call(7, &own_id),
        Some(Invocation {
            id: Id::ReadAt(7),
            signers: Number::Reg(R3),
        })
    );
    // The number found first, the ID still an argument: it goes up found.
    let own_number = at(regs![R1 => given(R2), R5 => Val::Consts(ConstSet::from([1]))]);
    assert_eq!(
        invocation.through_call(7, &own_number),
        Some(Invocation {
            id: Id::Passed(fact(R2, false, Len::Fixed(32))),
            signers: Number::Found(Found::NonZero),
        })
    );
    // Both known at the call: told in full there, and passed no further up.
    let both = at(regs![R1 => frame, R5 => Val::Consts(ConstSet::from([0]))]);
    assert_eq!(invocation.through_call(7, &both), None);
}

#[test]
fn a_comparison_writes_its_result_where_it_is_told_and_an_unknown_syscall_may_write_anything() {
    let result = MayEffect::Writes(Memory::Arg(fact(R4, false, Len::Fixed(4))));
    assert!(
        syscalls::comparing(R1, R2, R3, R4)
            .may()
            .any(|e| *e == result)
    );
    assert_eq!(syscall_effects("unknown_syscall"), unknown());
}

#[test]
fn memcmp_with_a_constant_length_is_a_fixed_comparison() {
    let regs = regs![R1 => Entry(R1, Pointers::NONE, Offset::at(0)), R2 => Entry(R2, Pointers::NONE, Offset::at(0)), R3 => consts(32)];
    let (s, c) = region(&[(10, &[(14, memcmp(), regs)])]);
    assert!(compared(&summaries(&s, &c)[&10]).all(|a| a.len == Len::Fixed(32)));
}

#[test]
fn a_body_comparison_compares_both_registers() {
    assert_eq!(
        comparators_with_body(&[], 10)[&10],
        compares([
            fact(R2, false, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32))
        ])
    );
}

#[test]
fn wrapper_compares_the_arguments_it_passes() {
    // 20 passes its r3 and r1 to 10's compared registers r2 and r3.
    let regs = regs![R2 => Entry(R3, Pointers::NONE, Offset::at(0)), R3 => Entry(R1, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
    assert_eq!(
        found[&20],
        compares([
            fact(R1, false, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32))
        ])
    );
}

#[test]
fn one_argument_compared_with_something_of_the_function_s_own() {
    // 20 passes its r4 to 10's r3, and a buffer of its own to 10's r2: only r4 is compared.
    let regs =
        regs![R2 => Val::Stack(Offset::at(-64)), R3 => Entry(R4, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
    assert_eq!(found[&20], compares([fact(R4, false, Len::Fixed(32))]));
}

#[test]
fn a_wrapper_of_a_wrapper_at_a_lower_index() {
    // 0 calls 20 calls 10: found on the second pass.
    let to_20 = regs![R2 => Entry(R1, Pointers::NONE, Offset::at(0)), R3 => Entry(R2, Pointers::NONE, Offset::at(0))];
    let to_10 = regs![R2 => Entry(R2, Pointers::NONE, Offset::at(0)), R3 => Entry(R3, Pointers::NONE, Offset::at(0))];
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
        compares([
            fact(R1, false, Len::Fixed(32)),
            fact(R2, false, Len::Fixed(32))
        ])
    );
}

#[test]
fn facts_from_a_later_pass_are_added_to_a_function_already_found() {
    // 0 calls memcmp with its r1 (found on the first pass), and 20 with its r2. 20 calls 10
    // further down, so it is found later in the same pass, and 0 gains r2 on the next one.
    let memcmp_r1 = regs![R1 => Entry(R1, Pointers::NONE, Offset::at(0)), R3 => consts(32)];
    let to_20 = regs![R2 => Entry(R2, Pointers::NONE, Offset::at(0))];
    let to_10 = regs![R2 => Entry(R2, Pointers::NONE, Offset::at(0))];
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
    // 10's r3 is not given to it by 20: memory not told apart.
    let mut expected = compares([
        fact(R1, false, Len::Fixed(32)),
        fact(R2, false, Len::Fixed(32)),
    ]);
    expected.insert(MayEffect::Compares(Memory::Unknown));
    assert_eq!(found[&0], expected);
}

/// What register `r` points to on entry.
fn pointee(r: Reg) -> Val {
    Val::Loaded(Place::arg(r, Offset::at(0)), 8)
}

#[test]
fn passing_what_an_argument_points_to_adds_a_pointer_load() {
    // 20 passes *r2 to 10's r2, and its own r3 to 10's r3.
    let regs = regs![R2 => pointee(R2), R3 => Entry(R3, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
    assert_eq!(
        found[&20],
        compares([
            fact(R2, true, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32))
        ])
    );
}

#[test]
fn pointers_are_followed_one_by_one_however_many() {
    // Each function passes what its arguments point to on to the one before: 20 compares
    // through one pointer, 30 through two, and so on, 90 through eight, each named one by one.
    let to_10 = regs![R2 => pointee(R1), R3 => pointee(R2)];
    let pointees = regs![R1 => pointee(R1), R2 => pointee(R2)];
    let sites: Vec<(usize, Vec<Site>)> = (2..=9)
        .map(|n| {
            let (f, regs) = match n {
                2 => (10, to_10.clone()),
                _ => (10 * (n - 1), pointees.clone()),
            };
            (10 * n, vec![(10 * n + 4, Call::Internal(f), regs)])
        })
        .collect();
    let chain: Vec<Function> = sites.iter().map(|(f, s)| (*f, s.as_slice())).collect();
    let found = comparators_with_body(&chain, 10);
    let through = |n: usize| (0..n).fold(Pointers::NONE, |p, _| p.then(Step::Exact(0)));
    assert!(compared(&found[&30]).all(|m| m.pointers == through(2)));
    assert_eq!(compared(&found[&90]).count(), 2);
    assert!(compared(&found[&90]).all(|m| m.pointers == through(8) && m.pointers.is_singular()));
}

#[test]
fn a_recursive_walk_moving_a_pointer_ends_with_it_at_an_offset_not_known() {
    // 20 compares what r2 and r3 point to (by 10), then calls itself with r2 + 8 and r3 + 8, as a
    // walk down an array of pointers does: the pointer compared moves 8 bytes every pass, and is
    // widened to one anywhere in the memory, so the passes end.
    let to_10 = regs![R2 => pointee(R2), R3 => pointee(R3)];
    let moved = |r| Entry(r, Pointers::NONE, Offset::at(8));
    let walk = regs![R2 => moved(R2), R3 => moved(R3)];
    let found = comparators_with_body(
        &[(
            20,
            &[
                (24, Call::Internal(10), to_10),
                (26, Call::Internal(20), walk),
            ],
        )],
        10,
    );
    let anywhere = |reg| ArgMemory {
        pointers: Pointers::NONE.then(Step::Inexact),
        ..fact(reg, false, Len::Fixed(32))
    };
    assert_eq!(found[&20], compares([anywhere(R2), anywhere(R3)]));
}

#[test]
fn a_recursive_walk_ends_with_the_paths_it_grows_widened() {
    // 20 compares what r2 and r3 point to (by 10), then calls itself with what r2 and r3 point to,
    // as a walk down two lists does: the paths compared grow by a pointer every pass, and are
    // widened where they part from those found before, so the passes end.
    let to_10 = regs![R2 => pointee(R2), R3 => pointee(R3)];
    let walk = regs![R2 => pointee(R2), R3 => pointee(R3)];
    let found = comparators_with_body(
        &[(
            20,
            &[
                (24, Call::Internal(10), to_10),
                (26, Call::Internal(20), walk),
            ],
        )],
        10,
    );
    // Through r2 and r3: what each points to, and any further pointers, which names r2[0] and
    // r2[0][0] found first, and every longer path a further pass would find.
    let widened = Pointers::at(0)
        .then(Step::Exact(0))
        .widened(Pointers::at(0))
        .unwrap();
    assert_eq!(format!("{widened}"), "[0]..");
    let each = |reg| ArgMemory {
        pointers: widened,
        ..fact(reg, false, Len::Fixed(32))
    };
    assert_eq!(found[&20], compares([each(R2), each(R3)]));
}

#[test]
fn only_the_function_s_own_arguments_are_compared() {
    // 20 passes a constant and a stack buffer; 30 passes a constant and its own r1.
    let none = regs![R2 => consts(5), R3 => Val::Stack(Offset::at(-64))];
    let one = regs![R2 => consts(5), R3 => Entry(R1, Pointers::NONE, Offset::at(0))];
    let found = comparators_with_body(
        &[
            (20, &[(24, Call::Internal(10), none)]),
            (30, &[(34, Call::Internal(10), one)]),
        ],
        10,
    );
    assert!(!found.contains_key(&20));
    assert_eq!(found[&30], compares([fact(R1, false, Len::Fixed(32))]));
}

/// The 8 bytes at `offset` in r1's memory holding `value`.
fn holding(offset: i64, value: i64) -> PartialStore {
    let word = ArgMemory::word(R1, Pointers::NONE, offset);
    PartialStore::unit(word, constant([value]))
}

/// What a return yielding nothing known shows, memory holding `store`.
fn exit_with(store: PartialStore) -> Exit {
    Exit {
        store,
        yields: None,
        no_bytes: BTreeSet::new(),
    }
}

#[test]
fn a_return_whose_result_is_not_known_is_in_every_case() {
    // r0 = 0 with r1's first word 5; r0 not known with it 5 and its next 6; r0 = 1 with it 7:
    // where r0 is 1, the word is 5 or 7.
    let unknown = holding(0, 5).union(holding(8, 6));
    let five_or_seven =
        PartialStore::unit(ArgMemory::word(R1, Pointers::NONE, 0), constant([5, 7]));
    let exits = [
        Exit {
            yields: Some(constant([0])),
            ..exit_with(holding(0, 5))
        },
        exit_with(unknown.clone()),
        Exit {
            yields: Some(constant([1])),
            ..exit_with(holding(0, 7))
        },
    ];
    let returns = Returns::By {
        result: ResultAt::R0,
        cases: [
            (0, Outcome::holding(holding(0, 5))),
            (1, Outcome::holding(five_or_seven)),
        ]
        .into(),
        otherwise: Some(Outcome::holding(unknown)),
    };
    assert_eq!(Returns::of_exits(&exits), Some(returns));
}

#[test]
fn returns_alike_whatever_the_result_are_not_told_apart() {
    // r0 is 0 or 1, but memory holds the same either way: one outcome, yielding 0 or 1.
    let exit = |r0: i64| Exit {
        yields: Some(constant([r0])),
        ..exit_with(holding(0, 5))
    };
    let returns = Returns::Always(Outcome {
        yields: Some(constant([0, 1])),
        store: holding(0, 5),
    });
    assert_eq!(Returns::of_exits(&[exit(0), exit(1)]), Some(returns));
}

#[test]
fn returns_by_different_results_meet_whatever_the_result() {
    let by = |result, value| Returns::By {
        result,
        cases: [
            (0, Outcome::holding(holding(0, value))),
            (1, Outcome::default()),
        ]
        .into(),
        otherwise: None,
    };
    let memory = ResultAt::Memory(ArgMemory::word(R1, Pointers::NONE, 16));
    let one = by(ResultAt::R0, 5);
    assert_eq!(one.met(&by(memory, 5)), Returns::Always(Outcome::default()));
    let cases = [
        (0, Outcome::holding(holding(0, 5))),
        (1, Outcome::default()),
    ]
    .into();
    let same = Returns::By {
        result: ResultAt::R0,
        cases,
        otherwise: None,
    };
    assert_eq!(one.met(&by(ResultAt::R0, 5)), same);
}

#[test]
fn a_run_of_no_bytes_at_a_return_holds_what_the_others_say() {
    // memcpy(r1, r2, r3): one return copied r3 bytes; another has r3 at most zero, and no run.
    let start = |reg| ArgStart {
        reg,
        pointers: Pointers::NONE,
        offset: 0,
    };
    let r1_bytes = start(R1).memory(Len::Reg(R3));
    let copied = PartialStore::unit(r1_bytes, Contents::CopyOf(start(R2)));
    let exits = [
        exit_with(copied.clone()),
        Exit {
            no_bytes: [R3].into(),
            ..exit_with(PartialStore::new())
        },
    ];
    assert_eq!(
        Returns::of_exits(&exits),
        Some(Returns::Always(Outcome::holding(copied)))
    );
}
