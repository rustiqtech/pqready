use crate::sbpf::registers::*;
use crate::{
    domain::{
        closed::{Place, Slots, Val, consts},
        frame::Slot,
        memory::{ArgMemory, ArgStart, Len, Memory},
        pointers::{Pointers, Step},
        runs::{Held, Run, Runs, forget_write, insert_run},
        store::{Contents, PartialStore, Word},
        symbolic::{Affine, Base, Block, Def, Ident, Loc, Sym, Term, Var},
        value::Value,
        zone::Zone,
    },
    effects::{
        Effect, Effects, MayEffect, MustEffect, WRITES_UNKNOWN,
        returns::{Outcome, ResultAt, Returns},
    },
    flow::liveness::RegSet,
    interpret::{
        function::{FnInfo, analyze_function, block_states, effects_at, entry_state},
        joined::{derived, joined_runs},
        partition::{MAX_STATES, States},
        range::{Level, Summaries, analyze_range, analyze_range_while},
        state::{PerState, State, one},
        transfer::{refined, transfer},
    },
    lattice::{const_set::ConstSet, join::Merge, offset::Offset, wrapped::Wrapped},
    model::addressing::Addressing,
    observe::snapshots::{FnSnapshots, RangeSnapshots, RawSnapshots, Snapshots, Store},
    program::{
        code::{Call, Calls, Code, RelocCalls, Stops},
        regions::{DataRegion, ReadOnly},
    },
    sbpf::{self, OP_OR64_REG, OP_XOR64_REG, syscalls::syscall_hash},
    semantics::{Semantics, classify_calls},
    testing::{LDXDW, STXDW, call_to, exit, instr, lddw, memcmp_in_a_loop, mov, syscall},
};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::sync::{Arc, LazyLock};

const CURVE: &str = "observe";

/// Agave's syscalls, as the scan takes them.
static RUNTIME: LazyLock<Semantics> = LazyLock::new(crate::testing::runtime);

/// A syscall call site, as the analysis finds it.
#[derive(Debug)]
struct Site {
    name: String,
    /// Whether a function reachable from the roots reaches it.
    reachable: bool,
    /// The constants r1 holds there (`Analysis::constants_at_call`).
    r1: Option<ConstSet>,
}

/// An executable range analysed with `Snapshots`, as these tests read it.
struct RangeResult {
    snapshots: BTreeMap<usize, FnSnapshots>,
    effects: BTreeMap<usize, Effects>,
    summaries: Summaries,
    /// Every syscall call site, in code order.
    sites: Vec<Site>,
}

/// `code`, whose calls are `calls`, analysed from `roots` with `Snapshots`.
fn analyzed(code: &Code, calls: &Calls, roots: &BTreeSet<usize>) -> RangeResult {
    analyzed_with(code, calls, roots, &RUNTIME)
}

/// As `analyzed`, with `semantics`.
fn analyzed_with(
    code: &Code,
    calls: &Calls,
    roots: &BTreeSet<usize>,
    semantics: &Semantics,
) -> RangeResult {
    let analysis = analyze_range(code, calls, roots, semantics, &|| {
        Snapshots::new(code, calls)
    });
    let syscalls: BTreeMap<usize, &String> = calls
        .iter()
        .filter_map(|(&idx, call)| match call {
            Call::Syscall { name, .. } => Some((idx, name)),
            _ => None,
        })
        .collect();
    let sites = syscalls
        .into_iter()
        .map(|(idx, name)| Site {
            name: name.clone(),
            reachable: analysis.reaches_call(idx),
            r1: analysis.constants_at_call(idx, R1),
        })
        .collect();
    let range = RangeSnapshots::of(code, calls, semantics, &analysis);
    RangeResult {
        snapshots: range.snapshots,
        effects: range.effects,
        summaries: analysis.summaries,
        sites,
    }
}

/// The function entered at 0 in `code`, analysed alone with `Snapshots`, no callee's effects known.
fn function(code: &Code, calls: &Calls) -> FnInfo<RawSnapshots> {
    let observer = Snapshots::new(code, calls);
    analyze_function(
        code,
        calls,
        &Stops::default(),
        0,
        &RUNTIME,
        &|_| None,
        observer,
    )
}

fn run(prog: &[[u8; 8]], root_slots: &[usize]) -> RangeResult {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let roots = root_slots
        .iter()
        .map(|s| code.idx_at_slot(*s as i64).unwrap())
        .collect();
    analyzed(&code, &calls, &roots)
}

fn selectors_of(r: &RangeResult) -> Vec<Option<Vec<i64>>> {
    r.sites
        .iter()
        .filter(|s| s.name == CURVE)
        .map(|s| s.r1.as_ref().map(|x| x.iter().copied().collect()))
        .collect()
}

#[test]
fn straight_line_constant() {
    let r = run(&[mov(1, 1), mov(2, 7), syscall(CURVE), exit()], &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
    assert!(r.sites.iter().all(|s| s.reachable));
}

#[test]
fn branch_merges_both_constants() {
    // 0: if r2 == 0 goto 3; 1: r1 = 1; 2: goto 4; 3: r1 = 0; 4: call curve
    // The last mov in file order is r1 = 0; the old linear sweep reported
    // only {0}. Both paths must be reported.
    let prog = [
        instr(0x15, 2, 0, 2, 0), // jeq r2, 0: target 0 + 1 + 2 = 3
        mov(1, 1),
        instr(sbpf::OP_JA, 0, 0, 1, 0), // target 2 + 1 + 1 = 4
        mov(1, 0),
        syscall(CURVE),
        exit(),
    ];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
}

#[test]
fn value_from_unknown_source_is_unknown() {
    // r1 loaded from memory (ldxdw r1, [r2+0]) -> unknown, not the earlier mov
    let prog = [mov(1, 1), instr(0x79, 1, 2, 0, 0), syscall(CURVE), exit()];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![None]);
}

#[test]
fn selector_through_non_inlined_wrapper() {
    // root: r1 = 1; call W; r1 = 0; call W; exit
    // W (slot 5): call curve(r1); exit
    let prog = [
        mov(1, 1),
        call_to(1, 5),
        mov(1, 0),
        call_to(3, 5),
        exit(),
        syscall(CURVE),
        exit(),
    ];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
    assert!(r.sites[0].reachable);
}

#[test]
fn wrapper_that_is_also_a_root_is_unknown() {
    // Same as above, but W is exported (a root): external callers may pass anything.
    let prog = [
        mov(1, 1),
        call_to(1, 5),
        mov(1, 0),
        call_to(3, 5),
        exit(),
        syscall(CURVE),
        exit(),
    ];
    let r = run(&prog, &[0, 5]);
    assert_eq!(selectors_of(&r), vec![None]);
}

#[test]
fn a_syscall_changes_only_r0() {
    // r1 = 1; call log; call curve: the VM hands log r1 by value, so r1 is still 1.
    let prog = [mov(1, 1), syscall("log"), syscall(CURVE), exit()];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
}

#[test]
fn an_internal_call_keeps_r6_to_r9() {
    // r6 = 1; call f; r1 = r6; call curve: the VM restores r6 on f's exit.
    let prog = [
        mov(6, 1),
        call_to(1, 5),
        instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),
        syscall(CURVE),
        exit(),
        exit(),
    ];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
}

#[test]
fn a_value_passed_in_r6_is_resolved_through_the_caller() {
    // root: r6 = 7; call W; exit. W (slot 3): r1 = r6; call curve.
    let prog = [
        mov(6, 7),
        call_to(1, 3),
        exit(),
        instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),
        syscall(CURVE),
        exit(),
    ];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![Some(vec![7])]);
}

#[test]
fn an_internal_call_may_change_r0_to_r5() {
    // r1 = 1; call f; call curve: f may have changed r1. f (slot 4) only exits.
    let prog = [mov(1, 1), call_to(1, 4), syscall(CURVE), exit(), exit()];
    let r = run(&prog, &[0]);
    assert_eq!(selectors_of(&r), vec![None]);
}

#[test]
fn unreachable_site_is_flagged() {
    // root exits immediately; the curve call after it is never reached
    let prog = [mov(0, 0), exit(), mov(1, 1), syscall(CURVE), exit()];
    let r = run(&prog, &[0]);
    let site = r.sites.iter().find(|s| s.name == CURVE).unwrap();
    assert!(!site.reachable);
    assert_eq!(site.r1, None);
}

#[test]
fn lddw_is_two_slots_and_jump_targets_count_them() {
    // slots 0-1: lddw r3, X; 2: if r2 == 0 goto 4; 3: r1 = 1; 4: r1 = 2; 5: call curve
    let mut lddw = Vec::new();
    lddw.extend_from_slice(&instr(sbpf::OP_LDDW, 3, 0, 0, 5));
    lddw.extend_from_slice(&[0u8; 8]);
    let mut text = lddw;
    for i in [
        instr(0x15, 2, 0, 1, 0),
        mov(1, 1),
        mov(1, 2),
        syscall(CURVE),
        exit(),
    ] {
        text.extend_from_slice(&i);
    }
    let code = Code::decode(&text, 0, 0);
    assert_eq!(code.instrs.len(), 6);
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let r = analyzed(&code, &calls, &BTreeSet::from([0]));
    // jump from slot 2 skips slot 3 and lands on slot 4 (r1 = 2): both paths give 2
    assert_eq!(selectors_of(&r), vec![Some(vec![2])]);
}

#[test]
fn unknown_hash_and_indirect_calls_are_told_apart() {
    let prog = [
        instr(
            sbpf::OP_CALL,
            0,
            0,
            0,
            syscall_hash("future_syscall") as i32,
        ),
        instr(sbpf::OP_CALLX, 0, 2, 0, 0),
        exit(),
    ];
    let code = Code::decode(&prog.concat(), 0, 0);
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let hash = syscall_hash("future_syscall");
    assert_eq!(calls[&0], Call::Unresolved(hash));
    assert_eq!(calls[&1], Call::Indirect);
}

#[test]
fn a_syscall_the_semantics_are_given_is_named_and_does_what_they_say() {
    // call future_syscall, which never returns; then a curve call, not reached.
    let name = "future_syscall";
    let prog = [
        instr(sbpf::OP_CALL, 0, 0, 0, syscall_hash(name) as i32),
        syscall(CURVE),
        exit(),
    ];
    let code = Code::decode(&prog.concat(), 0, 0);
    let semantics = crate::testing::runtime().with_syscall(name, Effects::new());
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    let named = Call::Syscall {
        name: name.into(),
        via_reloc: false,
    };
    assert_eq!(calls[&0], named);
    let observer = || Snapshots::new(&code, &calls);
    let analysis = analyze_range(&code, &calls, &[0].into(), &semantics, &observer);
    assert!(analysis.reaches_call(0));
    assert!(!analysis.reaches_call(1));
}

#[test]
fn the_analysis_stops_after_the_level_it_is_told_to() {
    // The root (0 to 1) calls a function (2 to 3) calling another (4): three levels. Told to stop
    // after the second, it is shown two, the callees first, and stops with what it was told.
    let prog = [
        call_to(0, 2),
        exit(),
        call_to(2, 4),
        exit(),
        exit(), // 4
    ];
    let code = Code::decode(&prog.concat(), 0, 0);
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let observer = || Snapshots::new(&code, &calls);
    let mut shown = Vec::new();
    let mut go_on = |level: &Level<'_, _>| {
        shown.push(level.analysed.len());
        match shown.len() {
            2 => ControlFlow::Break("second"),
            _ => ControlFlow::Continue(()),
        }
    };
    let stopped = analyze_range_while(&code, &calls, &[0].into(), &RUNTIME, &observer, &mut go_on);
    assert_eq!(stopped.break_value(), Some("second"));
    assert_eq!(shown, [1, 1]);
}

/// r1 at a curve call appended after `prog`, with add/sub modelled or not.
fn r1_with(prog: &[[u8; 8]], model_alu: bool) -> Option<Vec<i64>> {
    let mut text: Vec<u8> = prog.concat();
    text.extend_from_slice(&syscall(CURVE));
    text.extend_from_slice(&exit());
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = model_alu;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let r = analyzed(&code, &calls, &BTreeSet::from([0]));
    r.sites[0].r1.as_ref().map(|s| s.iter().copied().collect())
}

/// A typical synthetic address (section 4, offset 0x100): above 32 bits.
const X: i64 = 0x4_0000_0100;

#[test]
fn add_immediate_to_constant() {
    let [a, b] = lddw(1, X);
    let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
    assert_eq!(r1_with(&prog, true), Some(vec![X + 0x20]));
}

#[test]
fn add_immediate_is_sign_extended() {
    let [a, b] = lddw(1, X);
    let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8)];
    assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
}

#[test]
fn sub_immediate_only_where_modelled() {
    let [a, b] = lddw(1, X);
    let prog = [a, b, instr(sbpf::OP_SUB64_IMM, 1, 0, 0, 8)];
    assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
    assert_eq!(r1_with(&prog, false), None);
}

#[test]
fn add_register_gives_pairwise_sums() {
    // r3 is 0 or 32 depending on a branch; then r1 = X + r3.
    let [a, b] = lddw(1, X);
    let prog = [
        a, // slots 0-1: lddw r1, X
        b,
        instr(0x15, 2, 0, 2, 0),               // slot 2: if r2 == 0 goto 5
        mov(3, 32),                            // slot 3
        instr(sbpf::OP_JA, 0, 0, 1, 0),        // slot 4: goto 6
        mov(3, 0),                             // slot 5
        instr(sbpf::OP_ADD64_REG, 1, 3, 0, 0), // slot 6: r1 += r3
    ];
    assert_eq!(r1_with(&prog, true), Some(vec![X, X + 32]));
}

#[test]
fn add_to_parameter_is_unknown() {
    // r1 on entry is a parameter of the root function (Entry(1)), not a constant.
    let prog = [instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
    assert_eq!(r1_with(&prog, true), None);
}

#[test]
fn sbpf_versions_with_v0_alu_semantics() {
    for v in [0, 1, 3, 4] {
        assert!(sbpf::models_alu(v), "e_flags {v}");
    }
    for v in [2, 5, 0x20] {
        assert!(!sbpf::models_alu(v), "e_flags {v}");
    }
}

#[test]
fn sbpf_versions_with_32_bit_jumps() {
    let with: Vec<u32> = (0..6).filter(|&v| sbpf::has_jmp32(v)).collect();
    assert_eq!(with, [3, 4]);
}

/// r1 at the call in a program that reaches it only through a 32-bit jump.
fn r1_behind_jmp32(jmp32: bool) -> Option<Val> {
    let prog = [
        mov(1, 7),
        instr(0x56, 1, 0, 1, 0), // if w1 != 0 goto 3
        exit(),
        syscall(CURVE),
        exit(),
    ];
    let mut code = Code::decode(&prog.concat(), 0, 0);
    code.model_alu = true;
    code.jmp32 = jmp32;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    info.calls.get(&3).map(|c| one(c).regs[R1].clone())
}

#[test]
fn jumps_32_bit_are_followed_where_the_version_has_them() {
    assert_eq!(r1_behind_jmp32(true), Some(consts(7)));
    assert_eq!(r1_behind_jmp32(false), None);
}
#[test]
fn an_unsigned_comparison_of_two_bounded_values_is_signed_in_the_zone() {
    // r2 <= 100 and r1 < r2, unsigned: r1 is at most 99, and the zone has r1 - r2 <= -1, as for a
    // signed comparison, both being no higher than i64::MAX.
    let prog = [
        instr(0x25, 2, 0, 3, 100), // 0: if r2 > 100 goto 4
        instr(0xad, 1, 2, 1, 0),   // 1: if r1 < r2 goto 3
        exit(),
        exit(), // 3
        exit(), // 4
    ];
    let st = one_state(&prog, 3);
    assert_eq!(st.regs[R1].within, Wrapped::from_to(0, 99));
    assert!(st.zone.proves(Var::Entry(R1), Var::Entry(R2), -1));
}

const MEMCMP: &str = "compare";

/// Analyse `prog` with roots at `root_slots`.
fn snaps(prog: &[[u8; 8]], root_slots: &[usize], model_alu: bool) -> (Code, RangeResult) {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = model_alu;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let roots = root_slots
        .iter()
        .map(|s| code.idx_at_slot(*s as i64).unwrap())
        .collect();
    let r = analyzed(&code, &calls, &roots);
    (code, r)
}

fn set(v: &[i64]) -> Option<ConstSet> {
    Some(v.iter().copied().collect())
}

fn at_slot(code: &Code, slot: usize) -> usize {
    code.idx_at_slot(slot as i64).unwrap()
}

#[test]
fn call_records_r1_to_r3() {
    let [a, b] = lddw(2, X);
    // slots 0-1: lddw r2, X; 2: r3 = 32; 3: call compare; 4: exit
    let prog = [a, b, mov(3, 32), syscall(MEMCMP), exit()];
    let (code, r) = snaps(&prog, &[0], true);
    let calls = &r.snapshots[&0].calls;
    // r1 is a parameter of the exported root, so unknown.
    assert_eq!(
        one(&calls[&at_slot(&code, 3)]).regs,
        regs![R2 => set(&[X]), R3 => set(&[32])]
    );
}

#[test]
fn parameter_resolved_through_caller() {
    // root: lddw r1, X; call W; exit.  W (slot 4): r3 = 32; call compare; exit
    let [a, b] = lddw(1, X);
    let prog = [
        a,
        b,
        call_to(2, 4),
        exit(),
        mov(3, 32),
        syscall(MEMCMP),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let w = &r.snapshots[&at_slot(&code, 4)];
    assert_eq!(one(&w.calls[&at_slot(&code, 5)]).regs[R1], set(&[X]));
}

#[test]
fn conditional_jump_operands_immediate_and_register() {
    let [a, b] = lddw(2, X);
    // 0: if r1 == 7 goto 1; 1-2: lddw r2, X; 3: if r1 != r2 goto 4; 4: exit
    let prog = [
        instr(0x15, 1, 0, 0, 7),
        a,
        b,
        instr(0x5d, 1, 2, 0, 0),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let jumps = &r.snapshots[&0].jumps;
    assert_eq!(*one(&jumps[&at_slot(&code, 0)]), [None, set(&[7])]);
    assert_eq!(*one(&jumps[&at_slot(&code, 3)]), [None, set(&[X])]);
}

#[test]
fn xor_operands() {
    let [a, b] = lddw(2, X);
    // 0-1: lddw r2, X; 2: r1 ^= r2; 3: exit
    let prog = [a, b, instr(OP_XOR64_REG, 1, 2, 0, 0), exit()];
    let (code, r) = snaps(&prog, &[0], true);
    assert_eq!(
        *one(&r.snapshots[&0].xors[&at_slot(&code, 2)]),
        [None, set(&[X])]
    );
}

#[test]
fn stores_record_address_value_and_size() {
    let [a, b] = lddw(1, X);
    // 0-1: lddw r1, X; 2: r2 = 5; 3: *(u64 *)(r1 + 8) = r2; 4: *(u32 *)(r1 + 0) = 9; 5: exit
    let prog = [
        a,
        b,
        mov(2, 5),
        instr(0x7b, 1, 2, 8, 0),
        instr(0x62, 1, 0, 0, 9),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let stores = &r.snapshots[&0].stores;
    assert_eq!(
        *one(&stores[&at_slot(&code, 3)]),
        Store {
            addr: set(&[X + 8]),
            value: set(&[5]),
            size: 8,
            place: None,
        }
    );
    assert_eq!(
        *one(&stores[&at_slot(&code, 4)]),
        Store {
            addr: set(&[X]),
            value: set(&[9]),
            size: 4,
            place: None,
        }
    );
}

#[test]
fn stores_and_xors_not_recorded_where_encodings_differ() {
    let [a, b] = lddw(1, X);
    let prog = [
        a,
        b,
        instr(0x7b, 1, 2, 8, 0),
        instr(OP_XOR64_REG, 1, 2, 0, 0),
        instr(0x15, 1, 0, 0, 7),
        exit(),
    ];
    let (_, r) = snaps(&prog, &[0], false);
    let s = &r.snapshots[&0];
    assert!(s.stores.is_empty() && s.xors.is_empty());
    assert_eq!(s.jumps.len(), 1, "jumps are still recorded");
}

#[test]
fn unreachable_function_has_no_snapshots() {
    // root exits at once; slots 2-4 are never reached
    let prog = [mov(0, 0), exit(), mov(3, 32), syscall(MEMCMP), exit()];
    let (_, r) = snaps(&prog, &[0], true);
    assert_eq!(r.snapshots.keys().copied().collect::<Vec<_>>(), vec![0]);
    assert!(r.snapshots[&0].calls.is_empty());
}

// --- lddw values, load addresses, unresolved call arguments ---

#[test]
fn lddw_values_and_load_addresses() {
    let [a, b] = lddw(1, X);
    // 0-1: lddw r1, X; 2: r1 += 0x20; 3: r2 = *(u64 *)(r1 + 8); 4: exit
    let prog = [
        a,
        b,
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20),
        instr(0x79, 2, 1, 8, 0),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let s = &r.snapshots[&0];
    assert_eq!(s.lddws, BTreeMap::from([(at_slot(&code, 0), X)]));
    assert_eq!(*one(&s.mem_loads[&at_slot(&code, 3)]), set(&[X + 0x28]));
}

#[test]
fn raw_call_arguments_keep_entry_values() {
    // W (slot 4) forwards its own r1..r3 to compare after saving r2 in r8
    // and putting it back, as the toolchain's memcmp does.
    // root: lddw r2, X; r3 = 32; call W; exit
    let [a, b] = lddw(2, X);
    let prog = [
        a,
        b,                                     // slots 0-1
        mov(3, 32),                            // 2
        call_to(3, 5),                         // 3
        exit(),                                // 4
        instr(sbpf::OP_MOV64_REG, 8, 2, 0, 0), // 5: r8 = r2
        mov(2, 0),                             // 6: r2 clobbered
        instr(sbpf::OP_MOV64_REG, 2, 8, 0, 0), // 7: r2 = r8
        syscall(MEMCMP),                       // 8
        exit(),                                // 9
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let w = &r.snapshots[&at_slot(&code, 5)];
    assert_eq!(
        one(&w.calls[&at_slot(&code, 8)]).raw.regs,
        on_entry().with(R8, Val::Entry(R2, Pointers::NONE, Offset::at(0)))
    );
    // Resolved through the caller, r2 and r3 are the constants it passed.
    let site = &one(&w.calls[&at_slot(&code, 8)]).regs;
    assert_eq!([&site[R2], &site[R3]], [&set(&[X]), &set(&[32])]);
    // The caller's own call to W carries the values the rules read.
    let site = &one(&r.snapshots[&0].calls[&at_slot(&code, 3)]).regs;
    assert_eq!([&site[R2], &site[R3]], [&set(&[X]), &set(&[32])]);
}

#[test]
fn rearranged_argument_is_not_an_entry_value() {
    // W changes r2 before the syscall: r2 = r2 + 8. No longer Entry(2).
    let prog = [
        call_to(0, 2),                         // 0: call W
        exit(),                                // 1
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8), // 2: r2 += 8
        syscall(MEMCMP),                       // 3
        exit(),                                // 4
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let w = &r.snapshots[&at_slot(&code, 2)];
    assert_eq!(
        one(&w.calls[&at_slot(&code, 3)]).raw.regs,
        on_entry().with(R2, Val::Entry(R2, Pointers::NONE, Offset::at(8)))
    );
}

/// Every register but r10 holding its value on entry.
fn on_entry() -> Regs<Val> {
    let mut regs = Regs::default();
    for r in Reg::inputs() {
        regs[r] = Val::Entry(r, Pointers::NONE, Offset::at(0));
    }
    regs
}

/// The raw values of `reg` at the call that ends `prog`, analysed as one function: one per
/// state reaching the call.
fn raw_states_before_last(prog: &[[u8; 8]], reg: Reg) -> Vec<Val> {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    let last = code.instrs.len() - 1;
    info.calls[&last]
        .iter()
        .map(|c| c.regs[reg].clone())
        .collect()
}

/// The raw value of `reg` at the call that ends `prog`, where one state reaches it.
fn raw_before_last(prog: &[[u8; 8]], reg: Reg) -> Val {
    match &raw_states_before_last(prog, reg)[..] {
        [v] => v.clone(),
        vs => panic!("one state expected: {vs:?}"),
    }
}

#[test]
fn frame_pointer_gives_stack_addresses() {
    let prog = [
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
        mov(4, 16),
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_REG, 2, 4, 0, 0),
        syscall(CURVE),
    ];
    assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::at(-64)));
    assert_eq!(raw_before_last(&prog, R2), Val::Stack(Offset::at(16)));
}

#[test]
fn moving_the_frame_pointer_moves_stack_addresses() {
    let prog = [
        instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        syscall(CURVE),
    ];
    assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::at(-32)));
}

#[test]
fn unmodelled_frame_pointer_move_loses_stack_addresses() {
    let prog = [
        instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        syscall(CURVE),
    ];
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = false;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    assert_eq!(one(&info.calls[&2]).regs[R1], Val::Unknown);
}

#[test]
fn different_stack_addresses_stay_apart_on_their_paths() {
    let prog = [
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
        instr(0x15, 2, 0, 1, 0),                // 1: if r2 == 0 goto 3
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8), // 2
        syscall(CURVE),                         // 3
    ];
    let mut r1 = raw_states_before_last(&prog, R1);
    r1.sort_by_key(|v| v.stack_at());
    assert_eq!(r1, [Val::Stack(Offset::at(-8)), Val::Stack(Offset::ZERO)]);
}

#[test]
fn stores_to_the_stack_record_stack_addresses() {
    let prog = [
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -32),
        instr(0x7b, 10, 2, -48, 0), // stxdw [r10 - 48], r2
        exit(),
    ];
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    assert_eq!(
        *one(&info.facts.stores[&2]),
        (Val::Stack(Offset::at(-48)), Val::Stack(Offset::at(-32)), 8)
    );
}

#[test]
fn stack_addresses_are_not_constants() {
    let prog = [
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        syscall(CURVE),
        exit(),
    ];
    assert_eq!(selectors_of(&run(&prog, &[0])), vec![None]);
}

#[test]
fn values_loaded_from_places_are_stored_as_loaded() {
    let prog = [
        instr(0x71, 1, 10, -72, 0), // r1 = *(u8 *)(r10 - 72): the frame
        instr(0x73, 10, 1, -15, 0), // *(u8 *)(r10 - 15) = r1
        instr(0x71, 2, 3, 4, 0),    // r2 = *(u8 *)(r3 + 4): memory an argument points to
        instr(0x73, 10, 2, -14, 0), // *(u8 *)(r10 - 14) = r2
        instr(0x27, 0, 0, 0, 3),    // r0 *= 3: not modelled, so unknown
        instr(0x71, 4, 0, 0, 0),    // r4 = *(u8 *)(r0 + 0)
        instr(0x73, 10, 4, -13, 0), // *(u8 *)(r10 - 13) = r4
        exit(),
    ];
    let mut code = Code::decode(&prog.concat(), 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let stores = function(&code, &calls).facts.stores;
    assert_eq!(
        *one(&stores[&1]),
        (
            Val::Stack(Offset::at(-15)),
            Val::Loaded(Place::Frame(Offset::at(-72)), 1),
            1
        )
    );
    assert_eq!(
        *one(&stores[&3]),
        (
            Val::Stack(Offset::at(-14)),
            Val::Loaded(Place::arg(R3, Offset::at(4)), 1),
            1
        )
    );
    assert_eq!(
        *one(&stores[&6]),
        (Val::Stack(Offset::at(-13)), Val::Unknown, 1)
    );
}

#[test]
fn stores_take_register_or_immediate_by_class() {
    let prog = [
        mov(1, 7),
        instr(0x63, 10, 1, -8, 0),  // stxw [r10 - 8], r1
        instr(0x73, 10, 1, -9, 0),  // stxb [r10 - 9], r1
        instr(0x6a, 10, 0, -12, 5), // sth  [r10 - 12], 5
        instr(0x7a, 10, 0, -24, 6), // stdw [r10 - 24], 6
        exit(),
    ];
    let mut code = Code::decode(&prog.concat(), 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let stores = function(&code, &calls).facts.stores;
    let values: Vec<Val> = (1..=4).map(|i| one(&stores[&i]).1.clone()).collect();
    assert_eq!(values, [consts(7), consts(7), consts(5), consts(6)]);
}

/// r1..r3 at the call that ends `prog`, and the stack slots recorded there.
fn at_last_call(prog: &[[u8; 8]]) -> (Regs<Val>, Slots) {
    let mut code = Code::decode(&prog.concat(), 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    let last = code.instrs.len() - 1;
    let call = one(&info.calls[&last]).clone();
    let slots = call.slots().collect();
    (call.regs, slots)
}

#[test]
fn slots_behind_a_recorded_pointer_are_recorded() {
    // *(r10 - 64) = 7; *(r10 - 8) = r10 - 64; r2 = r10 - 8; call: r2 is a pointer to a
    // pointer, and the slot it reaches is recorded too.
    let (regs, slots) = at_last_call(&[
        mov(1, 7),
        instr(STXDW, 10, 1, -64, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
        instr(STXDW, 10, 1, -8, 0),
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -8),
        mov(1, 0),
        syscall(CURVE),
    ]);
    assert_eq!(regs[R2], Val::Stack(Offset::at(-8)));
    assert_eq!(slots[&-8], Val::Stack(Offset::at(-64)));
    assert_eq!(slots[&-64], consts(7));
}

#[test]
fn a_spilled_register_reloads_as_its_value() {
    let (regs, _) = at_last_call(&[
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
        instr(STXDW, 10, 1, -8, 0), // spill r1 = r10 - 64
        mov(1, 0),
        instr(LDXDW, 2, 10, -8, 0), // reload into r2
        syscall(CURVE),
    ]);
    assert_eq!(regs[R2], Val::Stack(Offset::at(-64)));
}

#[test]
fn a_narrower_store_forgets_the_slot_it_overlaps() {
    let (regs, _) = at_last_call(&[
        mov(1, 7),
        instr(STXDW, 10, 1, -8, 0),
        instr(0x72, 10, 0, -5, 9), // stb [r10 - 5], 9: inside the slot at -8
        instr(LDXDW, 2, 10, -8, 0),
        syscall(CURVE),
    ]);
    assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-8)), 8));
}

#[test]
fn a_slot_known_on_one_path_only_is_not_known_after_they_meet() {
    let (regs, _) = at_last_call(&[
        mov(1, 7),                  // 0
        instr(0x45, 3, 0, 1, 1),    // 1: if r3 & 1 goto 3, bounding nothing
        instr(STXDW, 10, 1, -8, 0), // 2
        instr(LDXDW, 2, 10, -8, 0), // 3
        syscall(CURVE),             // 4
    ]);
    assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-8)), 8));
}

#[test]
fn a_hash_forgets_only_its_output() {
    // Slots at -64 and -24, then hash writing 32 bytes at r10 - 40: the slot at -24 is
    // inside the output, the one at -64 is not.
    let prog = [
        mov(1, 7),
        instr(STXDW, 10, 1, -64, 0),
        instr(STXDW, 10, 1, -24, 0),
        instr(sbpf::OP_MOV64_REG, 3, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -40),
        syscall("hash"),
        instr(LDXDW, 1, 10, -64, 0),
        instr(LDXDW, 2, 10, -24, 0),
        syscall(CURVE),
    ];
    let (regs, _) = at_last_call(&prog);
    assert_eq!(regs[R1], consts(7));
    assert_eq!(regs[R2], Val::Loaded(Place::Frame(Offset::at(-24)), 8));
}

#[test]
fn a_call_with_unknown_writes_forgets_the_stack_it_is_passed() {
    // r1 = r10 - 32 is passed to a callee with no summary: the slot at -16 (above it) may be
    // written, the one at -48 (below it) may not.
    let prog = [
        mov(2, 7),
        instr(STXDW, 10, 2, -48, 0),
        instr(STXDW, 10, 2, -16, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
        call_to(5, 9),
        instr(LDXDW, 1, 10, -48, 0),
        instr(LDXDW, 2, 10, -16, 0),
        syscall(CURVE),
        exit(),
    ];
    let mut code = Code::decode(&prog.concat(), 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let info = function(&code, &calls);
    let site = &one(&info.calls[&8]).regs;
    assert_eq!(
        [&site[R1], &site[R2]],
        [&consts(7), &Val::Loaded(Place::Frame(Offset::at(-16)), 8)]
    );
}

/// r2 at the curve call in: spill 7 at r10 - 16; call `callee` (at slot 12) with r1 = r10 - 72,
/// r2 = r10 - 200, r3 = `len`; reload r2 from r10 - 16. With the summaries.
fn spill_across(len: i32, callee: &[[u8; 8]]) -> (Val, RangeResult) {
    let mut prog = vec![
        mov(6, 7),
        instr(STXDW, 10, 6, -16, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -72),
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -200),
        mov(3, len),
        call_to(7, 12),
        instr(LDXDW, 2, 10, -16, 0),
        mov(1, 0),
        syscall(CURVE),
        exit(),
    ];
    prog.extend_from_slice(callee);
    let (_, r) = snaps(&prog, &[0], true);
    (one(&r.snapshots[&0].calls[&10]).raw[R2].clone(), r)
}

fn memcpy_wrapper() -> [[u8; 8]; 2] {
    [syscall("copy"), exit()]
}

/// What a function that never sets r0 returns with: r0 as it was given (`Word::given`), and memory
/// holding `store`.
fn leaving_r0(store: PartialStore) -> Outcome {
    Outcome {
        yields: Some(Contents::Word(Word::given(R0, 0))),
        store,
    }
}

/// The effects of a function writing `len` bytes from `offset` in r1's memory, returning with
/// the partial store of `runs`, and nothing known of what it yields.
fn writes_r1<const N: usize>(offset: i64, len: Len, runs: [(ArgMemory, Contents); N]) -> Effects {
    let m = ArgMemory {
        reg: R1,
        pointers: Pointers::NONE,
        offset: Offset::at(offset),
        len,
    };
    [
        Effect::from(MayEffect::Writes(Memory::Arg(m))),
        Effect::from(MustEffect::Returns(Returns::Always(Outcome::holding(
            runs.into_iter().collect(),
        )))),
    ]
    .into()
}

/// `v` in the 8 bytes `offset` bytes into `reg`'s memory.
fn constant(reg: Reg, offset: i64, v: i64) -> (ArgMemory, Contents) {
    (
        ArgMemory::word(reg, Pointers::NONE, offset),
        Contents::Constant {
            width: 8,
            values: [v].into(),
        },
    )
}

/// What a function with `effects` yields at every return, whatever the result.
fn yielded(effects: &Effects) -> Option<Contents> {
    effects.must().returns()?.always().yields
}

/// The partial store a function with `effects` returns with.
fn returned_store(effects: &Effects) -> &PartialStore {
    match effects.must().returns() {
        Some(Returns::Always(outcome)) => &outcome.store,
        returns => panic!("returning alike at every exit expected: {returns:?}"),
    }
}

#[test]
fn a_copy_ending_below_a_slot_keeps_it() {
    // 56 bytes from r10 - 72 end at r10 - 16, where the spill starts.
    let (r2, r) = spill_across(56, &memcpy_wrapper());
    assert_eq!(r2, consts(7));
    // The wrapper returns with r1's memory over r3 bytes holding what r2's held.
    let copied = (r1_over_r3(), Contents::CopyOf(start(R2, 0)));
    assert_eq!(r.summaries[&12], writes_r1(0, Len::Reg(R3), [copied]));
}

#[test]
fn a_copy_over_a_slot_sets_it_to_what_was_copied() {
    // 64 bytes from r10 - 200 to r10 - 72: the spill at r10 - 16 now holds what r10 - 144 did.
    let (r2, _) = spill_across(64, &memcpy_wrapper());
    assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-144)), 8));
}

/// r1's memory over r3 bytes.
fn r1_over_r3() -> ArgMemory {
    ArgMemory {
        len: Len::Reg(R3),
        ..ArgMemory::word(R1, Pointers::NONE, 0)
    }
}

/// `offset` bytes into `reg`'s memory.
fn start(reg: Reg, offset: i64) -> ArgStart {
    ArgStart {
        reg,
        pointers: Pointers::NONE,
        offset,
    }
}

/// The value r2 holds at the curve call at instruction `prog.len() + 1`, after `prog`, in a
/// function given its registers.
fn r2_after(prog: &[[u8; 8]]) -> Val {
    let mut prog = prog.to_vec();
    let curve = prog.len() + 1;
    prog.extend([mov(1, 0), syscall(CURVE), exit()]);
    let (_, r) = snaps(&prog, &[0], true);
    one(&r.snapshots[&0].calls[&curve]).raw[R2].clone()
}

#[test]
fn a_load_reads_what_the_function_wrote_to_memory_it_is_given() {
    // *r1 = 5, then r2 = *r1.
    let wrote = [
        mov(6, 5),
        instr(STXDW, 1, 6, 0, 0),
        instr(LDXDW, 2, 1, 0, 0),
    ];
    assert_eq!(r2_after(&wrote), consts(5));
    // *(r1 + 8) = *r2, then r2 = *(r1 + 8): what r2's memory held.
    let copied = [
        instr(LDXDW, 6, 2, 0, 0),
        instr(STXDW, 1, 6, 8, 0),
        instr(LDXDW, 2, 1, 8, 0),
    ];
    assert_eq!(r2_after(&copied), loaded_arg(R2, 0));
    // A byte written into the 5 in between: the word is no longer known.
    let overwritten = [
        mov(6, 5),
        instr(STXDW, 1, 6, 0, 0),
        instr(0x72, 1, 0, 3, 0),
        instr(LDXDW, 2, 1, 0, 0),
    ];
    assert_eq!(r2_after(&overwritten), loaded_arg(R1, 0));
}

#[test]
fn a_wrapper_given_the_length_returns_with_its_callees_copy() {
    // The callee at 12 calls the memcpy wrapper at 14 with its own r1, r2 and r3.
    let (_, r) = spill_across(0, &[call_to(12, 14), exit(), syscall("copy"), exit()]);
    let copied = PartialStore::unit(r1_over_r3(), Contents::CopyOf(start(R2, 0)));
    assert_eq!(returned_store(&r.summaries[&12]), &copied);
}

#[test]
fn a_copy_from_the_frame_returns_with_what_the_frame_held() {
    // The callee at 12: 7 at r10 - 8, copied 8 bytes to r1.
    let (_, r) = spill_across(
        0,
        &[
            mov(6, 7),
            instr(STXDW, 10, 6, -8, 0),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -8),
            mov(3, 8),
            syscall("copy"),
            exit(),
        ],
    );
    let held = PartialStore::from_iter([constant(R1, 0, 7)]);
    assert_eq!(returned_store(&r.summaries[&12]), &held);
}

#[test]
fn a_copy_of_memory_written_first_takes_what_was_written() {
    // The callee at 12: *r2 = 5, then 8 bytes copied from r2 to r1.
    let (_, r) = spill_across(
        0,
        &[instr(0x7a, 2, 0, 0, 5), mov(3, 8), syscall("copy"), exit()],
    );
    let held = PartialStore::from_iter([constant(R1, 0, 5)]);
    assert_eq!(returned_store(&r.summaries[&12]), &held);
}

#[test]
fn a_callee_writing_at_an_index_not_known_forgets_only_from_where_it_is_given() {
    // 7 spilled at r10 - 200, below r1 = r10 - 72; the callee at 9 writes at r1 + 8 * r2.
    let prog = [
        mov(6, 7),
        instr(STXDW, 10, 6, -200, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -72),
        call_to(4, 9),
        instr(LDXDW, 2, 10, -200, 0),
        mov(1, 0),
        syscall(CURVE),
        exit(),
        instr(0x27, 2, 0, 0, 8),
        instr(sbpf::OP_ADD64_REG, 1, 2, 0, 0),
        instr(0x7a, 1, 0, 0, 1),
        exit(),
    ];
    let (_, r) = snaps(&prog, &[0], true);
    let written =
        |e: &MayEffect| matches!(e, MayEffect::Writes(Memory::Arg(m)) if m.offset.lo().is_none());
    assert!(r.summaries[&9].may().any(written));
    assert_eq!(one(&r.snapshots[&0].calls[&7]).raw[R2], consts(7));
}

#[test]
fn a_callee_writing_through_a_loaded_pointer_forgets_it() {
    // r1 = *r1; *r1 = 1: the pointer read could be into the caller's frame anywhere above r1.
    // The callee writes, and returns with, the 8 bytes behind the pointer r1 points to.
    let (r2, r) = spill_across(
        0,
        &[instr(LDXDW, 1, 1, 0, 0), instr(0x7a, 1, 0, 0, 1), exit()],
    );
    assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-16)), 8));
    let behind = ArgMemory::word(R1, Pointers::at(0), 0);
    let returned = PartialStore::unit(
        behind,
        Contents::Constant {
            width: 8,
            values: [1].into(),
        },
    );
    let expected = [
        Effect::from(MayEffect::Writes(Memory::Arg(behind))),
        Effect::from(MustEffect::Returns(Returns::Always(leaving_r0(returned)))),
    ];
    assert_eq!(r.summaries[&12], expected.into());
}

#[test]
fn a_callee_writing_through_a_pointer_the_caller_holds_forgets_only_where_it_points() {
    // The caller keeps r10 - 120 at r10 - 72 and passes r1 = r10 - 72; the callee writes 1 behind
    // the pointer r1 points to. That is the caller's slot at -120, which then holds 1; the 7
    // spilled at -16, above r1 but not where the pointer leads, stays.
    let prog = [
        mov(6, 7),
        instr(STXDW, 10, 6, -16, 0),
        instr(sbpf::OP_MOV64_REG, 3, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -120),
        instr(STXDW, 10, 3, -72, 0),
        instr(STXDW, 10, 6, -120, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -72),
        call_to(8, 15),
        instr(LDXDW, 2, 10, -16, 0),
        instr(LDXDW, 3, 10, -120, 0),
        mov(1, 0),
        syscall(CURVE),
        exit(),
        exit(),
        instr(LDXDW, 1, 1, 0, 0),
        instr(0x7a, 1, 0, 0, 1),
        exit(),
    ];
    let (_, r) = snaps(&prog, &[0], true);
    let at = one(&r.snapshots[&0].calls[&12]);
    assert_eq!(at.raw[R2], consts(7));
    assert_eq!(at.raw[R3], consts(1));
}

#[test]
fn a_callee_writes_through_its_callees() {
    // The callee stores 8 bytes at r1 + 8, and passes r1 + 16 to a memcpy wrapper with
    // r3 = 8: two 8-byte writes, joined, at 8..24 from r1.
    let (_, r) = spill_across(
        0,
        &[
            instr(0x7a, 1, 0, 8, 1),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 16),
            mov(3, 8),
            call_to(15, 17),
            exit(),
            syscall("copy"),
            exit(),
        ],
    );
    // On the only path, the stored 1 at r1 + 8, and what r2's first 8 bytes held at r1 + 16.
    let copied = (
        ArgMemory::word(R1, Pointers::NONE, 16),
        Contents::CopyOf(start(R2, 0)),
    );
    assert_eq!(
        r.summaries[&12],
        writes_r1(8, Len::Fixed(16), [constant(R1, 8, 1), copied])
    );
}

#[test]
fn a_function_ending_in_a_call_that_never_returns_stops_there() {
    // f at 0: r1 = 5; call p, which panics. h at 2, right after: the curve call, then exit.
    let prog = [
        mov(1, 5),
        call_to(1, 5),
        syscall(CURVE),
        exit(),
        exit(),
        syscall("panic"),
    ];
    let (_, r) = snaps(&prog, &[0, 2], true);
    // The curve call is h's alone: f does not run on into it.
    assert!(r.snapshots[&0].calls.keys().all(|&site| site != 2));
    assert!(r.snapshots[&2].calls.contains_key(&2));
}

#[test]
fn a_cycle_settles_on_the_writes_of_its_members() {
    // f at 12: *r1 = 1; unless r2 == 0, call g. g at 16: *(r1 + 8) = 2; unless r2 == 0, call
    // f. Both write 0..16 from r1.
    let (_, r) = spill_across(
        0,
        &[
            instr(0x7a, 1, 0, 0, 1),
            instr(0x15, 2, 0, 1, 0),
            call_to(14, 16),
            exit(),
            instr(0x7a, 1, 0, 8, 2),
            instr(0x15, 2, 0, 1, 0),
            call_to(18, 12),
            exit(),
        ],
    );
    // Neither constant is left on every exit: where r2 == 0 each returns with only its own,
    // and the other may write over it.
    let both = writes_r1(0, Len::Fixed(16), []);
    assert_eq!(r.summaries[&12], both);
    assert_eq!(r.summaries[&16], both);
}

/// The secp256k1 program ID's first and last 8 bytes, as little-endian words.
const KEY_FIRST: i64 = 0xf0cc50f020fcc604_u64 as i64;

const KEY_LAST: i64 = 0x2012e83028;

/// A caller giving `getter` (at slot 7) r1 = r10 - 32, then reading the first 8 bytes back
/// into r2 for a curve call at instruction 5.
fn returned_through_r1(getter: &[[u8; 8]]) -> (Code, RangeResult) {
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
        call_to(2, 7),
        instr(LDXDW, 2, 10, -32, 0),
        mov(1, 0),
        syscall(CURVE),
        exit(),
    ];
    prog.extend_from_slice(getter);
    snaps(&prog, &[0], true)
}

#[test]
fn a_key_returned_through_a_pointer_is_on_the_callers_stack() {
    // As `fn id() -> Pubkey`: the key's words stored at *r1 from lddws (two of four here).
    let [a, b] = lddw(2, KEY_LAST);
    let [c, d] = lddw(2, KEY_FIRST);
    let getter = [
        a,
        b,
        instr(STXDW, 1, 2, 0x18, 0),
        c,
        d,
        instr(STXDW, 1, 2, 0, 0),
        exit(),
    ];
    let (code, r) = returned_through_r1(&getter);
    let store = PartialStore::from_iter([constant(R1, 0, KEY_FIRST), constant(R1, 0x18, KEY_LAST)]);
    assert_eq!(returned_store(&r.summaries[&at_slot(&code, 7)]), &store);
    assert_eq!(one(&r.snapshots[&0].calls[&5]).raw[R2], consts(KEY_FIRST));
}

#[test]
fn a_value_held_on_one_path_only_is_held_only_where_the_result_says() {
    // if r3 == 0 skip the store; *r1 = 5; exit.
    let getter = [instr(0x15, 3, 0, 1, 0), instr(0x7a, 1, 0, 0, 5), exit()];
    let (code, r) = returned_through_r1(&getter);
    let getter = &r.summaries[&at_slot(&code, 7)];
    let writes = getter.may().filter(|e| matches!(e, MayEffect::Writes(_)));
    assert_eq!(writes.count(), 1);
    // At every return the word is 5 or what it held: neither alone.
    let five_or_kept = Word {
        kept: true,
        bounds: Wrapped::ALL,
        ..Word::numbers(Wrapped::from_to(5, 5))
    };
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let always = getter.must().returns().expect("returns").always();
    assert_eq!(
        always.store,
        PartialStore::unit(word, Contents::Word(five_or_kept))
    );
    // The word tells the returns apart: the caller holds 5 only where the result is 5, as on a
    // jump's edge, and elsewhere what the slot held.
    let states = &r.snapshots[&0].calls[&5];
    assert_eq!(states.len(), 2);
    assert_eq!(
        states.iter().filter(|at| at.raw[R2] == consts(5)).count(),
        1
    );
}

#[test]
fn a_word_written_on_some_paths_is_it_or_what_the_caller_held() {
    // The caller keeps one heap address at r10 - 16 and passes r1 = r10 - 16, r2 another; the
    // callee, unless r4 is 0, stores r2 at *r1, as a vector growing stores its new buffer. After
    // the call the slot holds one of the two, not anything at all.
    let [a, b] = lddw(3, 0x3_0000_0100);
    let [c, d] = lddw(2, 0x3_0000_0200);
    let prog = [
        a,
        b,
        instr(STXDW, 10, 3, -16, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -16),
        c,
        d,
        call_to(7, 13),
        instr(LDXDW, 2, 10, -16, 0),
        mov(1, 0),
        syscall(CURVE),
        exit(),
        exit(),
        instr(0x15, 4, 0, 1, 0),
        instr(STXDW, 1, 2, 0, 0),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let at = one(&r.snapshots[&0].calls[&at_slot(&code, 10)]);
    assert_eq!(
        at.raw[R2],
        Val::Within(Wrapped::from_to(0x3_0000_0100, 0x3_0000_0200))
    );
}

/// Five paths, by r6 to r9, each setting r0 to one of `sources`, a register plus an immediate,
/// and then `last`: more paths than states are kept apart, so two are joined before `last`.
fn five_paths(sources: [(u8, i32); 5], last: [[u8; 8]; 2]) -> Vec<[u8; 8]> {
    let set = |(reg, k): (u8, i32)| {
        [
            instr(sbpf::OP_MOV64_REG, 0, reg, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 0, 0, 0, k),
        ]
    };
    // Each path: a branch to the next (but the last), two instructions, a jump to `last`.
    let mut prog = Vec::new();
    for (n, &source) in sources.iter().enumerate() {
        let start = 4 * n;
        if n < 4 {
            prog.push(instr(0x15, 6 + n as u8, 0, 3, 0));
        }
        prog.extend(set(source));
        let to_last = 4 * 4 + 2;
        let at = prog.len();
        if n < 4 {
            prog.push(instr(0x05, 0, 0, (to_last - at - 1) as i16, 0));
        }
        debug_assert!(prog.len() <= start + 4);
    }
    prog.extend(last);
    prog
}

/// Five paths, by r6 to r9, each setting r5 to 1 to 5, then a syscall, which leaves r5 be; then,
/// where `tested`, a jump on r5. The states at the call, by r5's constants.
fn flags_at_call(tested: bool) -> Vec<Option<ConstSet>> {
    let mut prog = Vec::new();
    for n in 0..5 {
        if n < 4 {
            prog.push(instr(0x15, 6 + n as u8, 0, 2, 0));
        }
        prog.push(mov(5, n + 1));
        if n < 4 {
            let at = prog.len();
            prog.push(instr(0x05, 0, 0, (4 * 3 + 1 - at - 1) as i16, 0));
        }
    }
    prog.push(syscall(CURVE));
    if tested {
        prog.push(instr(0x15, 5, 0, 0, 3));
    }
    prog.push(exit());
    let (code, r) = snaps(&prog, &[0], true);
    let site = code
        .instrs
        .iter()
        .position(|i| i.opc == sbpf::OP_CALL)
        .unwrap();
    let mut flags: Vec<Option<ConstSet>> = r.snapshots[&0].calls[&site]
        .iter()
        .map(|c| match &c.raw[R5] {
            Val::Consts(set) => Some(set.clone()),
            _ => None,
        })
        .collect();
    flags.sort();
    flags
}

#[test]
fn paths_a_later_test_tells_apart_are_kept_apart() {
    // r5 is 1 to 5 by the path. A jump after the call tests r5, so each path's state reaches the
    // call apart; with no such jump, past the states a block keeps, some are joined.
    let each = |k: i64| Some(ConstSet::from([k]));
    assert_eq!(
        flags_at_call(true),
        [each(1), each(2), each(3), each(4), each(5)]
    );
    assert!(flags_at_call(false).len() < 5);
}

#[test]
fn a_word_one_of_several_arguments_is_one_of_them() {
    // r0 = one of r1, r2, r3, r4 and r1 + 8 by the path; *r5 = r0. The paths joined have no
    // identity in common, but the word stored is one of the registers as given.
    let prog = five_paths(
        [(1, 0), (2, 0), (3, 0), (4, 0), (1, 8)],
        [instr(STXDW, 5, 0, 0, 0), exit()],
    );
    let (_, r) = snaps(&prog, &[0], true);
    let store = &r.summaries[&0]
        .must()
        .returns()
        .expect("returns")
        .always()
        .store;
    let given = [(R1, 0), (R2, 0), (R3, 0), (R4, 0), (R1, 8)].map(|(r, k)| Word::given(r, k));
    let one_of = given
        .iter()
        .skip(1)
        .fold(given[0].clone(), |w, g| w.either(g).unwrap());
    assert_eq!(
        *store,
        PartialStore::unit(
            ArgMemory::word(R5, Pointers::NONE, 0),
            Contents::Word(one_of)
        )
    );
}

#[test]
fn a_store_through_one_of_several_addresses_writes_each_and_no_other() {
    // r0 = one of r10 - 16, r2, r10 - 32, r2 + 8, r10 - 48 by the path; *r0 = 5: a write into the
    // frame, which callers do not see, or into r2's memory; not memory not told apart.
    let prog = five_paths(
        [(10, -16), (2, 0), (10, -32), (2, 8), (10, -48)],
        [instr(0x7a, 0, 0, 0, 5), exit()],
    );
    let (_, r) = snaps(&prog, &[0], true);
    let written: Vec<&MayEffect> = r.summaries[&0]
        .may()
        .filter(|e| e.written().is_some())
        .collect();
    let r2 = ArgMemory {
        len: Len::Fixed(16),
        ..ArgMemory::word(R2, Pointers::NONE, 0)
    };
    assert_eq!(written, [&MayEffect::Writes(Memory::Arg(r2))]);
}

#[test]
fn constants_held_on_different_paths_are_a_case_each() {
    // if r3 == 0 { *r1 = 5 } else { *r1 = 6 }: two IDs, say, by a flag. The word written tells
    // the exits apart, and the caller reads back each in a state of its own.
    let getter = [
        instr(0x15, 3, 0, 2, 0),
        instr(0x7a, 1, 0, 0, 6),
        exit(),
        instr(0x7a, 1, 0, 0, 5),
        exit(),
    ];
    let (code, r) = returned_through_r1(&getter);
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let holding = |v: i64| {
        PartialStore::unit(
            word,
            Contents::Constant {
                width: 8,
                values: [v].into(),
            },
        )
    };
    let returns = Returns::By {
        result: ResultAt::Memory(word),
        cases: [(5, leaving_r0(holding(5))), (6, leaving_r0(holding(6)))].into(),
        otherwise: None,
    };
    let getter = &r.summaries[&at_slot(&code, 7)];
    assert_eq!(getter.must().returns(), Some(&returns));
    let held: Vec<Val> = r.snapshots[&0].calls[&5]
        .iter()
        .map(|c| c.raw[R2].clone())
        .collect();
    assert_eq!(held, [Val::Consts([5].into()), Val::Consts([6].into())]);
}

#[test]
fn a_wrapper_returns_with_what_its_callee_returns_with() {
    // The getter at 7 calls the one at 9 with its own r1: *r1 = 5.
    let getter = [call_to(7, 9), exit(), instr(0x7a, 1, 0, 0, 5), exit()];
    let (code, r) = returned_through_r1(&getter);
    assert_eq!(
        returned_store(&r.summaries[&at_slot(&code, 7)]),
        &PartialStore::from_iter([constant(R1, 0, 5)])
    );
    assert_eq!(one(&r.snapshots[&0].calls[&5]).raw[R2], consts(5));
}

#[test]
fn a_store_through_another_argument_forgets_what_was_held() {
    // *r1 = 5; *r2 = 6: r2 may point into r1's memory, so only the 6 is known to be left.
    let getter = [instr(0x7a, 1, 0, 0, 5), instr(0x7a, 2, 0, 0, 6), exit()];
    let (code, r) = returned_through_r1(&getter);
    assert_eq!(
        returned_store(&r.summaries[&at_slot(&code, 7)]),
        &PartialStore::from_iter([constant(R2, 0, 6)])
    );
}

/// `copy` (moving r1 and r2 to the stack or not, setting r3, calling a copy), then a curve call
/// at the instruction after, with r1 = r10 - 32: the frame slots known there.
fn slots_after(copy: &[[u8; 8]], callees: &[[u8; 8]]) -> (Code, RangeResult, Slots) {
    let mut prog = copy.to_vec();
    let curve = prog.len() + 2;
    prog.extend([
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
        syscall(CURVE),
        exit(),
    ]);
    prog.extend_from_slice(callees);
    let (code, r) = snaps(&prog, &[0], true);
    let slots = one(&r.snapshots[&0].calls[&curve]).raw.slots().collect();
    (code, r, slots)
}

/// r1 = r10 + `offset`.
fn r1_at(offset: i32) -> [[u8; 8]; 2] {
    [
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, offset),
    ]
}

/// The 8 bytes `offset` bytes into `reg`'s memory, as loaded.
fn loaded_arg(reg: Reg, offset: i64) -> Val {
    Val::Loaded(Place::arg(reg, Offset::at(offset)), 8)
}

#[test]
fn a_copy_from_argument_memory_leaves_what_it_held_in_the_frame() {
    // memcpy(r10 - 32, r2, 32): the slots hold r2's first 32 bytes, as a key copied from an
    // account would.
    let [a, b] = r1_at(-32);
    let (_, _, slots) = slots_after(&[a, b, mov(3, 32), syscall("copy")], &[]);
    let copied: Vec<(i64, Val)> = (0..4)
        .map(|j| (-32 + 8 * j, loaded_arg(R2, 8 * j)))
        .collect();
    assert_eq!(slots.into_iter().collect::<Vec<_>>(), copied);
}

#[test]
fn a_copy_in_the_frame_reads_what_was_there_before_the_call() {
    // 1 and 2 at r10 - 32 and r10 - 24, moved 8 bytes up by memmove(r10 - 24, r10 - 32, 16).
    let [a, b] = r1_at(-24);
    let (_, _, slots) = slots_after(
        &[
            mov(6, 1),
            instr(STXDW, 10, 6, -32, 0),
            mov(6, 2),
            instr(STXDW, 10, 6, -24, 0),
            a,
            b,
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -32),
            mov(3, 16),
            syscall("copy"),
        ],
        &[],
    );
    let moved = [(-32, consts(1)), (-24, consts(1)), (-16, consts(2))];
    assert_eq!(slots.into_iter().collect::<Vec<_>>(), moved);
}

#[test]
fn a_function_copying_its_argument_returns_with_the_copy() {
    // The callee at 5 copies 16 bytes from r2's memory to r1's; the caller passes r10 - 32 and
    // its own r2.
    let [a, b] = r1_at(-32);
    let (code, r, slots) = slots_after(
        &[a, b, call_to(2, 7)],
        &[mov(3, 16), syscall("copy"), exit()],
    );
    // One run of 16 bytes: the copy syscall's, with r3 = 16, kept word by word and merged.
    let r2 = ArgStart {
        reg: R2,
        pointers: Pointers::NONE,
        offset: 0,
    };
    let r1 = ArgMemory {
        len: Len::Fixed(16),
        ..ArgMemory::word(R1, Pointers::NONE, 0)
    };
    let store = PartialStore::unit(r1, Contents::CopyOf(r2));
    assert_eq!(returned_store(&r.summaries[&at_slot(&code, 7)]), &store);
    let in_the_frame = [(-32, loaded_arg(R2, 0)), (-24, loaded_arg(R2, 8))];
    assert_eq!(slots.into_iter().collect::<Vec<_>>(), in_the_frame);
}

#[test]
fn a_cycle_writing_further_on_every_pass_writes_with_no_upper_bound() {
    // f at 12: *r1 = 1; r1 += 8; unless r2 == 0, call f: one more slot each round.
    let (r2, r) = spill_across(
        0,
        &[
            instr(0x7a, 1, 0, 0, 1),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8),
            instr(0x15, 2, 0, 1, 0),
            call_to(15, 12),
            exit(),
        ],
    );
    // The 1 stays at r1 + 0: the call writes only from r1 + 8 up.
    assert_eq!(
        r.summaries[&12],
        writes_r1(0, Len::Unbounded, [constant(R1, 0, 1)])
    );
    assert_eq!(r2, Val::Loaded(Place::Frame(Offset::at(-16)), 8));
}

#[test]
fn loads_through_pointers_read_from_an_argument_name_the_memory_behind_them() {
    // r5 = *(r2 + 8); r4 = *(r5 + 16); r3 = *(r4 + 24); r0 = *(r3 + 0): through three pointers.
    let (regs, _) = at_last_call(&[
        instr(LDXDW, 5, 2, 8, 0),
        instr(LDXDW, 4, 5, 16, 0),
        instr(LDXDW, 3, 4, 24, 0),
        instr(LDXDW, 0, 3, 0, 0),
        syscall(CURVE),
    ]);
    let behind = |pointers: &[i64], offset: i64| {
        let pointers = pointers
            .iter()
            .fold(Pointers::NONE, |p, &at| p.then(Step::Exact(at)));
        let place = Place::Arg {
            reg: R2,
            pointers,
            offset: Offset::at(offset),
        };
        Val::Loaded(place, 8)
    };
    assert_eq!(regs[R5], Val::Loaded(Place::arg(R2, Offset::at(8)), 8));
    assert_eq!(regs[R4], behind(&[8], 16));
    assert_eq!(regs[R3], behind(&[8, 16], 24));
    assert_eq!(regs[R0], behind(&[8, 16, 24], 0));
    assert_eq!(
        format!("{:?}", regs[R0]),
        "Loaded(Arg(r2[8][16][24], 0), 8)"
    );
}

#[test]
fn a_pointer_loaded_at_an_offset_not_known_names_a_pointer_anywhere_there() {
    // r5 = *(r2 + 0x8000), past what a path's 16-bit offsets hold; r4 = *(r2 + (r1 & 0xf8)), at
    // an offset not known. What each points to is memory behind a pointer somewhere in r2's memory: some one
    // of many, not a wrong one.
    let (regs, _) = at_last_call(&[
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8),
        instr(LDXDW, 5, 2, 0x7ff8, 0),
        instr(LDXDW, 3, 5, 0, 0),
        instr(sbpf::OP_AND64_IMM, 1, 0, 0, 0xf8),
        instr(sbpf::OP_MOV64_REG, 4, 2, 0, 0),
        instr(sbpf::OP_ADD64_REG, 4, 1, 0, 0),
        instr(LDXDW, 4, 4, 0, 0),
        instr(LDXDW, 0, 4, 16, 0),
        syscall(CURVE),
    ]);
    assert_eq!(regs[R5], Val::Loaded(Place::arg(R2, Offset::at(0x8000)), 8));
    let anywhere = |offset: i64| {
        let place = Place::Arg {
            reg: R2,
            pointers: Pointers::NONE.then(Step::Inexact),
            offset: Offset::at(offset),
        };
        Val::Loaded(place, 8)
    };
    assert_eq!(regs[R3], anywhere(0));
    assert_eq!(regs[R0], anywhere(16));
}

#[test]
fn a_store_through_a_pointer_named_among_many_is_not_read_back_through_another() {
    // r4 and r5 are pointers loaded at offsets not known into r2's memory, both named r2[*]: a
    // store of 7 through r4 may be to other memory than r5 points to, so a load through r5 reads
    // what that memory held, not 7; nor is what was loaded through r5 before taken as still held.
    let (regs, _) = at_last_call(&[
        instr(sbpf::OP_AND64_IMM, 1, 0, 0, 0xf8),
        instr(sbpf::OP_AND64_IMM, 3, 0, 0, 0xf0),
        instr(sbpf::OP_MOV64_REG, 4, 2, 0, 0),
        instr(sbpf::OP_ADD64_REG, 4, 1, 0, 0),
        instr(LDXDW, 4, 4, 0, 0),
        instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0),
        instr(sbpf::OP_ADD64_REG, 5, 3, 0, 0),
        instr(LDXDW, 5, 5, 0, 0),
        mov(0, 7),
        instr(STXDW, 4, 0, 0, 0),
        instr(LDXDW, 3, 5, 0, 0),
        syscall(CURVE),
    ]);
    assert_ne!(regs[R3], consts(7));
    assert!(regs[R3].single().is_none());
}

#[test]
fn a_call_records_every_known_slot_of_the_frame() {
    let (_, slots) = at_last_call(&[
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -64),
        instr(STXDW, 10, 2, -32, 0), // a slice's address
        instr(0x7a, 10, 0, -24, 32), // stdw [r10 - 24], 32: its length
        instr(0x7a, 10, 0, -72, 5),  // below r1, recorded too
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
        syscall("hash"),
    ]);
    let known = [
        (-72, consts(5)),
        (-32, Val::Stack(Offset::at(-64))),
        (-24, consts(32)),
    ];
    assert_eq!(slots, known.into_iter().collect());
}

/// A state with `regs` set (register, value), the rest unknown, and `slots` known.
fn state(regs: &[(Reg, Val)], slots: &[(i64, Val)]) -> State {
    let mut st = State {
        regs: Arc::default(),
        frame: slots
            .iter()
            .map(|&(offset, ref v)| (Slot { offset, width: 8 }, Value::closing_to(v)))
            .collect(),
        store: Runs::default(),
        compared: Runs::default(),
        overwritten: Default::default(),
        cursor: None,
        zone: Zone::default(),
    };
    for (reg, v) in regs {
        st.regs_mut()[*reg] = Value::closing_to(v);
    }
    st
}

/// What the rules see of register `r` in `st`.
fn closed(st: &State, r: Reg) -> Val {
    st.regs[r].closed(&st.zone)
}

/// What the rules see of `st`'s frame slots.
fn closed_slots(st: &State) -> Slots {
    st.frame
        .iter()
        .map(|(k, v)| (k.offset, v.closed(&st.zone)))
        .collect()
}

fn consts_of(values: &[i64]) -> Val {
    Val::Consts(values.iter().copied().collect())
}

/// The states before instruction `idx` of the function entered at 0 in `prog`, its calls
/// classified as the scan does, no callee's effects known.
fn states_before(prog: &[[u8; 8]], idx: usize) -> Vec<State> {
    states_before_with(prog, idx, &RUNTIME)
}

/// `states_before`, with `semantics`.
fn states_before_with(prog: &[[u8; 8]], idx: usize, semantics: &Semantics) -> Vec<State> {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), semantics);
    let none = |_: usize| None;
    let step = |i: usize, st: &State| {
        let call = calls.get(&i);
        transfer(
            i,
            &code.instrs[i],
            st,
            &code,
            call,
            effects_at(call, semantics, &none),
            semantics,
        )
    };
    let (cfg, state) = block_states(&code, &calls, &Stops::default(), &|_| false, 0, &step);
    let mut out = Vec::new();
    for (b, block) in cfg.blocks.iter().enumerate() {
        if let Some(n) = block.instrs.iter().position(|&i| i == idx) {
            for st in &state[b].0 {
                let before = block.instrs[..n]
                    .iter()
                    .fold(PerState::from_elem(st.clone(), 1), |sts, &i| {
                        sts.iter().flat_map(|st| step(i, st)).collect()
                    });
                out.extend(before);
            }
        }
    }
    out
}

/// compiler-builtins' `memcpy(r1, r2, r3)`, as A3Rq has it: past 15 operations (words and
/// tail bytes), `copy`; else 8 bytes at a time while whole words remain (`word`, 11),
/// then a byte at a time to `r3` (`byte`, 21). It returns at 30.
fn memcpy_loops() -> Vec<[u8; 8]> {
    vec![
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 0: r6 = r1
        instr(sbpf::OP_MOV64_REG, 4, 3, 0, 0), // 1: r4 = r3
        instr(0x77, 4, 0, 0, 3),               // 2: r4 >>= 3
        instr(sbpf::OP_MOV64_REG, 1, 4, 0, 0), // 3: r1 = r4
        instr(0x27, 1, 0, 0, -7),              // 4: r1 *= -7
        instr(sbpf::OP_ADD64_REG, 1, 3, 0, 0), // 5: r1 += r3
        instr(0x25, 1, 0, 24, 15),             // 6: if r1 > 15 goto 31
        mov(1, 0),                             // 7: r1 = 0
        mov(5, 8),                             // 8: r5 = 8
        instr(0x2d, 5, 3, 10, 0),              // 9: if r5 > r3 goto 20
        mov(5, 0),                             // 10: r5 = 0
        instr(sbpf::OP_MOV64_REG, 0, 6, 0, 0), // 11 word: r0 = r6
        instr(sbpf::OP_ADD64_REG, 0, 1, 0, 0), // 12: r0 += r1
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // 13: r7 = r2
        instr(sbpf::OP_ADD64_REG, 7, 1, 0, 0), // 14: r7 += r1
        instr(LDXDW, 7, 7, 0, 0),              // 15: r7 = *(u64 *)r7
        instr(STXDW, 0, 7, 0, 0),              // 16: *(u64 *)r0 = r7
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8), // 17: r1 += 8
        instr(sbpf::OP_ADD64_IMM, 5, 0, 0, 1), // 18: r5 += 1
        instr(0x2d, 4, 5, -9, 0),              // 19: if r4 > r5 goto 11
        instr(0x7d, 1, 3, 8, 0),               // 20: if r1 s>= r3 goto 29
        instr(sbpf::OP_MOV64_REG, 4, 6, 0, 0), // 21 byte: r4 = r6
        instr(sbpf::OP_ADD64_REG, 4, 1, 0, 0), // 22: r4 += r1
        instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 23: r5 = r2
        instr(sbpf::OP_ADD64_REG, 5, 1, 0, 0), // 24: r5 += r1
        instr(0x71, 5, 5, 0, 0),               // 25: r5 = *(u8 *)r5
        instr(0x73, 4, 5, 0, 0),               // 26: *(u8 *)r4 = r5
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1), // 27: r1 += 1
        instr(0x6d, 3, 1, -8, 0),              // 28: if r3 s> r1 goto 21
        instr(sbpf::OP_MOV64_REG, 0, 6, 0, 0), // 29: r0 = r6
        exit(),                                // 30
        instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0), // 31: r1 = r6
        syscall("copy"),                       // 32
        instr(sbpf::OP_JA, 0, 0, -5, 0),       // 33: goto 29
    ]
}

/// The affine identity `st` has for register `r`.
fn affine_of(st: &State, r: Reg) -> Affine {
    st.regs[r]
        .affine()
        .unwrap_or_else(|| panic!("{r:?} holds {:?}", st.regs[r]))
}

/// The one state before `idx`, as at a loop's head.
fn one_state(prog: &[[u8; 8]], idx: usize) -> State {
    one_state_with(prog, idx, &RUNTIME)
}

/// `one_state`, with `semantics`.
fn one_state_with(prog: &[[u8; 8]], idx: usize, semantics: &Semantics) -> State {
    let mut states = states_before_with(prog, idx, semantics);
    assert_eq!(states.len(), 1, "one state before {idx}");
    states.remove(0)
}

/// The symbol `st` has joined at the start of the block at position `at` for register `r`.
fn joined(at: u32, r: Reg) -> Sym {
    Sym {
        at: Def::Join(at),
        loc: Loc::Reg(r),
        earlier: false,
    }
}

/// The symbol a term names, and its factor.
fn term_of(a: Affine) -> (Sym, i64) {
    match a.term {
        Term::Sym(s, f) => (s, f),
        term => panic!("{a:?} has term {term:?}"),
    }
}

#[test]
fn a_copy_loop_stores_where_it_loads_at_one_index() {
    let prog = memcpy_loops();
    // At the word loop's head, r5 counts words from 0, and the index r1 is 8 bytes a word.
    let at_head = one_state(&prog, 11);
    let (counter, 1) = term_of(affine_of(&at_head, R5)) else {
        panic!("r5 at the head: {:?}", at_head.regs[R5])
    };
    let index = Affine::sym(counter).scaled(8).unwrap();
    assert_eq!(affine_of(&at_head, R1), index);
    assert!(at_head.zone.proves(Var::Zero, Var::Sym(counter), 0));
    // The load from r2 + index, and the store of what it loaded to r1 + index.
    let at = |base| Affine::added(Affine::of(base), index).unwrap();
    let load = one_state(&prog, 15);
    assert_eq!(affine_of(&load, R7), at(Base::entry(R2)));
    let store = one_state(&prog, 16);
    assert_eq!(affine_of(&store, R0), at(Base::entry(R1)));
    assert_eq!(
        store.regs[R7].ident,
        Some(Ident::Loaded(at(Base::entry(R2)), 8))
    );
    // What the loop has stored so far: r1's memory up to the index, a copy of r2's.
    let copied = Run {
        start: Affine::of(Base::entry(R1)),
        len: index,
        held: Held::Copy(Affine::of(Base::entry(R2))),
    };
    assert_eq!(*at_head.store, vec![copied]);
}

#[test]
fn a_copy_loop_returns_with_the_bytes_up_to_the_length_copied() {
    // Through either loop or the syscall: r1's memory over r3 bytes holds what r2's held.
    let (_, r) = snaps(&memcpy_loops(), &[0], true);
    let copied = (r1_over_r3(), Contents::CopyOf(start(R2, 0)));
    assert_eq!(
        returned_store(&r.summaries[&0]),
        &[copied].into_iter().collect()
    );
}

#[test]
fn a_state_coming_back_to_a_block_drops_what_names_its_symbols() {
    // A state reaching block 3 again: r2 is 1 past r1's value when it last came there.
    let here = joined(3, R1);
    let mut st = state(&[], &[]);
    st.regs_mut()[R2] = Value::of(Ident::Affine(Affine::sym(here).plus(1).unwrap()));
    st.regs_mut()[R4] = Value::number(7);
    st.zone.add(Var::Sym(here), Var::Zero, 9);
    let mut states = States::default();
    assert!(states.add(&st, Merge::Join, 3, RegSet::default()));
    let kept = &states.0[0];
    assert_eq!(kept.regs[R2], Value::default());
    assert_eq!(kept.regs[R4], Value::number(7));
    assert_eq!(kept.zone, Zone::default());
}

#[test]
fn paths_disagreeing_on_a_location_give_it_a_symbol_bounded_by_both() {
    // r1 is 0 on one path, 8 on the other: at block 5, its symbol, 0 to 8.
    let zero = state(&[(R1, consts(0))], &[]);
    let eight = state(&[(R1, consts(8))], &[]);
    let mut both = zero.clone();
    assert!(both.merge(&eight, Merge::Join, 5));
    let sym = joined(5, R1);
    assert_eq!(both.regs[R1].ident, Some(Ident::Affine(Affine::sym(sym))));
    assert_eq!(both.zone.bound(Var::Sym(sym), Var::Zero), Some(8));
    assert_eq!(both.zone.bound(Var::Zero, Var::Sym(sym)), Some(0));
    assert_eq!(closed(&both, R1), consts_of(&[0, 8]));
    // A location both paths agree on keeps what it holds; joining again changes nothing.
    assert!(!both.clone().merge(&eight, Merge::Join, 5));
}

#[test]
fn a_location_stepping_with_another_is_counted_by_its_symbol() {
    // r6 counts rounds, 0 then 1; r7 steps 8 bytes through r2's memory: r2 + 8·s.
    let first = state(
        &[
            (R6, consts(0)),
            (R7, Val::Entry(R2, Pointers::NONE, Offset::at(0))),
        ],
        &[],
    );
    let second = state(
        &[
            (R6, consts(1)),
            (R7, Val::Entry(R2, Pointers::NONE, Offset::at(8))),
        ],
        &[],
    );
    let mut both = first.clone();
    assert!(both.merge(&second, Merge::Join, 4));
    let counter = joined(4, R6);
    let expected = Affine {
        base: Base::entry(R2),
        term: Term::Sym(counter, 8),
        k: 0,
    };
    assert_eq!(affine_of(&both, R7), expected);
    assert_eq!(
        closed(&both, R7),
        Val::Entry(R2, Pointers::NONE, range(Some(0), Some(8)))
    );
}

#[test]
fn a_value_computed_and_bounded_on_no_path_gets_no_symbol() {
    // r3 is what an instruction computed on each path, a different one: nothing at the join.
    let computed = |at| {
        let sym = Sym {
            at: Def::Computed(at),
            loc: Loc::Reg(R3),
            earlier: false,
        };
        Value::of(Ident::Affine(Affine::sym(sym)))
    };
    let mut one = state(&[], &[]);
    one.regs_mut()[R3] = computed(10);
    let mut other = state(&[], &[]);
    other.regs_mut()[R3] = computed(20);
    assert!(one.merge(&other, Merge::Join, 6));
    assert_eq!(one.regs[R3], Value::default());
}

#[test]
fn a_jump_bounds_what_it_compares_on_each_edge() {
    // if r1 s< r3 on the taken edge: r1 - r3 ≤ -1; on the other, r3 - r1 ≤ 0.
    let st = entry_state();
    let decoded = |encoded: [u8; 8]| Code::decode(&encoded, 0, 0).instrs[0];
    let jslt = decoded(instr(0xcd, 1, 3, 4, 0));
    let taken = refined(&st, &jslt, true).expect("taken");
    assert!(taken.zone.proves(Var::Entry(R1), Var::Entry(R3), -1));
    let fallen = refined(&st, &jslt, false).expect("fallen through");
    assert!(fallen.zone.proves(Var::Entry(R3), Var::Entry(R1), 0));
    // Unsigned, below a constant: from 0 up to under it.
    let jlt = decoded(instr(0xa5, 1, 0, 4, 16));
    let below = refined(&st, &jlt, true).expect("taken");
    assert!(below.zone.proves(Var::Entry(R1), Var::Zero, 15));
    assert!(below.zone.proves(Var::Zero, Var::Entry(R1), 0));
    // Unsigned, above a constant: nothing, as it may be negative signed.
    assert!(refined(&st, &jlt, false).expect("fallen through").zone == st.zone);
}

#[test]
fn joining_a_state_that_shares_everything_changes_nothing() {
    let mut cur = state(
        &[(R1, consts(7))],
        &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))],
    );
    let new = cur.clone();
    assert!(!cur.merge(&new, Merge::Join, 1));
}

#[test]
fn equal_slots_in_separate_maps_change_nothing() {
    let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
    let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
    assert!(!cur.merge(&new, Merge::Join, 1));
    assert_eq!(cur.frame.len(), 2);
}

/// `paths` paths from one function's entry, each setting r1 to r10 minus one of `minus` before
/// they meet at a call: r1 at the call, one per state.
fn r1_where_paths_meet(minus: &[i32]) -> Vec<Val> {
    // Each path: if r2 == k goto its block; then the blocks, each r1 = r10 - n and a jump to
    // the call (the last falls through).
    let n = minus.len();
    let block = |i: usize| n + 3 * i;
    let call = block(n) - 1;
    let mut prog: Vec<[u8; 8]> = (0..n)
        .map(|i| instr(0x15, 2, 0, (block(i) - i - 1) as i16, i as i32))
        .collect();
    for (i, &k) in minus.iter().enumerate() {
        prog.push(instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0));
        prog.push(instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -k));
        if i + 1 < n {
            prog.push(instr(sbpf::OP_JA, 0, 0, (call - block(i) - 3) as i16, 0));
        }
    }
    prog.extend([syscall(MEMCMP), exit()]);
    let (_, r) = snaps(&prog, &[0], true);
    r.snapshots[&0].calls[&call]
        .iter()
        .map(|c| c.raw[R1].clone())
        .collect()
}

#[test]
fn paths_meeting_outside_a_loop_stay_apart() {
    // In every arrival order: three paths, three states, each with its own address.
    for order in [
        [8, 16, 24],
        [8, 24, 16],
        [16, 8, 24],
        [16, 24, 8],
        [24, 8, 16],
        [24, 16, 8],
    ] {
        let mut r1 = r1_where_paths_meet(&order);
        r1.sort_by_key(|v| v.stack_at());
        let each = [-24, -16, -8].map(|k| Val::Stack(Offset::at(k)));
        assert_eq!(r1, each, "{order:?}");
    }
}

#[test]
fn paths_past_the_most_states_are_joined() {
    // Six paths, at most MAX_STATES states: some joined, each address in one of them.
    let minus = [8, 16, 24, 32, 40, 48];
    let r1 = r1_where_paths_meet(&minus);
    assert!(r1.len() <= MAX_STATES, "{r1:?}");
    for k in minus {
        let at = -i64::from(k);
        let held = |v: &Val| match v {
            Val::Stack(o) => o.lo().is_none_or(|lo| lo <= at) && o.hi().is_none_or(|hi| at <= hi),
            _ => false,
        };
        assert!(r1.iter().any(held), "{k}: {r1:?}");
    }
}

#[test]
fn registers_are_joined() {
    let mut cur = state(&[(R1, consts(1)), (R2, Val::Stack(Offset::at(-8)))], &[]);
    let new = state(&[(R1, consts(2)), (R2, Val::Stack(Offset::at(-16)))], &[]);
    assert!(cur.merge(&new, Merge::Join, 1));
    assert_eq!(closed(&cur, R1), consts_of(&[1, 2]));
    assert_eq!(closed(&cur, R2), Val::Stack(range(Some(-16), Some(-8))));
}

#[test]
fn a_slot_known_on_this_path_only_is_dropped() {
    let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
    let new = state(&[], &[(-8, consts(1))]);
    assert!(cur.merge(&new, Merge::Join, 1));
    assert_eq!(closed_slots(&cur), closed_slots(&new));
}

#[test]
fn a_slot_known_on_the_other_path_only_is_not_added() {
    let mut cur = state(&[], &[(-8, consts(1))]);
    let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
    assert!(!cur.merge(&new, Merge::Join, 1));
    assert_eq!(closed_slots(&cur), [(-8, consts(1))].into_iter().collect());
}

#[test]
fn differing_slots_are_joined() {
    let mut cur = state(&[], &[(-8, consts(1)), (-16, Val::Stack(Offset::at(-64)))]);
    let new = state(&[], &[(-8, consts(2)), (-16, Val::Stack(Offset::at(-72)))]);
    assert!(cur.merge(&new, Merge::Join, 1));
    // Constants join into a set; two different stack addresses into one between them.
    let joined = [
        (-8, consts_of(&[1, 2])),
        (-16, Val::Stack(range(Some(-72), Some(-64)))),
    ];
    assert_eq!(closed_slots(&cur), joined.into_iter().collect());
}

#[test]
fn joining_the_same_state_again_changes_nothing() {
    // After the first join, the slot holds {1, 2} and the register {3, 4}: joining the same
    // incoming state again leaves both as they are, so the fixpoint loop can stop.
    let mut cur = state(&[(R1, consts(3))], &[(-8, consts(1))]);
    let new = state(&[(R1, consts(4))], &[(-8, consts(2))]);
    assert!(cur.merge(&new, Merge::Join, 1));
    assert!(!cur.merge(&new, Merge::Join, 1));
    assert_eq!(closed(&cur, R1), consts_of(&[3, 4]));
    assert_eq!(
        closed_slots(&cur),
        [(-8, consts_of(&[1, 2]))].into_iter().collect()
    );
}

/// A store state's runs once `size` bytes at r1 + `at` are written.
fn after_store(runs: Vec<Run>, at: i64, size: i64) -> Vec<Run> {
    let mut runs = Arc::new(runs);
    let address = Affine::of(Base::entry(R1)).plus(at).unwrap();
    forget_write(&mut runs, &Zone::default(), address, Some(size));
    Arc::unwrap_or_clone(runs)
}

/// A run of `len` bytes from r1 + `from`, holding `held`.
fn run_at(from: i64, len: i64, held: Held) -> Run {
    Run {
        start: Affine::of(Base::entry(R1)).plus(from).unwrap(),
        len: Affine::number(len),
        held,
    }
}

#[test]
fn a_write_trims_constants_by_whole_words_and_copies_by_bytes() {
    let five = || Held::Constant {
        width: 8,
        values: [5].into(),
    };
    let r2 = |k| Held::Copy(Affine::of(Base::entry(R2)).plus(k).unwrap());
    // 4 bytes at 12 into 32 bytes of constants: the words before and after stay.
    assert_eq!(
        after_store(vec![run_at(0, 32, five())], 12, 4),
        vec![run_at(0, 8, five()), run_at(16, 16, five())]
    );
    // The same into a copy: the bytes before and after stay, with their sources.
    assert_eq!(
        after_store(vec![run_at(0, 32, r2(0))], 12, 4),
        vec![run_at(0, 12, r2(0)), run_at(16, 16, r2(16))]
    );
    // A write wholly past a run leaves it.
    assert_eq!(
        after_store(vec![run_at(0, 8, five())], 8, 8),
        vec![run_at(0, 8, five())]
    );
}

#[test]
fn a_write_through_another_base_forgets_every_run() {
    let mut runs = Arc::new(vec![run_at(
        0,
        8,
        Held::Constant {
            width: 8,
            values: [5].into(),
        },
    )]);
    let through_r2 = Affine::of(Base::entry(R2));
    forget_write(&mut runs, &Zone::default(), through_r2, Some(8));
    assert!(runs.is_empty());
}

#[test]
fn a_run_starting_within_another_cuts_it_where_it_starts() {
    // r1 over 0 to t + 8 compared, then r1 + s, 1 byte, with s from t to t + 8: one run of
    // s + 1 bytes, as the bytes past s are not known to be within it.
    let (s, t) = (joined(2, R5), joined(2, R6));
    let mut zone = Zone::default();
    zone.add(Var::Zero, Var::Sym(t), 0);
    zone.add(Var::Sym(t), Var::Sym(s), 0);
    zone.add(Var::Sym(s), Var::Sym(t), 8);
    let against = |k: Affine| Held::Against(Affine::added(Affine::of(Base::entry(R2)), k).unwrap());
    let words = Run {
        start: Affine::of(Base::entry(R1)),
        len: Affine::sym(t).plus(8).unwrap(),
        held: against(Affine::number(0)),
    };
    let byte = Run {
        start: Affine::added(Affine::of(Base::entry(R1)), Affine::sym(s)).unwrap(),
        len: Affine::number(1),
        held: against(Affine::sym(s)),
    };
    let mut runs = vec![words.clone()];
    insert_run(&mut runs, byte.clone(), &zone);
    assert_eq!(
        runs,
        vec![Run {
            len: Affine::sym(s).plus(1).unwrap(),
            ..words.clone()
        }]
    );
    // Where it is proven within, the run stays as it was.
    zone.add(Var::Sym(s), Var::Sym(t), 7);
    let mut runs = vec![words.clone()];
    insert_run(&mut runs, byte, &zone);
    assert_eq!(runs, vec![words]);
}

/// A run of zeros from r1 + 1, as many bytes as `s` less 8: a length no zone here bounds.
fn zeros_to(s: Sym) -> Run {
    Run {
        start: Affine::of(Base::entry(R1)).plus(1).unwrap(),
        len: Affine::sym(s).plus(-8).unwrap(),
        held: Held::Constant {
            width: 1,
            values: [0].into(),
        },
    }
}

#[test]
fn a_run_already_there_is_not_added_again() {
    let run = zeros_to(joined(2, R5));
    let mut runs = vec![run.clone()];
    insert_run(&mut runs, run.clone(), &Zone::default());
    assert_eq!(runs, vec![run]);
}

#[test]
fn runs_both_paths_hold_are_kept_once_however_many_joins_follow() {
    // Once, along a chain of joins: kept twice, a run doubles at each join after.
    let run = zeros_to(joined(2, R5));
    let zone = Zone::default();
    let mut runs: Runs = Arc::new(vec![run.clone(), run.clone()]);
    for _ in 0..8 {
        let other: Runs = Arc::new((*runs).clone());
        runs = joined_runs([&runs, &other], &[], [&zone, &zone], Merge::Join);
    }
    assert_eq!(*runs, vec![run]);
}

/// The effects a one-function program's body shows.
fn compares(prog: &[[u8; 8]]) -> Effects {
    let (_, r) = snaps(prog, &[0], true);
    r.snapshots[&0].body_effects.clone()
}

fn compared(regs: [Reg; 2], len: Len) -> Effects {
    regs.map(|reg| {
        MayEffect::Compares(Memory::Arg(ArgMemory {
            reg,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len,
        }))
    })
    .into()
}

#[test]
fn a_comparison_in_a_loop_is_bounded_by_the_length() {
    // Through equal bytes, r3 bytes of each. Where the first words differ, the bytes are
    // compared from there: no path returns having compared those 8 only, as at least 8 remain.
    let expected = compared([R1, R2], Len::Reg(R3));
    assert_eq!(compares(&memcmp_in_a_loop()), expected);
}

#[test]
fn a_comparison_wrapped_as_slice_inequality_is_recognised() {
    // `a != b` for byte slices (r1, r2) and (r3, r4). Different lengths or the same pointers
    // decide alone; otherwise memcmp(r1, r3, r2) (at 15).
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 0: r5 = r2
        mov(0, 1),                             // 1
        instr(0x5d, 5, 4, 9, 0),               // 2: if r5 != r4 goto 12
        mov(0, 0),                             // 3
        instr(0x1d, 1, 3, 7, 0),               // 4: if r1 == r3 goto 12
        instr(sbpf::OP_MOV64_REG, 2, 3, 0, 0), // 5: r2 = r3
        instr(sbpf::OP_MOV64_REG, 3, 5, 0, 0), // 6: r3 = r5
        call_to(7, 15),                        // 7
        instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0), // 8: r1 = r0
        mov(0, 1),                             // 9
        instr(0x55, 1, 0, 1, 0),               // 10: if r1 != 0 goto 12
        mov(0, 0),                             // 11
        instr(0x57, 0, 0, 0, 1),               // 12: r0 &= 1
        exit(),                                // 13
        exit(),                                // 14
    ];
    prog.extend(memcmp_in_a_loop());
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let r = analyzed(&code, &calls, &[0].into());
    // memcmp's comparisons in the caller's terms: r2 bytes.
    let mut returning = compared([R1, R3], Len::Reg(R2));
    // It yields 0 or 1 at its exits: an and with 1.
    returning.insert(MustEffect::Returns(Returns::Always(Outcome {
        yields: Some(Contents::Word(Word::numbers(Wrapped::from_to(0, 1)))),
        store: PartialStore::new(),
    })));
    assert_eq!(r.effects[&0], returning);
}

#[test]
fn a_loop_bounded_by_a_compared_pointer_compares_up_to_it() {
    // r7 = r1; loop: if *r7 != *r2 exit; r7 += 8; if r7 != r1 + 64 loop: on the path through
    // equal words, 64 bytes of each; where they differ, at least the first word.
    let prog = [
        instr(sbpf::OP_MOV64_REG, 7, 1, 0, 0),  // 0
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0),  // 1
        instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 64), // 2: r6 = r1 + 64
        instr(LDXDW, 4, 7, 0, 0),               // 3
        instr(LDXDW, 5, 2, 0, 0),               // 4
        instr(0x5d, 4, 5, 3, 0),                // 5: if r4 != r5 goto 9
        instr(sbpf::OP_ADD64_IMM, 7, 0, 0, 8),  // 6
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8),  // 7
        instr(0x5d, 7, 6, -6, 0),               // 8: if r7 != r6 goto 3
        exit(),                                 // 9
    ];
    let mut expected = compared([R1, R2], Len::Fixed(64));
    expected.add(compared([R1, R2], Len::Fixed(8)));
    assert_eq!(compares(&prog), expected);
}

#[test]
fn a_loop_of_counted_rounds_compares_what_they_cover() {
    // if r3 > 100 exit; then a loop of 4 steps comparing *r1 and *r2: 32 bytes of each, the
    // pointers counted by the rounds, r3 bounding nothing; where they differ, at least the
    // first word.
    let prog = [
        instr(0x25, 3, 0, 9, 100),             // 0: if r3 > 100 goto 10
        mov(6, 0),                             // 1
        instr(LDXDW, 4, 1, 0, 0),              // 2
        instr(LDXDW, 5, 2, 0, 0),              // 3
        instr(0x5d, 4, 5, 5, 0),               // 4: if r4 != r5 goto 10
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8), // 5
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8), // 6
        instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 1), // 7
        instr(0x55, 6, 0, -7, 4),              // 8: if r6 != 4 goto 2
        exit(),                                // 9
        exit(),                                // 10
    ];
    let mut expected = compared([R1, R2], Len::Fixed(32));
    expected.add(compared([R1, R2], Len::Fixed(8)));
    assert_eq!(compares(&prog), expected);
}

/// The offset with these bounds, written as a range: `range(Some(0), Some(8))` is `0..=8`.
fn range(lo: Option<i64>, hi: Option<i64>) -> Offset {
    Offset::between(lo, hi).expect("valid bounds")
}

/// The registers at the call after a loop moving r7 (from r2) by `step` while *r7 != 0.
fn after_a_loop_moving_r7(step: i32) -> Vec<Val> {
    let prog = [
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0),    // 0: r7 = r2
        instr(LDXDW, 4, 7, 0, 0),                 // 1: r4 = *r7
        instr(sbpf::OP_ADD64_IMM, 7, 0, 0, step), // 2
        instr(0x55, 4, 0, -3, 0),                 // 3: if r4 != 0 goto 1
        instr(sbpf::OP_MOV64_REG, 1, 7, 0, 0),    // 4: r1 = r7
        syscall(CURVE),                           // 5
    ];
    raw_states_before_last(&prog, R1)
}

#[test]
fn a_pointer_moved_up_in_a_loop_is_at_least_its_start() {
    // After one round, and after any number of them.
    let r1 = after_a_loop_moving_r7(8);
    let any = Val::Entry(R2, Pointers::NONE, range(Some(8), None));
    assert_eq!(r1, [Val::Entry(R2, Pointers::NONE, Offset::at(8)), any]);
}

#[test]
fn a_pointer_moved_down_in_a_loop_is_at_most_its_start() {
    let r1 = after_a_loop_moving_r7(-8);
    let any = Val::Entry(R2, Pointers::NONE, range(None, Some(-8)));
    assert_eq!(r1, [Val::Entry(R2, Pointers::NONE, Offset::at(-8)), any]);
}

#[test]
fn a_buffer_filled_in_a_loop_keeps_the_slots_below_it() {
    // *(r10 - 80) = 7 and *(r10 - 8) = 7; zero 8 bytes at a time from r10 - 64 up while r2 != 0;
    // then r2 = *(r10 - 80), r3 = *(r10 - 8).
    let prog = [
        mov(6, 7),                               // 0
        instr(STXDW, 10, 6, -80, 0),             // 1
        instr(STXDW, 10, 6, -8, 0),              // 2
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),  // 3
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64), // 4
        instr(0x7a, 1, 0, 0, 0),                 // 5: *r1 = 0
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8),   // 6
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -1),  // 7
        instr(0x55, 2, 0, -4, 0),                // 8: if r2 != 0 goto 5
        instr(LDXDW, 2, 10, -80, 0),             // 9
        instr(LDXDW, 3, 10, -8, 0),              // 10
        syscall(CURVE),                          // 11
    ];
    // On every set of paths out of the loop, the slot below it; the one above, after its first
    // round, which wrote only r10 - 64, and not after any number of rounds.
    assert!(
        raw_states_before_last(&prog, R2)
            .iter()
            .all(|v| *v == consts(7))
    );
    let r3 = raw_states_before_last(&prog, R3);
    assert_eq!(
        r3,
        [consts(7), Val::Loaded(Place::Frame(Offset::at(-8)), 8)]
    );
}

#[test]
fn a_buffer_filled_in_a_loop_through_an_argument_is_a_known_write() {
    // memset-like: *(u8 *)r1 = 0, r1 += 1, r2 -= 1, while r2 != 0. Its caller (the wrapper at
    // 12, passing its own r1 + 16) writes from 16 up through its r1.
    let (_, r) = spill_across(
        0,
        &[
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 16), // 12
            call_to(13, 15),                        // 13
            exit(),                                 // 14
            instr(0x72, 1, 0, 0, 0),                // 15: *(u8 *)r1 = 0
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1),  // 16
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -1), // 17
            instr(0x55, 2, 0, -4, 0),               // 18: if r2 != 0 goto 15
            exit(),                                 // 19
        ],
    );
    // Neither sets r0.
    let from = |offset| {
        let m = ArgMemory {
            offset: Offset::at(offset),
            len: Len::Unbounded,
            ..ArgMemory::word(R1, Pointers::NONE, 0)
        };
        let returned = Returns::Always(leaving_r0(PartialStore::new()));
        let effects = [
            Effect::from(MayEffect::Writes(Memory::Arg(m))),
            Effect::from(MustEffect::Returns(returned)),
        ];
        Effects::from(effects)
    };
    assert_eq!(r.summaries[&15], from(0));
    assert_eq!(r.summaries[&12], from(16));
}

#[test]
fn a_store_somewhere_on_the_stack_forgets_every_slot() {
    // *(r10 - 8) = 7; r1 = r10 - 64 + r2 (an index); *r1 = 0; then r2 = *(r10 - 8).
    let prog = [
        mov(6, 7),
        instr(STXDW, 10, 6, -8, 0),
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
        instr(sbpf::OP_ADD64_REG, 1, 2, 0, 0),
        instr(0x72, 1, 0, 0, 0), // *(u8 *)r1 = 0
        instr(LDXDW, 2, 10, -8, 0),
        syscall(CURVE),
    ];
    assert_eq!(raw_before_last(&prog, R1), Val::Stack(Offset::ANY));
    assert_eq!(
        raw_before_last(&prog, R2),
        Val::Loaded(Place::Frame(Offset::at(-8)), 8)
    );
}

#[test]
fn a_number_computed_from_an_argument_indexes_an_address() {
    // r1 = r3; r1 s>>= 3; r1 *= 5: a number computed, five times what the shift gave, not
    // bounded. r2 = r1 + r4: r4 may be an address, indexed by that number.
    let prog = [
        instr(sbpf::OP_MOV64_REG, 1, 3, 0, 0),
        instr(0xc7, 1, 0, 0, 3),
        instr(0x27, 1, 0, 0, 5),
        instr(sbpf::OP_MOV64_REG, 2, 1, 0, 0),
        instr(0x0f, 2, 4, 0, 0),
        syscall(CURVE),
    ];
    assert_eq!(raw_before_last(&prog, R1), Val::Unknown);
    assert_eq!(
        raw_before_last(&prog, R2),
        Val::Entry(R4, Pointers::NONE, Offset::ANY)
    );
}

#[test]
fn memory_behind_r6_and_r7_on_entry_is_compared() {
    // r1 = *r6; r2 = *r7; if r1 != r2 goto exit: a convention passing values in r6 and r7.
    let prog = [
        instr(LDXDW, 1, 6, 0, 0),
        instr(LDXDW, 2, 7, 0, 0),
        instr(0x5d, 1, 2, 0, 0),
        exit(),
    ];
    assert_eq!(compares(&prog), compared([R6, R7], Len::Fixed(8)));
}

#[test]
fn xored_pairs_are_a_comparison() {
    // r3 = *r1 ^ *r2; r4 = *(r1 + 8) ^ *(r2 + 8); r3 |= r4; if r3 != 0 goto exit
    let prog = [
        instr(LDXDW, 3, 1, 0, 0),
        instr(LDXDW, 4, 2, 0, 0),
        instr(OP_XOR64_REG, 3, 4, 0, 0),
        instr(LDXDW, 4, 1, 8, 0),
        instr(LDXDW, 5, 2, 8, 0),
        instr(OP_XOR64_REG, 4, 5, 0, 0),
        instr(0x4f, 3, 4, 0, 0),
        instr(0x55, 3, 0, 0, 0),
        exit(),
    ];
    assert_eq!(compares(&prog), compared([R1, R2], Len::Fixed(16)));
}

/// Words of r2's memory compared with r3's, one jump each, at the offsets `at`, in that order;
/// any difference ends the function.
fn words_compared(at: &[i16]) -> Vec<[u8; 8]> {
    let n = at.len() as i16;
    let mut prog: Vec<[u8; 8]> = at
        .iter()
        .enumerate()
        .flat_map(|(i, &k)| {
            let left = 3 * (n - i as i16) - 3;
            [
                instr(LDXDW, 4, 2, k, 0),
                instr(LDXDW, 5, 3, k, 0),
                instr(0x5d, 4, 5, left, 0),
            ]
        })
        .collect();
    prog.push(exit());
    prog
}

/// Comparisons of r2's memory with r3's, from each of `from` (offset, length).
fn compared_from(from: &[(i64, i64)]) -> Effects {
    from.iter()
        .flat_map(|&(offset, len)| {
            [R2, R3].map(|reg| {
                MayEffect::Compares(Memory::Arg(ArgMemory {
                    reg,
                    pointers: Pointers::NONE,
                    offset: Offset::at(offset),
                    len: Len::Fixed(len),
                }))
            })
        })
        .collect()
}

#[test]
fn words_compared_in_any_order_are_one_run() {
    // 0, 16, 8, 24: one run of 32 bytes on the path through equal words. At the exits where a
    // word differs, what was compared by then: 8 bytes from 0; those and 8 from 16; 24 from 0.
    let expected = compared_from(&[(0, 32), (0, 8), (16, 8), (0, 24)]);
    assert_eq!(compares(&words_compared(&[0, 16, 8, 24])), expected);
}

#[test]
fn words_compared_with_a_gap_are_two_runs() {
    // 0, 8 and 24: 16 bytes from 0, and 8 from 24; where the first word differs, 8 from 0.
    let expected = compared_from(&[(0, 16), (24, 8), (0, 8)]);
    assert_eq!(compares(&words_compared(&[0, 8, 24])), expected);
}

#[test]
fn words_at_different_offsets_are_not_compared_as_runs_of_one_another() {
    // r2 + 0 against r3 + 8, then r2 + 8 against r3 + 16: one run, r2's from 0 against r3's
    // from 8, which closes as memory from r2 and from r3 + 8.
    let prog = [
        instr(LDXDW, 4, 2, 0, 0),
        instr(LDXDW, 5, 3, 8, 0),
        instr(0x5d, 4, 5, 4, 0),
        instr(LDXDW, 4, 2, 8, 0),
        instr(LDXDW, 5, 3, 16, 0),
        instr(0x5d, 4, 5, 0, 0),
        exit(),
    ];
    let at = |reg, k, n| {
        MayEffect::Compares(Memory::Arg(ArgMemory {
            offset: Offset::at(k),
            len: Len::Fixed(n),
            ..ArgMemory::word(reg, Pointers::NONE, 0)
        }))
    };
    let expected = [at(R2, 0, 16), at(R3, 8, 16)].into();
    assert_eq!(compares(&prog), expected);
}

#[test]
fn a_step_whose_quotient_overflows_derives_nothing() {
    // On one path 0 and 0; on the other -1 and i64::MIN: i64::MIN / -1 does not fit.
    let offsets = [Affine::number(0), Affine::number(i64::MIN)];
    let from = [Affine::number(0), Affine::number(-1)];
    assert_eq!(derived(offsets, from), None);
    // Factors of one symbol likewise.
    let s = joined(1, R1);
    let times = |f| Affine {
        term: Term::Sym(s, f),
        ..Affine::number(0)
    };
    assert_eq!(derived([times(i64::MIN); 2], [times(-1); 2]), None);
    // An exact step still derives: 8 bytes a round.
    let steps = [Affine::number(0), Affine::number(8)];
    let rounds = [Affine::number(0), Affine::number(1)];
    assert_eq!(derived(steps, rounds), Some((8, 0)));
}

/// The address `offset` bytes into memory register `r` points to on entry.
fn entry_at(r: Reg, offset: i64) -> Affine {
    Affine::of(Base::entry(r)).plus(offset).unwrap()
}

#[test]
fn a_word_found_equal_to_a_constant_holds_it() {
    // if *r1 != KEY_FIRST goto 6; r4 = *r1: KEY_FIRST, and r2 with it.
    let [a, b] = lddw(3, KEY_FIRST);
    let prog = [
        instr(LDXDW, 2, 1, 0, 0),
        a,
        b,
        instr(0x5d, 2, 3, 2, 0),
        instr(LDXDW, 4, 1, 0, 0),
        exit(),
        exit(),
    ];
    let st = one_state(&prog, 4);
    assert_eq!(closed(&st, R4), consts(KEY_FIRST));
    assert_eq!(closed(&st, R2), consts(KEY_FIRST));
}

#[test]
fn an_unrolled_comparison_with_a_constant_proves_each_word() {
    // r2 = (*r1 ^ KEY_FIRST) | (*(r1 + 8) ^ KEY_LAST); if r2 != 0 goto 13; then the words.
    let [a, b] = lddw(3, KEY_FIRST);
    let [c, d] = lddw(5, KEY_LAST);
    let prog = [
        instr(LDXDW, 2, 1, 0, 0),
        a,
        b,
        instr(OP_XOR64_REG, 2, 3, 0, 0),
        instr(LDXDW, 4, 1, 8, 0),
        c,
        d,
        instr(OP_XOR64_REG, 4, 5, 0, 0),
        instr(OP_OR64_REG, 2, 4, 0, 0),
        instr(0x55, 2, 0, 3, 0),
        instr(LDXDW, 6, 1, 0, 0),
        instr(LDXDW, 7, 1, 8, 0),
        exit(),
        exit(),
    ];
    let st = one_state(&prog, 10);
    assert_eq!(closed(&st, R6), consts(KEY_FIRST));
    assert_eq!(closed(&st, R7), consts(KEY_LAST));
}

#[test]
fn memory_found_equal_to_other_memory_is_a_copy_of_it() {
    // if *r1 != *r2 goto 4: r1's 8 bytes hold what r2's did, and a load reads that.
    let prog = [
        instr(LDXDW, 3, 1, 0, 0),
        instr(LDXDW, 4, 2, 0, 0),
        instr(0x5d, 3, 4, 1, 0),
        exit(),
        exit(),
    ];
    let st = one_state(&prog, 3);
    let loaded = st.load(entry_at(R1, 0), 8);
    assert_eq!(loaded.ident, Some(Ident::Loaded(entry_at(R2, 0), 8)));
}

#[test]
fn an_edge_no_execution_takes_is_pruned() {
    // r1 = 5; if r1 != 6 goto 4: nothing falls through.
    let prog = [
        mov(1, 5),
        instr(0x55, 1, 0, 2, 6),
        mov(2, 1),
        exit(),
        exit(),
    ];
    assert!(states_before(&prog, 2).is_empty());
    assert_eq!(states_before(&prog, 4).len(), 1);
}

/// A caller giving the callee at slot 9 r1 = r10 - 32 and r3 = its own r3, then, where the
/// callee's result (`r0`, or else the byte at r10 - 32) is 0, reading the 8 bytes from
/// `read_at` into r2 for a curve call at slot 6.
fn branching_on_the_result(in_r0: bool, read_at: i16, callee: &[[u8; 8]]) -> (Code, RangeResult) {
    let result = match in_r0 {
        true => instr(sbpf::OP_MOV64_REG, 3, 0, 0, 0),
        false => instr(0x71, 3, 10, -32, 0),
    };
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
        call_to(2, 9),
        result,
        instr(0x55, 3, 0, 3, 0),
        instr(LDXDW, 2, 10, read_at, 0),
        syscall(CURVE),
        exit(),
        exit(),
    ];
    prog.extend_from_slice(callee);
    snaps(&prog, &[0], true)
}

#[test]
fn a_callee_returning_0_where_it_writes_a_key_has_a_case_for_it() {
    // if r3 != 0 { r0 = 1 } else { *r1 = KEY_FIRST; r0 = 0 }: the caller, going on where r0
    // is 0, reads the key back.
    let [a, b] = lddw(2, KEY_FIRST);
    let callee = [
        instr(0x55, 3, 0, 5, 0),
        a,
        b,
        instr(STXDW, 1, 2, 0, 0),
        mov(0, 0),
        exit(),
        mov(0, 1),
        exit(),
    ];
    let (code, r) = branching_on_the_result(true, -32, &callee);
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let key = PartialStore::unit(
        word,
        Contents::Constant {
            width: 8,
            values: [KEY_FIRST].into(),
        },
    );
    let returns = Returns::By {
        result: ResultAt::R0,
        cases: [
            (
                0,
                Outcome {
                    yields: Some(Contents::Constant {
                        width: 8,
                        values: [0].into(),
                    }),
                    store: key,
                },
            ),
            (
                1,
                Outcome {
                    yields: Some(Contents::Constant {
                        width: 8,
                        values: [1].into(),
                    }),
                    // Where it does not write the key, the word holds what it held.
                    store: PartialStore::unit(word, Contents::Word(Word::kept())),
                },
            ),
        ]
        .into(),
        otherwise: None,
    };
    assert_eq!(
        r.summaries[&at_slot(&code, 9)].must().returns(),
        Some(&returns)
    );
    assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
}

#[test]
fn a_byte_written_where_the_result_is_returned_tells_the_cases_apart() {
    // As `Result<Pubkey, E>` through r1: a byte 0 and the key 8 bytes on, or a byte 1.
    let [a, b] = lddw(2, KEY_FIRST);
    let callee = [
        instr(0x55, 3, 0, 6, 0),
        mov(4, 0),
        instr(0x73, 1, 4, 0, 0),
        a,
        b,
        instr(STXDW, 1, 2, 8, 0),
        exit(),
        mov(4, 1),
        instr(0x73, 1, 4, 0, 0),
        exit(),
    ];
    let (code, r) = branching_on_the_result(false, -24, &callee);
    let byte = ArgMemory {
        len: Len::Fixed(1),
        ..ArgMemory::word(R1, Pointers::NONE, 0)
    };
    let returns = r.summaries[&at_slot(&code, 9)].must().returns();
    let Some(Returns::By {
        result,
        cases,
        otherwise: None,
    }) = returns
    else {
        panic!("cases expected: {returns:?}");
    };
    assert_eq!(*result, ResultAt::Memory(byte));
    assert_eq!(cases.keys().copied().collect::<Vec<_>>(), [0, 1]);
    assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
}

#[test]
fn a_wrapper_returns_by_the_cases_of_its_callee() {
    // A wrapper calling the callee returning 0 with the key, and returning what it returns.
    let [a, b] = lddw(2, KEY_FIRST);
    let callee = [
        call_to(9, 11),
        exit(),
        instr(0x55, 3, 0, 5, 0),
        a,
        b,
        instr(STXDW, 1, 2, 0, 0),
        mov(0, 0),
        exit(),
        mov(0, 1),
        exit(),
    ];
    let (code, r) = branching_on_the_result(true, -32, &callee);
    let wrapper = r.summaries[&at_slot(&code, 9)].must().returns();
    assert!(
        matches!(
            wrapper,
            Some(Returns::By {
                result: ResultAt::R0,
                ..
            })
        ),
        "{wrapper:?}"
    );
    assert_eq!(one(&r.snapshots[&0].calls[&6]).raw[R2], consts(KEY_FIRST));
}

#[test]
fn memory_found_equal_by_a_comparison_holds_what_it_was_compared_with() {
    // *(r10 - 64) = KEY_FIRST; compare(r1, r10 - 64, 8, r10 - 8); where the 4 bytes at
    // r10 - 8 are 0, r1's first 8 bytes are the key; where they are not, nothing is read.
    let [a, b] = lddw(2, KEY_FIRST);
    let prog = [
        a,
        b,
        instr(STXDW, 10, 2, -64, 0),
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0),
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -64),
        mov(3, 8),
        instr(sbpf::OP_MOV64_REG, 4, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 4, 0, 0, -8),
        syscall(MEMCMP),
        instr(0x61, 5, 10, -8, 0),
        instr(0x55, 5, 0, 3, 0),
        instr(LDXDW, 2, 6, 0, 0),
        syscall(CURVE),
        exit(),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let read = &r.snapshots[&0].calls[&at_slot(&code, 13)];
    assert_eq!(one(read).raw[R2], consts(KEY_FIRST));
}

/// An allocator (nine slots): zero, or the word at the heap's start, read into r1, where it is at
/// least the heap's start plus 8, read unsigned, as a bump allocator's check of what it hands out
/// has it. Not what it is given: a number it does not know.
fn allocator() -> Vec<[u8; 8]> {
    let [h0, h1] = lddw(3, 0x3_0000_0000);
    let [a, b] = lddw(2, 0x3_0000_0008);
    vec![
        h0,
        h1,
        instr(LDXDW, 1, 3, 0, 0),
        a,
        b,
        mov(0, 0),
        instr(0x2d, 2, 1, 1, 0), // if r2 > r1 goto exit (unsigned)
        instr(sbpf::OP_MOV64_REG, 0, 1, 0, 0),
        exit(),
    ]
}

#[test]
fn an_unsigned_comparison_with_a_constant_bounds_the_other_operand() {
    // The allocator returns 0, or r1 at least 0x3_0000_0008: from there round past the largest
    // number to 0.
    let (_, r) = snaps(&allocator(), &[0], true);
    assert_eq!(
        yielded(&r.summaries[&0]),
        Some(Contents::Word(Word::numbers(Wrapped::from_to(
            0x3_0000_0008,
            0
        ))))
    );
}

/// The root (slots 0 to 9) gives a builder (10 to 19) the 16 bytes at r10 - 16 and, in r2, an
/// address in its frame (`r10 - 24`, holding 9) or else in its own r1's memory (`r1 + 16`); the
/// builder gets memory from the allocator (20 to 25) and writes 7 there, then 1 at its r1 and a
/// copy of its r2's first 8 bytes at r1 + 8. The root then reads both words into r1 and r2 for
/// the curve call.
fn building(source_in_frame: bool) -> (Code, RangeResult) {
    let source = match source_in_frame {
        true => [
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -24),
        ],
        false => [
            instr(sbpf::OP_MOV64_REG, 2, 1, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 16),
        ],
    };
    let mut prog = vec![
        instr(0x7a, 10, 0, -24, 9), // 0: *(r10 - 24) = 9
        source[0],
        source[1],
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 3
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -16),
        call_to(5, 10),
        instr(LDXDW, 1, 10, -16, 0), // 6
        instr(LDXDW, 2, 10, -8, 0),
        syscall(CURVE), // 8
        exit(),
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 10: r6 = r1
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // r7 = r2
        mov(1, 64),
        call_to(13, 20),
        instr(0x7a, 0, 0, 8, 7), // 14: *(r0 + 8) = 7
        instr(0x7a, 6, 0, 0, 1), // *(r6 + 0) = 1
        instr(LDXDW, 3, 7, 0, 0),
        instr(STXDW, 6, 3, 8, 0), // *(r6 + 8) = *r7
        exit(),
        exit(),
    ];
    prog.extend(allocator());
    snaps(&prog, &[0], true)
}

#[test]
fn writes_into_memory_an_allocator_returns_are_off_the_stack() {
    let (code, r) = building(true);
    let builder = at_slot(&code, 10);
    let written: Vec<Memory> = r.summaries[&builder]
        .may()
        .filter_map(MayEffect::written)
        .collect();
    assert!(written.contains(&Memory::OffStack));
    assert!(!written.contains(&Memory::Unknown));
    // What the builder returns with holds still: 1, and a copy of its r2's memory.
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 8)]);
    assert_eq!(curve.raw[R1], consts(1));
    assert_eq!(curve.raw[R2], consts(9));
}

#[test]
fn a_copy_of_memory_off_the_caller_s_frame_is_not_kept_past_writes_off_the_stack() {
    // The builder copies the root's own r1's memory, which may be where it wrote 7.
    let (code, r) = building(false);
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 8)]);
    assert_eq!(curve.raw[R1], consts(1));
    assert_eq!(curve.raw[R2], Val::Loaded(Place::Frame(Offset::at(-8)), 8));
}

#[test]
fn a_callee_that_never_returns_passes_up_no_writes() {
    // 0: if r1 == 0 goto 2; 1: exit; 2: call 4. 4: a write through a pointer read from a constant
    // address, not told apart, then panic.
    let [a, b] = lddw(2, 0x1000);
    let prog = [
        instr(0x15, 1, 0, 1, 0),
        exit(),
        call_to(2, 4),
        exit(),
        a,
        b,
        instr(LDXDW, 2, 2, 0, 0),
        instr(0x7a, 2, 0, 0, 1),
        syscall("panic"),
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let writes = |e: &MayEffect| matches!(e, MayEffect::Writes(_));
    assert!(r.summaries[&at_slot(&code, 4)].may().any(writes));
    assert!(!r.summaries[&0].may().any(writes));
}

/// `prog` analysed from slot 0, `data` mapped read-only at 0x2000.
fn reading(prog: &[[u8; 8]], data: &[u8]) -> (Code, RangeResult) {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    code.read_only = ReadOnly::of(&[DataRegion {
        bytes: data,
        address: 0x2000,
    }]);
    let calls = classify_calls(&code, &RelocCalls::default(), &RUNTIME);
    let r = analyzed(&code, &calls, &[0].into());
    (code, r)
}

/// 16 bytes of read-only data: two words.
const DATA: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];

#[test]
fn a_load_from_read_only_data_reads_what_it_holds() {
    // r1 = *(u64 *)(0x2000 + 8), and r2 the 4 bytes at 0x2000; past the data, nothing known.
    let [a, b] = lddw(3, 0x2000);
    let prog = [
        a,
        b,
        instr(LDXDW, 1, 3, 8, 0),
        instr(0x61, 2, 3, 0, 0),
        instr(LDXDW, 4, 3, 16, 0),
        syscall(CURVE),
        exit(),
    ];
    let (code, r) = reading(&prog, &DATA);
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 5)]);
    assert_eq!(curve.raw[R1], consts(2));
    assert_eq!(curve.raw[R2], consts(1));
    assert!(!matches!(curve.raw[R4], Val::Consts(_)));
}

#[test]
fn a_callee_s_copy_of_read_only_data_holds_the_data() {
    // The root gives a copy (at 8) its frame at r10 - 16 and the data's address; the copy writes
    // the two words through its r1, memory off the stack from the allocator (12) too.
    let [a, b] = lddw(2, 0x2000);
    let mut prog = vec![
        a,
        b,
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 2
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -16),
        call_to(4, 8),
        instr(LDXDW, 1, 10, -16, 0), // 5
        instr(LDXDW, 2, 10, -8, 0),
        syscall(CURVE),                        // 7
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 8: r6 = r1
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // r7 = r2
        call_to(10, 18),
        instr(0x7a, 0, 0, 0, 7), // 11: *(r0 + 0) = 7
        instr(LDXDW, 3, 7, 0, 0),
        instr(STXDW, 6, 3, 0, 0),
        instr(LDXDW, 3, 7, 8, 0),
        instr(STXDW, 6, 3, 8, 0),
        exit(),
        exit(),
    ];
    prog.extend(allocator());
    let (code, r) = reading(&prog, &DATA);
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 7)]);
    assert_eq!(curve.raw[R1], consts(1));
    assert_eq!(curve.raw[R2], consts(2));
}

/// The root (slots 0 to 8), once `source` (slots 0 to 2) points r2 at a word, gives a copy (9 on)
/// its frame at r10 - 8, then reads the word there for the curve call. The copy writes at an
/// address it computes from r3, memory not told apart, and then copies the word r2 points to. What
/// r1 holds at the curve call, and the copy's effects.
fn copied_after_a_write_anywhere(source: [[u8; 8]; 3]) -> (Val, Effects) {
    let mut prog = source.to_vec();
    prog.extend([
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 3
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8),
        call_to(5, 9),
        instr(LDXDW, 1, 10, -8, 0), // 6
        syscall(CURVE),
        exit(),
        instr(sbpf::OP_MOV64_REG, 5, 3, 0, 0), // 9: r5 = r3 * r3
        instr(0x2f, 5, 5, 0, 0),
        instr(0x7a, 5, 0, 0, 1), // 11: *(r5 + 0) = 1
        instr(LDXDW, 3, 2, 0, 0),
        instr(STXDW, 1, 3, 0, 0),
        exit(),
    ]);
    let (code, r) = reading(&prog, &DATA);
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 7)]);
    (
        curve.raw[R1].clone(),
        r.summaries[&at_slot(&code, 9)].clone(),
    )
}

#[test]
fn a_callee_s_copy_of_read_only_data_holds_the_data_whatever_else_it_writes() {
    // No write reaches read-only data: the copy is of the data's first word.
    let [a, b] = lddw(2, 0x2000);
    let (copied, effects) = copied_after_a_write_anywhere([a, b, mov(0, 0)]);
    assert!(effects.may().any(|e| *e == WRITES_UNKNOWN));
    assert_eq!(copied, consts(1));
}

#[test]
fn a_callee_s_copy_of_the_frame_after_a_write_anywhere_is_not_known() {
    // The write before the copy may be into the word r2 points to, which held 7.
    let (copied, _) = copied_after_a_write_anywhere([
        instr(0x7a, 10, 0, -16, 7), // *(r10 - 16) = 7
        instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -16),
    ]);
    assert_ne!(copied, consts(7));
}

/// An allocator handing out the word at the heap's start, read into r1, where it is an address in
/// the heap, up to its end, at least 0x3_0000_0008: in r0, else zero.
fn heap_allocator() -> Vec<[u8; 8]> {
    let [h0, h1] = lddw(3, 0x3_0000_0000);
    let [a, b] = lddw(2, 0x3_0000_0008);
    let [c, d] = lddw(2, 0x3_0000_8000);
    vec![
        h0,
        h1,
        instr(LDXDW, 1, 3, 0, 0),
        a,
        b,
        mov(0, 0),
        instr(0x2d, 2, 1, 4, 0), // if r2 > r1 goto exit (unsigned)
        c,
        d,
        instr(0x2d, 1, 2, 1, 0), // if r1 > r2 goto exit (unsigned)
        instr(sbpf::OP_MOV64_REG, 0, 1, 0, 0),
        exit(),
    ]
}

/// The root (slots 0 to 6) gives a builder (7 to 19) its frame at r10 - 8, then reads the word
/// there for the curve call. The builder gets memory from the allocator (20 to 28) and, where
/// the address is one in the heap, writes 7 at it plus three times r2, a number not known; then
/// stores the address at r1.
fn indexing(addressing: Addressing) -> (Code, RangeResult) {
    let [heap0, heap1] = lddw(2, 0x3_0000_0008);
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8),
        instr(0x7a, 10, 0, -8, 0),
        call_to(3, 7),
        instr(LDXDW, 1, 10, -8, 0), // 4
        syscall(CURVE),
        exit(),
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 7: r6 = r1
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // r7 = r2
        instr(0x27, 7, 0, 0, 3),               // r7 *= 3
        mov(1, 64),
        call_to(11, 20),
        heap0,
        heap1,                                 // 12: r2 = 0x3_0000_0008
        instr(0x2d, 2, 0, 3, 0),               // 14: if r2 > r0 goto 18
        instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0), // r1 = r0
        instr(sbpf::OP_ADD64_REG, 1, 7, 0, 0), // r1 += r7
        instr(0x7a, 1, 0, 0, 7),               // *r1 = 7
        instr(STXDW, 6, 0, 0, 0),              // 18: *r6 = r0
        exit(),
    ];
    prog.extend(heap_allocator());
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let semantics = crate::testing::runtime().with_addressing(addressing);
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    let r = analyzed_with(&code, &calls, &[0].into(), &semantics);
    (code, r)
}

#[test]
fn an_address_from_the_heap_moved_by_an_index_stays_off_the_stack_only_within_blocks() {
    let written = |addressing| {
        let (code, r) = indexing(addressing);
        let builder = at_slot(&code, 7);
        r.summaries[&builder]
            .may()
            .filter_map(MayEffect::written)
            .filter(|m| !matches!(m, Memory::Arg(_)))
            .collect::<Vec<_>>()
    };
    assert_eq!(written(Addressing::Exact), [Memory::Unknown]);
    assert_eq!(written(Addressing::WithinBlock), [Memory::OffStack]);
}

#[test]
fn a_negative_number_added_is_how_far_a_number_moves_not_an_address() {
    // 8 <= r1 <= 100; r2 = -8; r1 += r2: from 0 to 92, whether addresses stay within blocks or
    // not. Taken as an address near 2^64, -8 once kept r1 there, and r1 < 93 ruled out the path.
    let prog = [
        instr(0x25, 1, 0, 6, 100),             // 0: if r1 > 100 goto 7
        instr(0xa5, 1, 0, 5, 8),               // 1: if r1 < 8 goto 7
        mov(2, -8),                            // 2
        instr(sbpf::OP_ADD64_REG, 1, 2, 0, 0), // 3: r1 += r2
        instr(0xa5, 1, 0, 1, 93),              // 4: if r1 < 93 goto 6
        exit(),                                // 5
        mov(0, 1),                             // 6: reached
        exit(),                                // 7
    ];
    for addressing in [Addressing::Exact, Addressing::WithinBlock] {
        let semantics = crate::testing::runtime().with_addressing(addressing);
        let st = one_state_with(&prog, 4, &semantics);
        assert_eq!(
            st.regs[R1].within,
            Wrapped::from_to(0, 92),
            "{addressing:?}"
        );
        assert_eq!(
            states_before_with(&prog, 6, &semantics).len(),
            1,
            "{addressing:?}"
        );
    }
}

#[test]
fn an_address_a_callee_stores_keeps_its_bounds_at_the_caller() {
    // The builder returns with the allocator's address, or zero, at its r1, which the root reads
    // back.
    let (code, r) = indexing(Addressing::WithinBlock);
    let builder = at_slot(&code, 7);
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let heap = Wrapped::from_to(0, 0x3_0000_8000);
    let Some(Returns::Always(returned)) = r.summaries[&builder].must().returns() else {
        panic!("one store at every return");
    };
    assert_eq!(
        returned.store.get(&word),
        Some(&Contents::Word(Word::numbers(heap)))
    );
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 5)]);
    assert_eq!(curve.raw[R1], Val::Within(heap));
}

#[test]
fn a_word_a_callee_was_given_is_what_its_caller_passed() {
    // The root gives the callee (6) its frame at r10 - 8 and 1 in r2; the callee stores its r2 at
    // its r1.
    let prog = [
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8),
        mov(2, 1),
        call_to(3, 7),
        instr(LDXDW, 1, 10, -8, 0), // 4
        syscall(CURVE),
        exit(),
        instr(STXDW, 1, 2, 0, 0), // 7: *r1 = r2
        exit(),
    ];
    let (code, r) = snaps(&prog, &[0], true);
    let Some(Returns::Always(returned)) = r.summaries[&at_slot(&code, 7)].must().returns() else {
        panic!("one store at every return");
    };
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    assert_eq!(
        returned.store.get(&word),
        Some(&Contents::Word(Word::given(R2, 0)))
    );
    let curve = one(&r.snapshots[&0].calls[&at_slot(&code, 5)]);
    assert_eq!(curve.raw[R1], consts(1));
}

#[test]
fn a_word_allocated_or_given_is_either_at_the_caller() {
    // The callee stores the allocator's address on one path and its r2 on the other.
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8),
        instr(0x7a, 10, 0, -8, 0),
        mov(2, 1),
        call_to(4, 8),
        instr(LDXDW, 1, 10, -8, 0), // 5
        syscall(CURVE),
        exit(),
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 8: r6 = r1
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0), // r7 = r2
        call_to(10, 16),
        instr(0x15, 0, 0, 2, 0),  // 11: if r0 == 0 goto 14
        instr(STXDW, 6, 0, 0, 0), // *r6 = r0
        exit(),
        instr(STXDW, 6, 7, 0, 0), // 14: *r6 = r7
        exit(),
    ];
    prog.extend(allocator());
    let (code, r) = snaps(&prog, &[0], true);
    let callee = at_slot(&code, 8);
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let heap = Wrapped::from_to(0x3_0000_0008, 0);
    // Its returns told apart by r0: where it is zero, r2 or the address, which may be zero too;
    // where it is not, the address.
    let Some(Returns::By {
        cases, otherwise, ..
    }) = r.summaries[&callee].must().returns()
    else {
        panic!("returns by result");
    };
    let either = Word::numbers(heap).either(&Word::given(R2, 0)).unwrap();
    assert_eq!(cases[&0].store.get(&word), Some(&Contents::Word(either)));
    let allocated = Contents::Word(Word::numbers(heap));
    assert_eq!(
        otherwise.as_ref().and_then(|o| o.store.get(&word)),
        Some(&allocated)
    );
    // At the root, on the one path the address or 1, on the other the address.
    let mut read: Vec<Val> = r.snapshots[&0].calls[&at_slot(&code, 6)]
        .iter()
        .map(|c| c.raw[R1].clone())
        .collect();
    read.sort_by_key(|v| format!("{v:?}"));
    let or_one = Wrapped::from_to(0x3_0000_0008, 1);
    assert_eq!(read, [Val::Within(heap), Val::Within(or_one)]);
}

#[test]
fn an_and_or_a_shift_right_by_a_constant_bounds_the_result() {
    // r0 = r1 & 0xff, or r0 = r1 >> 60: at most 0xff, or 15.
    let returned = |op: [u8; 8]| {
        let prog = [instr(sbpf::OP_MOV64_REG, 0, 1, 0, 0), op, exit()];
        let (_, r) = snaps(&prog, &[0], true);
        yielded(&r.summaries[&0])
    };
    let up_to = |n| Some(Contents::Word(Word::numbers(Wrapped::from_to(0, n))));
    assert_eq!(returned(instr(0x57, 0, 0, 0, 0xff)), up_to(0xff));
    assert_eq!(returned(instr(0x77, 0, 0, 0, 60)), up_to(15));
}

#[test]
fn an_and_rounding_down_keeps_the_operands_range_rounded_and_moves_it_less_than_a_step() {
    // 0x101 <= r1 <= 0x200, then r1 &= -8: from 0x100 to 0x200, at most 7 below r1 before.
    let prog = [
        instr(0x25, 1, 0, 4, 0x200),           // 0: if r1 > 0x200 goto 5
        instr(0xa5, 1, 0, 3, 0x101),           // 1: if r1 < 0x101 goto 5
        instr(sbpf::OP_MOV64_REG, 2, 1, 0, 0), // 2: r2 = r1
        instr(0x57, 1, 0, 0, -8),              // 3: r1 &= -8
        exit(),                                // 4
        exit(),                                // 5
    ];
    let st = one_state(&prog, 4);
    assert_eq!(st.regs[R1].within, Wrapped::from_to(0x100, 0x200));
    let (Some(before), Some(after)) = (st.regs[R2].affine(), st.regs[R1].affine()) else {
        panic!("affine values");
    };
    assert!(st.entails(&crate::domain::facts::Fact::less_eq(before, after, 7)));
    assert!(st.entails(&crate::domain::facts::Fact::less_eq(after, before, 0)));
}

#[test]
fn a_word_naming_a_block_handed_out_again_is_still_an_address_within_its_bounds() {
    // r1's word holds a number up to 7, or the block handed out at 6, up to the heap's end. Once 6
    // hands out again, the block it named is an older one: the word may still be its start, so a
    // load reads up to the heap's end, not only up to 7.
    let mut st = state(&[], &[]);
    let at = Affine::of(Base::entry(R1));
    let heap = Wrapped::from_to(0, 0x3_0004_0000);
    let word = Word::numbers(Wrapped::from_to(0, 7))
        .either(&Word::fresh(Block::stored_at(6)))
        .unwrap();
    let word = Word {
        bounds: heap,
        ..word
    };
    st.store = Arc::new(vec![Run {
        start: at,
        len: Affine::number(8),
        held: Held::Word(word),
    }]);
    st.reallocated(6);
    assert_eq!(st.load(at, 8).bounds(), heap);
}

/// The root (0 to 6): 7 at r10 - 8, the callee (7 on) given r1 = r10 - 8, then r1 = r0 for the
/// curve call at 5: what r1 holds there.
fn yielded_at_the_caller(callee: &[[u8; 8]]) -> Val {
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8),
        instr(0x7a, 10, 0, -8, 7), // 2: *(r10 - 8) = 7
        call_to(3, 7),
        instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0), // 4: r1 = r0
        syscall(CURVE),
        exit(),
    ];
    prog.extend_from_slice(callee);
    let (code, r) = snaps(&prog, &[0], true);
    one(&r.snapshots[&0].calls[&at_slot(&code, 5)]).raw[R1].clone()
}

#[test]
fn constants_a_callee_yields_are_the_callers_exactly() {
    // r0 = 5, or 0 where r2 is 0: 0 or 5, not every number between.
    let callee = [
        mov(0, 5),               // 7
        instr(0x55, 2, 0, 1, 0), // if r2 != 0 goto 10
        mov(0, 0),
        exit(), // 10
    ];
    assert_eq!(yielded_at_the_caller(&callee), Val::Consts([0, 5].into()));
}

#[test]
fn a_word_a_callee_loads_and_yields_is_what_the_caller_holds_there() {
    // r0 = *r1: the caller's 7.
    let callee = [instr(LDXDW, 0, 1, 0, 0), exit()];
    assert_eq!(yielded_at_the_caller(&callee), consts(7));
}

#[test]
fn a_word_a_callee_yields_and_then_writes_over_is_not_what_the_caller_held() {
    // r0 = *r1; *r1 = 9: not the caller's 7 from before the call.
    let callee = [instr(LDXDW, 0, 1, 0, 0), instr(0x7a, 1, 0, 0, 9), exit()];
    assert_ne!(yielded_at_the_caller(&callee), consts(7));
}
