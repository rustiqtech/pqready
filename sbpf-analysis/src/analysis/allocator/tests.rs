use crate::{
    analysis::{
        Heap,
        allocator::{
            infer::{NotModelled, allocator},
            proof::Obligation,
        },
        analyze_range,
    },
    domain::{
        memory::{ArgMemory, Memory},
        pointers::Pointers,
        store::Contents,
    },
    effects::{Effects, MayEffect},
    lattice::const_set::ConstSet,
    model::{
        addressing::Addressing,
        allocator::{Allocator, CursorAccess, RuntimeHeap},
    },
    observe::snapshots::Snapshots,
    program::code::{Code, RelocCalls},
    sbpf::{self, memory_map::MM_HEAP_START, registers::R1},
    semantics::classify_calls,
    testing::{LDXDW, STXDW, call_to, exit, instr, lddw, mov, syscall},
};
use std::collections::BTreeSet;

const CURSOR: i64 = MM_HEAP_START as i64;

/// The SDK's allocator, inlined (`BumpAllocator::alloc`, as compiled): the cursor read, the heap's
/// top where it holds zero, less the size in `size`, saturating; rounded down to 8; null below the
/// cursor's word, jumping to the second slot after it, else stored, and in r0 (23 slots).
fn allocation(size: u8) -> Vec<[u8; 8]> {
    let [c0, c1] = lddw(4, CURSOR);
    let [t0, t1] = lddw(0, CURSOR + 0x8000);
    let [m0, m1] = lddw(5, CURSOR + 8);
    let [s0, s1] = lddw(4, CURSOR);
    vec![
        c0,
        c1,                       // 0: r4 = cursor's address
        instr(LDXDW, 4, 4, 0, 0), // 2: r4 = *r4
        t0,
        t1,                                    // 3: r0 = the heap's top
        instr(0x15, 4, 0, 1, 0),               // 5: if r4 == 0 goto 7
        instr(sbpf::OP_MOV64_REG, 0, 4, 0, 0), // 6: r0 = r4
        instr(sbpf::OP_MOV64_REG, 5, 0, 0, 0), // 7: r5 = r0
        instr(0x1f, 5, size, 0, 0),            // 8: r5 -= size
        mov(6, 0),                             // 9
        mov(7, 1),                             // 10
        instr(0x2d, 5, 0, 1, 0),               // 11: if r5 > r0 goto 13
        mov(7, 0),                             // 12
        instr(0x55, 7, 0, 1, 0),               // 13: if r7 != 0 goto 15
        instr(sbpf::OP_MOV64_REG, 6, 5, 0, 0), // 14: r6 = r5
        instr(0x57, 6, 0, 0, -8),              // 15: r6 &= -8
        m0,
        m1,                      // 16: r5 = cursor + 8
        instr(0x2d, 5, 6, 5, 0), // 18: if r5 > r6 goto 24
        s0,
        s1,                                    // 19: r4 = cursor's address
        instr(STXDW, 4, 6, 0, 0),              // 21: *r4 = r6
        instr(sbpf::OP_MOV64_REG, 0, 6, 0, 0), // 22: r0 = r6
    ]
}

/// `prog`, its calls classified, analysed from slot 0 with the allocator where it is proved.
fn analysed(
    prog: &[[u8; 8]],
) -> (
    Code,
    Heap,
    crate::interpret::range::Analysis<crate::observe::snapshots::RawSnapshots>,
) {
    let text: Vec<u8> = prog.concat();
    let mut code = Code::decode(&text, 0, 0);
    code.model_alu = true;
    let semantics = crate::testing::runtime().with_addressing(Addressing::WithinBlock);
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    let roots = BTreeSet::from([0]);
    let (analysis, heap) = analyze_range(&code, &calls, &roots, &semantics, &|| {
        Snapshots::new(&code, &calls)
    });
    (code, heap, analysis)
}

/// Where the test runtime's heap ends (`testing::runtime`): 256 KiB into the heap's region.
const HEAP_END: u64 = MM_HEAP_START + 256 * 1024;

/// Whether a function with `effects` yields a block handed out during the call, or null, at every
/// return.
fn yields_a_block(effects: &Effects) -> bool {
    let returns = effects.must().returns();
    let yields = returns.and_then(|r| r.always().yields);
    matches!(yields, Some(Contents::Word(w)) if w.fresh_or_below_stack().is_some())
}

/// An allocation of r1 bytes returning the block, or null at slot 23 on.
fn alloc_function() -> Vec<[u8; 8]> {
    let mut prog = allocation(1);
    prog.extend([exit(), mov(0, 0), exit()]); // 23: exit; 24: r0 = 0; 25: exit
    prog
}

#[test]
fn the_sdks_allocator_inlined_is_proved_and_returns_a_block_of_its_own() {
    let (_, heap, analysis) = analysed(&alloc_function());
    let cursor = MM_HEAP_START;
    let heap_end = HEAP_END;
    assert_eq!(heap, Heap::Proved(Allocator { cursor, heap_end }));
    assert_eq!(heap.to_string(), "bump_down at 0x300000000");
    // It yields the block it handed out, or null.
    assert!(yields_a_block(&analysis.summaries[&0]));
}

/// The cursor read and, where past its word, stored 8 higher (at slot 9), then `then` (slot 10 on,
/// where slot 5 jumps past the store, to `then`'s second slot).
fn cursor_moved_up(then: [[u8; 8]; 2]) -> Vec<[u8; 8]> {
    let [c0, c1] = lddw(4, CURSOR);
    let [m0, m1] = lddw(2, CURSOR + 8);
    vec![
        c0,
        c1,                       // 0
        instr(LDXDW, 1, 4, 0, 0), // 2: r1 = *cursor
        m0,
        m1,                                    // 3
        instr(0x2d, 2, 1, 5, 0),               // 5: if r2 > r1 goto 11
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 8), // 6: r1 += 8
        c0,
        c1,                       // 7
        instr(STXDW, 4, 1, 0, 0), // 9: *cursor = r1
        then[0],
        then[1], // 11
    ]
}

#[test]
fn a_cursor_moved_up_is_not_the_model() {
    let (_, heap, _) = analysed(&cursor_moved_up([exit(), exit()]));
    assert_eq!(
        heap,
        Heap::NotModelled(NotModelled::Unproved(Obligation::CursorMonotone, 9 * 8))
    );
}

#[test]
fn what_does_not_hold_in_a_callee_is_found_before_its_callers_are_analysed() {
    // The root (0 to 11) moves the cursor up at 9, then calls a function (12 on) that does at 21:
    // the callee, analysed first, is where the analysis with the model stops.
    let mut prog = cursor_moved_up([call_to(10, 12), exit()]);
    prog.extend(cursor_moved_up([exit(), exit()]));
    let (_, heap, _) = analysed(&prog);
    assert_eq!(
        heap,
        Heap::NotModelled(NotModelled::Unproved(Obligation::CursorMonotone, 21 * 8))
    );
}

#[test]
fn a_write_into_a_block_handed_out_keeps_what_argument_memory_holds() {
    // *(r1 + 0) = 7; the allocation of r2 bytes; *(r6 + 0) = 5, which null skips: r1's word still
    // holds 7.
    let mut prog = vec![instr(0x7a, 1, 0, 0, 7)];
    prog.extend(allocation(2));
    prog.extend([instr(0x7a, 6, 0, 0, 5), exit()]);
    let (_, heap, analysis) = analysed(&prog);
    assert!(matches!(heap, Heap::Proved(_)), "{heap}");
    let returns = analysis.summaries[&0].must().returns().expect("returns");
    let stores: Vec<_> = returns.outcomes().map(|o| &o.store).collect();
    let word = ArgMemory::word(R1, Pointers::NONE, 0);
    let seven = Contents::Constant {
        width: 8,
        values: ConstSet::from([7]),
    };
    assert!(
        stores.iter().all(|store| store.get(&word) == Some(&seven)),
        "{returns:?}"
    );
}

#[test]
fn a_block_a_call_hands_out_is_fresh_at_the_caller() {
    // The root: *(r1 + 0) = 7; r0 = alloc(r1 = 16); *(r0 + 0) = 5; r1's word still holds 7.
    let mut prog = vec![
        instr(0x7a, 1, 0, 0, 7),               // 0
        instr(sbpf::OP_MOV64_REG, 9, 1, 0, 0), // 1: r9 = r1
        mov(1, 16),                            // 2
        call_to(3, 8),                         // 3
        instr(0x15, 0, 0, 1, 0),               // 4: if r0 == 0 goto 6
        instr(0x7a, 0, 0, 0, 5),               // 5: *r0 = 5
        instr(sbpf::OP_MOV64_REG, 1, 9, 0, 0), // 6: r1 = r9
        exit(),                                // 7
    ];
    prog.extend(alloc_function()); // 8
    let (code, heap, analysis) = analysed(&prog);
    assert!(matches!(heap, Heap::Proved(_)), "{heap}");
    let callee = code.idx_at_slot(8).unwrap();
    assert!(yields_a_block(&analysis.summaries[&callee]));
    // The caller's write through r0 is into the block, which its callers do not see.
    let written: Vec<_> = analysis.summaries[&0]
        .may()
        .filter_map(crate::effects::MayEffect::written)
        .collect();
    assert_eq!(written.len(), 1, "{written:?}");
}

#[test]
fn the_allocator_is_not_tried_where_the_code_shows_no_cursor_or_another_allocator() {
    let code_of = |prog: &[[u8; 8]]| {
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        code
    };
    let semantics = crate::testing::runtime();
    let none = code_of(&[mov(1, 1), exit()]);
    let calls = classify_calls(&none, &RelocCalls::default(), &semantics);
    assert_eq!(
        allocator(&none, &calls, &semantics),
        Err(NotModelled::NoCursor)
    );
    let mut runtime = alloc_function();
    runtime.push(syscall("alloc_free"));
    let code = code_of(&runtime);
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    assert_eq!(
        allocator(&code, &calls, &semantics),
        Err(NotModelled::RuntimeAllocator("alloc_free".into(), 26 * 8))
    );
    let code = code_of(&alloc_function());
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    assert_eq!(
        allocator(&code, &calls, &semantics),
        Ok(Allocator {
            cursor: MM_HEAP_START,
            heap_end: HEAP_END,
        })
    );
    // A heap the runtime does not say starts zeroed: no base for the proof.
    let unknown = semantics.clone().with_heap(RuntimeHeap::UNKNOWN);
    assert_eq!(
        allocator(&code, &calls, &unknown),
        Err(NotModelled::HeapNotZeroFilled)
    );
    // Addresses taken exactly: no block model, so no proof.
    let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
    let (_, heap) = analyze_range(&code, &calls, &BTreeSet::from([0]), &semantics, &|| {
        Snapshots::new(&code, &calls)
    });
    assert_eq!(heap, Heap::NotModelled(NotModelled::ExactAddressing));
}

#[test]
fn the_cursor_holds_zero_or_up_to_the_largest_heaps_end_and_stores_past_its_word() {
    let allocator = Allocator {
        cursor: MM_HEAP_START,
        heap_end: HEAP_END,
    };
    assert_eq!(
        allocator.held(),
        crate::lattice::wrapped::Wrapped::from_to(0, HEAP_END)
    );
    assert_eq!(
        allocator.stored(),
        (MM_HEAP_START + 8, MM_HEAP_START + 256 * 1024)
    );
    // Through r4, holding the cursor's address: its 8 bytes, loaded or stored, but no fewer and
    // none past them.
    let r4 = |n: u8| (n == 4).then_some(CURSOR);
    let access = |op: [u8; 8]| allocator.access(&Code::decode(&op, 0, 0).instrs[0], r4);
    assert_eq!(access(instr(LDXDW, 1, 4, 0, 0)), Some(CursorAccess::Load));
    assert_eq!(access(instr(STXDW, 4, 1, 0, 0)), Some(CursorAccess::Store));
    assert_eq!(access(instr(0x63, 4, 1, 0, 0)), None);
    assert_eq!(access(instr(STXDW, 4, 1, 8, 0)), None);
}

#[test]
fn two_blocks_one_call_hands_out_are_two_blocks_at_the_caller() {
    // The root: r0 = pair(r1); r2 = *(r1 + 0) - r0; if r2 > 0, *(r1 + 16) = 1. `pair` yields one
    // block and leaves another in r1's word: two blocks, whose starts differ unless both are null,
    // so the write may happen.
    let mut prog = vec![
        instr(sbpf::OP_MOV64_REG, 9, 1, 0, 0), // 0: r9 = r1
        call_to(1, 8),                         // 1: pair
        instr(LDXDW, 2, 9, 0, 0),              // 2: r2 = *r9
        instr(0x1f, 2, 0, 0, 0),               // 3: r2 -= r0
        instr(0x25, 2, 0, 1, 0),               // 4: if r2 > 0 goto 6
        exit(),                                // 5
        instr(0x7a, 9, 0, 16, 1),              // 6: *(r9 + 16) = 1
        exit(),                                // 7
        // pair: two allocations of 16 bytes; the first yielded, the second left in r1's word.
        instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0), // 8: r6 = r1
        mov(1, 16),                            // 9
        call_to(10, 17),                       // 10
        instr(sbpf::OP_MOV64_REG, 7, 0, 0, 0), // 11: r7 = r0
        mov(1, 16),                            // 12
        call_to(13, 17),                       // 13
        instr(STXDW, 6, 0, 0, 0),              // 14: *r6 = r0
        instr(sbpf::OP_MOV64_REG, 0, 7, 0, 0), // 15: r0 = r7
        exit(),                                // 16
    ];
    prog.extend(alloc_function()); // 17
    let (_, heap, analysis) = analysed(&prog);
    eprintln!("DBG {:?}", analysis.summaries[&0]);
    assert!(matches!(heap, Heap::Proved(_)), "{heap}");
    let at_16 = |m: &Memory| matches!(m, Memory::Arg(m) if m.offset.exact() == Some(16));
    let written: Vec<Memory> = analysis.summaries[&0]
        .may()
        .filter_map(MayEffect::written)
        .collect();
    assert!(written.iter().any(at_16), "{written:?}");
}
