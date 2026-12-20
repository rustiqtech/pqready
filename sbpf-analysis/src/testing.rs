//! Programs built instruction by instruction, for tests of this crate and of the rules built on
//! it; a runtime for the crate's own tests (`runtime`); and the effects of hand-made functions,
//! worked out callee first (`summaries`).

use crate::{
    domain::{
        memory::{ArgMemory, Len, Number},
        pointers::Pointers,
    },
    effects::{
        Effects,
        syscalls::{comparing, copying, filling, hashing, invoking, returning, stopping},
    },
    flow::callgraph,
    interpret::summaries::{Function, of_component},
    lattice::offset::Offset,
    model::allocator::RuntimeHeap,
    observe::snapshots::FnSnapshots,
    program::code::{Call, Calls, Stops},
    sbpf::{
        self,
        registers::{R1, R2, R3, R4, R5},
        syscalls::syscall_hash,
    },
    semantics::Semantics,
};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};

/// A runtime for the crate's own tests: a syscall of each shape a runtime binds its syscalls to
/// (`effects::syscalls`), by names no runtime has, so that nothing here stands in for a real
/// runtime's table: `copy`, `fill` and `compare` over r1, r2 and r3 (`compare`'s result at r4),
/// `hash` of r2 slices described at r1 into 32 bytes at r3, `invoke` of the program whose ID r1's
/// first field points to, adding r5 signers, `log`, which only returns, and `panic`, which never does. And `observe`,
/// known by its name only, which may write memory not told apart, for tests to see the registers
/// at; `alloc_free`, handing out heap memory itself; and a 256 KiB heap, zero-filled.
pub fn runtime() -> Semantics {
    let id = ArgMemory {
        reg: R1,
        pointers: Pointers::at(0),
        offset: Offset::ZERO,
        len: Len::Fixed(32),
    };
    Semantics::new()
        .with_syscall("copy", copying(R1, R2, R3))
        .with_syscall("fill", filling(R1, R3))
        .with_syscall("compare", comparing(R1, R2, R3, R4))
        .with_syscall("hash", hashing("hash", R1, R2, R3, 32))
        .with_syscall("invoke", invoking(id, Number::Reg(R5)))
        .with_syscall("log", returning())
        .with_syscall("panic", stopping())
        .with_named("observe")
        .with_named("alloc_free")
        .with_heap_allocator("alloc_free")
        .with_heap(RuntimeHeap {
            bytes: 256 * 1024,
            zero_filled: true,
        })
}

/// One instruction: its opcode, registers, offset and immediate, as SBPF encodes them.
pub fn instr(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (src << 4) | (dst & 0x0f);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

/// `mov64 dst, imm`.
pub fn mov(dst: u8, imm: i32) -> [u8; 8] {
    instr(sbpf::OP_MOV64_IMM, dst, 0, 0, imm)
}

/// A static call to the syscall `name`, by its hash.
pub fn syscall(name: &str) -> [u8; 8] {
    instr(sbpf::OP_CALL, 0, 0, 0, syscall_hash(name) as i32)
}

/// Internal call (src = 1) from `slot` to `target`.
pub fn call_to(slot: usize, target: usize) -> [u8; 8] {
    instr(sbpf::OP_CALL, 0, 1, 0, target as i32 - slot as i32 - 1)
}

/// `exit`.
pub fn exit() -> [u8; 8] {
    instr(sbpf::OP_EXIT, 0, 0, 0, 0)
}

/// `lddw dst, v` as its two slots.
pub fn lddw(dst: u8, v: i64) -> [[u8; 8]; 2] {
    let mut hi = [0u8; 8];
    hi[4..8].copy_from_slice(&((v >> 32) as i32).to_le_bytes());
    [instr(sbpf::OP_LDDW, dst, 0, 0, v as i32), hi]
}

/// `stxdw`: an 8-byte store from a register.
pub const STXDW: u8 = 0x7b;

/// `ldxdw`: an 8-byte load into a register.
pub const LDXDW: u8 = 0x79;

/// compiler-builtins' `memcmp(r1, r2, r3)`: 8 bytes at a time while at least 8 remain (0 to
/// 26), then a byte at a time (27 to 40). The difference is returned at 41 to 43.
pub fn memcmp_in_a_loop() -> Vec<[u8; 8]> {
    vec![
        mov(0, 0),                              // 0
        instr(sbpf::OP_MOV64_REG, 4, 3, 0, 0),  // 1: r4 = r3
        instr(sbpf::OP_ADD64_IMM, 4, 0, 0, 7),  // 2
        mov(6, 15),                             // 3
        mov(5, 0),                              // 4
        instr(0x2d, 6, 4, 0x17, 0),             // 5: if r6 > r4 goto 29
        mov(5, 0),                              // 6
        mov(4, 8),                              // 7
        instr(0x6d, 4, 3, 0x12, 0),             // 8: if r4 s> r3 goto 27
        instr(sbpf::OP_MOV64_REG, 5, 3, 0, 0),  // 9: r5 = r3
        instr(0xc7, 5, 0, 0, 0x3f),             // 10: r5 s>>= 63
        instr(0x77, 5, 0, 0, 0x3d),             // 11: r5 >>= 61
        instr(sbpf::OP_MOV64_REG, 0, 3, 0, 0),  // 12: r0 = r3
        instr(sbpf::OP_ADD64_REG, 0, 5, 0, 0),  // 13: r0 += r5
        instr(0xc7, 0, 0, 0, 3),                // 14: r0 s>>= 3, the words to compare
        mov(6, 0),                              // 15
        instr(sbpf::OP_MOV64_REG, 7, 2, 0, 0),  // 16: r7 = r2
        instr(sbpf::OP_MOV64_REG, 8, 1, 0, 0),  // 17: r8 = r1
        instr(LDXDW, 9, 7, 0, 0),               // 18: r9 = *r7
        instr(LDXDW, 4, 8, 0, 0),               // 19: r4 = *r8
        instr(sbpf::OP_MOV64_REG, 5, 6, 0, 0),  // 20: r5 = r6
        instr(0x5d, 4, 9, 5, 0),                // 21: if r4 != r9 goto 27
        instr(sbpf::OP_ADD64_IMM, 7, 0, 0, 8),  // 22
        instr(sbpf::OP_ADD64_IMM, 8, 0, 0, 8),  // 23
        instr(sbpf::OP_ADD64_IMM, 6, 0, 0, 1),  // 24
        instr(sbpf::OP_MOV64_REG, 5, 0, 0, 0),  // 25: r5 = r0
        instr(0x5d, 0, 6, -9, 0),               // 26: if r0 != r6 goto 18
        instr(0x67, 5, 0, 0, 3),                // 27: r5 <<= 3
        mov(0, 0),                              // 28
        instr(0x7d, 5, 3, 0xd, 0),              // 29: if r5 s>= r3 goto 43
        instr(sbpf::OP_ADD64_REG, 1, 5, 0, 0),  // 30: r1 += r5
        instr(sbpf::OP_ADD64_REG, 2, 5, 0, 0),  // 31: r2 += r5
        instr(0x1f, 3, 5, 0, 0),                // 32: r3 -= r5
        instr(sbpf::OP_JA, 0, 0, 4, 0),         // 33: goto 38
        instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 1),  // 34
        instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 1),  // 35
        instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -1), // 36
        instr(0x15, 3, 0, 5, 0),                // 37: if r3 == 0 goto 43
        instr(0x71, 4, 2, 0, 0),                // 38: w4 = *(u8 *)r2
        instr(0x71, 5, 1, 0, 0),                // 39: w5 = *(u8 *)r1
        instr(0x1d, 5, 4, -7, 0),               // 40: if r5 == r4 goto 34
        instr(sbpf::OP_MOV64_REG, 0, 5, 0, 0),  // 41: r0 = r5
        instr(0x1f, 0, 4, 0, 0),                // 42: r0 -= r4
        exit(),                                 // 43
    ]
}

/// Every function's effects, worked out callee first as `interpret` does, from snapshots, under
/// `semantics`, every call returning: for tests that make up their functions.
pub fn summaries(
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
    semantics: &Semantics,
) -> BTreeMap<usize, Effects> {
    let entries: BTreeSet<usize> = snapshots.keys().copied().collect();
    let callees: FxHashMap<usize, Vec<usize>> = snapshots
        .iter()
        .map(|(&e, fs)| {
            let called: BTreeSet<usize> = fs
                .calls
                .keys()
                .filter_map(|site| match calls.get(site) {
                    Some(Call::Internal(t)) if entries.contains(t) => Some(*t),
                    _ => None,
                })
                .collect();
            (e, called.into_iter().collect())
        })
        .collect();
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for (members, cyclic) in callgraph::components(&entries, &callees) {
        let functions: Vec<Function> = members
            .iter()
            .map(|&entry| {
                let fs = &snapshots[&entry];
                Function {
                    entry,
                    body: &fs.body_effects,
                    calls: fs
                        .calls
                        .iter()
                        .flat_map(|(&site, states)| states.iter().map(move |c| (site, &c.raw)))
                        .collect(),
                }
            })
            .collect();
        let stops = Stops::default();
        let component = of_component(&functions, cyclic, calls, &stops, semantics, &|t| {
            found.get(&t)
        });
        found.extend(component);
    }
    found
}
