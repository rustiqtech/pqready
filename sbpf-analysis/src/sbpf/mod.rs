//! The SBPF instruction set: instructions (`Instr`), their classes and the sizes they load and
//! store; the register file (`registers`), the VM's memory map (`memory_map`), and how static calls
//! name syscalls (`syscalls`). A program's decoded code is the loader's (`program::code`).
//!
//! Instructions are addressed by slot (8 bytes); `lddw` occupies two slots. Jump targets are `slot
//! + 1 + off`, relative call targets `slot + 1 + imm`.

pub mod memory_map;
pub mod registers;
pub mod syscalls;

pub const OP_LDDW: u8 = 0x18;
pub const OP_JA: u8 = 0x05;
pub const OP_CALL: u8 = 0x85;
pub const OP_CALLX: u8 = 0x8d;
pub const OP_EXIT: u8 = 0x95;
/// `return` in newer SBPF versions; unused in legacy, so safe to treat as exit.
pub const OP_RETURN: u8 = 0x9d;
pub const OP_MOV64_IMM: u8 = 0xb7;
pub const OP_MOV32_IMM: u8 = 0xb4;
pub const OP_MOV64_REG: u8 = 0xbf;
pub const OP_MOV32_REG: u8 = 0xbc;
pub const OP_ADD64_IMM: u8 = 0x07;
pub const OP_SUB64_IMM: u8 = 0x17;
pub const OP_ADD64_REG: u8 = 0x0f;

const CLASS_MASK: u8 = 0x07;
const CLASS_ST: u8 = 0x02;
const CLASS_STX: u8 = 0x03;
const CLASS_JMP: u8 = 0x05;
const CLASS_JMP32: u8 = 0x06;

#[derive(Clone, Copy, Debug)]
pub struct Instr {
    pub slot: usize,
    pub opc: u8,
    pub dst: u8,
    pub src: u8,
    pub off: i16,
    pub imm: i32,
    /// Full 64-bit immediate for `lddw`; equals `imm` otherwise.
    pub imm64: i64,
    /// Length in slots (2 for `lddw`).
    pub len: usize,
}

pub fn is_cond_jump(opc: u8) -> bool {
    opc & CLASS_MASK == CLASS_JMP
        && !matches!(opc, OP_JA | OP_CALL | OP_CALLX | OP_EXIT | OP_RETURN)
}

/// A conditional jump comparing the low 32 bits of its operands. The class has no unconditional
/// jump, call or exit in SBPF (sbpf `ebpf.rs`: `JEQ32_IMM` to `JSLE32_REG`).
pub fn is_cond_jump32(opc: u8) -> bool {
    opc & CLASS_MASK == CLASS_JMP32 && !matches!(opc & 0xf0, 0x00 | 0x80 | 0x90)
}

pub fn is_store(opc: u8) -> bool {
    matches!(opc & CLASS_MASK, CLASS_ST | CLASS_STX)
}

/// Whether a store writes a register (class STX) rather than an immediate (class ST).
pub fn stores_register(opc: u8) -> bool {
    opc & CLASS_MASK == CLASS_STX
}

/// Whether the 64-bit add/sub encodings of this SBPF version (from `e_flags`) mean what they mean
/// in V0. False for V2, which swaps the operands of `sub` with an immediate and reassigns
/// instruction classes, and for values sbpf treats as reserved. Source: sbpf `program.rs`
/// (SBPFVersion features) and `elf.rs` (`e_flags` mapping).
pub fn models_alu(e_flags: u32) -> bool {
    matches!(e_flags, 0 | 1 | 3 | 4)
}

/// Whether this SBPF version (from `e_flags`) has 32-bit conditional jumps: V3 and V4
/// (SIMD-0377). V2 uses the same instruction class for memory instructions. Source: sbpf
/// `program.rs`, `enable_jmp32`.
pub fn has_jmp32(e_flags: u32) -> bool {
    matches!(e_flags, 3 | 4)
}

/// `sub64` with a register.
pub const OP_SUB64_REG: u8 = 0x1f;

/// `mul64` by an immediate.
pub const OP_MUL64_IMM: u8 = 0x27;

/// `lsh64` by an immediate.
pub const OP_LSH64_IMM: u8 = 0x67;

pub const OP_XOR64_IMM: u8 = 0xa7;

pub const OP_XOR64_REG: u8 = 0xaf;

/// `or64` with a register.
pub const OP_OR64_REG: u8 = 0x4f;

/// `and64` with an immediate.
pub const OP_AND64_IMM: u8 = 0x57;

/// `and64` with a register.
pub const OP_AND64_REG: u8 = 0x5f;

/// `rsh64` (logical) by an immediate.
pub const OP_RSH64_IMM: u8 = 0x77;

/// Size in bytes of a plain load from memory (LDX, BPF_MEM mode), or None.  0x61 w, 0x69 h, 0x71 b,
/// 0x79 dw.
pub fn load_size(opc: u8) -> Option<u8> {
    match opc {
        0x61 => Some(4),
        0x69 => Some(2),
        0x71 => Some(1),
        0x79 => Some(8),
        _ => None,
    }
}

/// Size in bytes of a plain store (BPF_MEM mode), or None for any other opcode.  ST (immediate
/// value): 0x62 w, 0x6a h, 0x72 b, 0x7a dw; STX (register value): 0x63, 0x6b, 0x73, 0x7b. Atomic
/// and other modes are not stores here.
pub fn store_size(opc: u8) -> Option<u8> {
    match opc {
        0x62 | 0x63 => Some(4),
        0x6a | 0x6b => Some(2),
        0x72 | 0x73 => Some(1),
        0x7a | 0x7b => Some(8),
        _ => None,
    }
}
