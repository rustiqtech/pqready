//! Abstract interpretation of Solana SBPF programs: what each function does with the registers,
//! its stack frame and the memory its registers point to, summarised for its callers as its
//! effects, and shown to rules as it goes.
//!
//! The layers, each built on those before it:
//!
//! - `program`: the ELF as the loader lays it out: code, data, imports, roots;
//! - `sbpf`: the instruction set: decoding, registers, calls and syscalls;
//! - `flow`: control flow: basic blocks, loops and the call graph;
//! - `domain`: the abstract domains: what is known of values and memory;
//! - `interpret`: the abstract interpreter, function by function, callees first;
//! - `effects`: what a function does, as its callers see it;
//! - `semantics`: the runtime's syscalls and what they do, given to the analysis;
//! - `heap`: the program's allocator, determined and proved for each program, and the analysis run
//!   with it;
//! - `observe`: what rules see: each state before each instruction, through an observer;
//! - `solana`: facts about Solana programs over these: the programs a program invokes.
//!
//! Rules built on the crate analyse a range (`interpret::range::analyze_range`) with an observer
//! of their own, or the ready-made one (`observe::snapshots`), and read what it records, with the
//! functions' effects.

pub mod domain;
pub mod effects;
pub mod flow;
pub mod heap;
pub mod interpret;
pub mod observe;
pub mod program;
pub mod sbpf;
pub mod semantics;
pub mod solana;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
