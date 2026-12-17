//! Abstract interpretation of Solana SBPF programs: what each function does with the registers,
//! its stack frame and the memory its registers point to, summarised for its callers as its
//! effects, and recorded for rules to read.
//!
//! The layers, each built on those before it:
//!
//! - `program`: the ELF as the loader lays it out: code, data, imports, roots;
//! - `sbpf`: the instruction set: decoding, registers, calls and syscalls;
//! - `flow`: control flow: basic blocks, loops and the call graph;
//! - `domain`: the abstract domains: what is known of values and memory;
//! - `interpret`: the abstract interpreter, function by function, callees first;
//! - `effects`: what a function does, as its callers see it;
//! - `solana`: facts about Solana programs over these: the programs a program invokes.
//!
//! Rules built on the crate read its facts: the snapshots `interpret` records, and the effects.

pub mod domain;
pub mod effects;
pub mod flow;
pub mod interpret;
pub mod program;
pub mod sbpf;
pub mod solana;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
