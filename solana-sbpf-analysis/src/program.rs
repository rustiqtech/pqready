//! A program as the loader lays it out: loaded from its ELF (`Program`), with how its syscalls are
//! named (`Evidence`); the data it loads (`DataRegion`, `regions`); its executable ranges decoded
//! (`Code`) and what each call instruction calls (`Call`, `Calls`); and the 32-byte entries around
//! an address in its data, for review (`inspect`).

pub use sbpf_analysis::program::{
    code::{Call, Calls, Code},
    elf::{Evidence, Inspection, Program, inspect},
    regions::{self, DataRegion},
};
