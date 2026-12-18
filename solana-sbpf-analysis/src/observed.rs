//! What the analysis of a program observed, in the terms rules read it: each reachable function's
//! snapshots, before calls and stores (`FnSnapshots`, `AtCall`, `Store`), as a range holds them
//! (`RangeSnapshots`); values and places in closed form (`Val`, `Place`, with `ConstSet`, `Offset`,
//! `Pointers`); what functions do as their callers see it (`Effects`, `MayEffect`, `Digest`,
//! `HashFunction`), on memory named in their own terms (`Memory`, `ArgMemory`, `Len`); where such
//! memory is at an observed call (`start_at`, `place_at`) and the keys it holds there (`keys_at`);
//! and the registers. Nothing of the interpreter's own state.

pub use sbpf_analysis::{
    domain::{
        closed::{Place, Val},
        memory::{ArgMemory, Len, Memory, place_at},
        pointers::Pointers,
    },
    effects::{Digest, Effects, MayEffect, compared, hashed, invoked},
    lattice::{const_set::ConstSet, offset::Offset},
    observe::{
        memory::{Start, keys_at, start_at},
        snapshots::{AtCall, FnSnapshots, RangeSnapshots, Store},
    },
    sbpf::registers,
};

pub use crate::runtime::HashFunction;
