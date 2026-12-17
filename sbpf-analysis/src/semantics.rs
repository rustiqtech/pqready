//! What the runtime does that a program's code does not show: the effects of its syscalls
//! (`Semantics`). A value the analysis is given, not built into it, so that a tool can describe
//! another runtime release, or a syscall the table lacks, without changing the crate.

use crate::{
    domain::{offset::Offset, pointers::Pointers},
    effects::{
        Digest, Effects, HashFunction, MayEffect, MustEffect, WRITES_UNKNOWN,
        memory::{ArgMemory, ArgStart, Len, Memory},
        returns::{ResultAt, Returns},
        store::{Contents, PartialStore},
        summaries::settle,
        unknown,
    },
    sbpf::registers::{R1, R2, R3, R4},
};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;

/// The memory holding the ID of the program an invoke syscall invokes. `sol_invoke_signed_rust`
/// takes a `StableInstruction` (`repr(C)`: two 24-byte vectors, then the ID itself) at r1; the C
/// ABI calls take a `SolInstruction`, whose first field points to the ID.
const RUST_INSTRUCTION_ID: ArgMemory = ArgMemory {
    reg: R1,
    pointers: Pointers::NONE,
    offset: Offset::at(48),
    len: Len::Fixed(32),
};

const C_INSTRUCTION_ID: ArgMemory = ArgMemory {
    reg: R1,
    pointers: Pointers::at(0),
    offset: Offset::ZERO,
    len: Len::Fixed(32),
};

/// The runtime as the analysis sees it: each syscall's effects, by name.
#[derive(Debug, Clone)]
pub struct Semantics {
    syscalls: FxHashMap<String, Effects>,
}

impl Semantics {
    /// Agave's syscalls whose effects are known (`agave_syscalls`).
    pub fn agave_default() -> Semantics {
        Semantics {
            syscalls: agave_syscalls(),
        }
    }

    /// These semantics, with the syscall `name` having `effects`, settled (`summaries::settle`),
    /// in place of any it had. A syscall that is called by its hash must also be in the table
    /// calls are classified with (`sbpf::classify_calls`).
    pub fn with_syscall(mut self, name: &str, mut effects: Effects) -> Semantics {
        settle(&mut effects);
        self.syscalls.insert(name.to_string(), effects);
        self
    }

    /// A syscall's effects: those known, and for any other, that it may write memory not told
    /// apart (`effects::unknown`).
    pub fn syscall(&self, name: &str) -> &Effects {
        self.syscalls.get(name).unwrap_or_else(|| unknown())
    }
}

/// Agave's syscalls whose effects are known: `sol_memcmp_` compares r1 and r2 over r3 bytes and writes
/// its result at r4, as 4 bytes, 0 where r1's memory holds what r2's does; the memory syscalls
/// write r1's memory over r3 bytes, `sol_memcpy_` and `sol_memmove_` returning with what r2's held
/// there; the hash syscalls hash r2 slices described at r1 into r3; logging writes nothing. The
/// invoke syscalls invoke the program whose ID their instruction holds, and may write memory not
/// told apart, as the program invoked may. Each returns, but `abort` and `sol_panic_`, which do
/// nothing else.
fn agave_syscalls() -> FxHashMap<String, Effects> {
    let from_start = |reg, len| ArgMemory {
        reg,
        pointers: Pointers::NONE,
        offset: Offset::ZERO,
        len,
    };
    let at = |reg, len| Memory::Arg(from_start(reg, len));
    let hashes = HashFunction::ALL.map(|function| {
        let digest = Digest {
            function,
            slices: at(R1, Len::Reg(R2)),
            output: at(R3, Len::Fixed(HashFunction::DIGEST_LEN)),
        };
        (function.syscall(), vec![MayEffect::Hashes(digest)])
    });
    let memory = ["sol_memcpy_", "sol_memmove_", "sol_memset_"]
        .map(|name| (name, vec![MayEffect::Writes(at(R1, Len::Reg(R3)))]));
    let none = [
        "sol_log_",
        "sol_log_64_",
        "sol_log_pubkey",
        "sol_log_compute_units_",
        "sol_log_data",
    ]
    .map(|name| (name, vec![]));
    let others = [
        (
            "sol_memcmp_",
            vec![
                MayEffect::Compares(at(R1, Len::Reg(R3))),
                MayEffect::Compares(at(R2, Len::Reg(R3))),
                MayEffect::Writes(at(R4, Len::Fixed(4))),
            ],
        ),
        (
            "sol_invoke_signed_rust",
            vec![
                MayEffect::Invokes(Memory::Arg(RUST_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
        (
            "sol_invoke_signed_c",
            vec![
                MayEffect::Invokes(Memory::Arg(C_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
        (
            "sol_invoke_signed_v2",
            vec![
                MayEffect::Invokes(Memory::Arg(C_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
    ];
    let r2 = ArgStart {
        reg: R2,
        pointers: Pointers::NONE,
        offset: 0,
    };
    let copied = PartialStore::unit(from_start(R1, Len::Reg(R3)), Contents::CopyOf(r2));
    let compared = Returns::By {
        result: ResultAt::Memory(from_start(R4, Len::Fixed(4))),
        cases: BTreeMap::from([(0, copied.clone())]),
        otherwise: Some(PartialStore::new()),
    };
    let returning = hashes
        .into_iter()
        .chain(memory)
        .chain(none)
        .chain(others)
        .map(|(name, may)| {
            let returns = match name {
                "sol_memcpy_" | "sol_memmove_" => Returns::Always(copied.clone()),
                "sol_memcmp_" => compared.clone(),
                _ => Returns::Always(PartialStore::new()),
            };
            let mut effects: Effects = may.into_iter().collect();
            effects.insert(MustEffect::Returns(returns));
            (name, effects)
        });
    let stopping = ["sol_panic_", "abort"].map(|name| (name, Effects::new()));
    returning
        .chain(stopping)
        .map(|(name, mut effects)| {
            settle(&mut effects);
            (name.to_string(), effects)
        })
        .collect()
}
