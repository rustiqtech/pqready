//! What the runtime provides that a program's code does not show: its syscalls, by name and by the
//! hash a static call names them by, and what each does, as effects (`Semantics`), so the callee of
//! each call instruction (`classify_calls`); and which of the model's hypotheses the analysis takes
//! (`model`): how addresses move (`model::addressing`) and the program's allocator
//! (`model::allocator`). A value the analysis is given, not built into it, so that a tool can
//! describe another runtime release, or a syscall the tables lack, or choose what to assume,
//! without changing the crate.

use crate::{
    domain::{
        memory::{ArgMemory, ArgStart, Len, Memory},
        pointers::Pointers,
        store::{Contents, PartialStore},
    },
    effects::{
        Digest, Effects, HashFunction, MayEffect, MustEffect, WRITES_UNKNOWN,
        returns::{Outcome, ResultAt, Returns},
        summaries::settle,
        unknown,
    },
    lattice::offset::Offset,
    model::{addressing::Addressing, allocator::Allocator},
    program::code::{Call, Calls, Code, RelocCall, RelocCalls},
    sbpf::{
        OP_CALL, OP_CALLX,
        registers::{R1, R2, R3, R4},
        syscalls::syscall_hash,
    },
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

/// Agave's syscalls, by name.
///
/// VERIFY this list against Agave's syscall registry for the scanned release
/// (`create_program_runtime_environment` in the bpf_loader / syscalls crate). A missing name only
/// means its calls are reported as "unresolved static call hashes" or "unknown imports" instead of
/// being named, so nothing is silently dropped.
const AGAVE_SYSCALLS: &[&str] = &[
    "sol_secp256k1_recover",
    "sol_curve_validate_point",
    "sol_curve_group_op",
    "sol_curve_multiscalar_mul",
    "sol_curve_decompress",
    "sol_curve_pairing_map",
    "sol_alt_bn128_group_op",
    "sol_alt_bn128_compression",
    "sol_big_mod_exp",
    "sol_poseidon",
    "abort",
    "sol_panic_",
    "sol_log_",
    "sol_log_64_",
    "sol_log_pubkey",
    "sol_log_compute_units_",
    "sol_log_data",
    "sol_create_program_address",
    "sol_try_find_program_address",
    "sol_sha256",
    "sol_sha512",
    "sol_keccak256",
    "sol_blake3",
    "sol_get_clock_sysvar",
    "sol_get_epoch_schedule_sysvar",
    "sol_get_fees_sysvar",
    "sol_get_rent_sysvar",
    "sol_get_epoch_rewards_sysvar",
    "sol_get_last_restart_slot",
    "sol_get_sysvar",
    "sol_get_epoch_stake",
    "sol_memcpy_",
    "sol_memmove_",
    "sol_memcmp_",
    "sol_memset_",
    "sol_invoke_signed_c",
    "sol_invoke_signed_rust",
    "sol_invoke_signed_v2",
    "sol_alloc_free_",
    "sol_set_return_data",
    "sol_get_return_data",
    "sol_get_processed_sibling_instruction",
    "sol_get_stack_height",
    "sol_remaining_compute_units",
];

/// The runtime as the analysis sees it: its syscalls, and what each of them does; how it takes an
/// address moved by a number; and the program's allocator, where the analysis takes one
/// (`model::allocator::Allocator`).
#[derive(Debug, Clone)]
pub struct Semantics {
    /// Each syscall's name, by the hash a static call names it by (`sbpf::syscalls::syscall_hash`).
    names: FxHashMap<u32, String>,
    /// The effects of the syscalls whose effects are known, by name.
    effects: FxHashMap<String, Effects>,
    pub addressing: Addressing,
    pub allocator: Option<Allocator>,
}

impl Semantics {
    /// Agave's syscalls (`AGAVE_SYSCALLS`), with the effects of those whose effects are known
    /// (`agave_effects`); addresses taken exactly (`Addressing::Exact`); no allocator.
    pub fn agave_default() -> Semantics {
        Semantics {
            names: AGAVE_SYSCALLS
                .iter()
                .map(|&name| (syscall_hash(name), name.to_string()))
                .collect(),
            effects: agave_effects(),
            addressing: Addressing::Exact,
            allocator: None,
        }
    }

    /// These semantics, taking addresses moved as `addressing` says.
    pub fn with_addressing(self, addressing: Addressing) -> Semantics {
        Semantics { addressing, ..self }
    }

    /// These semantics, with the program's allocator `allocator`, or none.
    pub fn with_allocator(self, allocator: Option<Allocator>) -> Semantics {
        Semantics { allocator, ..self }
    }

    /// These semantics, with the syscall `name`, doing `effects`, settled (`summaries::settle`),
    /// in place of what it did.
    ///
    /// Panics if `name`'s hash names another syscall already: the runtime cannot register both
    /// either, as a static call could not tell them apart.
    pub fn with_syscall(mut self, name: &str, mut effects: Effects) -> Semantics {
        let hash = syscall_hash(name);
        if let Some(other) = self.names.get(&hash) {
            assert_eq!(other, name, "{name} has the hash {hash:#010x} of {other}");
        }
        self.names.insert(hash, name.to_string());
        settle(&mut effects);
        self.effects.insert(name.to_string(), effects);
        self
    }

    /// Whether the runtime has the syscall `name`.
    pub fn knows(&self, name: &str) -> bool {
        self.named_by(syscall_hash(name)) == Some(name)
    }

    /// The syscall a static call names by `hash`, if the runtime has one.
    pub fn named_by(&self, hash: u32) -> Option<&str> {
        self.names.get(&hash).map(String::as_str)
    }

    /// Whether a call other than to an internal function returns, by its effects: a syscall's, by
    /// these semantics, and for anything not known, that it does.
    pub fn returns(&self, call: &Call) -> bool {
        let effects = match call {
            Call::Syscall { name, .. } => self.syscall_effects(name),
            _ => unknown(),
        };
        effects.must().returns().is_some()
    }

    /// The effects of the syscall `name`: those known, and for any other, that it may write memory
    /// not told apart (`effects::unknown`).
    pub fn syscall_effects(&self, name: &str) -> &Effects {
        self.effects.get(name).unwrap_or_else(|| unknown())
    }
}

/// The effects of Agave's syscalls whose effects are known: `sol_memcmp_` compares r1 and r2 over
/// r3 bytes and writes its result at r4, as 4 bytes, 0 where r1's memory holds what r2's does; the
/// memory syscalls write r1's memory over r3 bytes, `sol_memcpy_` and `sol_memmove_` returning with
/// what r2's held there; the hash syscalls hash r2 slices described at r1 into r3; logging writes
/// nothing. The invoke syscalls invoke the program whose ID their instruction holds, and may write
/// memory not told apart, as the program invoked may. Each returns, but `abort` and `sol_panic_`,
/// which do nothing else.
fn agave_effects() -> FxHashMap<String, Effects> {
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
        cases: BTreeMap::from([(0, Outcome::holding(copied.clone()))]),
        otherwise: Some(Outcome::default()),
    };
    let returning = hashes
        .into_iter()
        .chain(memory)
        .chain(none)
        .chain(others)
        .map(|(name, may)| {
            let returns = match name {
                "sol_memcpy_" | "sol_memmove_" => Returns::Always(Outcome::holding(copied.clone())),
                "sol_memcmp_" => compared.clone(),
                _ => Returns::Always(Outcome::default()),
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

/// The calls in `code`: each one's callee, by the relocation at it (`reloc_calls`), or by its
/// immediate: a syscall's hash, as `semantics` names syscalls, or a relative target.
pub fn classify_calls(code: &Code, reloc_calls: &RelocCalls, semantics: &Semantics) -> Calls {
    let mut calls = Calls::default();
    for (idx, i) in code.instrs.iter().enumerate() {
        let call = match i.opc {
            OP_CALLX => Call::Indirect,
            OP_CALL => {
                if let Some(rc) = reloc_calls.get(&code.file_off(idx)) {
                    match rc {
                        RelocCall::Syscall(name) => Call::Syscall {
                            name: name.clone(),
                            via_reloc: true,
                        },
                        RelocCall::Internal(t) => {
                            code.idx_at_file(*t).map_or(Call::Unknown, Call::Internal)
                        }
                    }
                } else if let Some(sc) = (i.src == 0)
                    .then(|| semantics.named_by(i.imm as u32))
                    .flatten()
                {
                    Call::Syscall {
                        name: sc.to_string(),
                        via_reloc: false,
                    }
                } else if i.imm == -1 {
                    Call::Unknown
                } else if let Some(t) = code.idx_at_slot(i.slot as i64 + 1 + i64::from(i.imm)) {
                    Call::Internal(t)
                } else if i.src == 0 {
                    Call::Unresolved(i.imm as u32)
                } else {
                    Call::Unknown
                }
            }
            _ => continue,
        };
        calls.insert(idx, call);
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agaves_syscall_names_have_no_colliding_hashes() {
        let agave = Semantics::agave_default();
        assert_eq!(agave.names.len(), AGAVE_SYSCALLS.len());
    }

    #[test]
    fn every_syscall_with_effects_is_one_agave_has() {
        let agave = Semantics::agave_default();
        assert!(agave.effects.keys().all(|name| agave.knows(name)));
    }

    #[test]
    fn a_syscall_added_is_named_by_its_hash_and_does_what_it_is_given() {
        let name = "sol_future_syscall";
        assert!(!Semantics::agave_default().knows(name));
        let semantics = Semantics::agave_default().with_syscall(name, Effects::new());
        assert_eq!(semantics.named_by(syscall_hash(name)), Some(name));
        assert!(semantics.syscall_effects(name).is_empty());
    }

    #[test]
    #[should_panic(expected = "has the hash")]
    fn a_syscall_whose_hash_names_another_is_refused() {
        // Collisions are hard to come by for real names; one stands in, renamed.
        let mut semantics = Semantics::agave_default();
        let hash = syscall_hash("sol_log_");
        semantics.names.insert(hash, "sol_log_renamed".to_string());
        let _ = semantics.with_syscall("sol_log_", Effects::new());
    }
}
