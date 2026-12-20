//! Solana's runtime, as the analysis is given it (`agave`): Agave's syscalls, by name, with what
//! those whose effects are known do, in the shapes the analysis takes syscalls in
//! (`sbpf_analysis::effects::syscalls`); the heap it gives a program (`MAX_HEAP_BYTES`, zero-filled);
//! and the syscall handing out heap memory itself (`sol_alloc_free_`). And the hash functions its
//! syscalls compute (`HashFunction`), by the names the analysis carries them under.

use sbpf_analysis::{
    domain::{
        memory::{ArgMemory, Found, Len, Number},
        pointers::Pointers,
    },
    effects::{
        Digest, Effects,
        syscalls::{comparing, copying, filling, hashing, invoking, returning, stopping},
    },
    lattice::offset::Offset,
    model::allocator::RuntimeHeap,
    sbpf::registers::{R1, R2, R3, R4, R5},
    semantics::Semantics,
};

/// A hash function one of Agave's syscalls computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HashFunction {
    Sha256,
    Keccak256,
    Blake3,
}

impl HashFunction {
    /// Bytes of every hash function's output.
    pub const DIGEST_LEN: i64 = 32;

    /// Every hash function a syscall computes.
    pub const ALL: [HashFunction; 3] = [
        HashFunction::Sha256,
        HashFunction::Keccak256,
        HashFunction::Blake3,
    ];

    /// The syscall computing this hash function, which is also the name a digest it computes
    /// carries (`Digest::function`).
    pub const fn syscall(self) -> &'static str {
        match self {
            HashFunction::Sha256 => "sol_sha256",
            HashFunction::Keccak256 => "sol_keccak256",
            HashFunction::Blake3 => "sol_blake3",
        }
    }

    /// The hash function `digest` was computed with, where Agave's syscalls compute it.
    pub fn of(digest: &Digest) -> Option<HashFunction> {
        HashFunction::ALL
            .into_iter()
            .find(|f| f.syscall() == digest.function)
    }
}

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

/// The number of signers an invoke syscall adds: `sol_invoke_signed_rust` and `_c` take the signer
/// seeds as an address and a count, in r4 and r5, one entry per program-derived address the
/// invoking program signs as. VERIFY `sol_invoke_signed_v2`'s arguments (SIMD-0670) before
/// following its count; until then, not known.
const SIGNERS: Number = Number::Reg(R5);
const SIGNERS_V2: Number = Number::Found(Found::Unknown);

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

/// Bytes of the largest heap a transaction may request (Agave's compute budget
/// `MAX_HEAP_FRAME_BYTES`, 256 KiB).
pub const MAX_HEAP_BYTES: u64 = 256 * 1024;

/// Agave's runtime: its syscalls (`AGAVE_SYSCALLS`), with the effects of those whose effects are
/// known (`agave_effects`); the heap it gives a program, the largest a transaction may request,
/// zero-filled (VERIFY: agave `program-runtime`'s `create_vm!` takes the heap from its memory pool,
/// `mem_pool.rs`, zero-filled; the SDK allocator's branch for its first allocation relies on it);
/// and `sol_alloc_free_`, handing out heap memory itself. Addresses are taken exactly, and no
/// allocator, until the analysis is told otherwise (`Semantics::with_addressing`).
pub fn agave() -> Semantics {
    let named = AGAVE_SYSCALLS
        .iter()
        .fold(Semantics::new(), |s, name| s.with_named(name));
    agave_effects()
        .into_iter()
        .fold(named, |s, (name, effects)| s.with_syscall(name, effects))
        .with_heap(RuntimeHeap {
            bytes: MAX_HEAP_BYTES,
            zero_filled: true,
        })
        .with_heap_allocator("sol_alloc_free_")
}

/// The effects of Agave's syscalls whose effects are known: `sol_memcmp_` compares r1 and r2 over
/// r3 bytes and writes its result at r4; the memory syscalls write r1's memory over r3 bytes,
/// `sol_memcpy_` and `sol_memmove_` copying r2's there; the hash syscalls hash r2 slices described
/// at r1 into 32 bytes at r3; logging only returns. The invoke syscalls invoke the program whose ID
/// their instruction holds (`RUST_INSTRUCTION_ID`, `C_INSTRUCTION_ID`). Each returns, but `abort`
/// and `sol_panic_`, which do nothing else.
fn agave_effects() -> Vec<(&'static str, Effects)> {
    let hashes = HashFunction::ALL.map(|f| {
        let effects = hashing(f.syscall(), R1, R2, R3, HashFunction::DIGEST_LEN);
        (f.syscall(), effects)
    });
    let logs = [
        "sol_log_",
        "sol_log_64_",
        "sol_log_pubkey",
        "sol_log_compute_units_",
        "sol_log_data",
    ]
    .map(|name| (name, returning()));
    let others = [
        ("sol_memcpy_", copying(R1, R2, R3)),
        ("sol_memmove_", copying(R1, R2, R3)),
        ("sol_memset_", filling(R1, R3)),
        ("sol_memcmp_", comparing(R1, R2, R3, R4)),
        (
            "sol_invoke_signed_rust",
            invoking(RUST_INSTRUCTION_ID, SIGNERS),
        ),
        ("sol_invoke_signed_c", invoking(C_INSTRUCTION_ID, SIGNERS)),
        (
            "sol_invoke_signed_v2",
            invoking(C_INSTRUCTION_ID, SIGNERS_V2),
        ),
        ("sol_panic_", stopping()),
        ("abort", stopping()),
    ];
    hashes.into_iter().chain(logs).chain(others).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sbpf_analysis::{
        domain::{
            memory::{ArgStart, Memory},
            store::{Contents, PartialStore},
        },
        effects::{MayEffect, unknown},
    };

    #[test]
    fn agaves_syscall_names_have_no_colliding_hashes() {
        // `with_named` refuses a name whose hash names another.
        let agave = agave();
        assert!(AGAVE_SYSCALLS.iter().all(|name| agave.knows(name)));
    }

    #[test]
    fn every_syscall_with_effects_is_one_agave_has() {
        for (name, _) in agave_effects() {
            assert!(AGAVE_SYSCALLS.contains(&name), "{name}");
        }
    }

    #[test]
    fn the_copying_syscalls_return_with_what_r2_held_at_r1() {
        let agave = agave();
        let r2 = ArgStart {
            reg: R2,
            pointers: Pointers::NONE,
            offset: 0,
        };
        let r1 = ArgMemory {
            reg: R1,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len: Len::Reg(R3),
        };
        let copied = PartialStore::unit(r1, Contents::CopyOf(r2));
        for name in ["sol_memcpy_", "sol_memmove_"] {
            let returns = agave.syscall_effects(name).must().returns();
            assert_eq!(
                returns.map(|r| r.always().store),
                Some(copied.clone()),
                "{name}"
            );
        }
        let memset = agave.syscall_effects("sol_memset_").must().returns();
        assert_eq!(memset.map(|r| r.always().store), Some(PartialStore::new()));
    }

    #[test]
    fn every_syscall_returns_but_those_that_stop() {
        let agave = agave();
        for stops in ["abort", "sol_panic_"] {
            assert!(agave.syscall_effects(stops).is_empty(), "{stops}");
        }
        for returns in [
            "sol_log_",
            "sol_memcpy_",
            "sol_sha256",
            "sol_invoke_signed_c",
        ] {
            let effects = agave.syscall_effects(returns);
            assert!(effects.must().returns().is_some(), "{returns}");
        }
    }

    #[test]
    fn memcmp_writes_its_result_through_r4_and_a_syscall_agave_lacks_may_write_anything() {
        let agave = agave();
        let result = MayEffect::Writes(Memory::Arg(ArgMemory {
            reg: R4,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len: Len::Fixed(4),
        }));
        assert!(
            agave
                .syscall_effects("sol_memcmp_")
                .may()
                .any(|e| *e == result)
        );
        assert_eq!(agave.syscall_effects("sol_unknown_"), unknown());
    }

    #[test]
    fn a_digest_names_the_hash_function_its_syscall_computes() {
        let agave = agave();
        for f in HashFunction::ALL {
            let digest = agave
                .syscall_effects(f.syscall())
                .may()
                .find_map(|e| match e {
                    MayEffect::Hashes(d) => Some(*d),
                    _ => None,
                });
            assert_eq!(digest.as_ref().and_then(HashFunction::of), Some(f));
        }
    }

    #[test]
    fn agaves_heap_is_the_largest_a_transaction_may_request_zero_filled() {
        let agave = agave();
        assert_eq!(agave.heap.bytes, 256 * 1024);
        assert!(agave.heap.zero_filled);
        assert!(agave.hands_out_heap("sol_alloc_free_"));
    }
}
