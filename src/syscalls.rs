//! Syscall names the scanner recognises, their classification, and the murmur3 hashes used by SBPF
//! static syscalls.
//!
//! VERIFY this list against Agave's syscall registry for the scanned release
//! (`create_program_runtime_environment` in the bpf_loader / syscalls crate). A missing name only
//! means its calls are reported as "unresolved static call hashes" or "unknown imports" instead of
//! being classified, so nothing is silently dropped.

use pqready_schema::{Class, Confidence};
use rustc_hash::FxHashMap;

/// How strongly a call to a syscall indicates its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Indication {
    /// The call is the vulnerable operation itself (curve ops, pairings, ECDSA recovery).
    Direct,
    /// The call may or may not be vulnerable crypto (big_mod_exp: RSA or not).
    Ambiguous,
    /// The call is not vulnerable itself, but points to a design that usually is (Poseidon).
    Hint,
}

impl Indication {
    /// The confidence of a row for a syscall with this indication, given how many
    /// of its call sites are reachable.
    pub fn confidence(self, reachable_calls: usize) -> Confidence {
        match self {
            Indication::Direct if reachable_calls > 0 => Confidence::Confirmed,
            Indication::Direct | Indication::Ambiguous => Confidence::Review,
            Indication::Hint => Confidence::Weak,
        }
    }
}

pub struct Syscall {
    pub name: &'static str,
    pub indicates: Option<(Class, Indication)>,
    /// What register r1 means at the call site, if useful for classification.
    pub r1_meaning: &'static str,
}

const fn s(
    name: &'static str,
    class: Class,
    indication: Indication,
    r1_meaning: &'static str,
) -> Syscall {
    Syscall {
        name,
        indicates: Some((class, indication)),
        r1_meaning,
    }
}

/// A syscall irrelevant to PQ, listed so that static calls to it resolve to a name.
const fn b(name: &'static str) -> Syscall {
    Syscall {
        name,
        indicates: None,
        r1_meaning: "",
    }
}

use Class::*;
use Indication::*;

pub const SYSCALLS: &[Syscall] = &[
    // --- quantum-relevant ---
    s("sol_secp256k1_recover", QuantumVulnerable, Direct, ""),
    s(
        "sol_curve_validate_point",
        QuantumVulnerable,
        Direct,
        "curve id",
    ),
    s("sol_curve_group_op", QuantumVulnerable, Direct, "curve id"),
    s(
        "sol_curve_multiscalar_mul",
        QuantumVulnerable,
        Direct,
        "curve id",
    ),
    s(
        "sol_curve_decompress",
        QuantumVulnerable,
        Direct,
        "curve id",
    ),
    s(
        "sol_curve_pairing_map",
        QuantumVulnerable,
        Direct,
        "curve id",
    ),
    s(
        "sol_alt_bn128_group_op",
        QuantumVulnerable,
        Direct,
        "op (add/sub/mul/pairing)",
    ),
    s("sol_alt_bn128_compression", QuantumVulnerable, Direct, "op"),
    s("sol_big_mod_exp", QuantumVulnerable, Ambiguous, ""),
    s("sol_poseidon", QuantumVulnerable, Hint, "parameters"),
    // --- benign (listed so static calls to them resolve to a name) ---
    b("abort"),
    b("sol_panic_"),
    b("sol_log_"),
    b("sol_log_64_"),
    b("sol_log_pubkey"),
    b("sol_log_compute_units_"),
    b("sol_log_data"),
    b("sol_create_program_address"),
    b("sol_try_find_program_address"),
    b("sol_sha256"),
    b("sol_sha512"),
    b("sol_keccak256"),
    b("sol_blake3"),
    b("sol_get_clock_sysvar"),
    b("sol_get_epoch_schedule_sysvar"),
    b("sol_get_fees_sysvar"),
    b("sol_get_rent_sysvar"),
    b("sol_get_epoch_rewards_sysvar"),
    b("sol_get_last_restart_slot"),
    b("sol_get_sysvar"),
    b("sol_get_epoch_stake"),
    b("sol_memcpy_"),
    b("sol_memmove_"),
    b("sol_memcmp_"),
    b("sol_memset_"),
    b("sol_invoke_signed_c"),
    b("sol_invoke_signed_rust"),
    b("sol_invoke_signed_v2"),
    b("sol_alloc_free_"),
    b("sol_set_return_data"),
    b("sol_get_return_data"),
    b("sol_get_processed_sibling_instruction"),
    b("sol_get_stack_height"),
    b("sol_remaining_compute_units"),
];

pub fn by_name(name: &str) -> Option<&'static Syscall> {
    SYSCALLS.iter().find(|s| s.name == name)
}

/// murmur3_32 with seed 0, as used by SBPF to hash symbol names.
pub fn murmur3_32(data: &[u8], seed: u32) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h = seed;
    let blocks = data.len() / 4;
    for i in 0..blocks {
        let mut k = u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let tail = &data[4 * blocks..];
    let mut k1 = 0u32;
    if tail.len() >= 3 {
        k1 ^= (tail[2] as u32) << 16;
    }
    if tail.len() >= 2 {
        k1 ^= (tail[1] as u32) << 8;
    }
    if !tail.is_empty() {
        k1 ^= tail[0] as u32;
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k1;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

pub fn syscall_hash(name: &str) -> u32 {
    murmur3_32(name.as_bytes(), 0)
}

/// hash -> syscall, for resolving static-syscall call immediates.
pub fn hash_table() -> FxHashMap<u32, &'static Syscall> {
    SYSCALLS.iter().map(|s| (syscall_hash(s.name), s)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn murmur3_reference_vectors() {
        assert_eq!(murmur3_32(b"", 0), 0);
        assert_eq!(murmur3_32(b"hello", 0), 0x248b_fa47);
        assert_eq!(
            murmur3_32(b"The quick brown fox jumps over the lazy dog", 0),
            0x2e4f_f723
        );
    }

    #[test]
    fn known_syscall_hashes() {
        // Cross-checked against Python mmh3 (seed 0) and Solana's published values.
        assert_eq!(syscall_hash("abort"), 0xb6fc_1a11);
        assert_eq!(syscall_hash("sol_log_"), 0x2075_59bd);
        assert_eq!(syscall_hash("sol_secp256k1_recover"), 0x17e4_0350);
        assert_eq!(syscall_hash("sol_alt_bn128_group_op"), 0xae0c_318b);
        assert_eq!(syscall_hash("sol_curve_group_op"), 0xdd1c_41a6);
        assert_eq!(syscall_hash("sol_curve_decompress"), 0x080c_98b0);
        assert_eq!(syscall_hash("sol_sha512"), 0x9229_cdcc);
    }

    #[test]
    fn hash_table_has_no_collisions() {
        assert_eq!(hash_table().len(), SYSCALLS.len());
    }
}
