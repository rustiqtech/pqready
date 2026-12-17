//! The syscall names the analysis recognises, and the murmur3 hashes SBPF static syscalls call
//! them by.
//!
//! VERIFY this list against Agave's syscall registry for the scanned release
//! (`create_program_runtime_environment` in the bpf_loader / syscalls crate). A missing name only
//! means its calls are reported as "unresolved static call hashes" or "unknown imports" instead of
//! being named, so nothing is silently dropped.

use rustc_hash::FxHashMap;

/// The syscalls by name.
pub const NAMES: &[&str] = &[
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

/// Whether `name` is a syscall the analysis recognises.
pub fn is_known(name: &str) -> bool {
    NAMES.contains(&name)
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

/// hash -> syscall name, for resolving static-syscall call immediates.
pub fn hash_table() -> FxHashMap<u32, &'static str> {
    NAMES
        .iter()
        .map(|&name| (syscall_hash(name), name))
        .collect()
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
        assert_eq!(hash_table().len(), NAMES.len());
    }
}
