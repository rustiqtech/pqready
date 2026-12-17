//! How SBPF static calls name a syscall: by the murmur3 hash of its name (`syscall_hash`). Which
//! syscalls the runtime has is part of its semantics (`semantics::Semantics`).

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

/// The hash a static call names the syscall `name` by.
pub fn syscall_hash(name: &str) -> u32 {
    murmur3_32(name.as_bytes(), 0)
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
}
