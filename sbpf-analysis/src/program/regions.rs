use std::sync::Arc;

pub struct DataRegion<'a> {
    pub bytes: &'a [u8],
    pub address: u64,
}

/// The `len` bytes at virtual address `a`, if one data region holds all of them.
pub fn bytes_at<'a>(regions: &[DataRegion<'a>], a: u64, len: usize) -> Option<&'a [u8]> {
    regions.iter().find_map(|&DataRegion { bytes, address }| {
        let off = usize::try_from(a.checked_sub(address)?).ok()?;
        bytes.get(off..off.checked_add(len)?)
    })
}

/// The 32 bytes at virtual address `a`, if one data region holds all of them.
pub fn entry_at(regions: &[DataRegion<'_>], a: u64) -> Option<[u8; 32]> {
    bytes_at(regions, a, 32).map(|s| s.try_into().unwrap())
}

/// The data the VM maps read-only with a program's code, owned, so that the code can carry it
/// (`program::code::Code::read_only`): the loader rejects writable sections and maps the rest as one
/// read-only region (sbpf `elf.rs`: `WritableSectionNotSupported`, `get_ro_region`), so a load from
/// a constant address in it reads what the ELF holds there, which no write changes.
#[derive(Clone, Debug, Default)]
pub struct ReadOnly(Arc<[(u64, Box<[u8]>)]>);

impl ReadOnly {
    /// The bytes of `regions`, each at its address.
    pub fn of(regions: &[DataRegion]) -> ReadOnly {
        ReadOnly(
            regions
                .iter()
                .map(|r| (r.address, Box::from(r.bytes)))
                .collect(),
        )
    }

    /// The `size` bytes (1 to 8) at address `a`, little-endian and zero-extended, as a load of them
    /// reads; None where no region holds them all.
    pub fn read(&self, a: u64, size: u8) -> Option<i64> {
        let n = usize::from(size).min(8);
        let bytes = self.0.iter().find_map(|(address, bytes)| {
            let off = usize::try_from(a.checked_sub(*address)?).ok()?;
            bytes.get(off..off.checked_add(n)?)
        })?;
        let mut word = [0u8; 8];
        word[..n].copy_from_slice(bytes);
        Some(i64::from_le_bytes(word))
    }

    /// Each 8-byte word at an address that is a multiple of 8, with its address, as a load of it
    /// reads.
    pub fn words(&self) -> impl Iterator<Item = (u64, i64)> + '_ {
        self.0.iter().flat_map(|(address, bytes)| {
            let skip = address.next_multiple_of(8) - address;
            bytes
                .get(skip as usize..)
                .unwrap_or_default()
                .chunks_exact(8)
                .enumerate()
                .map(move |(n, w)| {
                    let at = address + skip + 8 * n as u64;
                    (at, i64::from_le_bytes(w.try_into().expect("8 bytes")))
                })
        })
    }

    /// Whether every one of the `len` bytes from address `a` is in it.
    pub fn holds(&self, a: u64, len: u64) -> bool {
        self.0.iter().any(|(address, bytes)| {
            a.checked_sub(*address)
                .and_then(|off| off.checked_add(len))
                .is_some_and(|end| end <= bytes.len() as u64)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_data_reads_little_endian_within_a_region() {
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let ro = ReadOnly::of(&[DataRegion {
            bytes: &bytes,
            address: 0x100,
        }]);
        assert_eq!(ro.read(0x100, 8), Some(0x0807_0605_0403_0201));
        assert_eq!(ro.read(0x101, 2), Some(0x0302));
        assert_eq!(ro.read(0x102, 8), None);
        assert_eq!(ro.read(0xff, 1), None);
        assert!(ro.holds(0x100, 9));
        assert!(!ro.holds(0x101, 9));
    }

    #[test]
    fn read_only_words_are_those_at_multiples_of_8() {
        let bytes = [9, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        let ro = ReadOnly::of(&[DataRegion {
            bytes: &bytes,
            address: 0x107,
        }]);
        let words: Vec<(u64, i64)> = ro.words().collect();
        assert_eq!(words, [(0x108, 1), (0x110, 2)]);
    }
}
