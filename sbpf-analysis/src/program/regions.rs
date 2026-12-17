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
