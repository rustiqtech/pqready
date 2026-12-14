//! In-program PDA derivation (`Address::derive_program_address` and the like): SHA-256 over the
//! seeds, the program ID and "ProgramDerivedAddress", then `sol_curve_validate_point` on the
//! digest, to make sure it is not an Ed25519 point. That check relies on no elliptic-curve
//! security: a PDA has no private key to recover.

use crate::{
    constprop::{FnSnapshots, Place, Val},
    regions::{self, DataRegion},
    registers::{R1, R2, R3, Regs},
    sbpf::{Call, Calls},
};
use std::collections::{BTreeMap, BTreeSet};

const PDA_MARKER: &[u8] = b"ProgramDerivedAddress";
/// `sol_curve_validate_point`'s curve ID for Ed25519 (`CURVE25519_EDWARDS`).
const EDWARDS: i64 = 0;
/// Seeds, bump, program ID and marker: no derivation hashes more slices.
const MAX_SLICES: i64 = 16 + 3;

/// The `sol_curve_validate_point` call sites in one code region that check a derived PDA.
pub fn off_curve_checks(
    snapshots: &BTreeMap<usize, FnSnapshots>,
    calls: &Calls,
    data: &[DataRegion],
) -> BTreeSet<usize> {
    let calls_syscall = |site: &usize, syscall: &str| matches!(calls.get(site), Some(Call::Syscall { name, .. }) if name == syscall);
    let mut checks = BTreeSet::new();
    for fs in snapshots.values() {
        let derived: Vec<Place> = fs
            .raw_calls
            .iter()
            .filter(|(site, regs)| {
                calls_syscall(site, "sol_sha256") && hashes_marker(fs, **site, regs, data)
            })
            .filter_map(|(_, regs)| regs[R3].place().filter(|p| p.has_known_offset()))
            .collect();
        checks.extend(
            fs.raw_calls
                .iter()
                .filter(|(site, regs)| {
                    calls_syscall(site, "sol_curve_validate_point")
                        && regs[R1].single() == Some(EDWARDS)
                        && regs[R2]
                            .place()
                            .is_some_and(|p| p.has_known_offset() && derived.contains(&p))
                })
                .map(|(site, _)| *site),
        );
    }
    checks
}

/// Whether a hash call's slices (r1 = array, r2 = count) include the PDA marker in loaded data.
fn hashes_marker(fs: &FnSnapshots, site: usize, regs: &Regs<Val>, data: &[DataRegion]) -> bool {
    let (Some(array), Some(n)) = (regs[R1].place(), regs[R2].single()) else {
        return false;
    };
    (0..n.min(MAX_SLICES)).any(|i| {
        let address = fs
            .slot_at_call(site, array.offset(16 * i))
            .and_then(|v| v.single());
        let len = fs
            .slot_at_call(site, array.offset(16 * i + 8))
            .and_then(|v| v.single());
        matches!((address, len), (Some(a), Some(l))
            if l == PDA_MARKER.len() as i64
                && regions::bytes_at(data, a as u64, PDA_MARKER.len()) == Some(PDA_MARKER))
    })
}
