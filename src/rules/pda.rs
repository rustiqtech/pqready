//! In-program PDA derivation (`Address::derive_program_address` and the like): SHA-256 over the
//! seeds, the program ID and "ProgramDerivedAddress", then `sol_curve_validate_point` on the
//! digest, to make sure it is not an Ed25519 point. That check relies on no elliptic-curve
//! security: a PDA has no private key to recover.

use sbpf_analysis::{
    domain::closed::Place,
    observe::snapshots::{AtCall, RangeSnapshots},
    program::regions::{self, DataRegion},
    sbpf::{
        Call,
        registers::{R1, R2, R3},
    },
};
use std::collections::BTreeSet;

const PDA_MARKER: &[u8] = b"ProgramDerivedAddress";
/// `sol_curve_validate_point`'s curve ID for Ed25519 (`CURVE25519_EDWARDS`).
const EDWARDS: i64 = 0;
/// Seeds, bump, program ID and marker: no derivation hashes more slices.
const MAX_SLICES: i64 = 16 + 3;

/// The `sol_curve_validate_point` call sites in one code region (`range`) that check a derived PDA.
pub fn off_curve_checks(range: &RangeSnapshots, data: &[DataRegion]) -> BTreeSet<usize> {
    let RangeSnapshots {
        calls, snapshots, ..
    } = range;
    let calls_syscall = |site: &usize, syscall: &str| matches!(calls.get(site), Some(Call::Syscall { name, .. }) if name == syscall);
    let mut checks = BTreeSet::new();
    for fs in snapshots.values() {
        // Where a derivation leaves its hash, on any path.
        let derived: Vec<Place> = fs
            .calls
            .iter()
            .filter(|(site, _)| calls_syscall(site, "sol_sha256"))
            .flat_map(|(_, states)| states)
            .filter(|c| hashes_marker(c, data))
            .filter_map(|c| c.raw[R3].place().filter(|p| p.has_known_offset()))
            .collect();
        // A check removes the call from the evidence, so it must check a derived hash on every
        // path.
        let checks_derived = |c: &AtCall| {
            c.raw[R1].single() == Some(EDWARDS)
                && c.raw[R2]
                    .place()
                    .is_some_and(|p| p.has_known_offset() && derived.contains(&p))
        };
        checks.extend(
            fs.calls
                .iter()
                .filter(|(site, states)| {
                    calls_syscall(site, "sol_curve_validate_point")
                        && states.iter().all(checks_derived)
                })
                .map(|(site, _)| *site),
        );
    }
    checks
}

/// Whether a hash call given `c` hashes the PDA marker in loaded data among its slices (r1 = array,
/// r2 = count).
fn hashes_marker(c: &AtCall, data: &[DataRegion]) -> bool {
    let (Some(array), Some(n)) = (c.raw[R1].place(), c.raw[R2].single()) else {
        return false;
    };
    (0..n.min(MAX_SLICES)).any(|i| {
        let address = c.slot(array.offset(16 * i)).and_then(|v| v.single());
        let len = c.slot(array.offset(16 * i + 8)).and_then(|v| v.single());
        matches!((address, len), (Some(a), Some(l))
            if l == PDA_MARKER.len() as i64
                && regions::bytes_at(data, a as u64, PDA_MARKER.len()) == Some(PDA_MARKER))
    })
}
