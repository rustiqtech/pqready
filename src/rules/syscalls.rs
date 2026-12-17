//! The syscalls quantum-vulnerable cryptography is called through, and how strongly a call to each
//! indicates it. Every other syscall the runtime has (`semantics::Semantics::knows`) is irrelevant
//! to it.

use pqready_schema::{Class, Confidence};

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
    pub indicates: (Class, Indication),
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
        indicates: (class, indication),
        r1_meaning,
    }
}

use Class::*;
use Indication::*;

pub const SYSCALLS: &[Syscall] = &[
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
];

pub fn by_name(name: &str) -> Option<&'static Syscall> {
    SYSCALLS.iter().find(|s| s.name == name)
}
