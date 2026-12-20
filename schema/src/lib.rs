//! The schema of the files written by pqready

use serde::{Deserialize, Serialize, Serializer};
use std::fmt;

/// Raised when files written under the previous version no longer deserialize into these
/// types. Additions that old files still satisfy (new files, enum values, Option columns) leave it
/// unchanged.
pub const SCHEMA_VERSION: u32 = 1;

pub const REPOSITORY: &str = env!("CARGO_PKG_REPOSITORY");

/// What a piece of evidence is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Crypto broken by a quantum adversary (elliptic curves, pairings, RSA).
    QuantumVulnerable,
    /// A post-quantum implementation (lattice schemes, hash-based proofs).
    PqImplementation,
    /// A syscall missing from pqready's table.
    Unknown,
}

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Class::QuantumVulnerable => "quantum_vulnerable",
            Class::PqImplementation => "pq_implementation",
            Class::Unknown => "unknown",
        }
    }
}

/// How sure the scanner is that the evidence means what its class says. Declared strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// The class's operation was found in reachable code.
    Confirmed,
    /// The class's own primitive is present, but its use couldn't be established.
    Review,
    /// Not the class's primitive, only correlated with it.
    Weak,
}

impl Confidence {
    pub fn as_str(self) -> &'static str {
        match self {
            Confidence::Confirmed => "confirmed",
            Confidence::Review => "review",
            Confidence::Weak => "weak",
        }
    }
}

/// The loader that owns a program account.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoaderVersion {
    /// BPFLoader1111111111111111111111111111111111 (deprecated).
    V1,
    /// BPFLoader2111111111111111111111111111111111.
    V2,
    /// BPFLoaderUpgradeab1e11111111111111111111111 (loader-v3, upgradeable).
    V3,
    /// LoaderV411111111111111111111111111111111111.
    V4,
}

impl LoaderVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            LoaderVersion::V1 => "v1",
            LoaderVersion::V2 => "v2",
            LoaderVersion::V3 => "v3",
            LoaderVersion::V4 => "v4",
        }
    }
}

/// The kinds of rows in vulnerable.csv.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulnerableKind {
    /// A call to a syscall.
    Syscall,
    /// A precompile or program ID, classified by the precompile rules.
    PrecompileRef,
    /// Some of an ID's 8-byte pieces as constants, without a complete compare.
    InlinePieces,
}

impl VulnerableKind {
    pub fn as_str(self) -> &'static str {
        match self {
            VulnerableKind::Syscall => "syscall",
            VulnerableKind::PrecompileRef => "precompile_ref",
            VulnerableKind::InlinePieces => "inline_pieces",
        }
    }
}

/// The kinds of rows in pq.csv.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PqKind {
    /// A scheme's constant table, found in loaded data.
    Table,
    /// A scheme's constant, found only as an instruction operand.
    Constant,
    /// hash calls that feed their own output back: walking hash chains.
    HashChain,
}

impl PqKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PqKind::Table => "table",
            PqKind::Constant => "constant",
            PqKind::HashChain => "hash_chain",
        }
    }
}

/// Where the ID of an invoked program comes from, in cpi.csv.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpiTarget {
    /// An ID the analysis reads at the call.
    Id,
    /// Memory whose bytes the analysis does not know at the call.
    Unknown,
    /// The program's input: memory reached through the entrypoint's r1, the serialized accounts
    /// and instruction data.
    Input,
    /// Memory given to any other function no call in the program reaches, by an indirect or
    /// external caller.
    Argument,
}

impl CpiTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            CpiTarget::Id => "id",
            CpiTarget::Unknown => "unknown",
            CpiTarget::Input => "input",
            CpiTarget::Argument => "argument",
        }
    }
}

/// Whether a program signs for an invocation, in cpi.csv and calls.csv: as one or more of its
/// program-derived addresses, so that the invoked program acts with the invoking program's
/// authority; adding no signer, so that it acts only with signatures the transaction carries; or
/// not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Signing {
    Signed,
    Unsigned,
    Unknown,
}

impl Signing {
    pub fn as_str(self) -> &'static str {
        match self {
            Signing::Signed => "signed",
            Signing::Unsigned => "unsigned",
            Signing::Unknown => "unknown",
        }
    }
}

/// How a scan took an address moved by a number (sbpf-analysis `semantics::addressing`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Addressing {
    /// As the VM computes it: nothing assumed.
    Exact,
    /// An address from the heap's region up stays in the regions it points into, as the program's
    /// language requires of pointer arithmetic.
    WithinBlock,
}

impl Addressing {
    pub fn as_str(self) -> &'static str {
        match self {
            Addressing::Exact => "exact",
            Addressing::WithinBlock => "within_block",
        }
    }
}

macro_rules! as_text {
    ($($t:ty),*) => {$(
        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }
        impl Serialize for $t {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }
    )*};
}
as_text!(
    Class,
    Confidence,
    LoaderVersion,
    VulnerableKind,
    PqKind,
    CpiTarget,
    Signing,
    Addressing
);

/// One row of scan_summary.csv: one per program scanned.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryRow {
    pub program_id: String,
    pub loader: LoaderVersion,
    pub upgradeable: bool,
    pub e_machine: Option<u16>,
    pub e_flags: Option<u32>,
    pub parse_ok: bool,
    /// The read or parse error, when parse_ok is false.
    pub error: String,
    pub parse_note: String,
    /// Strongest confidence among the program's quantum-vulnerable rows.
    pub vulnerable: Option<Confidence>,
    /// Strongest confidence among its post-quantum rows.
    pub post_quantum: Option<Confidence>,
    pub instructions_sysvar_compared: bool,
    /// Vulnerable IDs present but not used, as "name:rule", ';'-separated.
    pub precompile_ids_unused: String,
    pub keccak_table: bool,
    pub keccak_constants_inline: usize,
    /// `sol_curve_validate_point` calls that only to check a derived PDA is off the curve.
    pub pda_off_curve_checks: Option<usize>,
    pub unresolved_static_hashes: usize,
    pub indirect_calls: usize,
    pub roots_found: bool,
    /// Syscalls missing from pqready's table, ';'-separated.
    pub unknown_imports: String,
    /// How the scan took addresses moved by numbers; empty in files written before it was recorded.
    pub addressing: Option<Addressing>,
    /// The program's allocator as the scan took it (sbpf-analysis `heap`), one per executable
    /// range, ';'-separated: `bump_down at 0x…`, proved; `no_cursor`; or `not_modelled: ` and why,
    /// with the address it concerns. Empty in files written before it was recorded.
    pub allocator: Option<String>,
    /// How many functions' effects the analysis worked out. Empty in files written before it was
    /// recorded, as are the two after it.
    pub summaries: Option<usize>,
    /// How many of those may write memory not told apart, which makes their callers forget most.
    pub summaries_writing_unknown: Option<usize>,
    /// How often blocks' states were joined because more paths reached a block than the analysis
    /// keeps apart.
    pub ceiling_joins: Option<u64>,
}

/// One row of vulnerable.csv: one piece of evidence for quantum-vulnerable crypto.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulnerableRow {
    pub program_id: String,
    pub kind: VulnerableKind,
    /// Syscall or ID name.
    pub name: String,
    /// QuantumVulnerable, or Unknown for syscalls missing from the table.
    pub class: Class,
    pub confidence: Confidence,
    /// How it was found: "relocation", "static_call", ..., or the precompile rule.
    pub evidence: String,
    /// Call sites, rule sites, or pieces seen.
    pub count: usize,
    /// Constant r1 values at the call sites, ';'-separated.
    pub selectors: String,
    pub unknown_selector_sites: usize,
    pub unknown_argument_sites: usize,
    pub unreachable_sites: usize,
    /// Inline pieces seen, in hex, ';'-separated.
    pub matched: String,
}

/// One row of pq.csv: one piece of evidence for a post-quantum implementation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqRow {
    pub program_id: String,
    pub kind: PqKind,
    /// "ml-dsa", "ml-kem", "falcon", or a constant's name.
    pub scheme: String,
    pub class: Class,
    pub confidence: Confidence,
    /// Tables: the stored form.
    pub form: Option<String>,
    /// Tables: the virtual address, in hex.
    pub address: Option<String>,
    pub windows_matched: Option<usize>,
    pub windows_tried: Option<usize>,
    /// Tables: reachable code references.
    pub code_refs: Option<usize>,
    /// Constants: the value, in hex.
    pub matched: Option<String>,
    /// Constants: immediates found.
    pub count: Option<usize>,
}

/// One row of cpi.csv: one place a program reads the ID of a program it invokes, with one row per
/// ID where it reads several.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpiRow {
    pub program_id: String,
    /// The call's virtual address, or the function's entry's for `argument`, in hex.
    pub address: String,
    pub target: CpiTarget,
    /// Whether the program signs for the invocation; a place with several gives a row for each.
    pub signing: Signing,
    /// `id`: the invoked program's ID, in base58.
    pub invoked: Option<String>,
    /// `unknown`: what the register holds, then each pointer loaded on the way, ';'-separated.
    pub via: Option<String>,
    /// `unknown`, memory on the stack: its four 8-byte slots, ';'-separated.
    pub slots: Option<String>,
    /// `input` and `argument`: the memory, as register and offset range, or register, where in
    /// its memory each pointer on the way is, and the offset range from the last: `r1[48]`,
    /// `r1[0]->[0]`, `r2[8]->[16]->[0]`.
    pub memory: Option<String>,
}

/// One row of calls.csv: a program invoking another, with one signing. A program is named by its
/// row in the same scan's scan_summary.csv, counted from 0 after the header; one invoked but not
/// scanned, by its ID.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CallsRow {
    /// The invoking program's row in scan_summary.csv.
    pub program: usize,
    /// The invoked program's row in scan_summary.csv, where it was scanned.
    pub invoked: Option<usize>,
    /// The invoked program's ID, in base58, where it was not scanned.
    pub invoked_key: Option<String>,
    pub signing: Signing,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each value's written spelling reads back as the same value.
    fn round_trip<T>(values: &[T])
    where
        T: Copy + PartialEq + fmt::Debug + fmt::Display + Serialize + for<'de> Deserialize<'de>,
    {
        for &v in values {
            let mut w = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(Vec::new());
            w.serialize([v]).unwrap();
            let text = String::from_utf8(w.into_inner().unwrap()).unwrap();
            assert_eq!(
                text.trim_end(),
                v.to_string(),
                "{v:?} is written as its as_str"
            );
            let mut r = csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(text.as_bytes());
            let back: [T; 1] = r.deserialize().next().unwrap().unwrap();
            assert_eq!(back[0], v, "{text:?} reads back as {v:?}");
        }
    }

    #[test]
    fn enum_spellings_round_trip() {
        round_trip(&[
            Class::QuantumVulnerable,
            Class::PqImplementation,
            Class::Unknown,
        ]);
        round_trip(&[Confidence::Confirmed, Confidence::Review, Confidence::Weak]);
        round_trip(&[
            LoaderVersion::V1,
            LoaderVersion::V2,
            LoaderVersion::V3,
            LoaderVersion::V4,
        ]);
        round_trip(&[
            VulnerableKind::Syscall,
            VulnerableKind::PrecompileRef,
            VulnerableKind::InlinePieces,
        ]);
        round_trip(&[PqKind::Table, PqKind::Constant, PqKind::HashChain]);
        round_trip(&[
            CpiTarget::Id,
            CpiTarget::Unknown,
            CpiTarget::Input,
            CpiTarget::Argument,
        ]);
        round_trip(&[Signing::Signed, Signing::Unsigned, Signing::Unknown]);
    }

    #[test]
    fn confidence_orders_strongest_first() {
        assert!(
            Confidence::Confirmed < Confidence::Review && Confidence::Review < Confidence::Weak
        );
    }

    /// Rows survive a CSV write and read, with empty fields for None.
    #[test]
    fn rows_round_trip_through_csv() {
        fn check<T: Serialize + for<'de> Deserialize<'de> + PartialEq + fmt::Debug>(
            row: T,
        ) -> String {
            let mut w = csv::Writer::from_writer(Vec::new());
            w.serialize(&row).unwrap();
            let text = String::from_utf8(w.into_inner().unwrap()).unwrap();
            let back: T = csv::Reader::from_reader(text.as_bytes())
                .deserialize()
                .next()
                .unwrap()
                .unwrap();
            assert_eq!(back, row);
            text
        }
        check(SummaryRow {
            program_id: "P".into(),
            loader: LoaderVersion::V3,
            upgradeable: false,
            e_machine: None,
            e_flags: None,
            parse_ok: false,
            error: "read: missing".into(),
            parse_note: String::new(),
            vulnerable: None,
            post_quantum: Some(Confidence::Weak),
            instructions_sysvar_compared: false,
            precompile_ids_unused: "ed25519_precompile:key_list".into(),
            keccak_table: false,
            keccak_constants_inline: 0,
            pda_off_curve_checks: None,
            unresolved_static_hashes: 0,
            indirect_calls: 0,
            roots_found: false,
            unknown_imports: String::new(),
            addressing: Some(Addressing::WithinBlock),
            allocator: Some("bump_down at 0x300000000".into()),
            summaries: Some(12),
            summaries_writing_unknown: Some(3),
            ceiling_joins: Some(7),
        });
        check(VulnerableRow {
            program_id: "P".into(),
            kind: VulnerableKind::PrecompileRef,
            name: "ed25519_precompile".into(),
            class: Class::QuantumVulnerable,
            confidence: Confidence::Confirmed,
            evidence: "id_compared+sysvar_compared".into(),
            count: 5,
            selectors: String::new(),
            unknown_selector_sites: 0,
            unknown_argument_sites: 7,
            unreachable_sites: 0,
            matched: String::new(),
        });
        check(CpiRow {
            program_id: "P".into(),
            address: "0x13f8".into(),
            target: CpiTarget::Unknown,
            signing: Signing::Unknown,
            invoked: None,
            via: Some("Stack(-96);Unknown".into()),
            slots: None,
            memory: None,
        });
        check(CallsRow {
            program: 0,
            invoked: Some(7),
            invoked_key: None,
            signing: Signing::Signed,
        });
        check(CallsRow {
            program: 3,
            invoked: None,
            invoked_key: Some("11111111111111111111111111111111".into()),
            signing: Signing::Unsigned,
        });
        let text = check(PqRow {
            program_id: "P".into(),
            kind: PqKind::Constant,
            scheme: "ml-kem q".into(),
            class: Class::PqImplementation,
            confidence: Confidence::Weak,
            form: None,
            address: None,
            windows_matched: None,
            windows_tried: None,
            code_refs: None,
            matched: Some("0xd01".into()),
            count: Some(3),
        });
        assert!(
            text.lines().nth(1).unwrap().contains(",,,,,"),
            "None columns are empty fields: {text}"
        );
    }
}
