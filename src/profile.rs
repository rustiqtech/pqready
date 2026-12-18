//! `pqready profile`: one row per flagged program, saying what it is, what it
//! uses quantum-vulnerable crypto for, and who controls it.
//!
//! A program is flagged when `dependencies.csv` has a row for it with class
//! `quantum_vulnerable`, `review` or `pq_implementation`. Its row combines:
//!
//! - identity: security.txt (from the ELF) and, with `--rpc`, the name and
//!   version in its on-chain IDL (legacy Anchor account, then Program Metadata);
//! - crypto roles: what each dependency row is used for, from the syscall and
//!   its selectors (curve id, BN254 operation), precompile references and PQ
//!   tables;
//! - control: the upgrade authority, whether it is a plain Ed25519 key or a
//!   program-derived address, how many programs it controls and how many of
//!   those are flagged;
//! - joins: optional labels (by program id, then by authority), reviews and
//!   activity CSVs, whose columns are copied with a prefix.
//!
//! It also writes `authorities.csv`: every upgrade authority over all
//! programs, not only flagged ones, with its kind and program counts. Every
//! program under a `key` authority can be replaced by whoever holds (or
//! recovers) that one Ed25519 private key. A `pda` authority (multisig,
//! governance) still resolves to its members' keys, which this does not see.
//!
//! Input CSVs are read by header name, so extra columns are ignored.

use crate::fetch;
use anyhow::{Context, Result, bail};
use pqready_schema::Confidence;
use rayon::prelude::*;
use serde::Deserialize;
use solana_sbpf_analysis::{address, identity};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

pub struct ProfileOpts {
    pub raw: PathBuf,
    pub scan: PathBuf,
    pub out: PathBuf,
    pub rpc: Option<String>,
    pub labels: Option<PathBuf>,
    pub reviews: Option<PathBuf>,
    pub activity: Option<PathBuf>,
    pub sort_by: Option<String>,
}

/// One dependencies.csv row, by header name.
#[derive(Debug, Clone)]
pub struct Dependency {
    pub kind: String,
    pub name: String,
    pub evidence: String,
    pub selectors: Vec<u64>,
}

/// Curve ids of the sol_curve_* syscalls (solana-define-syscall 5.3.0
/// definitions, curve25519 / bls12-381 / secp256r1); 0x80 marks big-endian.
fn curve_name(id: u64) -> &'static str {
    match id & 0x7f {
        0 => "Curve25519 Edwards",
        1 => "Ristretto255",
        4 => "BLS12-381 pairing",
        5 => "BLS12-381 G1",
        6 => "BLS12-381 G2",
        7 => "secp256r1",
        _ => "unknown curve",
    }
}

/// sol_alt_bn128_group_op operations (solana-bn254 3.2.1); 0x80 = little-endian.
fn bn254_op(op: u64) -> &'static str {
    match op & 0x7f {
        0..=2 => "BN254 G1 arithmetic",
        3 => "BN254 pairing",
        4..=6 => "BN254 G2 arithmetic",
        _ => "BN254 unknown operation",
    }
}

/// sol_alt_bn128_compression operations (solana-bn254 3.2.1).
fn bn254_compression(op: u64) -> &'static str {
    match op & 0x7f {
        0 | 1 => "BN254 G1 compression",
        2 | 3 => "BN254 G2 compression",
        _ => "BN254 unknown compression",
    }
}

/// What a dependency is used for, one role per distinct selector. Empty for
/// rows that are not roles (benign, weak PQ immediates).
pub fn roles(d: &Dependency) -> Vec<String> {
    let per_selector = |f: &dyn Fn(u64) -> String, none: &str| -> Vec<String> {
        if d.selectors.is_empty() {
            vec![none.to_string()]
        } else {
            d.selectors
                .iter()
                .map(|&s| f(s))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        }
    };
    match (d.kind.as_str(), d.name.as_str()) {
        ("syscall", "sol_secp256k1_recover") => vec!["secp256k1 ECDSA public-key recovery".into()],
        ("syscall", "sol_curve_validate_point") => per_selector(
            &|s| format!("{} point validation", curve_name(s)),
            "curve point validation",
        ),
        ("syscall", "sol_curve_group_op") => per_selector(
            &|s| format!("{} group arithmetic", curve_name(s)),
            "curve group arithmetic",
        ),
        ("syscall", "sol_curve_multiscalar_mul") => per_selector(
            &|s| format!("{} multiscalar multiplication", curve_name(s)),
            "curve multiscalar multiplication",
        ),
        ("syscall", "sol_curve_pairing_map") => {
            per_selector(&|s| format!("{} pairing", curve_name(s)), "curve pairing")
        }
        ("syscall", "sol_curve_decompress") => per_selector(
            &|s| format!("{} point decompression", curve_name(s)),
            "curve point decompression",
        ),
        ("syscall", "sol_alt_bn128_group_op") => {
            per_selector(&|s| bn254_op(s).into(), "BN254 group operation")
        }
        ("syscall", "sol_alt_bn128_compression") => {
            per_selector(&|s| bn254_compression(s).into(), "BN254 compression")
        }
        ("syscall", "sol_big_mod_exp") => vec!["big-integer modular exponentiation".into()],
        ("syscall", "sol_poseidon") => vec!["Poseidon hash".into()],
        ("precompile_ref", "ed25519_precompile") => {
            vec![format!("Ed25519 signature precompile [{}]", d.evidence)]
        }
        ("precompile_ref", "secp256k1_precompile") => {
            vec![format!("secp256k1 signature precompile [{}]", d.evidence)]
        }
        ("precompile_ref", "secp256r1_precompile") => {
            vec![format!("secp256r1 signature precompile [{}]", d.evidence)]
        }
        ("precompile_ref", "zk_elgamal_proof_program") => {
            vec![format!("ZK ElGamal proof program [{}]", d.evidence)]
        }
        _ => vec![],
    }
}

/// Coarse uses, from the roles. Several can apply.
pub fn uses(roles: &BTreeSet<String>) -> BTreeSet<&'static str> {
    let has = |s: &str| roles.iter().any(|r| r.contains(s));
    let mut u = BTreeSet::new();
    if has("BN254 pairing") || has("BLS12-381 pairing") {
        u.insert("zk_proof_verification");
    }
    if has("secp256k1") {
        u.insert("ethereum_signatures");
    }
    if has("secp256r1") {
        u.insert("passkey_signatures");
    }
    if has("Ed25519 signature") {
        u.insert("ed25519_signatures");
    }
    if has("ZK ElGamal") || has("Ristretto255") {
        u.insert("confidential_balances");
    }
    if has("BLS12-381") && !has("BLS12-381 pairing") {
        u.insert("bls_arithmetic");
    }
    if has("Curve25519 Edwards") {
        u.insert("curve25519_arithmetic");
    }
    if has("modular exponentiation") {
        u.insert("rsa_or_modexp");
    }
    u
}

/// Read a CSV into header-keyed maps.
fn read_csv(path: &Path) -> Result<Vec<BTreeMap<String, String>>> {
    let mut r =
        csv::Reader::from_path(path).with_context(|| format!("reading {}", path.display()))?;
    let headers = r.headers()?.clone();
    r.records()
        .map(|rec| {
            let rec = rec?;
            Ok(headers
                .iter()
                .zip(rec.iter())
                .map(|(h, v)| (h.to_string(), v.to_string()))
                .collect())
        })
        .collect()
}

/// Output column names, and per key its (column, value) pairs.
type Joined = (Vec<String>, HashMap<String, Vec<(String, String)>>);

/// Rows of an optional CSV keyed by the first non-empty of `keys`, other
/// columns prefixed.
fn keyed(path: Option<&Path>, keys: &[&str], prefix: &str) -> Result<Joined> {
    let Some(path) = path else {
        return Ok((vec![], HashMap::new()));
    };
    let rows = read_csv(path)?;
    let mut columns = BTreeSet::new();
    let mut map = HashMap::new();
    for row in rows {
        let Some(key) = keys
            .iter()
            .find_map(|k| row.get(*k).filter(|v| !v.is_empty()))
        else {
            continue;
        };
        let vals: Vec<_> = row
            .iter()
            .filter(|(k, _)| !keys.contains(&k.as_str()))
            // "label" in labels.csv stays "label"; other columns get the prefix.
            .map(|(k, v)| {
                (
                    if *k == prefix.trim_end_matches('_') {
                        k.clone()
                    } else {
                        format!("{prefix}{k}")
                    },
                    v.clone(),
                )
            })
            .collect();
        columns.extend(vals.iter().map(|(k, _)| k.clone()));
        map.insert(key.clone(), vals);
    }
    if map.is_empty() {
        bail!(
            "{}: no rows with a {} column",
            path.display(),
            keys.join(" or ")
        );
    }
    Ok((columns.into_iter().collect(), map))
}

#[derive(Default)]
struct Identity {
    security_txt: BTreeMap<String, String>,
    idl: Option<identity::Idl>,
    idl_address: String,
    idl_error: String,
}

/// Fetch and parse each program's IDL accounts. Legacy Anchor first, then
/// Program Metadata; the first that parses wins.
/// Per program: the IDL if one parsed, the account it came from, and the
/// parse errors otherwise.
type FetchedIdl = (Option<identity::Idl>, String, String);

fn fetch_idls(rpc: &str, programs: &[String]) -> Result<HashMap<String, FetchedIdl>> {
    let addrs: Vec<(
        String,
        address::Address,
        Option<address::Address>,
        Option<address::Address>,
    )> = programs
        .par_iter()
        .filter_map(|p| {
            let id = address::from_base58(p)?;
            Some((
                p.clone(),
                id,
                identity::legacy_idl_address(&id),
                identity::metadata_idl_address(&id),
            ))
        })
        .collect();
    let mut query = Vec::new();
    for (_, _, legacy, meta) in &addrs {
        for a in [legacy, meta].into_iter().flatten() {
            query.push(address::to_base58(a));
        }
    }
    eprintln!("fetching {} IDL accounts", query.len());
    let data: HashMap<String, Option<Vec<u8>>> = query
        .iter()
        .cloned()
        .zip(fetch::fetch_accounts(rpc, &query)?)
        .collect();

    let mut out = HashMap::new();
    for (p, id, legacy, meta) in addrs {
        let mut errors = Vec::new();
        let mut found = None;
        let candidates = [
            (
                legacy,
                &(|d: &[u8], _: &address::Address| identity::parse_legacy_idl(d))
                    as &dyn Fn(&[u8], &address::Address) -> Result<identity::Idl>,
            ),
            (meta, &identity::parse_metadata_idl),
        ];
        for (addr, parse) in candidates {
            let Some(addr) = addr else { continue };
            let a = address::to_base58(&addr);
            if let Some(Some(d)) = data.get(&a) {
                match parse(d, &id) {
                    Ok(idl) => {
                        found = Some((idl, a));
                        break;
                    }
                    Err(e) => errors.push(format!("{a}: {e:#}")),
                }
            }
        }
        let entry = match found {
            Some((idl, a)) => (Some(idl), a, String::new()),
            None => (None, String::new(), errors.join("; ")),
        };
        out.insert(p, entry);
    }
    Ok(out)
}

/// The scan_summary.csv columns profile reads.
#[derive(Deserialize)]
struct SummaryEvidence {
    program_id: String,
    vulnerable: Option<Confidence>,
    post_quantum: Option<Confidence>,
}

/// The vulnerable.csv columns profile reads.
#[derive(Deserialize)]
struct VulnerableEvidence {
    program_id: String,
    kind: String,
    name: String,
    confidence: Confidence,
    evidence: String,
    selectors: String,
}

/// The pq.csv columns profile reads.
#[derive(Deserialize)]
struct PqEvidence {
    program_id: String,
    scheme: String,
    confidence: Confidence,
    form: Option<String>,
}

/// Rows of one scan CSV, by program. Columns not named by `T` are ignored.
fn read_by_program<T: for<'de> Deserialize<'de>>(
    path: &Path,
    id: impl Fn(&T) -> &str,
) -> Result<BTreeMap<String, Vec<T>>> {
    let mut out: BTreeMap<String, Vec<T>> = BTreeMap::new();
    for row in csv::Reader::from_path(path)
        .with_context(|| format!("reading {}", path.display()))?
        .deserialize::<T>()
    {
        let r = row.with_context(|| format!("reading {}", path.display()))?;
        out.entry(id(&r).to_string()).or_default().push(r);
    }
    Ok(out)
}

/// Whether a program belongs in profile.csv: some evidence, vulnerable or PQ, at confirmed or
/// review confidence.
fn selected(s: &SummaryEvidence) -> bool {
    let counted = |c| matches!(c, Some(Confidence::Confirmed | Confidence::Review));
    counted(s.vulnerable) || counted(s.post_quantum)
}

/// Label columns for a program: matched by program ID first, then by its upgrade authority. Returns
/// how it matched ("program_id", "authority" or "") and the values.
fn label_for<'a>(
    labels: &'a HashMap<String, Vec<(String, String)>>,
    program: &str,
    authority: &str,
) -> (&'static str, Option<&'a Vec<(String, String)>>) {
    if let Some(v) = labels.get(program) {
        ("program_id", Some(v))
    } else if let Some(v) = labels.get(authority).filter(|_| !authority.is_empty()) {
        ("authority", Some(v))
    } else {
        ("", None)
    }
}

/// Order for --sort-by: numbers descending, numbers before text, text ascending, empty values last.
fn sort_key_cmp(x: &str, y: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering::{Greater, Less};
    match (x.parse::<f64>(), y.parse::<f64>()) {
        (Ok(x), Ok(y)) => y.total_cmp(&x),
        (Ok(_), Err(_)) => Less,
        (Err(_), Ok(_)) => Greater,
        _ => (x.is_empty(), x).cmp(&(y.is_empty(), y)),
    }
}

/// Per upgrade authority: programs it controls, and how many of those are flagged.
/// Takes (program ID, upgrade authority) pairs.
fn authority_counts<'a>(
    programs: impl IntoIterator<Item = (&'a str, &'a str)>,
    flagged: &BTreeSet<&str>,
) -> HashMap<&'a str, (usize, usize)> {
    let mut controls: HashMap<&str, (usize, usize)> = HashMap::new();
    for (id, authority) in programs.into_iter().filter(|(_, a)| !a.is_empty()) {
        let c = controls.entry(authority).or_default();
        c.0 += 1;
        c.1 += usize::from(flagged.contains(id));
    }
    controls
}

pub fn run(o: &ProfileOpts) -> Result<()> {
    let summary: Vec<SummaryEvidence> = csv::Reader::from_path(o.scan.join("scan_summary.csv"))?
        .deserialize()
        .collect::<Result<_, _>>()
        .context("reading scan_summary.csv")?;
    let vulnerable = read_by_program(&o.scan.join("vulnerable.csv"), |r: &VulnerableEvidence| {
        &r.program_id
    })?;
    let pq = read_by_program(&o.scan.join("pq.csv"), |r: &PqEvidence| &r.program_id)?;

    let chosen: Vec<&SummaryEvidence> = summary.iter().filter(|s| selected(s)).collect();
    let flagged: Vec<String> = chosen.iter().map(|s| s.program_id.clone()).collect();
    let flagged_set: BTreeSet<&str> = flagged.iter().map(|s| s.as_str()).collect();
    eprintln!("{} programs to profile", flagged.len());

    let programs: HashMap<String, fetch::ProgramRow> =
        csv::Reader::from_path(o.raw.join("programs.csv"))?
            .deserialize::<fetch::ProgramRow>()
            .map(|r| r.map(|p| (p.program_id.clone(), p)))
            .collect::<Result<_, _>>()?;

    // Upgrade-authority clusters over all programs and over profiled ones.
    let controls = authority_counts(
        programs
            .values()
            .map(|p| (p.program_id.as_str(), p.upgrade_authority.as_str())),
        &flagged_set,
    );
    let kinds: HashMap<&str, &'static str> = controls
        .keys()
        .map(|a| (*a, address::signer_kind(a)))
        .collect();

    let mut ids: HashMap<String, Identity> = flagged
        .par_iter()
        .map(|p| {
            let path = o.raw.join("elf").join(format!("{p}.so"));
            let security_txt = fs::read(path)
                .ok()
                .and_then(|b| identity::security_txt(&b))
                .unwrap_or_default();
            (
                p.clone(),
                Identity {
                    security_txt,
                    ..Default::default()
                },
            )
        })
        .collect();
    if let Some(rpc) = &o.rpc {
        for (p, (idl, addr, err)) in fetch_idls(rpc, &flagged)? {
            let id = ids.entry(p).or_default();
            (id.idl, id.idl_address, id.idl_error) = (idl, addr, err);
        }
    }

    let (label_cols, labels) = keyed(o.labels.as_deref(), &["program_id", "authority"], "label_")?;
    let (review_cols, reviews) = keyed(o.reviews.as_deref(), &["program_id"], "review_")?;
    let (activity_cols, activity) = keyed(o.activity.as_deref(), &["program_id"], "activity_")?;

    let mut header: Vec<String> = [
        "program_id",
        "name",
        "name_source",
        "project_url",
        "source_code",
        "contacts",
        "idl_name",
        "idl_version",
        "idl_source",
        "idl_address",
        "idl_url",
        "idl_error",
        "vulnerable",
        "post_quantum",
        "uses",
        "crypto_roles",
        "pq_implementations",
        "loader",
        "upgradeable",
        "upgrade_authority",
        "upgrade_authority_kind",
        "authority_programs",
        "authority_flagged_programs",
        "label_matched_by",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    header.extend(
        label_cols
            .iter()
            .chain(&review_cols)
            .chain(&activity_cols)
            .cloned(),
    );

    let no_rows: Vec<VulnerableEvidence> = Vec::new();
    let no_pq: Vec<PqEvidence> = Vec::new();
    let mut rows: Vec<Vec<String>> = Vec::new();
    for s in &chosen {
        let p = &s.program_id;
        let prog = programs.get(p);
        let id = ids.remove(p).unwrap_or_default();
        let st = |k: &str| id.security_txt.get(k).cloned().unwrap_or_default();
        let idl = id.idl.clone().unwrap_or_default();
        let (name, name_source) = if !st("name").is_empty() {
            (st("name"), "security_txt")
        } else if !idl.name.is_empty() {
            (idl.name.clone(), idl.source)
        } else {
            (String::new(), "")
        };

        // Roles come from evidence of use (confirmed or review); weak rows are hints only.
        let role_set: BTreeSet<String> = vulnerable
            .get(p)
            .unwrap_or(&no_rows)
            .iter()
            .filter(|v| v.confidence != Confidence::Weak)
            .map(|v| Dependency {
                kind: v.kind.clone(),
                name: v.name.clone(),
                evidence: v.evidence.clone(),
                selectors: v
                    .selectors
                    .split(';')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect(),
            })
            .flat_map(|d| roles(&d))
            .collect();
        // PQ implementations, like roles, come from confirmed or review evidence; weak rows
        // are hints only.
        let pq_impls: BTreeSet<String> = pq
            .get(p)
            .unwrap_or(&no_pq)
            .iter()
            .filter(|q| q.confidence != Confidence::Weak)
            .map(|q| match &q.form {
                Some(f) => format!("{} [{f}]", q.scheme),
                None => q.scheme.clone(),
            })
            .collect();

        let authority = prog
            .map(|p| p.upgrade_authority.clone())
            .unwrap_or_default();
        let (ap, af) = controls
            .get(authority.as_str())
            .copied()
            .unwrap_or_default();
        let (label_by, label_vals) = label_for(&labels, p, &authority);
        let join = |e: &mut Vec<String>, cols: &[String], vals: Option<&Vec<(String, String)>>| {
            for c in cols {
                e.push(
                    vals.and_then(|v| v.iter().find(|(k, _)| k == c))
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default(),
                );
            }
        };
        let text = |c: Option<Confidence>| c.map(|c| c.as_str().to_string()).unwrap_or_default();
        let mut row = vec![
            p.clone(),
            name,
            name_source.into(),
            st("project_url"),
            st("source_code"),
            st("contacts"),
            idl.name,
            idl.version,
            idl.source.into(),
            id.idl_address,
            idl.url,
            id.idl_error,
            text(s.vulnerable),
            text(s.post_quantum),
            uses(&role_set).into_iter().collect::<Vec<_>>().join(";"),
            role_set.into_iter().collect::<Vec<_>>().join(";"),
            pq_impls.into_iter().collect::<Vec<_>>().join(";"),
            prog.map(|p| p.loader.to_string()).unwrap_or_default(),
            prog.map(|p| p.upgradeable.to_string()).unwrap_or_default(),
            authority.clone(),
            kinds
                .get(authority.as_str())
                .copied()
                .unwrap_or_default()
                .into(),
            if authority.is_empty() {
                String::new()
            } else {
                ap.to_string()
            },
            if authority.is_empty() {
                String::new()
            } else {
                af.to_string()
            },
            label_by.into(),
        ];
        join(&mut row, &label_cols, label_vals);
        join(&mut row, &review_cols, reviews.get(p));
        join(&mut row, &activity_cols, activity.get(p));
        rows.push(row);
    }

    if let Some(col) = &o.sort_by {
        let i = header
            .iter()
            .position(|h| h == col)
            .with_context(|| format!("--sort-by {col}: no such column"))?;
        rows.sort_by(|a, b| sort_key_cmp(&a[i], &b[i]));
    }

    fs::create_dir_all(&o.out)?;
    let path = o.out.join("profile.csv");
    let mut w = csv::Writer::from_path(&path)?;
    w.write_record(&header)?;
    for r in rows {
        w.write_record(&r)?;
    }
    w.flush()?;
    eprintln!("wrote {}", path.display());

    write_authorities(&o.out, &controls, &kinds, &label_cols, &labels)
}

/// authorities.csv, most programs first, and a summary on stderr.
fn write_authorities(
    out: &Path,
    controls: &HashMap<&str, (usize, usize)>,
    kinds: &HashMap<&str, &'static str>,
    label_cols: &[String],
    labels: &HashMap<String, Vec<(String, String)>>,
) -> Result<()> {
    let mut list: Vec<(&str, usize, usize)> =
        controls.iter().map(|(a, (n, f))| (*a, *n, *f)).collect();
    list.sort_by(|x, y| (y.1, y.2, x.0).cmp(&(x.1, x.2, y.0)));
    let path = out.join("authorities.csv");
    let mut w = csv::Writer::from_path(&path)?;
    let mut header = vec!["upgrade_authority", "kind", "programs", "flagged_programs"];
    header.extend(label_cols.iter().map(|s| s.as_str()));
    w.write_record(&header)?;
    let mut totals: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    for (a, n, f) in list {
        let kind = kinds[a];
        let t = totals.entry(kind).or_default();
        (t.0, t.1, t.2) = (t.0 + 1, t.1 + n, t.2 + f);
        let mut row = vec![
            a.to_string(),
            kind.to_string(),
            n.to_string(),
            f.to_string(),
        ];
        for c in label_cols {
            row.push(
                labels
                    .get(a)
                    .and_then(|v| v.iter().find(|(k, _)| k == c))
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default(),
            );
        }
        w.write_record(&row)?;
    }
    w.flush()?;
    for (kind, (a, n, f)) in &totals {
        eprintln!(
            "upgrade authorities of kind {kind}: {a}, controlling {n} programs ({f} flagged)"
        );
    }
    eprintln!("wrote {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(kind: &str, name: &str, selectors: &[u64]) -> Dependency {
        Dependency {
            kind: kind.into(),
            name: name.into(),
            evidence: "e".into(),
            selectors: selectors.to_vec(),
        }
    }

    #[test]
    fn roles_from_selectors() {
        assert_eq!(
            roles(&dep("syscall", "sol_alt_bn128_group_op", &[0, 2, 3, 0x83])),
            ["BN254 G1 arithmetic", "BN254 pairing"]
        );
        assert_eq!(
            roles(&dep("syscall", "sol_curve_group_op", &[1])),
            ["Ristretto255 group arithmetic"]
        );
        assert_eq!(
            roles(&dep("syscall", "sol_curve_validate_point", &[0x87])),
            ["secp256r1 point validation"]
        );
        assert_eq!(
            roles(&dep("syscall", "sol_curve_multiscalar_mul", &[])),
            ["curve multiscalar multiplication"]
        );
        assert_eq!(
            roles(&dep("precompile_ref", "ed25519_precompile", &[])),
            ["Ed25519 signature precompile [e]"]
        );
        assert!(roles(&dep("pq_table", "ml-dsa", &[])).is_empty());
    }

    #[test]
    fn uses_from_roles() {
        let r: BTreeSet<String> = [
            "BN254 pairing",
            "BN254 G1 arithmetic",
            "secp256k1 ECDSA public-key recovery",
        ]
        .map(String::from)
        .into();
        assert_eq!(
            uses(&r),
            ["ethereum_signatures", "zk_proof_verification"].into()
        );
    }

    #[test]
    fn selection_by_confidence() {
        use Confidence::*;
        let s = |vulnerable, post_quantum| SummaryEvidence {
            program_id: "P".into(),
            vulnerable,
            post_quantum,
        };
        assert!(selected(&s(Some(Confirmed), None)));
        assert!(selected(&s(Some(Review), None)));
        assert!(
            !selected(&s(Some(Weak), None)),
            "weak vulnerable evidence only"
        );
        assert!(selected(&s(None, Some(Confirmed))));
        assert!(selected(&s(None, Some(Review))));
        assert!(!selected(&s(None, Some(Weak))), "weak PQ evidence only");
        assert!(!selected(&s(None, None)));
    }

    #[test]
    fn labels_by_program_then_authority() {
        let labels: HashMap<String, Vec<(String, String)>> = HashMap::from([
            (
                "P1".to_string(),
                vec![("label".to_string(), "Program label".to_string())],
            ),
            (
                "AUTH".to_string(),
                vec![("label".to_string(), "Team label".to_string())],
            ),
        ]);
        let label = |p, a| {
            let (by, v) = label_for(&labels, p, a);
            (by, v.map(|v| v[0].1.as_str()))
        };
        assert_eq!(label("P1", "AUTH"), ("program_id", Some("Program label")));
        assert_eq!(label("P2", "AUTH"), ("authority", Some("Team label")));
        assert_eq!(label("P3", "OTHER"), ("", None));
        assert_eq!(
            label("P3", ""),
            ("", None),
            "an immutable program has no authority to match"
        );
    }

    #[test]
    fn sort_order() {
        let mut v = vec!["", "b", "2", "10", "a", "1.5"];
        v.sort_by(|a, b| sort_key_cmp(a, b));
        assert_eq!(v, ["10", "2", "1.5", "a", "b", ""]);
    }

    #[test]
    fn authority_counts_programs_and_flagged() {
        let programs = [
            ("P1", "A"),
            ("P2", "A"),
            ("P3", "A"),
            ("P4", "B"),
            ("P5", ""),
        ];
        let flagged: BTreeSet<&str> = ["P1", "P3", "P5"].into();
        let c = authority_counts(programs, &flagged);
        assert_eq!(c.get("A"), Some(&(3, 2)));
        assert_eq!(c.get("B"), Some(&(1, 0)));
        assert_eq!(c.len(), 2, "programs without an authority are not counted");
    }
}
