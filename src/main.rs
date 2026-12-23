//! pqready: census of Solana programs depending on quantum-vulnerable crypto.
//!
//!   pqready fetch --rpc https://api.mainnet.solana.com --out data/raw
//!   pqready scan --raw data/raw --out data/scan
//!   pqready scan-one data/raw/elf/<program-id>.so
//!   pqready inspect data/raw/elf/<program-id>.so 0x15e0 --before 4 --after 30
//!   pqready profile --raw data/raw --scan data/scan --out data/profile \
//!       --rpc https://api.mainnet.solana.com --labels labels.csv --sort-by authority_flagged_programs

mod fetch;
mod profile;
mod report;
mod rules;
mod schedule;
mod snapshot;

use crate::{
    report::{ElfReport, scan_elf},
    rules::{hashchain, precompile, syscalls},
};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use pqready_schema::{
    self as schema, CallsRow, Class, Confidence, CpiRow, CpiTarget, PqKind, PqRow, Signing,
    SummaryRow, VulnerableKind, VulnerableRow,
};
use precompile::RefName;
use solana_sbpf_analysis::{Addressing, Semantics, cpi, keys, observed::Val, program, runtime};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;
use std::{
    fs,
    path::{Path, PathBuf},
};
use syscalls::Indication;

/// mimalloc rather than glibc's malloc: the census runs a thread per worker beside rayon's, and
/// glibc keeps what each thread frees for that thread, so the process held half as much again as
/// the programs running did, past what `schedule::MemoryGate` lets run.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download program metadata and ELFs from an RPC node, or read them from snapshot archives.
    Fetch {
        #[arg(long, default_value = "http://127.0.0.1:8899")]
        rpc: String,
        #[arg(long, default_value = "data/raw")]
        out: PathBuf,
        /// Accounts per getMultipleAccounts call (max 100).
        #[arg(long, default_value_t = 100)]
        batch: usize,
        /// Metadata only (upgradeability, authorities); no ELF download.
        #[arg(long)]
        skip_elfs: bool,
        /// A previous fetch output: unchanged ELFs are linked from it instead of being stored as
        /// duplicates.
        #[arg(long)]
        previous: Option<PathBuf>,
        /// Read every program from snapshot archives instead of an RPC node: a full snapshot
        /// (snapshot-<slot>-<hash>.tar.zst), then optionally an incremental one built on it.
        #[arg(long, num_args = 1..=2, conflicts_with = "rpc")]
        snapshot: Vec<PathBuf>,
    },
    /// Scan downloaded ELFs and write dependency tables.
    Scan {
        #[arg(long, default_value = "data/raw")]
        raw: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// MiB the programs being scanned may be expected to need together (see
        /// `schedule::EXPECTED_BYTES_PER_ELF_BYTE`); by default, the memory available at the start.
        #[arg(long)]
        memory: Option<u64>,
        /// How addresses moved by numbers are taken: `exact`, as the VM computes them, or
        /// `within_block`, staying in the memory they point into as the program's language
        /// requires (solana-sbpf-analysis `Addressing`). Recorded in each summary row.
        #[arg(long, value_parser = parse_addressing, default_value = "within_block")]
        addressing: Addressing,
    },
    /// Scan a single ELF and print what was found (for validation).
    ScanOne {
        path: PathBuf,
        /// As for `scan`.
        #[arg(long, value_parser = parse_addressing, default_value = "within_block")]
        addressing: Addressing,
    },
    /// Show the 32-byte entries around an address in a program's data, labelled where they are
    /// built-in programs or sysvars, and the instructions that load addresses in that range. For
    /// reviewing precompile and key-list rows.
    Inspect {
        path: PathBuf,
        /// Address as printed by scan-one, e.g. 0x15e0.
        #[arg(value_parser = parse_address)]
        address: u64,
        #[arg(long, default_value_t = 12)]
        before: u64,
        #[arg(long, default_value_t = 12)]
        after: u64,
    },
    /// One row per flagged program (classes quantum_vulnerable, review, pq_implementation): name
    /// from security.txt or the on-chain IDL, what the crypto is used for, the upgrade authority
    /// and how many programs it controls, joined with optional labels, reviews and activity CSVs.
    Profile {
        #[arg(long, default_value = "data/raw")]
        raw: PathBuf,
        /// Directory with dependencies.csv from `scan`.
        #[arg(long)]
        scan: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Fetch IDL accounts (legacy Anchor, Program Metadata) from this RPC.
        #[arg(long)]
        rpc: Option<String>,
        /// CSV with `label` and `program_id` or `authority`; other columns are copied.
        #[arg(long)]
        labels: Option<PathBuf>,
        /// CSV keyed by `program_id`; columns copied with a `review_` prefix.
        #[arg(long)]
        reviews: Option<PathBuf>,
        /// CSV keyed by `program_id`; columns copied with an `activity_` prefix.
        #[arg(long)]
        activity: Option<PathBuf>,
        /// Output column to sort by: numbers descending, text ascending.
        #[arg(long)]
        sort_by: Option<String>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Fetch {
            rpc: _,
            out,
            batch: _,
            skip_elfs,
            previous,
            snapshot,
        } if !snapshot.is_empty() => snapshot::run(&snapshot::SnapshotOpts {
            archives: snapshot,
            out,
            skip_elfs,
            previous,
        }),
        Cmd::Fetch {
            rpc,
            out,
            batch,
            skip_elfs,
            previous,
            snapshot: _,
        } => fetch::run(&fetch::FetchOpts {
            rpc,
            out,
            batch,
            skip_elfs,
            previous,
        }),
        Cmd::Scan {
            raw,
            out,
            memory,
            addressing,
        } => scan_all(&raw, &out, memory, addressing),
        Cmd::ScanOne { path, addressing } => scan_one(&path, addressing),
        Cmd::Inspect {
            path,
            address,
            before,
            after,
        } => inspect(&path, address, before, after),

        Cmd::Profile {
            raw,
            scan,
            out,
            rpc,
            labels,
            reviews,
            activity,
            sort_by,
        } => profile::run(&profile::ProfileOpts {
            raw,
            scan,
            out,
            rpc,
            labels,
            reviews,
            activity,
            sort_by,
        }),
    }
}

/// `exact` or `within_block`, as summary rows record them.
fn parse_addressing(s: &str) -> Result<Addressing, String> {
    [Addressing::Exact, Addressing::WithinBlock]
        .into_iter()
        .find(|a| recorded(*a).as_str() == s)
        .ok_or_else(|| format!("{s:?}: exact or within_block"))
}

/// `addressing` as summary rows record it.
fn recorded(addressing: Addressing) -> schema::Addressing {
    match addressing {
        Addressing::Exact => schema::Addressing::Exact,
        Addressing::WithinBlock => schema::Addressing::WithinBlock,
    }
}

fn parse_address(s: &str) -> Result<u64, String> {
    let t = s.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16),
        None => t.parse(),
    }
    .map_err(|e| format!("{s:?}: {e}"))
}

fn inspect(path: &Path, address: u64, before: u64, after: u64) -> Result<()> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let r = program::inspect(&bytes, address, before, after)?;
    let labels = keys::all();
    println!("entries (32 bytes each; * = {address:#x}):");
    for (a, e) in &r.entries {
        let mark = if *a == address { '*' } else { ' ' };
        match e {
            Some(b) => {
                let label = labels.get(b).copied().unwrap_or("");
                println!(
                    "{mark} {a:#10x}  {:<44}  {label}",
                    bs58::encode(b).into_string()
                );
            }
            None => println!("{mark} {a:#10x}  (not in loaded data)"),
        }
    }
    println!("\nlddw instructions loading an address in this range:");
    if r.loads.is_empty() {
        println!("  none");
    }
    for (insn, v) in &r.loads {
        // V3 code may use the run-time address (base 2^32) of the same data.
        let t = (*v as u64)
            .checked_sub(1 << 32)
            .filter(|t| *t < (1 << 32))
            .unwrap_or(*v as u64);
        let rel = (t as i64 - address as i64).div_euclid(32);
        println!("  at {insn:#x}: {v:#x}  (entry {rel:+} from {address:#x})");
    }
    Ok(())
}

/// The invoked programs' IDs read at calls, with the number of calls each, then each call whose ID
/// is not known and each function given the ID's memory from outside the code.
fn print_invokes(invokes: &[cpi::Invoke]) {
    let labels = keys::all();
    let mut sites: BTreeMap<[u8; 32], usize> = BTreeMap::new();
    for i in invokes {
        if let cpi::Target::Keys(keys) = &i.target {
            for k in keys {
                *sites.entry(*k).or_default() += 1;
            }
        }
    }
    for (k, n) in &sites {
        let label = labels.get(k).copied().unwrap_or("");
        println!(
            "cpi {:<44} sites={n:<3} {label}",
            bs58::encode(k).into_string()
        );
    }
    for i in invokes {
        match &i.target {
            cpi::Target::Keys(_) => {}
            cpi::Target::Unknown { via, slots } => {
                print!("cpi unknown at {:#x} via={via:?}", i.address);
                if let Some(s) = slots {
                    print!(" slots={s:?}");
                }
                println!();
            }
            cpi::Target::Input(m) | cpi::Target::Argument(m) => {
                let kind = match i.target {
                    cpi::Target::Input(_) => "input",
                    _ => "argument",
                };
                println!("cpi {kind} of function at {:#x}: {m}", i.address)
            }
        }
    }
}

fn scan_one(path: &Path, addressing: Addressing) -> Result<()> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let semantics = runtime::agave().with_addressing(addressing);
    let refs = precompile::decoded_refs();
    let r = scan_elf(&bytes, &semantics, &refs)?;
    // The row builders take a program; outside a scan, the file stem stands in for its ID.
    let program_id = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    println!(
        "e_machine={} e_flags={:#x} functions={} indirect_calls={} roots_found={}",
        r.e_machine, r.e_flags, r.functions, r.indirect_calls, r.roots_found
    );
    if !r.parse_note.is_empty() {
        println!("note: {}", r.parse_note);
    }
    println!("allocator={}", r.allocators.join(";"));

    for v in vulnerable_rows(&program_id, &r, &semantics) {
        print!(
            "vulnerable {:<14} {:<32} class={:<18} confidence={:<9} count={:<4} evidence={}",
            v.kind, v.name, v.class, v.confidence, v.count, v.evidence
        );
        if !v.selectors.is_empty() {
            print!(" selectors={{{}}}", v.selectors);
        }
        for (label, n) in [
            ("unknown_selector_sites", v.unknown_selector_sites),
            ("unknown_argument_sites", v.unknown_argument_sites),
            ("unreachable_sites", v.unreachable_sites),
        ] {
            if n > 0 {
                print!(" {label}={n}");
            }
        }
        if !v.matched.is_empty() {
            print!(" matched={}", v.matched);
        }
        if let Some(id) = r.located_ids.iter().find(|l| l.r.name.as_str() == v.name)
            && !id.addresses.is_empty()
        {
            let at: Vec<String> = id.addresses.iter().map(|a| format!("{a:#x}")).collect();
            print!(" at={}", at.join(";"));
        }
        println!();
    }

    for q in pq_rows(&program_id, &r) {
        match q.kind {
            PqKind::Table => println!(
                "pq {:<8} {:<13} confidence={:<9} form={} at {} windows={}/{} code_refs={}",
                q.kind,
                q.scheme,
                q.confidence,
                q.form.unwrap_or_default(),
                q.address.unwrap_or_default(),
                q.windows_matched.unwrap_or_default(),
                q.windows_tried.unwrap_or_default(),
                q.code_refs.unwrap_or_default()
            ),
            PqKind::HashChain => println!(
                "pq {:<8} {:<13} confidence={:<9} form={} at {} count={}",
                q.kind,
                q.scheme,
                q.confidence,
                q.form.unwrap_or_default(),
                q.address.unwrap_or_default(),
                q.count.unwrap_or_default()
            ),
            _ => println!(
                "pq {:<8} {:<13} confidence={:<9} matched={} count={}",
                q.kind,
                q.scheme,
                q.confidence,
                q.matched.unwrap_or_default(),
                q.count.unwrap_or_default()
            ),
        }
    }

    if r.sysvar_compared {
        println!("instructions sysvar compared");
    }
    for v in r
        .precompile
        .iter()
        .filter(|v| precompile::confidence(v, r.sysvar_compared).is_none())
    {
        println!(
            "precompile id unused {:<28} rule={}",
            v.name.as_str(),
            v.rule.as_str()
        );
    }
    if r.pq_tables.iter().any(|t| t.scheme == "keccak-f1600") {
        println!("keccak round constant table in data");
    }
    if r.keccak_constants_inline > 0 {
        println!(
            "keccak round constants as lddw: {}/24 distinct",
            r.keccak_constants_inline
        );
    }
    print_invokes(&r.invokes);
    let pda_checks: usize = r.syscalls.values().map(|h| h.off_curve_pda_checks).sum();
    if pda_checks > 0 {
        println!("pda off-curve checks: {pda_checks} (not counted as evidence)");
    }
    for (h, n) in &r.unresolved_static_hashes {
        println!("unresolved static call hash {h:#010x} x{n}");
    }
    let irrelevant: Vec<&str> = r
        .syscalls
        .keys()
        .filter(|n| semantics.knows(n) && syscalls::by_name(n).is_none())
        .map(|n| n.as_str())
        .collect();
    if !irrelevant.is_empty() {
        println!("other syscalls: {}", irrelevant.join(" "));
    }
    Ok(())
}

/// How many programs reached each counted confidence level.
#[derive(Default)]
struct Tally {
    confirmed: usize,
    review: usize,
    weak: usize,
}

impl Tally {
    fn add(&mut self, confidence: Option<Confidence>) {
        match confidence {
            Some(Confidence::Confirmed) => self.confirmed += 1,
            Some(Confidence::Review) => self.review += 1,
            Some(Confidence::Weak) => self.weak += 1,
            None => {}
        }
    }
}

/// One program's scan: its summary, vulnerable and PQ rows.
type Scan = (SummaryRow, Vec<VulnerableRow>, Vec<PqRow>, Vec<CpiRow>);

/// A scan of the same ELF, as program `p`'s: its ID, loader and upgradeability.
fn with_identity((s, vs, ps, cs): &Scan, p: &fetch::ProgramRow) -> Scan {
    let id = &p.program_id;
    let summary = SummaryRow {
        program_id: id.clone(),
        loader: p.loader,
        upgradeable: p.upgradeable,
        ..s.clone()
    };
    let vulnerable = vs.iter().map(|v| VulnerableRow {
        program_id: id.clone(),
        ..v.clone()
    });
    let pq = ps.iter().map(|q| PqRow {
        program_id: id.clone(),
        ..q.clone()
    });
    let cpi = cs.iter().map(|c| CpiRow {
        program_id: id.clone(),
        ..c.clone()
    });
    (summary, vulnerable.collect(), pq.collect(), cpi.collect())
}

fn scan_all(raw: &Path, out: &Path, memory_mib: Option<u64>, addressing: Addressing) -> Result<()> {
    fs::create_dir_all(out)?;
    let semantics = runtime::agave().with_addressing(addressing);
    let refs = precompile::decoded_refs();

    // Programs with a downloaded ELF: closed ones have none, nor any a fetch with --skip-elfs left;
    // retracted ones keep theirs.
    let mut programs = Vec::new();
    for row in csv::Reader::from_path(raw.join("programs.csv"))?.deserialize::<fetch::ProgramRow>()
    {
        let p = row?;
        if elf_path(raw, &p).exists() {
            programs.push(p);
        }
    }
    // Scan each program once, even if programs.csv lists it twice.
    let mut seen = HashSet::new();
    programs.retain(|p| seen.insert(p.program_id.clone()));

    // Clones share the ELF: analyse each distinct one once. Rows without a hash (--skip-elfs) are
    // scanned individually.
    let mut first: HashMap<&str, usize> = HashMap::new();
    let source: Vec<usize> = programs
        .iter()
        .enumerate()
        .map(|(i, p)| match p.elf_sha256.as_str() {
            "" => i,
            sha => *first.entry(sha).or_insert(i),
        })
        .collect();
    // Largest first, each with the memory its scan is expected to need (`schedule`): the large
    // ones run beside the many small ones rather than together at the end.
    let elf_size = |i: usize| fs::metadata(elf_path(raw, &programs[i])).map_or(0, |m| m.len());
    let mut unique: Vec<(usize, u64)> = (0..programs.len())
        .filter(|&i| source[i] == i)
        .map(|i| (i, elf_size(i)))
        .collect();
    unique.sort_by_key(|&(i, size)| (std::cmp::Reverse(size), i));
    let budget = match memory_mib {
        Some(mib) => mib << 20,
        None => schedule::available_memory()?,
    };
    let workers = rayon::current_num_threads();
    eprintln!(
        "{workers} workers, {} MiB for the programs running",
        budget >> 20
    );
    let bar = ProgressBar::new(unique.len() as u64).with_style(ProgressStyle::with_template(
        "{wide_bar} {pos:>6}/{len:6} {percent:>3}% {per_sec:>11} eta {eta_precise}",
    )?);
    let started = Instant::now();
    let scans = schedule::run(
        &unique,
        workers,
        &schedule::MemoryGate::new(budget),
        |&(_, size)| size * schedule::EXPECTED_BYTES_PER_ELF_BYTE,
        |&(i, _)| scan_program(&programs[i], raw, &semantics, &refs),
        || bar.inc(1),
    );
    bar.finish();
    let elapsed = started.elapsed();
    let scanned: HashMap<usize, Scan> = unique.iter().map(|&(i, _)| i).zip(scans).collect();
    let results: Vec<_> = programs
        .iter()
        .zip(&source)
        .map(|(p, &i)| with_identity(&scanned[&i], p))
        .collect();

    let mut summary = csv::Writer::from_path(out.join("scan_summary.csv"))?;
    let mut vulnerable = csv::Writer::from_path(out.join("vulnerable.csv"))?;
    let mut pq = csv::Writer::from_path(out.join("pq.csv"))?;
    let mut cpi = csv::Writer::from_path(out.join("cpi.csv"))?;
    let mut calls = csv::Writer::from_path(out.join("calls.csv"))?;
    let ids: Vec<&str> = results
        .iter()
        .map(|(s, ..)| s.program_id.as_str())
        .collect();
    for row in calls_rows(&ids, results.iter().flat_map(|(.., cs)| cs)) {
        calls.serialize(row)?;
    }
    let (mut vtally, mut ptally) = (Tally::default(), Tally::default());
    for (s, vs, ps, cs) in &results {
        vtally.add(s.vulnerable);
        ptally.add(s.post_quantum);
        summary.serialize(s)?;
        for v in vs {
            vulnerable.serialize(v)?;
        }
        for q in ps {
            pq.serialize(q)?;
        }
        for c in cs {
            cpi.serialize(c)?;
        }
    }
    summary.flush()?;
    vulnerable.flush()?;
    pq.flush()?;
    cpi.flush()?;
    calls.flush()?;

    println!(
        "scanned {} programs ({} distinct ELFs) in {}",
        programs.len(),
        unique.len(),
        indicatif::HumanDuration(elapsed)
    );
    println!();
    println!(
        "{:<22}{:>11}{:>9}{:>7}",
        "programs", "confirmed", "review", "weak"
    );
    for (label, t) in [("quantum-vulnerable", &vtally), ("post-quantum", &ptally)] {
        println!("{label:<22}{:>11}{:>9}{:>7}", t.confirmed, t.review, t.weak);
    }

    Ok(())
}

fn elf_path(raw: &Path, p: &fetch::ProgramRow) -> PathBuf {
    raw.join("elf").join(format!("{}.so", p.program_id))
}

fn vulnerable_row(
    program_id: &str,
    kind: VulnerableKind,
    name: &str,
    class: Class,
    confidence: Confidence,
) -> VulnerableRow {
    VulnerableRow {
        program_id: program_id.to_string(),
        kind,
        name: name.to_string(),
        class,
        confidence,
        evidence: String::new(),
        count: 0,
        selectors: String::new(),
        unknown_selector_sites: 0,
        unknown_argument_sites: 0,
        unreachable_sites: 0,
        matched: String::new(),
    }
}

fn hex_list(values: &[i64]) -> String {
    values
        .iter()
        .map(|&v| format!("{:#x}", v as u64))
        .collect::<Vec<_>>()
        .join(";")
}

/// Rows for vulnerable.csv: syscalls, precompile IDs, and inline pieces of IDs
/// without a dependency row. A syscall `semantics` knows of but the rules do not classify is
/// irrelevant; one it does not know of is unknown.
fn vulnerable_rows(program_id: &str, r: &ElfReport, semantics: &Semantics) -> Vec<VulnerableRow> {
    let mut rows = Vec::new();

    for (name, hit) in &r.syscalls {
        let (class, indication) = match syscalls::by_name(name) {
            Some(syscall) => syscall.indicates,
            None if semantics.knows(name) => continue,
            None => (Class::Unknown, Indication::Ambiguous),
        };
        if hit.count == 0 && hit.off_curve_pda_checks > 0 {
            continue;
        }
        let reachable_calls = hit.count - hit.unreachable_sites;
        rows.push(VulnerableRow {
            evidence: hit
                .evidence
                .iter()
                .map(|e| e.as_str())
                .collect::<Vec<_>>()
                .join("+"),
            count: hit.count,
            selectors: hit
                .selectors
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(";"),
            unknown_selector_sites: hit.unknown_selector_sites,
            unreachable_sites: hit.unreachable_sites,
            ..vulnerable_row(
                program_id,
                VulnerableKind::Syscall,
                name,
                class,
                indication.confidence(reachable_calls),
            )
        });
    }

    for v in &r.precompile {
        let Some(confidence) = precompile::confidence(v, r.sysvar_compared) else {
            continue;
        };
        let mut evidence = v.rule.as_str().to_string();
        if confidence == Confidence::Confirmed && v.name != RefName::ZkElgamalProofProgram {
            evidence.push_str("+sysvar_compared");
        }
        rows.push(VulnerableRow {
            evidence,
            count: v.sites,
            unknown_argument_sites: v.unknown_argument_sites,
            ..vulnerable_row(
                program_id,
                VulnerableKind::PrecompileRef,
                v.name.as_str(),
                Class::QuantumVulnerable,
                confidence,
            )
        });
    }

    for (name, pieces) in &r.inline_pieces {
        rows.push(VulnerableRow {
            evidence: "inline_pieces".into(),
            count: pieces.len(),
            matched: hex_list(pieces),
            ..vulnerable_row(
                program_id,
                VulnerableKind::InlinePieces,
                name.as_str(),
                Class::QuantumVulnerable,
                Confidence::Weak,
            )
        });
    }

    rows
}

/// Rows for pq.csv: lattice tables found in data, and PQ constants found only
/// as immediates. Keccak constants are not rows; see the summary.
/// cpi.csv rows: one per place an invoked program's ID is read and signing it is invoked with
/// there, and one per ID where several are read there.
fn cpi_rows(program_id: &str, invokes: &[cpi::Invoke]) -> Vec<CpiRow> {
    let joined = |vals: &[Val]| {
        vals.iter()
            .map(|v| format!("{v:?}"))
            .collect::<Vec<_>>()
            .join(";")
    };
    let mut rows = Vec::new();
    for i in invokes {
        let base = |target| CpiRow {
            program_id: program_id.to_string(),
            address: format!("{:#x}", i.address),
            target,
            signing: match i.signing {
                cpi::Signing::Signed => Signing::Signed,
                cpi::Signing::Unsigned => Signing::Unsigned,
                cpi::Signing::Unknown => Signing::Unknown,
            },
            invoked: None,
            via: None,
            slots: None,
            memory: None,
        };
        match &i.target {
            cpi::Target::Keys(keys) => rows.extend(keys.iter().map(|k| CpiRow {
                invoked: Some(bs58::encode(k).into_string()),
                ..base(CpiTarget::Id)
            })),
            cpi::Target::Unknown { via, slots } => rows.push(CpiRow {
                via: Some(joined(via)),
                slots: slots.as_ref().map(|s| joined(s)),
                ..base(CpiTarget::Unknown)
            }),
            cpi::Target::Input(m) | cpi::Target::Argument(m) => rows.push(CpiRow {
                memory: Some(m.to_string()),
                ..base(match i.target {
                    cpi::Target::Input(_) => CpiTarget::Input,
                    _ => CpiTarget::Argument,
                })
            }),
        }
    }
    rows
}

/// calls.csv rows, from cpi.csv's (`cpi`): one per program, program it invokes, and signing, each
/// program named by its row among `programs`, scan_summary.csv's in order, or, invoked but not
/// scanned, by its ID; sorted.
fn calls_rows<'a>(
    programs: &[&str],
    cpi: impl IntoIterator<Item = &'a CpiRow>,
) -> BTreeSet<CallsRow> {
    let row: HashMap<&str, usize> = programs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let mut rows = BTreeSet::new();
    for c in cpi {
        let (Some(&program), Some(id)) = (row.get(c.program_id.as_str()), &c.invoked) else {
            continue;
        };
        let invoked = row.get(id.as_str()).copied();
        rows.insert(CallsRow {
            program,
            invoked,
            invoked_key: invoked.is_none().then(|| id.clone()),
            signing: c.signing,
        });
    }
    rows
}

fn pq_rows(program_id: &str, r: &ElfReport) -> Vec<PqRow> {
    let base = |kind, scheme: &str, confidence| PqRow {
        program_id: program_id.to_string(),
        kind,
        scheme: scheme.to_string(),
        class: Class::PqImplementation,
        confidence,
        form: None,
        address: None,
        windows_matched: None,
        windows_tried: None,
        code_refs: None,
        matched: None,
        count: None,
    };
    let tables = r
        .pq_tables
        .iter()
        .filter(|t| t.scheme != "keccak-f1600")
        .map(|t| PqRow {
            form: Some(t.form.clone()),
            address: Some(format!("{:#x}", t.address)),
            windows_matched: Some(t.windows_matched),
            windows_tried: Some(t.windows_tried),
            code_refs: Some(t.code_refs),
            ..base(PqKind::Table, t.scheme, Confidence::Confirmed)
        });
    let constants = r.pq_weak.iter().map(|w| PqRow {
        matched: Some(format!("{:#x}", w.value)),
        count: Some(w.count),
        ..base(PqKind::Constant, w.name, Confidence::Weak)
    });
    let chains = hashchain::confidence(&r.chain_steps).map(|confidence| {
        let hashes: BTreeSet<&str> = r.chain_steps.iter().map(|s| s.function.syscall()).collect();
        PqRow {
            form: Some(hashes.into_iter().collect::<Vec<_>>().join(";")),
            address: r.chain_steps.first().map(|s| format!("{:#x}", s.address)),
            count: Some(r.chain_steps.len()),
            ..base(PqKind::HashChain, "winternitz", confidence)
        }
    });
    tables.chain(constants).chain(chains).collect()
}

/// Scan one program's ELF. Never fails: read and parse errors are recorded in the summary row so
/// one bad file does not stop the run.
fn scan_program(
    p: &fetch::ProgramRow,
    raw: &Path,
    semantics: &Semantics,
    refs: &[precompile::RefBytes],
) -> Scan {
    let mut s = SummaryRow {
        program_id: p.program_id.clone(),
        loader: p.loader,
        upgradeable: p.upgradeable,
        e_machine: None,
        e_flags: None,
        parse_ok: false,
        error: String::new(),
        parse_note: String::new(),
        vulnerable: None,
        post_quantum: None,
        instructions_sysvar_compared: false,
        precompile_ids_unused: String::new(),
        keccak_table: false,
        keccak_constants_inline: 0,
        pda_off_curve_checks: None,
        unresolved_static_hashes: 0,
        indirect_calls: 0,
        roots_found: false,
        unknown_imports: String::new(),
        addressing: Some(recorded(semantics.addressing)),
        allocator: None,
        summaries: None,
        summaries_writing_unknown: None,
        ceiling_joins: None,
    };

    let bytes = match fs::read(elf_path(raw, p)) {
        Ok(b) => b,
        Err(e) => {
            s.error = format!("read: {e}");
            return (s, Vec::new(), Vec::new(), Vec::new());
        }
    };
    let r = match scan_elf(&bytes, semantics, refs) {
        Ok(r) => r,
        Err(e) => {
            s.error = format!("{e:#}");
            return (s, Vec::new(), Vec::new(), Vec::new());
        }
    };

    let vrows = vulnerable_rows(&p.program_id, &r, semantics);
    let prows = pq_rows(&p.program_id, &r);
    let crows = cpi_rows(&p.program_id, &r.invokes);

    s.parse_ok = true;
    s.e_machine = Some(r.e_machine);
    s.e_flags = Some(r.e_flags);
    s.parse_note = r.parse_note.clone();
    s.vulnerable = vrows
        .iter()
        .filter(|v| v.class == Class::QuantumVulnerable)
        .map(|v| v.confidence)
        .min();
    s.post_quantum = prows.iter().map(|v| v.confidence).min();
    s.instructions_sysvar_compared = r.sysvar_compared;
    s.precompile_ids_unused = r
        .precompile
        .iter()
        .filter(|v| precompile::confidence(v, r.sysvar_compared).is_none())
        .map(|v| format!("{}:{}", v.name.as_str(), v.rule.as_str()))
        .collect::<Vec<_>>()
        .join(";");
    s.keccak_table = r.pq_tables.iter().any(|t| t.scheme == "keccak-f1600");
    s.keccak_constants_inline = r.keccak_constants_inline;
    s.pda_off_curve_checks = Some(r.syscalls.values().map(|h| h.off_curve_pda_checks).sum());
    s.unresolved_static_hashes = r.unresolved_static_hashes.len();
    s.indirect_calls = r.indirect_calls;
    s.roots_found = r.roots_found;
    s.allocator = Some(r.allocators.join(";"));
    s.summaries = Some(r.summaries.0);
    s.summaries_writing_unknown = Some(r.summaries.1);
    s.ceiling_joins = Some(r.ceiling_joins);
    s.unknown_imports = vrows
        .iter()
        .filter(|v| v.class == Class::Unknown)
        .map(|v| v.name.as_str())
        .collect::<Vec<_>>()
        .join(";");

    (s, vrows, prows, crows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use solana_sbpf_analysis::observed::{ArgMemory, Len, Offset, Pointers, Val, registers::R1};

    #[test]
    fn cpi_rows_give_one_row_per_id_and_spell_out_the_rest() {
        let invoke = |address, target| cpi::Invoke {
            address,
            target,
            signing: cpi::Signing::Unknown,
        };
        let signed = cpi::Invoke {
            signing: cpi::Signing::Signed,
            ..invoke(0x50, cpi::Target::Keys([[1; 32]].into()))
        };
        let rows = cpi_rows(
            "P",
            &[
                invoke(0x10, cpi::Target::Keys([[0; 32], [1; 32]].into())),
                invoke(
                    0x20,
                    cpi::Target::Unknown {
                        via: vec![Val::Stack(Offset::at(-96)), Val::Unknown],
                        slots: None,
                    },
                ),
                invoke(
                    0x30,
                    cpi::Target::Argument(ArgMemory {
                        reg: R1,
                        pointers: Pointers::at(0),
                        offset: Offset::ZERO,
                        len: Len::Fixed(32),
                    }),
                ),
                invoke(
                    0x40,
                    cpi::Target::Input(ArgMemory {
                        reg: R1,
                        pointers: Pointers::NONE,
                        offset: Offset::at(48),
                        len: Len::Fixed(32),
                    }),
                ),
                signed,
            ],
        );
        let shown: Vec<(&str, CpiTarget, Signing, Option<&str>)> = rows
            .iter()
            .map(|r| {
                let detail = [&r.invoked, &r.via, &r.memory].into_iter().flatten().next();
                (
                    r.address.as_str(),
                    r.target,
                    r.signing,
                    detail.map(String::as_str),
                )
            })
            .collect();
        assert_eq!(
            shown,
            [
                (
                    "0x10",
                    CpiTarget::Id,
                    Signing::Unknown,
                    Some("11111111111111111111111111111111")
                ),
                (
                    "0x10",
                    CpiTarget::Id,
                    Signing::Unknown,
                    Some("4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi")
                ),
                (
                    "0x20",
                    CpiTarget::Unknown,
                    Signing::Unknown,
                    Some("Stack(-96);Unknown")
                ),
                (
                    "0x30",
                    CpiTarget::Argument,
                    Signing::Unknown,
                    Some("r1[0]->[0]")
                ),
                ("0x40", CpiTarget::Input, Signing::Unknown, Some("r1[48]")),
                (
                    "0x50",
                    CpiTarget::Id,
                    Signing::Signed,
                    Some("4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi")
                ),
            ]
        );
    }

    #[test]
    fn calls_rows_name_programs_by_their_row_and_others_by_their_id() {
        // A invokes B at two places, unsigned at one and signed at the other, and the system
        // program, not scanned; an ID not known adds no row.
        let row = |program: &str, address: &str, invoked: Option<&str>, signing| CpiRow {
            program_id: program.into(),
            address: address.into(),
            target: match invoked {
                Some(_) => CpiTarget::Id,
                None => CpiTarget::Unknown,
            },
            signing,
            invoked: invoked.map(Into::into),
            via: None,
            slots: None,
            memory: None,
        };
        let system = "11111111111111111111111111111111";
        let cpi = [
            row("A", "0x10", Some("B"), Signing::Unsigned),
            row("A", "0x20", Some("B"), Signing::Signed),
            row("A", "0x28", Some("B"), Signing::Signed),
            row("A", "0x30", Some(system), Signing::Unsigned),
            row("A", "0x40", None, Signing::Unknown),
        ];
        let call = |invoked: Option<usize>, key: Option<&str>, signing| CallsRow {
            program: 1,
            invoked,
            invoked_key: key.map(Into::into),
            signing,
        };
        assert_eq!(
            calls_rows(&["B", "A"], &cpi)
                .into_iter()
                .collect::<Vec<_>>(),
            [
                call(None, Some(system), Signing::Unsigned),
                call(Some(0), None, Signing::Signed),
                call(Some(0), None, Signing::Unsigned),
            ]
        );
    }
}
