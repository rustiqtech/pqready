//! What pqready reports of one ELF (`ElfReport`): the program loaded (`program::elf`), each
//! executable range analysed (`interpret`) with the ready-made observer (`observe::snapshots`),
//! and the rules run over what it records (`rules`).
//!
//! A syscall site not reachable from any root through direct calls is counted separately as
//! possible dead code.

use crate::rules::{
    hashchain, pda, pqtables,
    precompile::{self, IdFacts, IdVerdict, LocatedId, RefBytes, RefName, Rule},
    selectors,
};
use anyhow::Result;
use rustc_hash::FxHashMap;
#[cfg(test)]
use sbpf_analysis::observe::snapshots::FnSnapshots;
use sbpf_analysis::{
    interpret::range::analyze_range,
    observe::snapshots::{RangeSnapshots, Snapshots},
    program::elf::{Evidence, Program},
    sbpf::{Call, classify_calls},
    semantics::Semantics,
    solana::cpi,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Default)]
pub struct Hit {
    pub evidence: BTreeSet<Evidence>,
    /// Call sites found in executable code (0 = imported but never called).
    pub count: usize,
    /// Union of selector values proven at call sites (selector syscalls only).
    pub selectors: BTreeSet<i64>,
    /// Call sites whose selector is not constant on every path.
    pub unknown_selector_sites: usize,
    /// Call sites not reachable from any root through direct calls.
    pub unreachable_sites: usize,
    /// Call sites that only check that a derived PDA is off the curve; not in count.
    pub off_curve_pda_checks: usize,
}

#[derive(Debug, Default)]
pub struct ElfReport {
    pub e_machine: u16,
    pub e_flags: u32,
    pub syscalls: BTreeMap<String, Hit>,
    /// `call` immediates (src = 0) matching no known syscall name.
    pub unresolved_static_hashes: BTreeMap<u32, usize>,
    /// `callx` instructions; selector sets may be incomplete if these reach functions whose
    /// address-taking we did not detect.
    pub indirect_calls: usize,
    pub functions: usize,
    /// False if no entry point, exported function or address-taken function was found; reachability
    /// is then not meaningful and is not reported.
    pub roots_found: bool,
    /// Non-empty when the ELF needed a fallback to be parsed (see module docs).
    pub parse_note: String,
    pub located_ids: Vec<LocatedId>,
    /// Recorded register values per executable range, for tests only: the rules that use them run
    /// inside `scan_elf`.
    #[cfg(test)]
    pub snapshots: Vec<BTreeMap<usize, FnSnapshots>>,
    /// PQ constant tables found in loaded data (see `pqtables`).
    pub pq_tables: Vec<pqtables::TableHit>,
    /// Distinct Keccak round constants among reachable `lddw` values.
    pub keccak_constants_inline: usize,
    /// Weak signals: moduli among immediates, by name, with counts.
    pub pq_weak: Vec<pqtables::WeakConstant>,
    /// Precompile rule application results.
    pub precompile: Vec<IdVerdict>,
    /// Convenience flag for comparison against instructions_sysvar account.
    pub sysvar_compared: bool,
    /// One entry per ID that the verdicts filter dropped but whose pieces were seen.
    pub inline_pieces: Vec<(RefName, Vec<i64>)>,
    /// Hash calls walking hash chains (see `hashchain`).
    pub chain_steps: Vec<hashchain::ChainStep>,
    /// Where invoked programs' IDs are read (see `cpi`).
    pub invokes: Vec<cpi::Invoke>,
}

/// What pqready reports of the ELF `bytes`: its syscalls called by hash named by `table`, what
/// they do by `semantics`, and the precompile IDs `rbs` located in it.
pub fn scan_elf(
    bytes: &[u8],
    table: &FxHashMap<u32, &'static str>,
    semantics: &Semantics,
    rbs: &[RefBytes],
) -> Result<ElfReport> {
    let program = Program::load(bytes)?;
    let mut report = ElfReport {
        e_machine: program.e_machine,
        e_flags: program.e_flags,
        parse_note: program.parse_note.clone(),
        ..Default::default()
    };
    for (name, evidence) in &program.imports {
        let hit = report.syscalls.entry(name.clone()).or_default();
        hit.evidence.extend(evidence);
    }
    let regions = &program.regions[..];
    report.located_ids = precompile::locate_ids(regions, bytes, rbs);
    let mut facts = vec![IdFacts::default(); report.located_ids.len()];
    let mut reachable_lddws: Vec<i64> = Vec::new();

    // Analyse each range.
    for code in &program.codes {
        let calls = classify_calls(code, &program.reloc_calls, table);

        let mut roots = program.roots(code);
        let roots_found = !roots.is_empty();
        if !roots_found && !code.instrs.is_empty() {
            roots.insert(0); // analyse from the start; reachability not reported
        }
        report.roots_found |= roots_found;

        let snapshots = || Snapshots::new(code, &calls);
        let analysis = analyze_range(code, &calls, &roots, semantics, &snapshots);
        let range = RangeSnapshots::of(code, &calls, semantics, &analysis);
        for (id, f) in report.located_ids.iter().zip(facts.iter_mut()) {
            f.merge(&precompile::region_facts(id, &range, regions));
        }
        report.invokes.extend(cpi::invokes(
            &range,
            &roots,
            program.entry_vaddr.and_then(|v| code.idx_at_vaddr(v)),
            regions,
        ));
        report.chain_steps.extend(hashchain::chain_steps(&range));

        #[cfg(test)]
        report.snapshots.push(range.snapshots.clone());

        reachable_lddws.extend(
            range
                .snapshots
                .values()
                .flat_map(|f| f.lddws.values().copied()),
        );
        report.functions += analysis.functions.len();
        let pda_checks = pda::off_curve_checks(&range, regions);

        for (&idx, call) in &calls {
            let (name, via_reloc) = match call {
                Call::Syscall { name, via_reloc } => (name, *via_reloc),
                Call::Unresolved(h) => {
                    *report.unresolved_static_hashes.entry(*h).or_default() += 1;
                    continue;
                }
                Call::Indirect => {
                    report.indirect_calls += 1;
                    continue;
                }
                Call::Internal(_) | Call::Unknown => continue,
            };
            let hit = report.syscalls.entry(name.clone()).or_default();
            hit.evidence.insert(if via_reloc {
                Evidence::Relocation
            } else {
                Evidence::StaticCall
            });
            if pda_checks.contains(&idx) {
                hit.off_curve_pda_checks += 1;
                continue;
            }
            hit.count += 1;
            if roots_found && !analysis.reaches_call(idx) {
                hit.unreachable_sites += 1;
            }
            if selectors::takes_selector(name) {
                match selectors::selectors_at(&analysis, idx) {
                    Some(s) => hit.selectors.extend(s),
                    None => hit.unknown_selector_sites += 1,
                }
            }
        }
    }

    // PQ constant tables in loaded data, and weak signals in code.
    report.pq_tables = pqtables::find_tables(regions, &pqtables::table_forms(), &reachable_lddws);
    report.keccak_constants_inline = pqtables::keccak_constants_inline(&reachable_lddws);
    report.pq_weak = pqtables::weak_signals(
        program
            .codes
            .iter()
            .flat_map(|c| c.instrs.iter().map(|i| i.imm)),
        &reachable_lddws,
    );

    let verdicts: Vec<IdVerdict> = report
        .located_ids
        .iter()
        .zip(&facts)
        .filter(|(id, f)| id.in_file || f.chunks_seen)
        .map(|(id, f)| {
            let rule = precompile::verdict(f, id, regions);
            IdVerdict {
                name: id.r.name,
                rule,
                sites: f.sites_for(rule),
                unknown_argument_sites: f.unknown_argument_sites,
            }
        })
        .collect();
    report.sysvar_compared = verdicts
        .iter()
        .any(|v| v.name == RefName::InstructionsSysvar && v.rule == Rule::IdCompared);
    report.precompile = verdicts;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::hashchain;
    use goblin::elf::Elf;
    use sbpf_analysis::sbpf::registers::*;
    use sbpf_analysis::{
        effects::HashFunction, program::elf::Evidence, sbpf::syscalls::hash_table,
    };

    // Generated by tests/gen_dyn_elf.py: `r1 = 1; call sol_curve_group_op; exit`
    // with the call patched by a dynamic relocation.
    const MAPPED: &[u8] = include_bytes!("../tests/fixtures/mapped.so");
    const UNMAPPED: &[u8] = include_bytes!("../tests/fixtures/unmapped.so");

    fn curve_hit(r: &ElfReport) -> &Hit {
        &r.syscalls["sol_curve_group_op"]
    }

    #[test]
    fn dynamic_tables_in_loaded_segment() {
        let r = scan_elf(MAPPED, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        assert!(r.parse_note.is_empty());
        assert_eq!(curve_hit(&r).count, 1);
        assert_eq!(curve_hit(&r).selectors, BTreeSet::from([1]));
    }

    #[test]
    fn dynamic_tables_outside_loaded_segments_fall_back_to_sections() {
        // goblin alone fails on this file (it reads the string table from offset 0).
        assert!(Elf::parse(UNMAPPED).is_err());
        let r = scan_elf(UNMAPPED, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        assert!(r.parse_note.contains("section headers"));
        let hit = curve_hit(&r);
        assert!(hit.evidence.contains(&Evidence::Relocation));
        assert_eq!(hit.count, 1);
        assert_eq!(hit.selectors, BTreeSet::from([1]));
    }

    #[test]
    fn hash_calls_in_nested_and_unrolled_loops() {
        // tests/fixtures/chain.c, built with
        // `clang --target=bpf -mcpu=v3 -O2 -fPIC -fno-builtin -c`
        // and marked as SBPF V3 so that its 32-bit jumps are followed.
        // wots_recover walks chains inside a loop over chains; merkle_batch's 8-level proof
        // loop is unrolled inside the loop over proofs. Depths per function, in code order.
        let mut bytes = include_bytes!("../tests/fixtures/chain.o").to_vec();
        bytes[0x30..0x34].copy_from_slice(&3u32.to_le_bytes()); // e_flags
        let r = scan_elf(&bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        let depths: Vec<BTreeSet<usize>> = r
            .snapshots
            .iter()
            .flat_map(|m| m.values())
            .map(|fs| fs.calls.keys().map(|&site| fs.loops_around(site)).collect())
            .collect();
        assert_eq!(depths, [[2].into(), [1].into()]);
    }

    #[test]
    fn chain_walk_is_a_chain_step_and_merkle_proofs_are_not() {
        // tests/fixtures/chain.c: one hash call walking chains in wots_recover, at depth 2; the
        // eight hash calls of merkle_batch's unrolled proofs each take a sibling.
        let mut bytes = include_bytes!("../tests/fixtures/chain.o").to_vec();
        bytes[0x30..0x34].copy_from_slice(&3u32.to_le_bytes()); // e_flags
        let r = scan_elf(&bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        let found: Vec<(&str, usize)> = r
            .chain_steps
            .iter()
            .map(|s| (s.function.syscall(), s.depth))
            .collect();
        assert_eq!(found, [("sol_keccak256", 2)]);
        assert_eq!(
            hashchain::confidence(&r.chain_steps),
            Some(pqready_schema::Confidence::Confirmed)
        );
    }

    #[test]
    fn winterwallet_walks_chains_and_derives_pdas() {
        // tests/fixtures/winterwallet.so: mainnet program
        // winter5vMwvf51xrSVPTxbAAD6qiSTmPeRTSizMCQCa (SHA-256 9c27f60e…5068), SBPF V0.
        // Its chain walks reuse stack slots that other hashes in the same function also use,
        // so the slice arrays are only known flow-sensitively.
        let r = scan_elf(
            include_bytes!("../tests/fixtures/winterwallet.so"),
            &hash_table(),
            &Semantics::agave_default(),
            &[],
        )
        .unwrap();
        assert!(
            r.chain_steps
                .iter()
                .all(|s| s.function == HashFunction::Sha256)
        );
        assert_eq!(r.chain_steps.len(), 6);
        assert_eq!(
            hashchain::confidence(&r.chain_steps),
            Some(pqready_schema::Confidence::Confirmed)
        );
        let curve = &r.syscalls["sol_curve_validate_point"];
        assert_eq!((curve.count, curve.off_curve_pda_checks), (0, 2));
    }

    fn curve_site(bytes: &[u8]) -> (usize, usize, BTreeSet<i64>) {
        let r = scan_elf(bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        let h = &r.syscalls["sol_curve_group_op"];
        (
            h.unreachable_sites,
            h.unknown_selector_sites,
            h.selectors.clone(),
        )
    }

    #[test]
    fn object_file_function_pointer_via_lddw_is_a_root() {
        // tests/fixtures/fnptr.c (clang --target=bpf -O2 -fPIC -c): `on_curve` is
        // static and called only through a pointer loaded by
        // `r3 = 0x30 ll` + R_BPF_64_64 .text.
        let bytes = include_bytes!("../tests/fixtures/fnptr.o");
        assert_eq!(curve_site(bytes), (0, 0, BTreeSet::from([1])));
    }

    #[test]
    fn function_pointer_in_data_is_read_as_the_loader_reads_it() {
        // tests/gen_dyn_elf.py reldata.so: R_BPF_64_RELATIVE in .data.rel.ro,
        // address in the 32 bits at r_offset + 4. Reading 64 bits at r_offset
        // instead gives address << 32 and the handler looks unreachable.
        let bytes = include_bytes!("../tests/fixtures/reldata.so");
        assert_eq!(curve_site(bytes), (0, 0, BTreeSet::from([1])));
    }

    fn ed25519() -> [u8; 32] {
        bs58::decode("Ed25519SigVerify111111111111111111111111111")
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap()
    }

    #[test]
    fn memcmp_call_receives_the_id_address_and_length() {
        // tests/fixtures/memcmp_call.c with -fno-builtin: memcmp(key, ED25519_ID, 32).
        // ED25519_ID is at offset 0 of .rodata, section 4: address 4 << 32.
        let bytes = include_bytes!("../tests/fixtures/memcmp_call.o");
        let r = scan_elf(bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        let found = r
            .snapshots
            .iter()
            .flat_map(|m| m.values())
            .flat_map(|f| f.calls.values().flatten())
            .any(|c| {
                c.regs[R2] == Some(BTreeSet::from([4i64 << 32]))
                    && c.regs[R3] == Some(BTreeSet::from([32]))
            });
        assert!(found, "{:#?}", r.snapshots);
    }

    #[test]
    fn inlined_memcmp_compares_all_four_chunks_in_one_function() {
        // Same source without -fno-builtin: clang inlines memcmp into four
        // 64-bit comparisons against lddw constants.
        let bytes = include_bytes!("../tests/fixtures/memcmp_inline.o");
        let r = scan_elf(bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        let id = ed25519();
        let chunks: Vec<i64> = (0..4)
            .map(|k| i64::from_le_bytes(id[8 * k..8 * k + 8].try_into().unwrap()))
            .collect();
        let one_function_has_all = r.snapshots.iter().flat_map(|m| m.values()).any(|f| {
            let operands: BTreeSet<i64> = f
                .jumps
                .values()
                .chain(f.xors.values())
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .copied()
                .collect();
            chunks.iter().all(|c| operands.contains(c))
        });
        assert!(
            one_function_has_all,
            "chunks {chunks:x?}\n{:#?}",
            r.snapshots
        );
    }

    /// (scheme, form, windows matched, code refs) for each table found.
    fn tables(bytes: &[u8]) -> Vec<(&'static str, String, usize, usize)> {
        let r = scan_elf(bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        r.pq_tables
            .iter()
            .map(|t| (t.scheme, t.form.clone(), t.windows_matched, t.code_refs))
            .collect()
    }

    fn one(
        scheme: &'static str,
        form: &str,
        refs: usize,
    ) -> Vec<(&'static str, String, usize, usize)> {
        vec![(scheme, form.to_string(), 3, refs)]
    }

    // tests/fixtures/pq/*.o: tables from maintained implementations, extracted
    // into pq/*.c and compiled with clang --target=bpf -O2 -fPIC -ffreestanding.
    #[test]
    fn tables_from_maintained_implementations() {
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/mldsa_native_zetas.o")),
            one("ml-dsa", "bitrev,mont32,centred,4B", 1)
        );
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/mlkem_native_zetas.o")),
            one("ml-kem", "bitrev,mont16,centred,2B", 1)
        );
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/fndsa_gm.o")),
            one("falcon", "bitrev,mont32,unsigned,2B", 1)
        );
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/falcon_gmb.o")),
            one("falcon", "bitrev,mont16,unsigned,2B", 1)
        );
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/keccak_rc.o")),
            one("keccak-f1600", "round constants,8B", 1)
        );
    }

    // tests/fixtures/pq/*.so: synthetic programs with other storage forms.
    #[test]
    fn other_storage_forms_and_reachability() {
        assert_eq!(
            tables(include_bytes!(
                "../tests/fixtures/pq/mldsa_plain_natural_u32.so"
            )),
            one("ml-dsa", "natural,plain,unsigned,4B", 1)
        );
        assert_eq!(
            tables(include_bytes!(
                "../tests/fixtures/pq/mlkem_gamma_plain_u16.so"
            )),
            one("ml-kem", "gamma,plain,unsigned,2B", 1)
        );
        // Present but never loaded by code.
        assert_eq!(
            tables(include_bytes!("../tests/fixtures/pq/mlkem_mont_u64.so")),
            one("ml-kem", "bitrev,mont16,unsigned,8B", 0)
        );
    }

    #[test]
    fn no_tables_where_there_are_none() {
        for bytes in [
            &include_bytes!("../tests/fixtures/pq/decoy_small_ints.so")[..],
            include_bytes!("../tests/fixtures/mapped.so"),
            include_bytes!("../tests/fixtures/memcmp_call.o"),
            include_bytes!("../tests/fixtures/memcmp_inline.o"),
            include_bytes!("../tests/fixtures/fnptr.o"),
            include_bytes!("../tests/fixtures/reldata.so"),
        ] {
            assert!(tables(bytes).is_empty());
        }
    }
}

#[cfg(test)]
mod rule_fixture_tests {
    //! Facts the precompile rules rely on, checked on tests/fixtures/rules/*.so
    //! (generated by tests/gen_rule_fixtures.py; expected rule outcomes are
    //! listed there). These programs map file offsets to identical addresses.
    use super::*;
    use memchr::memmem;
    use sbpf_analysis::sbpf::registers::*;
    use sbpf_analysis::{
        domain::{closed::Val, offset::Offset, pointers::Pointers},
        observe::snapshots::FnSnapshots,
        sbpf::syscalls::hash_table,
    };

    const ED25519: &str = "Ed25519SigVerify111111111111111111111111111";
    const SYSVAR: &str = "Sysvar1nstructions1111111111111111111111111";

    fn addr_of(bytes: &[u8], id: &str) -> i64 {
        let id = bs58::decode(id).into_vec().unwrap();
        memmem::find(bytes, &id).unwrap() as i64
    }
    fn fns(bytes: &[u8]) -> Vec<FnSnapshots> {
        let r = scan_elf(bytes, &hash_table(), &Semantics::agave_default(), &[]).unwrap();
        r.snapshots
            .into_iter()
            .flat_map(|m| m.into_values())
            .collect()
    }
    /// Some reachable call has r2 = {addr} and r3 = {32}.
    fn passes(fs: &[FnSnapshots], addr: i64) -> bool {
        fs.iter().flat_map(|f| f.calls.values().flatten()).any(|c| {
            c.regs[R2] == Some(BTreeSet::from([addr])) && c.regs[R3] == Some(BTreeSet::from([32]))
        })
    }
    /// Some function calls a syscall with its own r1, r2, r3 unchanged.
    fn forwards(fs: &[FnSnapshots]) -> bool {
        fs.iter().flat_map(|f| f.calls.values().flatten()).any(|c| {
            [R1, R2, R3]
                .into_iter()
                .all(|r| c.raw[r] == Val::Entry(r, Pointers::NONE, Offset::ZERO))
        })
    }

    #[test]
    fn compare_via_wrapper() {
        let b = include_bytes!("../tests/fixtures/rules/rule_compare_via_wrapper.so");
        let fs = fns(b);
        assert!(
            passes(&fs, addr_of(b, ED25519)),
            "caller passes &ED25519 and 32 to the wrapper"
        );
        assert!(forwards(&fs), "wrapper forwards r1..r3 to sol_memcmp_");
        assert!(!passes(&fs, addr_of(b, SYSVAR)));
    }

    #[test]
    fn compare_with_sysvar() {
        let b = include_bytes!("../tests/fixtures/rules/rule_compare_with_sysvar.so");
        let fs = fns(b);
        assert!(passes(&fs, addr_of(b, ED25519)));
        assert!(passes(&fs, addr_of(b, SYSVAR)));
        assert!(forwards(&fs));
    }

    #[test]
    fn wrapper_rearranged_does_not_forward() {
        let b = include_bytes!("../tests/fixtures/rules/rule_wrapper_rearranged.so");
        let fs = fns(b);
        assert!(
            passes(&fs, addr_of(b, ED25519)),
            "the call to the wrapper still carries the ID"
        );
        assert!(!forwards(&fs), "r2 is changed before sol_memcmp_");
    }

    #[test]
    fn id_passed_to_a_non_comparing_function() {
        let b = include_bytes!("../tests/fixtures/rules/rule_id_passed.so");
        let fs = fns(b);
        assert!(passes(&fs, addr_of(b, ED25519)));
        assert!(!forwards(&fs), "the callee only logs");
    }

    #[test]
    fn unreferenced_id() {
        let b = include_bytes!("../tests/fixtures/rules/rule_unreferenced.so");
        let a = addr_of(b, ED25519);
        let fs = fns(b);
        let touched = fs.iter().any(|f| {
            f.lddws.values().any(|&v| (a..a + 32).contains(&v))
                || f.calls
                    .values()
                    .flatten()
                    .flat_map(|c| c.regs.set())
                    .flat_map(|(_, v)| v.iter().flatten())
                    .any(|&v| (a..a + 32).contains(&v))
        });
        assert!(!touched);
    }

    #[test]
    fn compare_by_direct_syscall() {
        let b = include_bytes!("../tests/fixtures/rules/rule_compare_direct_syscall.so");
        let fs = fns(b);
        assert!(
            passes(&fs, addr_of(b, ED25519)),
            "sol_memcmp_ itself receives &ED25519 and 32"
        );
    }
}
