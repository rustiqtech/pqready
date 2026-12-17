//! Locator of programs that verify signatures through precompiles

use memchr::memmem;
use pqready_schema::Confidence;
use sbpf_analysis::{
    domain::{closed::Place, offset::Offset, value::ConstSet},
    effects::{
        self,
        memory::{ArgMemory, Len, Memory, keys_at},
    },
    observe::snapshots::{AtCall, FnSnapshots, RangeSnapshots},
    program::regions::DataRegion,
    sbpf::{
        Call,
        registers::{R1, R2, R3, Reg, Regs},
    },
    solana::keys,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const MIN_KEY_LIST_RUN: usize = 20;
/// Built-in keys besides the ID in a key list on the stack (see `region_facts`). More than code
/// that checks the ID itself puts beside it: the ID and the instructions sysvar's, say, and the
/// sysvar owner's.
const MIN_STACK_KEY_LIST_OTHERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefName {
    Ed25519Precompile,
    Secp256k1Precompile,
    Secp256r1Precompile,
    ZkElgamalProofProgram,
    InstructionsSysvar,
}

impl RefName {
    /// The `name` column in dependencies.csv.
    pub fn as_str(self) -> &'static str {
        match self {
            RefName::Ed25519Precompile => "ed25519_precompile",
            RefName::Secp256k1Precompile => "secp256k1_precompile",
            RefName::Secp256r1Precompile => "secp256r1_precompile",
            RefName::ZkElgamalProofProgram => "zk_elgamal_proof_program",
            RefName::InstructionsSysvar => "instructions_sysvar",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Ref {
    pub id: &'static str,
    pub name: RefName,
}

/// Precompiles can't be called through CPI. A program depends on one by inspecting the
/// transaction's other instructions through the Instructions sysvar and comparing their program ID
/// with the precompile's. The ZK ElGamal proof program can be called through CPI, so for it a
/// copied ID (an instruction being built) is also evidence.
pub static REFS: &[Ref] = &[
    Ref {
        id: "Ed25519SigVerify111111111111111111111111111",
        name: RefName::Ed25519Precompile,
    },
    Ref {
        id: "KeccakSecp256k11111111111111111111111111111",
        name: RefName::Secp256k1Precompile,
    },
    Ref {
        id: "Secp256r1SigVerify1111111111111111111111111",
        name: RefName::Secp256r1Precompile,
    },
    Ref {
        id: "ZkE1Gama1Proof11111111111111111111111111111",
        name: RefName::ZkElgamalProofProgram,
    },
    Ref {
        id: "Sysvar1nstructions1111111111111111111111111",
        name: RefName::InstructionsSysvar,
    },
];

#[derive(Debug, Clone)]
pub struct RefBytes {
    pub r: &'static Ref,
    pub bytes: [u8; 32],
}

pub fn decoded_refs() -> Vec<RefBytes> {
    REFS.iter()
        .map(|r| {
            let v = bs58::decode(r.id)
                .into_vec()
                .expect("valid base58 program id");
            let bytes: [u8; 32] = v.try_into().expect("program id is 32 bytes");
            RefBytes { r, bytes }
        })
        .collect()
}

/// Returns (ref, occurrence count) for every reference found in `elf`.
#[cfg(test)]
pub fn find_refs<'a>(elf: &[u8], ref_bytes: &'a [RefBytes]) -> Vec<(&'a Ref, usize)> {
    ref_bytes
        .iter()
        .filter_map(|n| {
            let count = memmem::find_iter(elf, &n.bytes).count();
            (count > 0).then_some((n.r, count))
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct LocatedId {
    pub r: &'static Ref,
    pub addresses: BTreeSet<u64>,
    pub chunks: [i64; 4],
    pub in_file: bool,
}

impl LocatedId {
    /// The ID's 32 bytes.
    pub fn bytes(&self) -> [u8; 32] {
        let mut key = [0u8; 32];
        for (word, chunk) in key.as_chunks_mut::<8>().0.iter_mut().zip(self.chunks) {
            word.copy_from_slice(&chunk.to_le_bytes());
        }
        key
    }
}

pub fn locate_ids(
    regions: &[DataRegion<'_>],
    elf_bytes: &[u8],
    rbs: &[RefBytes],
) -> Vec<LocatedId> {
    rbs.iter()
        .map(|rb| {
            let addresses: BTreeSet<u64> = regions
                .iter()
                .flat_map(|reg| {
                    memmem::find_iter(reg.bytes, &rb.bytes)
                        .flat_map(move |pos| reg.address.checked_add(pos as u64))
                })
                .collect();
            let (words, _) = rb.bytes.as_chunks::<8>();
            let chunks: [i64; 4] = std::array::from_fn(|i| i64::from_le_bytes(words[i]));
            let in_file = memmem::find(elf_bytes, &rb.bytes).is_some();
            LocatedId {
                r: rb.r,
                addresses,
                chunks,
                in_file,
            }
        })
        .collect()
}

/// The rule an ID ended up with, in priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rule {
    KeyList,
    IdCompared,
    IdPassed,
    Referenced,
    BytesUnreferenced,
}

impl Rule {
    /// The `evidence` string in dependencies.csv.
    pub fn as_str(self) -> &'static str {
        match self {
            Rule::KeyList => "key_list",
            Rule::IdCompared => "id_compared",
            Rule::IdPassed => "id_passed",
            Rule::Referenced => "referenced",
            Rule::BytesUnreferenced => "bytes_unreferenced",
        }
    }
}

/// What one code region's reachable functions do with one ID. Counts are sites; merged across
/// regions by adding.
#[derive(Debug, Clone, Default)]
pub struct IdFacts {
    /// Calls to sol_memcmp_ or a forwarding wrapper where r1 or r2 is one of the ID's data
    /// addresses and r3 is exactly 32.
    pub compared_sites: usize,
    /// Functions in which all four inline chunks of the ID are operands of conditional jumps or
    /// xors.
    pub chunk_compared_functions: usize,
    /// Calls to any other internal function with one of the ID's data addresses in an argument
    /// register and 32 in another.
    pub passed_sites: usize,
    /// Reachable instructions that load, pass or store one of the ID's data addresses, whether or
    /// not a rule above applies.
    pub referencing_instructions: usize,
    /// Some reachable instruction refers to an address within the ID's own 32 bytes (lddw values,
    /// load addresses, call or store arguments).
    pub points_into_own_entry: bool,
    /// Some inline chunk of the ID appears as a jump operand, xor operand or lddw value, in a
    /// function that does not list the ID with other built-in keys on the stack.
    pub chunks_seen: bool,
    /// Some function lists the ID with other built-in keys on the stack, given to a call.
    pub in_stack_key_list: bool,
    /// Unresolved compare sites in functions that mention this ID.
    pub unknown_argument_sites: usize,
}

impl IdFacts {
    pub fn merge(&mut self, other: &IdFacts) {
        self.compared_sites += other.compared_sites;
        self.chunk_compared_functions += other.chunk_compared_functions;
        self.passed_sites += other.passed_sites;
        self.referencing_instructions += other.referencing_instructions;
        self.points_into_own_entry |= other.points_into_own_entry;
        self.chunks_seen |= other.chunks_seen;
        self.in_stack_key_list |= other.in_stack_key_list;
        self.unknown_argument_sites += other.unknown_argument_sites;
    }
}

impl IdFacts {
    pub fn sites_for(&self, rule: Rule) -> usize {
        match rule {
            Rule::IdCompared => self.compared_sites + self.chunk_compared_functions,
            Rule::IdPassed => self.passed_sites,
            Rule::Referenced => self.referencing_instructions,
            Rule::KeyList | Rule::BytesUnreferenced => 0,
        }
    }
}

/// Facts for `id` in one code region (`range`). Called in `report::scan_elf`'s range loop, after
/// `analyze_range`.
pub fn region_facts(id: &LocatedId, range: &RangeSnapshots, regions: &[DataRegion]) -> IdFacts {
    let RangeSnapshots {
        calls, snapshots, ..
    } = range;
    const REGISTER_PAIRS: [(Reg, Reg); 6] =
        [(R1, R2), (R1, R3), (R2, R1), (R2, R3), (R3, R1), (R3, R2)];

    let addresses: ConstSet = id.addresses.iter().map(|&a| a as i64).collect();
    let holds_address =
        |r: &Option<ConstSet>| r.as_ref().is_some_and(|s| !s.is_disjoint(&addresses));
    let in_an_entry = |s: &ConstSet| {
        addresses
            .iter()
            .any(|&a| s.range(a..a + 32).next().is_some())
    };
    let chunk_set: ConstSet = id.chunks.into();
    let id_bytes = id.bytes();
    let length_32 = ConstSet::from([32]);
    // The argument memory a call compares: `sol_memcmp_`'s, or a comparing function's.
    let compared_at =
        |site: &usize| -> Vec<ArgMemory> { effects::compared(range.effects_at(*site)).collect() };

    // The 32-byte entry at frame offset `k` given what a call is given: Some(Some(words)) when
    // all four 8-byte slots hold one known constant, Some(None) when only some do, None when none
    // does.
    let entry_at = |c: &AtCall, k: i64| {
        let words: Vec<Option<i64>> = (0..4)
            .map(|i| {
                c.slot(Place::Frame(Offset::at(k + 8 * i)))
                    .and_then(|v| v.single())
            })
            .collect();
        match words.iter().flatten().count() {
            0 => None,
            4 => Some(Some(std::array::from_fn::<i64, 4, _>(|i| {
                words[i].unwrap()
            }))),
            _ => Some(None),
        }
    };
    // A call is given a list of keys built on the stack that holds the ID: 32-byte entries from
    // the address in one of its registers, each the ID or a built-in key, with at least
    // MIN_STACK_KEY_LIST_OTHERS built-in keys besides the ID. An entry only partly known (copied
    // from data, say) is passed over; any other entry ends the list.
    let lists_id = |c: &AtCall| {
        let mut starts = Reg::inputs().filter_map(|r| c.raw[r].stack_at());
        starts.any(|start| {
            let (mut has_id, mut others) = (false, 0);
            let mut k = start;
            while k + 32 <= 0 {
                match entry_at(c, k) {
                    Some(Some(words)) if words == id.chunks => has_id = true,
                    Some(Some(words)) => {
                        let mut key = [0u8; 32];
                        for (i, w) in words.iter().enumerate() {
                            key[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
                        }
                        if !keys::is_builtin(&key) {
                            break;
                        }
                        others += 1;
                    }
                    Some(None) => {}
                    None => break,
                }
                k += 32;
            }
            has_id && others >= MIN_STACK_KEY_LIST_OTHERS
        })
    };
    let compares_32 = |c: ArgMemory, regs: &Regs<Option<ConstSet>>| match c.len {
        Len::Fixed(n) => n == 32,
        Len::Reg(r) => regs[r].as_ref() == Some(&length_32),
        Len::Unbounded => false,
    };
    let is_compared = |at: &AtCall, c: ArgMemory| {
        compares_32(c, &at.regs) && keys_at(at, c, regions).contains(&id_bytes)
    };

    // Each kind of evidence holds where some path shows it: facts about a call hold where some
    // state at the call does.
    let step = |mut facts: IdFacts, fs: &FnSnapshots| {
        let compared_sites = fs
            .calls
            .iter()
            .filter(|(site, states)| {
                let compared = compared_at(site);
                states
                    .iter()
                    .any(|at| compared.iter().any(|&c| is_compared(at, c)))
            })
            .count();

        let operands = fs.jumps.values().chain(fs.xors.values()).flatten();
        let seen_chunks: BTreeSet<i64> = operands
            .filter_map(|[a, b]| match (a, b) {
                (Some(c), None) | (None, Some(c)) => Some(c),
                _ => None,
            })
            .flat_map(|c| c.intersection(&chunk_set).copied())
            .collect();

        let passed_sites = fs
            .calls
            .iter()
            .filter(|(site, states)| {
                // The ID with 32 beside it, in a register the callee does not compare.
                let compared = compared_at(site);
                matches!(calls.get(site), Some(Call::Internal(_)))
                    && states.iter().any(|at| {
                        REGISTER_PAIRS.into_iter().any(|(r1, r2)| {
                            holds_address(&at.regs[r1])
                                && at.regs[r2].as_ref() == Some(&length_32)
                                && !compared
                                    .iter()
                                    .any(|c| c.reg == r1 && c.offset.exact() == Some(0))
                        })
                    })
            })
            .count();

        let mut referencing: BTreeSet<usize> = BTreeSet::new();
        referencing.extend(
            fs.lddws
                .iter()
                .filter(|(_, a)| addresses.contains(*a))
                .map(|(i, _)| *i),
        );
        referencing.extend(
            fs.mem_loads
                .iter()
                .filter(|(_, states)| states.iter().any(|c| c.as_ref().is_some_and(in_an_entry)))
                .map(|(i, _)| *i),
        );
        referencing.extend(
            fs.calls
                .iter()
                .filter(|(_, states)| {
                    let passes = |at: &AtCall| Reg::arguments().any(|r| holds_address(&at.regs[r]));
                    states.iter().any(passes)
                })
                .map(|(i, _)| *i),
        );
        referencing.extend(
            fs.stores
                .iter()
                .filter(|(_, states)| states.iter().any(|s| holds_address(&s.value)))
                .map(|(i, _)| *i),
        );

        let points_into_own_entry =
            fs.lddws
                .values()
                .any(|v| addresses.iter().any(|&a| (a..a + 32).contains(v)))
                || fs
                    .mem_loads
                    .values()
                    .flatten()
                    .any(|c| c.as_ref().is_some_and(in_an_entry))
                || fs.calls.values().flatten().any(|at| {
                    Reg::arguments().any(|r| at.regs[r].as_ref().is_some_and(in_an_entry))
                })
                || fs
                    .stores
                    .values()
                    .flatten()
                    .any(|s| s.value.as_ref().is_some_and(in_an_entry));

        let constants: ConstSet = fs
            .jumps
            .values()
            .chain(fs.xors.values())
            .flatten()
            .flatten()
            .flatten()
            .flatten()
            .copied()
            .chain(fs.lddws.values().copied())
            .collect();

        // A site is open where some path leaves the compared memory open and none compares the ID:
        // memory the calling function cannot tell apart (a callee's memory not told apart is open
        // where it first was), or that starts at the ID's address, over a length that may be 32.
        let unknown_argument_sites = fs
            .calls
            .iter()
            .filter(|(site, states)| {
                let args = compared_at(site);
                let open = |at: &AtCall, c: &ArgMemory| {
                    let length_open = match c.len {
                        Len::Fixed(n) => n == 32,
                        Len::Reg(r) => at.regs[r].as_ref().is_none_or(|l| *l == length_32),
                        Len::Unbounded => true,
                    };
                    // Holding the ID's address opens it only where the memory compared starts
                    // there.
                    let at_id = c.offset.exact() == Some(0) && holds_address(&at.regs[c.reg]);
                    let not_told_apart = c.through_call(&at.raw) == Some(Memory::Unknown);
                    length_open && (not_told_apart || at_id)
                };
                states.iter().any(|at| args.iter().any(|c| open(at, c)))
                    && !states
                        .iter()
                        .any(|at| args.iter().any(|&c| is_compared(at, c)))
            })
            .count();
        let in_stack_key_list = fs.calls.values().flatten().any(lists_id);
        let chunks_seen = !in_stack_key_list && !chunk_set.is_disjoint(&constants);
        // The ID on this function's stack at a call, from its own stores or from a callee returning
        // it through a pointer.
        let id_on_stack = !in_stack_key_list
            && fs.calls.values().flatten().any(|at| {
                Reg::inputs().any(|r| {
                    at.raw[r]
                        .stack_at()
                        .is_some_and(|k| at.key_on_stack(k) == Some(id_bytes))
                })
            });
        let mentions_id = !referencing.is_empty() || chunks_seen || id_on_stack;

        let fact = IdFacts {
            compared_sites,
            chunk_compared_functions: usize::from(chunk_set.is_subset(&seen_chunks)),
            passed_sites,
            referencing_instructions: referencing.len(),
            points_into_own_entry,
            chunks_seen,
            in_stack_key_list,
            unknown_argument_sites: if mentions_id {
                unknown_argument_sites
            } else {
                0
            },
        };
        facts.merge(&fact);
        facts
    };

    snapshots.values().fold(Default::default(), step)
}

/// Length of the longest run of consecutive 32-byte entries from `builtin` (keys::builtin()) that
/// contains one of the ID's addresses. Data only, no code.
pub fn key_list_run(id: &LocatedId, regions: &[DataRegion<'_>]) -> usize {
    id.addresses
        .iter()
        .map(|&a| keys::builtin_run_at(regions, a))
        .max()
        .unwrap_or(0)
}

/// Rule order. No ELF needed, so it's tested on hand-made facts.
pub fn rule_for(facts: &IdFacts, key_list_run: usize) -> Rule {
    let listed = key_list_run >= MIN_KEY_LIST_RUN || facts.in_stack_key_list;
    if listed && !facts.points_into_own_entry && !facts.chunks_seen {
        Rule::KeyList
    } else if facts.compared_sites > 0 || facts.chunk_compared_functions > 0 {
        Rule::IdCompared
    } else if facts.passed_sites > 0 {
        Rule::IdPassed
    } else if facts.referencing_instructions > 0 || facts.chunks_seen {
        Rule::Referenced
    } else {
        Rule::BytesUnreferenced
    }
}

pub fn verdict(facts: &IdFacts, id: &LocatedId, regions: &[DataRegion<'_>]) -> Rule {
    rule_for(facts, key_list_run(id, regions))
}

/// One row per located ID, for ElfReport.
#[derive(Debug, Clone)]
pub struct IdVerdict {
    pub name: RefName, // from RefBytes.r
    pub rule: Rule,
    pub sites: usize, // the sites behind `rule`
    pub unknown_argument_sites: usize,
}

/// The confidence of a precompile ID's row in vulnerable.csv, or None when its rule shows the ID is
/// present but not used (key lists, unreferenced bytes).
pub fn confidence(v: &IdVerdict, sysvar_compared: bool) -> Option<Confidence> {
    match (v.name, v.rule) {
        (_, Rule::KeyList | Rule::BytesUnreferenced) => None,
        (RefName::InstructionsSysvar, _) => Some(Confidence::Weak),
        (RefName::ZkElgamalProofProgram, Rule::IdCompared) => Some(Confidence::Confirmed),
        (_, Rule::IdCompared) if sysvar_compared => Some(Confidence::Confirmed),
        (_, Rule::IdCompared | Rule::IdPassed | Rule::Referenced) => Some(Confidence::Review),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sbpf_analysis::sbpf::registers::*;
    use sbpf_analysis::{
        domain::{
            closed::{RawCall, Val},
            offset::Offset,
            pointers::Pointers,
            value::ConstSet,
        },
        effects::{
            Effects, MayEffect,
            memory::{ArgMemory, Len, Memory, keys_at},
        },
        interpret::range::analyze_range,
        observe::snapshots::{AtCall, FnSnapshots, Snapshots},
        program::regions::DataRegion,
        sbpf::{self, Call, Calls, Code, RelocCalls, classify_calls, syscalls::hash_table},
        semantics::Semantics,
        testing::{LDXDW, STXDW, call_to, exit, instr, lddw, memcmp_in_a_loop, mov},
    };

    use std::collections::BTreeMap;

    const ED25519: usize = 0;
    const SYSVAR: usize = 4;

    #[test]
    fn ids_decode_to_32_bytes() {
        assert_eq!(decoded_refs().len(), REFS.len());
    }

    #[test]
    fn finds_embedded_id() {
        let ns = decoded_refs();
        let mut blob = vec![0xAAu8; 100];
        blob.extend_from_slice(&ns[2].bytes);
        blob.extend_from_slice(&[0u8; 7]);
        let hits = find_refs(&blob, &ns);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.name, RefName::Secp256r1Precompile);
    }

    /// One function with one call, at instruction 5, to `callee`: r1..r5 as `raw` before parameters
    /// are resolved, as `resolved` after, and the stack slots `slots` known at the call.
    fn one_call(
        callee: Call,
        raw: Regs<Val>,
        resolved: Regs<Option<ConstSet>>,
        slots: &[(i64, Val)],
    ) -> (BTreeMap<usize, FnSnapshots>, Calls) {
        let mut fs = FnSnapshots::default();
        let call = AtCall {
            raw: RawCall {
                regs: raw,
                slots: slots.iter().cloned().collect(),
            },
            regs: resolved,
        };
        fs.calls.insert(5, [call].into());
        ([(0, fs)].into(), [(5, callee)].into_iter().collect())
    }

    /// The Ed25519 ID's chunks in the four 8-byte slots from frame offset `k`, with chunk `wrong`
    /// (if any) replaced.
    fn id_on_stack(k: i64, wrong: Option<usize>) -> Vec<(i64, Val)> {
        let ids = locate_ids(&[], &[], &decoded_refs());
        (0..4)
            .map(|i| {
                let c = ids[ED25519].chunks[i] ^ i64::from(wrong == Some(i));
                (k + 8 * i as i64, Val::Consts([c].into()))
            })
            .collect()
    }

    /// r1 = the ID's copy at frame offset -96, r2 = another key, r3 = `len`.
    fn stack_call(len: Option<i64>) -> (Regs<Val>, Regs<Option<ConstSet>>) {
        let raw = regs![R1 => Val::Stack(Offset::at(-96))];
        let resolved = regs![R3 => len.map(|n| [n].into())];
        (raw, resolved)
    }

    /// Facts for ID `which` in the region, with one comparing function at 100.
    fn facts_for(
        which: usize,
        region: &(BTreeMap<usize, FnSnapshots>, Calls),
        compares_at_100: Effects,
    ) -> IdFacts {
        let ids = locate_ids(&[], &[], &decoded_refs());
        let (code, semantics) = (Code::decode(&[], 0, 0), Semantics::agave_default());
        let range = RangeSnapshots {
            code: &code,
            calls: &region.1,
            semantics: &semantics,
            snapshots: region.0.clone(),
            effects: [(100, compares_at_100)].into(),
        };
        region_facts(&ids[which], &range, &[])
    }

    /// A function comparing the memory of its r1 and r2 over `len` bytes, or the memory behind the
    /// pointer at the start of each where `behind`.
    fn compares_r1_r2(behind: bool, len: i64) -> Effects {
        [R1, R2]
            .map(|reg| {
                MayEffect::Compares(Memory::Arg(ArgMemory {
                    reg,
                    pointers: if behind {
                        Pointers::at(0)
                    } else {
                        Pointers::NONE
                    },
                    offset: Offset::ZERO,
                    len: Len::Fixed(len),
                }))
            })
            .into()
    }

    fn memcmp() -> Call {
        Call::Syscall {
            name: "sol_memcmp_".into(),
            via_reloc: true,
        }
    }

    const SECP256K1: usize = 1;

    /// `key`'s four chunks in the 8-byte slots from frame offset `k`, or only its first chunk when
    /// `partly` (the rest copied from data, so not known).
    fn key_on_stack(k: i64, key: &str, partly: bool) -> Vec<(i64, Val)> {
        let bytes = bs58::decode(key).into_vec().unwrap();
        let (words, _) = bytes.as_chunks::<8>();
        let chunks = if partly { 1 } else { 4 };
        (0..chunks)
            .map(|i| {
                let c = i64::from_le_bytes(words[i]);
                (k + 8 * i as i64, Val::Consts([c].into()))
            })
            .collect()
    }

    /// A function building `keys` as 32-byte entries from frame offset -0x140 with `lddw`s, and
    /// calling a function that compares its r1 and r2 over 32 bytes, as a "list contains key"
    /// check does, with r1 = the list and r2 unknown. `(key, partly)` as for `key_on_stack`.
    fn stack_key_list(keys: &[(&str, bool)]) -> IdFacts {
        let slots: Vec<(i64, Val)> = keys
            .iter()
            .enumerate()
            .flat_map(|(n, (key, partly))| key_on_stack(-0x140 + 32 * n as i64, key, *partly))
            .collect();
        let raw = regs![R1 => Val::Stack(Offset::at(-0x140))];
        let mut region = one_call(Call::Internal(100), raw, Regs::default(), &slots);
        let fs = region.0.get_mut(&0).unwrap();
        for (n, (_, v)) in slots.iter().enumerate() {
            fs.lddws.insert(200 + 2 * n, v.single().unwrap());
        }
        facts_for(SECP256K1, &region, compares_r1_r2(false, 32))
    }

    /// The list in `Pubkey::create_program_address` of an older solana-program, as built on the
    /// stack: the Vote entry's last 24 bytes are copied from data. The fifth entry was not in the
    /// disassembly seen; Stake is assumed.
    const BUILTIN_PROGRAMS: [(&str, bool); 10] = [
        ("BPFLoader2111111111111111111111111111111111", false),
        ("BPFLoader1111111111111111111111111111111111", false),
        ("Feature111111111111111111111111111111111111", false),
        ("Config1111111111111111111111111111111111111", false),
        ("Stake11111111111111111111111111111111111111", false),
        ("StakeConfig11111111111111111111111111111111", false),
        ("Vote111111111111111111111111111111111111111", true),
        ("KeccakSecp256k11111111111111111111111111111", false),
        ("11111111111111111111111111111111", false),
        ("Sysvar1111111111111111111111111111111111111", false),
    ];

    #[test]
    fn an_id_in_a_list_of_built_in_keys_on_the_stack_is_a_key_list() {
        assert_eq!(REFS[SECP256K1].name, RefName::Secp256k1Precompile);
        let f = stack_key_list(&BUILTIN_PROGRAMS);
        assert!(f.in_stack_key_list && !f.chunks_seen);
        assert_eq!(f.unknown_argument_sites, 0);
        assert_eq!(rule_for(&f, 0), Rule::KeyList);
    }

    #[test]
    fn an_id_beside_a_few_built_in_keys_is_not_a_key_list() {
        // The ID after the instructions sysvar's and the sysvar owner's: what code checking the
        // ID itself may put beside it. (The ID first would be the compared argument.)
        let f = stack_key_list(&[
            ("Sysvar1nstructions1111111111111111111111111", false),
            ("Sysvar1111111111111111111111111111111111111", false),
            ("KeccakSecp256k11111111111111111111111111111", false),
        ]);
        assert!(!f.in_stack_key_list && f.chunks_seen);
        assert_eq!(f.unknown_argument_sites, 1);
        assert_eq!(rule_for(&f, 0), Rule::Referenced);
    }

    #[test]
    fn a_key_not_built_in_ends_a_key_list() {
        // An SPL Token key after the first entry: the list is one entry long.
        let mut keys = BUILTIN_PROGRAMS;
        keys[1] = ("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", false);
        let f = stack_key_list(&keys);
        assert!(!f.in_stack_key_list);
        assert_eq!(rule_for(&f, 0), Rule::Referenced);
    }

    #[test]
    fn an_id_on_the_stack_at_a_call_mentions_it() {
        // No chunk constants here (a callee returned the ID through a pointer): the ID at -96 is
        // given to a call at 5 that compares nothing, and sol_memcmp_ at 9 compares two values not
        // known here.
        let (raw, resolved) = stack_call(None);
        let mut region = one_call(Call::Internal(200), raw, resolved, &id_on_stack(-96, None));
        let fs = region.0.get_mut(&0).unwrap();
        let memcmp_call = AtCall {
            regs: regs![R3 => Some([32].into())],
            ..AtCall::default()
        };
        fs.calls.insert(9, [memcmp_call].into());
        region.1.insert(9, memcmp());
        let f = facts_for(ED25519, &region, Effects::new());
        assert!(!f.chunks_seen);
        assert_eq!(f.unknown_argument_sites, 1);
    }

    #[test]
    fn memory_not_told_apart_is_open_only_where_it_first_is() {
        // The ID on the stack at a call to 100. A callee comparing memory not told apart was open
        // where that memory first was; one comparing its r2, given a value not known here, is open
        // here.
        let (raw, resolved) = stack_call(None);
        let region = one_call(
            Call::Internal(100),
            raw.clone(),
            resolved.clone(),
            &id_on_stack(-96, None),
        );
        let not_told_apart = [MayEffect::Compares(Memory::Unknown)].into();
        assert_eq!(
            facts_for(ED25519, &region, not_told_apart).unknown_argument_sites,
            0
        );
        let r2 = ArgMemory {
            reg: R2,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        };
        let region = one_call(
            Call::Internal(100),
            raw.with(R2, Val::Unknown),
            resolved,
            &id_on_stack(-96, None),
        );
        let compares_r2 = [MayEffect::Compares(Memory::Arg(r2))].into();
        assert_eq!(
            facts_for(ED25519, &region, compares_r2).unknown_argument_sites,
            1
        );
    }

    #[test]
    fn keys_are_read_on_the_stack_and_in_the_programs_data() {
        let ids = locate_ids(&[], &[], &decoded_refs());
        let key = ids[ED25519].bytes();
        let data = [vec![0u8; 8], key.to_vec()].concat();
        let regions = [DataRegion {
            bytes: &data,
            address: 0x1000,
        }];
        // r1: the key on the stack at -96; r2: its address in data, 0x1008.
        let raw = regs![R1 => Val::Stack(Offset::at(-96))];
        let resolved = regs![R2 => Some([0x1008].into())];
        let (snaps, _) = one_call(
            Call::Internal(100),
            raw,
            resolved.clone(),
            &id_on_stack(-96, None),
        );
        let call = &snaps[&0].calls[&5][0];
        let at = |reg, offset| ArgMemory {
            reg,
            pointers: Pointers::NONE,
            offset: Offset::at(offset),
            len: Len::Fixed(32),
        };
        let keys = |m| keys_at(call, m, &regions);
        assert_eq!(keys(at(R1, 0)), [key].into());
        assert_eq!(keys(at(R2, 0)), [key].into());
        // 8 bytes on, neither is the key; in data, 8 bytes before it is not.
        assert!(!keys(at(R1, 8)).contains(&key));
        assert!(!keys(at(R2, -8)).contains(&key));
        assert!(keys(at(R3, 0)).is_empty());
    }

    #[test]
    fn a_located_id_gives_back_its_bytes() {
        for rb in decoded_refs() {
            let id = &locate_ids(
                &[],
                &[],
                &[RefBytes {
                    r: rb.r,
                    bytes: rb.bytes,
                }],
            )[0];
            assert_eq!(id.bytes(), rb.bytes);
        }
    }

    #[test]
    fn id_on_the_stack_compared_by_a_comparator() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-96, None));
        let f = facts_for(ED25519, &region, compares_r1_r2(false, 32));
        assert_eq!(f.compared_sites, 1);
        assert_eq!(f.unknown_argument_sites, 0);
        assert_eq!(rule_for(&f, 0), Rule::IdCompared);
    }

    #[test]
    fn id_on_the_stack_compared_by_memcmp_over_32_bytes() {
        let (raw, resolved) = stack_call(Some(32));
        let region = one_call(memcmp(), raw, resolved, &id_on_stack(-96, None));
        assert_eq!(
            facts_for(ED25519, &region, compares_r1_r2(false, 32)).compared_sites,
            1
        );
    }

    #[test]
    fn one_wrong_chunk_is_not_the_id() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(
            Call::Internal(100),
            raw,
            resolved,
            &id_on_stack(-96, Some(2)),
        );
        let f = facts_for(ED25519, &region, compares_r1_r2(false, 32));
        assert_eq!(f.compared_sites, 0);
        assert_eq!(
            f.unknown_argument_sites, 0,
            "r2 is unknown, so it could be the ID's address"
        );
    }

    #[test]
    fn chunks_elsewhere_on_the_stack_are_not_the_argument() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-64, None));
        assert_eq!(
            facts_for(ED25519, &region, compares_r1_r2(false, 32)).compared_sites,
            0
        );
    }

    #[test]
    fn a_comparison_of_another_length_is_not_an_id_comparison() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-96, None));
        assert_eq!(
            facts_for(ED25519, &region, compares_r1_r2(false, 16)).compared_sites,
            0
        );
    }

    #[test]
    fn another_ids_chunks_do_not_count() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-96, None));
        assert_eq!(
            facts_for(SYSVAR, &region, compares_r1_r2(false, 32)).compared_sites,
            0
        );
    }

    #[test]
    fn a_function_comparing_only_the_ids_register_compares_the_id() {
        // The ID's copy is in r1; the callee compares r1 with something of its own.
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-96, None));
        let only_r1 = Effects::from([MayEffect::Compares(Memory::Arg(ArgMemory {
            reg: R1,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        }))]);
        assert_eq!(facts_for(ED25519, &region, only_r1).compared_sites, 1);
    }

    #[test]
    fn a_function_comparing_another_register_does_not_compare_the_id() {
        let (raw, resolved) = stack_call(None);
        let region = one_call(Call::Internal(100), raw, resolved, &id_on_stack(-96, None));
        let only_r2 = Effects::from([MayEffect::Compares(Memory::Arg(ArgMemory {
            reg: R2,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        }))]);
        assert_eq!(facts_for(ED25519, &region, only_r2).compared_sites, 0);
    }

    /// r2 = frame offset -24, whose slot points to the ID's copy at -1624 (`&&ID`).
    fn pointer_to_stack_id() -> (BTreeMap<usize, FnSnapshots>, Calls) {
        let raw = regs![R2 => Val::Stack(Offset::at(-24))];
        let mut slots = id_on_stack(-1624, None);
        slots.push((-24, Val::Stack(Offset::at(-1624))));
        one_call(Call::Internal(100), raw, Regs::default(), &slots)
    }

    #[test]
    fn id_behind_a_pointer_compared_by_a_comparator_that_loads_it() {
        assert_eq!(
            facts_for(ED25519, &pointer_to_stack_id(), compares_r1_r2(true, 32)).compared_sites,
            1
        );
    }

    #[test]
    fn a_pointer_to_the_id_is_not_the_id() {
        // The same call, to a comparator that compares the pointers' own slots.
        assert_eq!(
            facts_for(ED25519, &pointer_to_stack_id(), compares_r1_r2(false, 32)).compared_sites,
            0
        );
    }

    /// A file of `len` filler bytes with the given IDs written at the given offsets.
    fn file_with(len: usize, ids: &[(usize, &RefBytes)]) -> Vec<u8> {
        let mut f = vec![0xAA; len];
        for (off, rb) in ids {
            f[*off..*off + 32].copy_from_slice(&rb.bytes);
        }
        f
    }

    fn addrs(l: &LocatedId) -> Vec<u64> {
        l.addresses.iter().copied().collect()
    }

    #[test]
    fn empty_input_gives_every_id_not_found() {
        let refs = decoded_refs();
        let out = locate_ids(&[], &[], &refs);
        assert_eq!(out.len(), REFS.len());
        for (l, r) in out.iter().zip(REFS) {
            assert_eq!(l.r.name, r.name, "output keeps REFS order");
            assert!(l.addresses.is_empty());
            assert!(!l.in_file);
        }
    }

    #[test]
    fn one_match_in_one_region() {
        let refs = decoded_refs();
        let f = file_with(400, &[(100, &refs[ED25519])]);
        let regions = [DataRegion {
            bytes: &f[..],
            address: 0x3000,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert_eq!(addrs(&out[ED25519]), vec![0x3000 + 100]);
        assert!(out[ED25519].in_file);
        for (i, l) in out.iter().enumerate().filter(|(i, _)| *i != ED25519) {
            assert!(l.addresses.is_empty() && !l.in_file, "id {i} not present");
        }
    }

    #[test]
    fn match_position_is_relative_to_the_region_not_the_file() {
        let refs = decoded_refs();
        let f = file_with(400, &[(250, &refs[ED25519])]);
        // Region covers file bytes 200..400 and is loaded at 0x3000.
        let regions = [DataRegion {
            bytes: &f[200..],
            address: 0x3000,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert_eq!(addrs(&out[ED25519]), vec![0x3000 + 50]);
    }

    #[test]
    fn two_copies_in_one_region() {
        let refs = decoded_refs();
        let f = file_with(400, &[(0, &refs[ED25519]), (200, &refs[ED25519])]);
        let regions = [DataRegion {
            bytes: &f[..],
            address: 0x1000,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert_eq!(addrs(&out[ED25519]), vec![0x1000, 0x1000 + 200]);
    }

    #[test]
    fn two_regions_use_their_own_addresses() {
        let refs = decoded_refs();
        let f = file_with(400, &[(10, &refs[ED25519]), (210, &refs[ED25519])]);
        let regions = [
            DataRegion {
                bytes: &f[..200],
                address: 0x1000,
            },
            DataRegion {
                bytes: &f[200..],
                address: 0x9000,
            },
        ];
        let out = locate_ids(&regions, &f, &refs);
        assert_eq!(addrs(&out[ED25519]), vec![0x1000 + 10, 0x9000 + 10]);
    }

    #[test]
    fn in_file_but_outside_every_region() {
        let refs = decoded_refs();
        // ID at 300; the only region is 0..200 (e.g. the ID sits in code).
        let f = file_with(400, &[(300, &refs[SYSVAR])]);
        let regions = [DataRegion {
            bytes: &f[..200],
            address: 0x1000,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert!(out[SYSVAR].addresses.is_empty());
        assert!(out[SYSVAR].in_file);
    }

    #[test]
    fn id_crossing_a_region_boundary_is_not_an_address() {
        let refs = decoded_refs();
        // ID at 190..222 straddles the boundary at 200 between two adjacent regions.
        let f = file_with(400, &[(190, &refs[ED25519])]);
        let regions = [
            DataRegion {
                bytes: &f[..200],
                address: 0x1000,
            },
            DataRegion {
                bytes: &f[200..],
                address: 0x1000 + 200,
            },
        ];
        let out = locate_ids(&regions, &f, &refs);
        assert!(out[ED25519].addresses.is_empty());
        assert!(out[ED25519].in_file);
    }

    #[test]
    fn synthetic_section_address() {
        let refs = decoded_refs();
        let f = file_with(0x200, &[(0x120, &refs[ED25519])]);
        let regions = [DataRegion {
            bytes: &f[..],
            address: 4u64 << 32,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert_eq!(addrs(&out[ED25519]), vec![0x4_0000_0120]);
    }

    #[test]
    fn address_overflow_is_skipped_not_wrapped() {
        let refs = decoded_refs();
        let f = file_with(64, &[(16, &refs[ED25519])]);
        let regions = [DataRegion {
            bytes: &f[..],
            address: u64::MAX - 8,
        }];
        let out = locate_ids(&regions, &f, &refs);
        assert!(out[ED25519].addresses.is_empty());
        assert!(out[ED25519].in_file);
    }

    #[test]
    fn chunks_are_little_endian_words_of_the_id() {
        let refs = decoded_refs();
        let out = locate_ids(&[], &[], &refs);
        for (l, rb) in out.iter().zip(&refs) {
            for k in 0..4 {
                let word: [u8; 8] = rb.bytes[8 * k..8 * k + 8].try_into().unwrap();
                assert_eq!(
                    l.chunks[k],
                    i64::from_le_bytes(word),
                    "{} chunk {k}",
                    l.r.name.as_str()
                );
            }
        }
    }

    #[test]
    fn chunks_are_usable_fingerprints() {
        // One-time check on the real IDs: no chunk is 0 and all 20 are distinct.
        let refs = decoded_refs();
        let out = locate_ids(&[], &[], &refs);
        let all: Vec<i64> = out.iter().flat_map(|l| l.chunks).collect();
        assert!(all.iter().all(|&c| c != 0), "zero chunk: {out:?}");
        assert_eq!(
            all.iter().collect::<BTreeSet<_>>().len(),
            all.len(),
            "duplicate chunk: {out:?}"
        );
    }

    #[test]
    fn an_id_returned_through_a_pointer_and_compared_in_a_loop_is_compared() {
        // `id()` (at 11) writes the secp256k1 program ID through r1; the caller compares a key not
        // known here with it as byte slices (`ne` at 24, memcmp at 39).
        let chunks = [
            0xf0cc50f020fcc604_u64 as i64,
            0xf58c9f1c21d78455_u64 as i64,
            0x1e6a16bb8547c19e,
            0x2012e83028,
        ];
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 6, 10, 0, 0),  // 0: r6 = r10
            instr(sbpf::OP_ADD64_IMM, 6, 0, 0, -32), // 1
            instr(sbpf::OP_MOV64_REG, 1, 6, 0, 0),   // 2: r1 = r6
            call_to(3, 11),                          // 3: id()
            instr(LDXDW, 1, 7, 0, 0),                // 4: r1 = *r7, the key
            mov(2, 32),                              // 5
            instr(sbpf::OP_MOV64_REG, 3, 6, 0, 0),   // 6: r3 = the ID
            mov(4, 32),                              // 7
            call_to(8, 24),                          // 8: ne
            exit(),                                  // 9
            exit(),                                  // 10
        ];
        for (n, c) in chunks.iter().enumerate() {
            prog.extend(lddw(2, *c)); // 11 + 3n
            prog.push(instr(STXDW, 1, 2, 8 * n as i16, 0));
        }
        prog.push(exit()); // 23
        prog.extend([
            instr(sbpf::OP_MOV64_REG, 5, 2, 0, 0), // 24: r5 = r2
            mov(0, 1),
            instr(0x5d, 5, 4, 9, 0), // if r5 != r4 goto 36
            mov(0, 0),
            instr(0x1d, 1, 3, 7, 0), // if r1 == r3 goto 36
            instr(sbpf::OP_MOV64_REG, 2, 3, 0, 0),
            instr(sbpf::OP_MOV64_REG, 3, 5, 0, 0),
            call_to(31, 39), // memcmp
            instr(sbpf::OP_MOV64_REG, 1, 0, 0, 0),
            mov(0, 1),
            instr(0x55, 1, 0, 1, 0),
            mov(0, 0),
            instr(0x57, 0, 0, 0, 1), // 36: r0 &= 1
            exit(),
            exit(),
        ]);
        prog.extend(memcmp_in_a_loop()); // 39
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let semantics = Semantics::agave_default();
        let snapshots = || Snapshots::new(&code, &calls);
        let analysis = analyze_range(&code, &calls, &[0].into(), &semantics, &snapshots);
        let range = RangeSnapshots::of(&code, &calls, &semantics, &analysis);
        let id = LocatedId {
            r: &REFS[1],
            addresses: BTreeSet::new(),
            chunks,
            in_file: false,
        };
        assert_eq!(id.r.name, RefName::Secp256k1Precompile);
        let facts = region_facts(&id, &range, &[]);
        assert_eq!(facts.compared_sites, 1);
        assert_eq!(rule_for(&facts, 0), Rule::IdCompared);
    }
}
