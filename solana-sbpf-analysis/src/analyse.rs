//! A program analysed as a whole (`analyse`): loaded, each executable range's calls resolved by
//! the runtime's syscalls, and analysed from its roots under the hypotheses the code justifies
//! (`sbpf_analysis::analysis`); and each range as rules read it (`Range`).

use crate::cpi;
use anyhow::Result;
use sbpf_analysis::{
    analysis::{Heap, analyze_range},
    effects::WRITES_UNKNOWN,
    interpret::range::Analysis,
    lattice::const_set::ConstSet,
    observe::snapshots::{RangeSnapshots, RawSnapshots, Snapshots},
    program::{
        code::{Calls, Code},
        elf::Program,
    },
    sbpf::registers::Reg,
    semantics::{Semantics, classify_calls},
};
use std::collections::BTreeSet;

/// A program, as loaded from its ELF, analysed range by range under `semantics`.
pub struct ProgramAnalysis<'a> {
    pub program: Program<'a>,
    semantics: Semantics,
    ranges: Vec<Analysed>,
}

/// What the analysis keeps of one executable range: its calls, its roots, and what it found.
struct Analysed {
    calls: Calls,
    roots: BTreeSet<usize>,
    roots_found: bool,
    analysis: Analysis<RawSnapshots>,
    allocator: Heap,
}

/// The program in the ELF `bytes`, analysed under `semantics`: each executable range from its
/// roots, or from its start where the program shows none, with the ready-made observer
/// (`observe::snapshots`).
pub fn analyse<'a>(bytes: &'a [u8], semantics: &Semantics) -> Result<ProgramAnalysis<'a>> {
    let program = Program::load(bytes)?;
    let ranges = program
        .codes
        .iter()
        .map(|code| {
            let calls = classify_calls(code, &program.reloc_calls, semantics);
            let mut roots = program.roots(code);
            let roots_found = !roots.is_empty();
            if !roots_found && !code.instrs.is_empty() {
                roots.insert(0);
            }
            let snapshots = || Snapshots::new(code, &calls);
            let (analysis, allocator) = analyze_range(code, &calls, &roots, semantics, &snapshots);
            Analysed {
                calls,
                roots,
                roots_found,
                analysis,
                allocator,
            }
        })
        .collect();
    Ok(ProgramAnalysis {
        program,
        semantics: semantics.clone(),
        ranges,
    })
}

impl<'a> ProgramAnalysis<'a> {
    /// Each executable range, as rules read it, in the program's order.
    pub fn ranges(&self) -> Vec<Range<'_>> {
        self.program
            .codes
            .iter()
            .zip(&self.ranges)
            .map(|(code, a)| Range {
                code,
                calls: &a.calls,
                roots: &a.roots,
                roots_found: a.roots_found,
                allocator: &a.allocator,
                observed: RangeSnapshots::of(code, &a.calls, &self.semantics, &a.analysis),
                program: &self.program,
                analysis: &a.analysis,
            })
            .collect()
    }
}

/// One executable range of a program, as analysed: its code and calls; its roots, and whether the
/// program shows any (where not, it was analysed from its start, and what is reachable says
/// nothing); what the analysis took of its allocator; and what it observed.
pub struct Range<'a> {
    pub code: &'a Code,
    pub calls: &'a Calls,
    pub roots: &'a BTreeSet<usize>,
    pub roots_found: bool,
    pub allocator: &'a Heap,
    pub observed: RangeSnapshots<'a>,
    program: &'a Program<'a>,
    analysis: &'a Analysis<RawSnapshots>,
}

impl Range<'_> {
    /// How many functions the analysis found in it.
    pub fn functions(&self) -> usize {
        self.analysis.functions.len()
    }

    /// Whether the call at instruction `site` is in a function reachable from the roots.
    /// How many functions' effects were worked out, and of those how many may write memory not
    /// told apart: what makes their callers forget the most.
    pub fn summaries(&self) -> (usize, usize) {
        let effects = &self.analysis.effects;
        let unknown = effects
            .values()
            .filter(|e| e.may().any(|m| *m == WRITES_UNKNOWN))
            .count();
        (effects.len(), unknown)
    }

    /// How often blocks' states were joined because more paths reached a block than it keeps
    /// apart.
    pub fn ceiling_joins(&self) -> u64 {
        let joins = self.analysis.functions.values().map(|f| f.ceiling_joins);
        joins.map(u64::from).sum()
    }

    pub fn reaches_call(&self, site: usize) -> bool {
        self.analysis.reaches_call(site)
    }

    /// The constants register `r` holds at the call at instruction `site` on every path to it,
    /// where it holds one on each (`interpret::range::Analysis::constants_at_call`).
    pub fn constants_at_call(&self, site: usize, r: Reg) -> Option<ConstSet> {
        self.analysis.constants_at_call(site, r)
    }

    /// The programs it invokes, and where each one's ID comes from (`cpi::invokes`).
    pub fn invokes(&self) -> Vec<cpi::Invoke> {
        let entry = self
            .program
            .entry_vaddr
            .and_then(|v| self.code.idx_at_vaddr(v));
        cpi::invokes(&self.observed, self.roots, entry, &self.program.regions)
    }
}
