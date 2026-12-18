//! What tests of rules over the analysis build with (feature `testing`): the engine's program
//! builders and its driver of effects over hand-made functions (`sbpf_analysis::testing`), with
//! the instruction set they encode (`sbpf`); what a call is given, made by hand (`RawCall`); the
//! records an instruction holds, one per state (`PerState`); and a program of instructions
//! analysed as one range (`Built`).

pub use sbpf_analysis::{domain::call::RawCall, interpret::state::PerState, sbpf, testing::*};
use sbpf_analysis::{
    interpret::range::{Analysis, analyze_range},
    observe::snapshots::{RangeSnapshots, RawSnapshots, Snapshots},
    program::code::{Calls, Code, RelocCalls},
    semantics::{Semantics, classify_calls},
};

/// A program of instructions, decoded as one range and analysed.
pub struct Built {
    code: Code,
    calls: Calls,
    semantics: Semantics,
    analysis: Analysis<RawSnapshots>,
}

impl Built {
    /// `prog` decoded as one range, its arithmetic and stores modelled, analysed from instruction 0
    /// in Agave's runtime (`runtime::agave`).
    pub fn of(prog: &[[u8; 8]]) -> Built {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let semantics = crate::runtime::agave();
        let calls = classify_calls(&code, &RelocCalls::default(), &semantics);
        let snapshots = || Snapshots::new(&code, &calls);
        let analysis = analyze_range(&code, &calls, &[0].into(), &semantics, &snapshots);
        Built {
            code,
            calls,
            semantics,
            analysis,
        }
    }

    /// The range as rules read it.
    pub fn range(&self) -> RangeSnapshots<'_> {
        RangeSnapshots::of(&self.code, &self.calls, &self.semantics, &self.analysis)
    }
}
