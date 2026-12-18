//! A range analysed as a program is: under the hypotheses the code justifies, each discharged on
//! the states the analysis reaches, and again without one where it is not (`analyze_range`). The
//! one such hypothesis is the program's allocator (`allocator`): once with the model assumed, its
//! proof checked on the states reached (`allocator::proof`); again without it, only where the
//! proof fails or the model cannot be tried (`allocator::infer`).

pub mod allocator;

use crate::{
    analysis::allocator::{
        infer::{self, NotModelled},
        proof::{Checked, Obligations, Proof},
    },
    interpret::{
        observer::Observer,
        range::{self, Analysis, Level},
    },
    model::{addressing::Addressing, allocator::Allocator},
    program::code::{Calls, Code},
    semantics::Semantics,
};
use std::collections::BTreeSet;
use std::fmt;
use std::ops::ControlFlow;

/// What the analysis took of a range's allocator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Heap {
    /// The model's, proved: a bump allocator handing out memory downward from its cursor.
    Proved(Allocator),
    /// Not the model's, or not tried: why.
    NotModelled(NotModelled),
}

impl fmt::Display for Heap {
    /// `bump_down at 0x300000000`; else why not (`NotModelled`).
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Heap::Proved(allocator) => write!(f, "bump_down at {:#x}", allocator.cursor),
            Heap::NotModelled(why) => write!(f, "{why}"),
        }
    }
}

/// The functions of `code` analysed as `interpret::range::analyze_range` does, with the program's
/// allocator where the code has one (`infer::allocator`) and `semantics` take addresses within
/// blocks, which the proof needs: with the model assumed, and the proof's obligations checked on
/// the states reached, a level of the call graph at a time, callees first (`Proof`). Where they
/// hold, that analysis stands. Where one does not, that analysis stops at the end of the level,
/// with the first obligation there that does not hold, by instruction; then, as where the model is
/// not tried, the range is analysed without it.
pub fn analyze_range<O: Observer>(
    code: &Code,
    calls: &Calls,
    roots: &BTreeSet<usize>,
    semantics: &Semantics,
    observer: &(dyn Fn() -> O + Sync),
) -> (Analysis<O::Facts>, Heap) {
    let without = |why: NotModelled| {
        let plain = semantics.clone().with_allocator(None);
        let analysis = range::analyze_range(code, calls, roots, &plain, observer);
        (analysis, Heap::NotModelled(why))
    };
    let allocator = match infer::allocator(code, calls, semantics) {
        Ok(_) if semantics.addressing == Addressing::Exact => {
            return without(NotModelled::ExactAddressing);
        }
        Ok(allocator) => allocator,
        Err(why) => return without(why),
    };
    let modelled = semantics.clone().with_allocator(Some(allocator));
    let paired = || (observer(), Obligations::new(code, calls, allocator));
    let mut proof = Proof::new(code, calls, &modelled);
    let holds = &mut |level: &Level<'_, (O::Facts, Checked)>| {
        let checked = level.analysed.iter().map(|info| &info.facts.1);
        match proof.level(checked, level.summaries) {
            Ok(()) => ControlFlow::Continue(()),
            Err(violation) => ControlFlow::Break(violation),
        }
    };
    match range::analyze_range_while(code, calls, roots, &modelled, &paired, holds) {
        ControlFlow::Continue(analysis) => (analysis.split().0, Heap::Proved(allocator)),
        ControlFlow::Break(violation) => {
            let at = code.vaddr_base + 8 * code.instrs[violation.at].slot as u64;
            without(NotModelled::Unproved(violation.obligation, at))
        }
    }
}
