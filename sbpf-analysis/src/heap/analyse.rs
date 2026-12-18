//! A range analysed with the program's allocator (`analyze_range`): once with the model assumed,
//! its proof checked on the states reached (`proof`); again without it, only where the proof fails
//! or the model cannot be tried (`infer`).

use crate::{
    heap::{
        Allocator,
        infer::{self, NotModelled},
        proof::{self, Obligations},
    },
    interpret::range::{self, Analysis},
    observe::Observer,
    sbpf::{Calls, Code},
    semantics::{Semantics, addressing::Addressing},
};
use std::collections::BTreeSet;
use std::fmt;

/// What the analysis took of a range's allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
/// the states reached (`proof::prove`). Where they hold, that analysis stands; where they do not,
/// or the model is not tried, the range is analysed without it.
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
    let allocator = match infer::allocator(code, calls) {
        Ok(_) if semantics.addressing == Addressing::Exact => {
            return without(NotModelled::ExactAddressing);
        }
        Ok(allocator) => allocator,
        Err(why) => return without(why),
    };
    let modelled = semantics.clone().with_allocator(Some(allocator));
    let paired = || (observer(), Obligations::new(code, calls, allocator));
    let (analysis, checked) = range::analyze_range(code, calls, roots, &modelled, &paired).split();
    match proof::prove(&analysis, &checked, code, calls, &modelled) {
        Ok(()) => (analysis, Heap::Proved(allocator)),
        Err(violation) => {
            let at = code.vaddr_base + 8 * code.instrs[violation.at].slot as u64;
            without(NotModelled::Unproved(violation.obligation, at))
        }
    }
}
