//! An executable range analysed (`analyze_range`): its functions, callees first, each summarised
//! for its callers, and observed; what its functions' parameters hold on entry; and the
//! constants a register holds at a call, resolved through them (`Analysis::constants_at_call`).

use crate::{
    effects::{
        Effects, MustEffect,
        returns::{Outcome, Returns},
        summaries::{grown, settle},
    },
    flow::callgraph::{self, CallGraph},
    interpret::{
        entry::{EntryVals, entry_values, merge, resolve},
        function::{FnInfo, analyze_function},
        observer::Observer,
        summaries::{Function, of_component},
    },
    lattice::const_set::ConstSet,
    program::code::{Call, Calls, Code, Stops},
    sbpf::registers::Reg,
    semantics::Semantics,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::ops::ControlFlow;

/// An executable range analysed, with what an observer recorded in each function (`F`).
#[derive(Debug)]
pub struct Analysis<F> {
    /// Every function analysed, by its entry instruction.
    pub functions: BTreeMap<usize, FnInfo<F>>,
    /// The functions reachable from the roots through direct calls.
    pub reachable: BTreeSet<usize>,
    /// What each function's parameters hold on entry (see `interpret::entry`).
    pub entry_values: BTreeMap<usize, EntryVals>,
    /// What each reachable function does with the memory its registers point to, where it does
    /// anything (keyed by its entry instruction; see `effects`).
    pub effects: BTreeMap<usize, Effects>,
    /// What each function's callers see of it (keyed by its entry instruction).
    #[cfg(test)]
    pub summaries: Summaries,
}

impl<F> Analysis<F> {
    /// The constants register `r` holds at the call at `site` on every path into it, parameters
    /// resolved through every caller (`interpret::entry::resolve`). None where some path gives a
    /// value that is not one of a few constants; where no function analysed reaches the call; and
    /// where no caller gives a parameter a constant (e.g. a cycle of functions passing it around).
    pub fn constants_at_call(&self, site: usize, r: Reg) -> Option<ConstSet> {
        let mut found = Some(ConstSet::new());
        for (f, info) in &self.functions {
            for c in info.calls.get(&site).into_iter().flatten() {
                found = merge(&found, &resolve(&c.regs[r], &self.entry_values[f]));
            }
        }
        found.filter(|s| !s.is_empty())
    }

    /// Whether a function reachable from the roots reaches the call at `site`.
    pub fn reaches_call(&self, site: usize) -> bool {
        self.reachable
            .iter()
            .any(|f| self.functions[f].calls.contains_key(&site))
    }
}

impl<A, B> Analysis<(A, B)> {
    /// This analysis with what the first of two observers recorded in each function, and what the
    /// second did, by function.
    pub fn split(self) -> (Analysis<A>, BTreeMap<usize, B>) {
        let mut second = BTreeMap::new();
        let functions = self
            .functions
            .into_iter()
            .map(|(f, info)| {
                let (a, b) = info.facts;
                second.insert(f, b);
                let info = FnInfo {
                    facts: a,
                    calls: info.calls,
                    loops: info.loops,
                    returns: info.returns,
                    compared: info.compared,
                    body_effects: info.body_effects,
                    ceiling_joins: info.ceiling_joins,
                };
                (f, info)
            })
            .collect();
        let analysis = Analysis {
            functions,
            reachable: self.reachable,
            entry_values: self.entry_values,
            effects: self.effects,
            #[cfg(test)]
            summaries: self.summaries,
        };
        (analysis, second)
    }
}

/// Analyse the functions of `code` reachable from `roots` and from the calls in it, `observer`
/// giving the observer for each, and `semantics` what the syscalls do.
pub fn analyze_range<O: Observer>(
    code: &Code,
    calls: &Calls,
    roots: &BTreeSet<usize>,
    semantics: &Semantics,
    observer: &(dyn Fn() -> O + Sync),
) -> Analysis<O::Facts> {
    let go_on = &mut |_: &Level<'_, O::Facts>| ControlFlow::<Infallible>::Continue(());
    let ControlFlow::Continue(analysis) =
        analyze_range_while(code, calls, roots, semantics, observer, go_on);
    analysis
}

/// The functions of one level of the call graph, just analysed (see `analyze_callees_first`), and
/// what every function analysed so far shows its callers.
pub struct Level<'a, F> {
    pub analysed: Vec<&'a FnInfo<F>>,
    pub summaries: &'a Summaries,
}

/// Analyse the range as `analyze_range` does, while `go_on`, shown each level of the call graph
/// once analysed, says to go on: where it breaks, with what it breaks with.
pub fn analyze_range_while<O: Observer, B>(
    code: &Code,
    calls: &Calls,
    roots: &BTreeSet<usize>,
    semantics: &Semantics,
    observer: &(dyn Fn() -> O + Sync),
    go_on: &mut dyn FnMut(&Level<'_, O::Facts>) -> ControlFlow<B>,
) -> ControlFlow<B, Analysis<O::Facts>> {
    let mut entries = roots.clone();
    entries.extend(calls.values().filter_map(|c| match c {
        Call::Internal(t) => Some(*t),
        _ => None,
    }));
    let graph = callgraph::of_code(code, calls, &entries, &|c| semantics.returns(c));
    let (functions, summaries) =
        analyze_callees_first(code, calls, &graph, semantics, observer, go_on)?;

    // Functions reachable from the roots through direct calls.
    let mut reachable = BTreeSet::new();
    let mut stack: Vec<usize> = roots.iter().copied().collect();
    while let Some(f) = stack.pop() {
        if reachable.insert(f) {
            stack.extend(
                functions[&f]
                    .calls
                    .keys()
                    .filter_map(|site| match calls.get(site) {
                        Some(Call::Internal(t)) => Some(*t),
                        _ => None,
                    }),
            );
        }
    }

    // Parameter values across functions, to a fixpoint. Roots stay unknown.
    let entry_values = entry_values(&entries, roots, &functions, calls);
    let effects = summaries
        .iter()
        .filter(|(f, s)| reachable.contains(*f) && !s.is_empty())
        .map(|(&f, s)| (f, s.clone()))
        .collect();
    ControlFlow::Continue(Analysis {
        functions,
        reachable,
        entry_values,
        effects,
        #[cfg(test)]
        summaries,
    })
}

/// What each function's callers see of it, its effects, keyed by its entry instruction.
pub type Summaries = FxHashMap<usize, Effects>;

/// A function analysed: its entry instruction, what was recorded in it, and its summary.
type Analysed<F> = (usize, FnInfo<F>, Effects);

/// Every function analysed, by its entry instruction, with what was recorded in it.
type Functions<F> = BTreeMap<usize, FnInfo<F>>;

/// Analyse every function callee first, along `graph`, so that each call forgets only what its
/// callee writes and takes up its other effects (see `effects`), and execution goes on after it only
/// where the callee returns. Components of the call graph at the same level (one above the highest
/// component they call) do not depend on each other, and are analysed in parallel; each level,
/// once analysed, is shown to `go_on`, and analysis goes on only where it says to.
fn analyze_callees_first<O: Observer, B>(
    code: &Code,
    calls: &Calls,
    graph: &CallGraph,
    semantics: &Semantics,
    observer: &(dyn Fn() -> O + Sync),
    go_on: &mut dyn FnMut(&Level<'_, O::Facts>) -> ControlFlow<B>,
) -> ControlFlow<B, (Functions<O::Facts>, Summaries)> {
    let stops = graph.stops(calls, &|c| semantics.returns(c));
    let (components, callees) = (&graph.components, &graph.callees);
    let mut component_of: FxHashMap<usize, usize> = FxHashMap::default();
    let mut level_of = vec![0; components.len()];
    let mut levels: Vec<Vec<usize>> = Vec::new();
    for (c, (members, _)) in components.iter().enumerate() {
        // Callees in earlier components only: the component's own members are not added yet.
        let level = members
            .iter()
            .flat_map(|m| &callees[m])
            .filter_map(|t| component_of.get(t))
            .map(|&d| level_of[d] + 1)
            .max()
            .unwrap_or(0);
        level_of[c] = level;
        component_of.extend(members.iter().map(|&m| (m, c)));
        if levels.len() <= level {
            levels.resize_with(level + 1, Vec::new);
        }
        levels[level].push(c);
    }
    let mut fns = BTreeMap::new();
    let mut summaries = Summaries::default();
    for level in levels {
        let done: Vec<Vec<Analysed<O::Facts>>> = level
            .par_iter()
            .map(|&c| {
                let (members, cyclic) = &components[c];
                let component = Component {
                    members,
                    cyclic: *cyclic,
                    returning: &graph.returning,
                };
                analyze_component(
                    code, calls, &stops, &component, semantics, &summaries, observer,
                )
            })
            .collect();
        let mut entries = Vec::new();
        for (e, info, summary) in done.into_iter().flatten() {
            entries.push(e);
            fns.insert(e, info);
            summaries.insert(e, summary);
        }
        go_on(&Level {
            analysed: entries.iter().map(|e| &fns[e]).collect(),
            summaries: &summaries,
        })?;
    }
    ControlFlow::Continue((fns, summaries))
}

/// One component of the call graph: its functions, whether it is a cycle, and the functions of the
/// call graph that return.
struct Component<'a> {
    members: &'a [usize],
    cyclic: bool,
    returning: &'a FxHashSet<usize>,
}

/// Analyse the functions of one component of the call graph, given the summaries of those it
/// calls (`done`), and summarise them (`summarize`). A cycle starts from doing nothing else, and is
/// analysed again with what the last round found until its summaries stop changing, each round's
/// joined with the last's (`grown`). Each analysis of a function is shown to an observer of its
/// own; the last is kept.
fn analyze_component<O: Observer>(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    component: &Component,
    semantics: &Semantics,
    done: &Summaries,
    observer: &(dyn Fn() -> O + Sync),
) -> Vec<Analysed<O::Facts>> {
    let Component {
        members,
        cyclic,
        returning,
    } = *component;
    let analyze = |own: &Summaries| -> Vec<FnInfo<O::Facts>> {
        let lookup = |t: usize| own.get(&t).or_else(|| done.get(&t));
        members
            .iter()
            .map(|&m| analyze_function(code, calls, stops, m, semantics, &lookup, observer()))
            .collect()
    };
    let returns = |m: usize| returning.contains(&m);
    let mut own: Summaries = members
        .iter()
        .map(|&m| {
            let returned =
                returns(m).then(|| MustEffect::Returns(Returns::Always(Outcome::default())));
            (m, returned.into_iter().collect())
        })
        .collect();
    let mut round = 0;
    loop {
        round += 1;
        let infos = analyze(&own);
        let mut found = summarize(component, &infos, calls, stops, semantics, done);
        if !cyclic {
            return with_summaries(members, infos, &found);
        }
        let next: Summaries = if round == 1 {
            found
        } else {
            let widen = round > members.len();
            members
                .iter()
                .map(|m| {
                    let found = found.remove(m).unwrap_or_default();
                    (*m, grown(&own[m], found, widen))
                })
                .collect()
        };
        if next == own {
            return with_summaries(members, infos, &next);
        }
        own = next;
    }
}

/// The summaries of the functions of one component of the call graph, from what was recorded in
/// them (`infos`), given those of the functions it calls (`done`) and of the syscalls
/// (`semantics`), and the calls that never return (`stops`): their effects (`of_component`), and
/// whether each returns (`Component::returning`, settled by the call graph), with what it yields
/// and what memory it is given holds then (`FnInfo::returns`).
fn summarize<F>(
    component: &Component,
    infos: &[FnInfo<F>],
    calls: &Calls,
    stops: &Stops,
    semantics: &Semantics,
    done: &Summaries,
) -> Summaries {
    let Component {
        members,
        cyclic,
        returning,
    } = *component;
    let functions: Vec<Function> = members
        .iter()
        .zip(infos)
        .map(|(&entry, info)| Function {
            entry,
            body: &info.body_effects,
            calls: info
                .calls
                .iter()
                .flat_map(|(&site, states)| states.iter().map(move |c| (site, c)))
                .collect(),
        })
        .collect();
    let mut found = of_component(&functions, cyclic, calls, stops, semantics, &|t| {
        done.get(&t)
    });
    members
        .iter()
        .zip(infos)
        .map(|(m, info)| {
            let mut effects = found.remove(m).unwrap_or_default();
            if returning.contains(m) {
                let returned = info.returns.clone();
                let returned = returned.unwrap_or_else(|| Returns::Always(Outcome::default()));
                effects.insert(MustEffect::Returns(returned));
            }
            settle(&mut effects);
            (*m, effects)
        })
        .collect()
}

/// Each of `members` with what was recorded in it and its summary.
fn with_summaries<F>(
    members: &[usize],
    infos: Vec<FnInfo<F>>,
    summaries: &Summaries,
) -> Vec<Analysed<F>> {
    members
        .iter()
        .copied()
        .zip(infos)
        .map(|(m, info)| (m, info, summaries[&m].clone()))
        .collect()
}
