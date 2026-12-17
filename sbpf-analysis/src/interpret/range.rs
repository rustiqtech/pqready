//! An executable range analysed (`analyze_range`): its functions, callees first, each summarised
//! for its callers; and the selectors syscalls are given.

use crate::{
    domain::{closed::Val, value::ConstSet},
    effects::{
        Effects, MustEffect,
        returns::Returns,
        store::PartialStore,
        summaries::{Function, grown, of_component, settle},
    },
    flow::callgraph::{self, CallGraph},
    interpret::{
        function::{FnInfo, analyze_function},
        snapshot::{AtCall, EntryVals, FnSnapshots, Store, each_state, merge, resolve},
    },
    sbpf::{
        Call, Calls, Code, Stops,
        registers::{R1, Reg, Regs},
    },
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct SiteResult {
    pub idx: usize,
    pub name: String,
    pub via_reloc: bool,
    /// Reachable from a root through direct calls. False also covers code we
    /// could not attribute to any function.
    pub reachable: bool,
    /// Possible r1 values at this call site; None = unknown on some path.
    pub selectors: Option<ConstSet>,
}

#[derive(Debug, Default)]
pub struct RangeResult {
    pub sites: Vec<SiteResult>,
    pub unresolved: BTreeMap<u32, usize>,
    pub indirect_calls: usize,
    pub functions: usize,
    /// Recorded values per reachable function (keyed by its entry instruction).
    pub snapshots: BTreeMap<usize, FnSnapshots>,
    /// What each function's callers see of it (keyed by its entry instruction).
    #[cfg(test)]
    pub summaries: Summaries,
    /// What each reachable function does with the memory its registers point to, where it does
    /// anything (keyed by its entry instruction; see `effects`).
    pub effects: BTreeMap<usize, Effects>,
}

pub fn analyze_range(code: &Code, calls: &Calls, roots: &BTreeSet<usize>) -> RangeResult {
    let mut entries = roots.clone();
    entries.extend(calls.values().filter_map(|c| match c {
        Call::Internal(t) => Some(*t),
        _ => None,
    }));
    let graph = callgraph::of_code(code, calls, &entries);
    let (fns, summaries) = analyze_callees_first(code, calls, &graph);

    // Functions reachable from the roots through direct calls.
    let mut reachable_fns = BTreeSet::new();
    let mut stack: Vec<usize> = roots.iter().copied().collect();
    while let Some(f) = stack.pop() {
        if reachable_fns.insert(f) {
            stack.extend(fns[&f].call_args.iter().map(|(_, callee, _)| *callee));
        }
    }

    // Parameter values across functions, to a fixpoint. Roots stay unknown.
    let mut ev: BTreeMap<usize, EntryVals> = entries
        .iter()
        .map(|&e| {
            (
                e,
                if roots.contains(&e) {
                    Regs::default()
                } else {
                    Regs::filled(Some(ConstSet::new()))
                },
            )
        })
        .collect();
    loop {
        let mut updates: Vec<(usize, Reg, Option<ConstSet>)> = Vec::new();
        for (f, info) in &fns {
            for (_, callee, args) in &info.call_args {
                if roots.contains(callee) {
                    continue;
                }
                for r in Reg::inputs() {
                    updates.push((*callee, r, resolve(&args[r], &ev[f])));
                }
            }
        }
        let mut changed = false;
        for (callee, r, contrib) in updates {
            let cur = &mut ev.get_mut(&callee).unwrap()[r];
            let new = merge(cur, &contrib);
            if new != *cur {
                *cur = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let effects = summaries
        .iter()
        .filter(|(f, s)| reachable_fns.contains(*f) && !s.is_empty())
        .map(|(&f, s)| (f, s.clone()))
        .collect();
    let mut out = RangeResult {
        functions: fns.len(),
        effects,
        ..Default::default()
    };
    #[cfg(test)]
    {
        out.summaries = summaries;
    }
    // Snapshots of reachable functions, with parameters resolved through the values their callers
    // pass. An empty set (no caller contributes) is unknown.
    let res = |v: &Val, e: &EntryVals| resolve(v, e).filter(|s| !s.is_empty());
    for f in &reachable_fns {
        let (raw, e) = (&fns[f].raw, &ev[f]);
        let operands = |[a, b]: &[Val; 2]| Some([res(a, e), res(b, e)]);
        let snap = FnSnapshots {
            calls: each_state(&raw.calls, |c| {
                Some(AtCall {
                    raw: c.clone(),
                    regs: c.regs.map(|v| res(v, e)),
                })
            }),
            jumps: each_state(&raw.jumps, operands),
            xors: each_state(&raw.xors, operands),
            stores: each_state(&raw.stores, |(a, v, size)| {
                Some(Store {
                    addr: res(a, e),
                    value: res(v, e),
                    size: *size,
                    place: a.place().map(|p| (p, v.clone())),
                })
            }),
            lddws: raw.lddws.clone(),
            mem_loads: each_state(&raw.mem_loads, |a| Some(res(a, e))),
            loops: fns[f].loops.clone(),
            body_effects: fns[f].body_effects.clone(),
        };
        out.snapshots.insert(*f, snap);
    }
    for (&idx, call) in calls {
        match call {
            Call::Syscall { name, via_reloc } => {
                let mut selectors: Option<ConstSet> = Some(ConstSet::new());
                let (mut attributed, mut reachable) = (false, false);
                for (f, info) in &fns {
                    if let Some(states) = info.raw.calls.get(&idx) {
                        attributed = true;
                        reachable |= reachable_fns.contains(f);
                        for c in states {
                            selectors = merge(&selectors, &resolve(&c.regs[R1], &ev[f]));
                        }
                    }
                }
                // Unattributed code, or a parameter with no constant from any
                // caller (e.g. a cycle of functions passing it around): unknown.
                if !attributed || selectors.as_ref().is_some_and(|s| s.is_empty()) {
                    selectors = None;
                }
                out.sites.push(SiteResult {
                    idx,
                    name: name.clone(),
                    via_reloc: *via_reloc,
                    reachable,
                    selectors,
                });
            }
            Call::Unresolved(h) => *out.unresolved.entry(*h).or_default() += 1,
            Call::Indirect => out.indirect_calls += 1,
            _ => {}
        }
    }
    out.sites.sort_by_key(|s| s.idx);
    out
}

/// What each function's callers see of it, its effects, keyed by its entry instruction.
pub type Summaries = FxHashMap<usize, Effects>;

/// Analyse every function callee first, along `graph`, so that each call forgets only what its
/// callee writes and takes up its other effects (see `effects`), and execution goes on after it only
/// where the callee returns. Components of the call graph at the same level (one above the highest
/// component they call) do not depend on each other, and are analysed in parallel.
pub(super) fn analyze_callees_first(
    code: &Code,
    calls: &Calls,
    graph: &CallGraph,
) -> (BTreeMap<usize, FnInfo>, Summaries) {
    let stops = graph.stops(calls);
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
        let done: Vec<Vec<(usize, FnInfo, Effects)>> = level
            .par_iter()
            .map(|&c| {
                let (members, cyclic) = &components[c];
                let returning = &graph.returning;
                analyze_component(code, calls, &stops, members, *cyclic, &summaries, returning)
            })
            .collect();
        for (e, info, summary) in done.into_iter().flatten() {
            fns.insert(e, info);
            summaries.insert(e, summary);
        }
    }
    (fns, summaries)
}

/// Analyse the functions of one component of the call graph, given the summaries of those it
/// calls, and summarise them (`summarize`), those in `returning` returning. A cycle starts from
/// doing nothing else, and is analysed again with what the last round found until its summaries
/// stop changing, each round's joined with the last's (`grown`).
pub(super) fn analyze_component(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    members: &[usize],
    cyclic: bool,
    done: &Summaries,
    returning: &FxHashSet<usize>,
) -> Vec<(usize, FnInfo, Effects)> {
    let analyze = |own: &Summaries| -> Vec<FnInfo> {
        let lookup = |t: usize| own.get(&t).or_else(|| done.get(&t));
        members
            .iter()
            .map(|&m| analyze_function(code, calls, stops, m, &lookup))
            .collect()
    };
    let returns = |m: usize| returning.contains(&m);
    let mut own: Summaries = members
        .iter()
        .map(|&m| {
            let returned =
                returns(m).then(|| MustEffect::Returns(Returns::Always(PartialStore::new())));
            (m, returned.into_iter().collect())
        })
        .collect();
    let mut round = 0;
    loop {
        round += 1;
        let infos = analyze(&own);
        let mut found = summarize(members, &infos, cyclic, calls, done, &returns);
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

/// The summaries of the functions `members` of one component of the call graph, from what was
/// recorded in them (`infos`), given those of the functions it calls (`done`): their effects
/// (`of_component`), and whether each returns (`returns`, settled by the call graph), with
/// what memory it is given holds then (`FnInfo::returns`).
pub(super) fn summarize(
    members: &[usize],
    infos: &[FnInfo],
    cyclic: bool,
    calls: &Calls,
    done: &Summaries,
    returns: &dyn Fn(usize) -> bool,
) -> Summaries {
    let functions: Vec<Function> = members
        .iter()
        .zip(infos)
        .map(|(&entry, info)| Function {
            entry,
            body: &info.body_effects,
            calls: info
                .raw
                .calls
                .iter()
                .flat_map(|(&site, states)| states.iter().map(move |c| (site, c)))
                .collect(),
        })
        .collect();
    let mut found = of_component(&functions, cyclic, calls, &|t| done.get(&t));
    members
        .iter()
        .zip(infos)
        .map(|(m, info)| {
            let mut effects = found.remove(m).unwrap_or_default();
            if returns(*m) {
                let returned = info.returns.clone();
                let returned = returned.unwrap_or_else(|| Returns::Always(PartialStore::new()));
                effects.insert(MustEffect::Returns(returned));
            }
            settle(&mut effects);
            (*m, effects)
        })
        .collect()
}

/// Each of `members` with what was recorded in it and its summary.
pub(super) fn with_summaries(
    members: &[usize],
    infos: Vec<FnInfo>,
    summaries: &Summaries,
) -> Vec<(usize, FnInfo, Effects)> {
    members
        .iter()
        .copied()
        .zip(infos)
        .map(|(m, info)| (m, info, summaries[&m].clone()))
        .collect()
}
