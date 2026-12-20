//! A function's effects put together from its own body's and those its calls pass up, translated
//! through what each call is given, over a component of the call graph (`of_component`); the
//! effects of the call at a site (`at_call`).

use crate::{
    domain::call::RawCall,
    effects::{
        Effects, MayEffect,
        summaries::{grown, settle},
        unknown,
    },
    program::code::{Call, Calls, Stops},
    semantics::Semantics,
};
use std::collections::BTreeMap;

/// A function, as its effects are worked out: what its own body shows (`body_effects`), and each
/// call it makes, once per state reaching it: the call instruction and what the callee is given.
pub struct Function<'a> {
    pub entry: usize,
    pub body: &'a Effects,
    pub calls: Vec<(usize, &'a RawCall)>,
}

/// The effects of the functions of one component of the call graph (see `callgraph::walk`),
/// given those of the functions it calls (`done`) and of the syscalls (`semantics`): each one's own
/// body's, and its calls' on any path, translated through what each call is given
/// (`MayEffect::through_call`), but writes of a call in `stops` (`own_and_passed`), the memory
/// written settled (`settle_writes`). The functions of a cycle are worked out again until none
/// changes, each pass adding to what the last found (`grown`).
pub fn of_component<'a>(
    functions: &[Function],
    cyclic: bool,
    calls: &Calls,
    stops: &Stops,
    semantics: &'a Semantics,
    done: &dyn Fn(usize) -> Option<&'a Effects>,
) -> BTreeMap<usize, Effects> {
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for pass in 1.. {
        let mut changed = false;
        for f in functions {
            let callee = |t: usize| found.get(&t).or_else(|| done(t));
            let mut effects = own_and_passed(f, calls, stops, semantics, &callee);
            if cyclic && let Some(last) = found.get(&f.entry) {
                effects = grown(last, effects, pass > functions.len());
            }
            if found.get(&f.entry) != Some(&effects) {
                found.insert(f.entry, effects);
                changed = true;
            }
        }
        if !cyclic || !changed {
            break;
        }
    }
    found
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, by `semantics`, or an
/// internal function's from `summaries`.
pub fn at_call<'a>(
    semantics: &'a Semantics,
    calls: &Calls,
    summaries: &'a BTreeMap<usize, Effects>,
    site: usize,
) -> &'a Effects {
    callee_effects(calls, site, semantics, &|t| summaries.get(&t))
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, by `semantics`, or an
/// internal function's from `callee`; for any other call, that it may write memory not told apart.
pub(super) fn callee_effects<'a>(
    calls: &Calls,
    site: usize,
    semantics: &'a Semantics,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    static NONE: Effects = Effects::new();
    match calls.get(&site) {
        Some(Call::Syscall { name, .. }) => semantics.syscall_effects(name),
        Some(Call::Internal(i)) => callee(*i).unwrap_or(&NONE),
        _ => unknown(),
    }
}

/// A function's effects: its body's, and its calls' on any path, in its own terms; `semantics`
/// gives syscalls', and `callee` internal callees'. A call in `stops` passes up no writes: its
/// callee never returns but ends the program, which the VM stops with an error, so nothing after
/// the call sees what it wrote.
pub(super) fn own_and_passed<'a>(
    f: &Function,
    calls: &Calls,
    stops: &Stops,
    semantics: &'a Semantics,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> Effects {
    let mut effects = f.body.clone();
    for &(site, c) in &f.calls {
        let passed = callee_effects(calls, site, semantics, callee);
        let returns = !stops.contains(&site);
        let seen = |e: &MayEffect| returns || !matches!(e, MayEffect::Writes(_));
        let addressing = semantics.addressing;
        effects.extend(
            passed
                .may()
                .filter_map(|e| e.through_call(site, c, addressing))
                .filter(seen),
        );
    }
    settle(&mut effects);
    effects
}
