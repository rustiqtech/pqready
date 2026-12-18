//! What each function's parameters hold on entry: the constants its callers pass, to a fixpoint
//! (`entry_values`); and a value a function shows, resolved through them (`resolve`).

use crate::{
    domain::{
        closed::Val, const_set::ConstSet, offset::Offset, pointers::Pointers, value::MAX_SET,
    },
    interpret::function::FnInfo,
    sbpf::{
        Call, Calls,
        registers::{Reg, Regs},
    },
};
use std::collections::{BTreeMap, BTreeSet};

/// What each register holds on entry to a function: None where unknown; else the union of the
/// constants its callers pass so far.
pub type EntryVals = Regs<Option<ConstSet>>;

/// The constants `v` is, its function's parameters resolved through `ev`; None where unknown.
pub fn resolve(v: &Val, ev: &EntryVals) -> Option<ConstSet> {
    match v {
        Val::Consts(s) => Some(s.clone()),
        Val::Entry(r, Pointers::NONE, Offset::ZERO) => ev[*r].clone(),
        // An argument plus an offset could resolve to the callers' constants plus the offset.
        // Left unresolved for now, so that existing results do not change.
        Val::Entry(..) => None,
        // A stack address is not a constant: it depends on where the frame is; nor is an address
        // in a block handed out.
        Val::Stack(_) | Val::Fresh(_) | Val::Loaded(..) | Val::Within(_) | Val::Unknown => None,
    }
}

/// The union of two sets of constants, unknown where either is or where it holds more than
/// `MAX_SET`.
pub fn merge(a: &Option<ConstSet>, b: &Option<ConstSet>) -> Option<ConstSet> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let u: ConstSet = x | y;
            (u.len() <= MAX_SET).then_some(u)
        }
        _ => None,
    }
}

/// What the parameters of the functions entered at `entries` hold on entry, from what each call to
/// them in `functions` passes, to a fixpoint. The `roots`' stay unknown: they are entered other
/// than by a direct call.
pub(super) fn entry_values<F>(
    entries: &BTreeSet<usize>,
    roots: &BTreeSet<usize>,
    functions: &BTreeMap<usize, FnInfo<F>>,
    calls: &Calls,
) -> BTreeMap<usize, EntryVals> {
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
        for (f, info) in functions {
            for (site, states) in &info.calls {
                let Some(Call::Internal(callee)) = calls.get(site) else {
                    continue;
                };
                if roots.contains(callee) {
                    continue;
                }
                for c in states {
                    for r in Reg::inputs() {
                        updates.push((*callee, r, resolve(&c.regs[r], &ev[f])));
                    }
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
            return ev;
        }
    }
}
