//! The call graph between a code region's functions, and which of them return.
//!
//! One depth-first walk finds both (`walk`): a function's code is walked from its entry, and a call
//! is followed into its callee, whose component of the call graph (Tarjan's strongly connected
//! components) is finished before the walk comes back. Execution goes on after a call only where
//! the callee returns (`effects::MustEffect::Returns`), so a callee finished first tells the walk
//! whether to go on. Within a component still being walked, a call is taken not to return until
//! the component settles: its functions that reach an exit return, and the code after calls to
//! them is walked too, which can find more calls, until none is found. That is the least fixed
//! point, from no function returning.

use crate::{
    effects,
    sbpf::{self, Call, Calls, Code, Stops},
    semantics::Semantics,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;

/// A code region's functions, by entry: the components of their call graph, callees before their
/// callers, each with whether it is a cycle (even of one function calling itself); each function's
/// callees; and those that return.
#[derive(Debug, Default)]
pub struct CallGraph {
    pub components: Vec<(Vec<usize>, bool)>,
    pub callees: FxHashMap<usize, Vec<usize>>,
    pub returning: FxHashSet<usize>,
}

/// What one instruction of a function's code does, for the walk, with where execution goes on
/// from it: it exits; it goes on; or it calls a function, going on there where the callee returns.
pub enum Step {
    Exit,
    Next,
    Call(usize),
}

/// The call graph of the functions entered at `entries` in `code`: at each instruction, a call to
/// an internal function, a call that never returns (`returns`, by `semantics`), an exit, or a jump
/// or the next instruction (`sbpf::successors`).
pub fn of_code(
    code: &Code,
    calls: &Calls,
    entries: &BTreeSet<usize>,
    semantics: &Semantics,
) -> CallGraph {
    let none_stop = Stops::default();
    walk(entries, &|_, idx, out| {
        if matches!(code.instrs[idx].opc, sbpf::OP_EXIT | sbpf::OP_RETURN) {
            return Step::Exit;
        }
        sbpf::successors(code, &none_stop, idx, out);
        match calls.get(&idx) {
            Some(Call::Internal(t)) => Step::Call(*t),
            Some(call) if !returns(call, semantics) => {
                out.clear();
                Step::Next
            }
            _ => Step::Next,
        }
    })
}

/// Whether a call other than to an internal function returns, by its effects: a syscall's, by
/// `semantics`, and for anything not known, that it does.
fn returns(call: &Call, semantics: &Semantics) -> bool {
    let effects = match call {
        Call::Syscall { name, .. } => semantics.syscall(name),
        _ => effects::unknown(),
    };
    effects.must().returns().is_some()
}

impl CallGraph {
    /// The call instructions among `calls` after which execution does not go on: calls whose callee
    /// does not return, by `semantics` for those not to an internal function.
    pub fn stops(&self, calls: &Calls, semantics: &Semantics) -> Stops {
        calls
            .iter()
            .filter(|(_, call)| match call {
                Call::Internal(t) => !self.returning.contains(t),
                call => !returns(call, semantics),
            })
            .map(|(&idx, _)| idx)
            .collect()
    }
}

/// A function as the walk finds it.
struct Walked {
    /// Instructions to walk next, and those walked.
    work: Vec<usize>,
    seen: FxHashSet<usize>,
    /// Its callees, in the order found, and how many of them the walk has followed.
    callees: Vec<usize>,
    followed: usize,
    exits: bool,
    /// Tarjan's index and low link, and where it is on the stack of functions not yet in a
    /// finished component.
    index: usize,
    low: usize,
    at: usize,
}

/// The call graph of the functions entered at `entries`, walking each one's code with `step`: what
/// instruction `idx` of function `f` does, with where execution goes on from it put in `out`.
pub fn walk(
    entries: &BTreeSet<usize>,
    step: &dyn Fn(usize, usize, &mut Vec<usize>) -> Step,
) -> CallGraph {
    let mut walked: FxHashMap<usize, Walked> = FxHashMap::default();
    let mut stack: Vec<usize> = Vec::new();
    let mut finished: FxHashSet<usize> = FxHashSet::default();
    let mut graph = CallGraph::default();
    // Code after calls to a function not yet known to return: by callee, the caller and where it
    // goes on.
    let mut waiting: FxHashMap<usize, Vec<(usize, Vec<usize>)>> = FxHashMap::default();
    let mut out = Vec::new();
    let visit = |f: usize, walked: &mut FxHashMap<usize, Walked>, stack: &mut Vec<usize>| {
        let n = walked.len();
        walked.insert(
            f,
            Walked {
                work: vec![f],
                seen: FxHashSet::default(),
                callees: Vec::new(),
                followed: 0,
                exits: false,
                index: n,
                low: n,
                at: stack.len(),
            },
        );
        stack.push(f);
    };
    for &root in entries {
        if walked.contains_key(&root) {
            continue;
        }
        visit(root, &mut walked, &mut stack);
        let mut dfs = vec![root];
        while let Some(&f) = dfs.last() {
            // Its code, as far as execution is known to go.
            let w = walked.get_mut(&f).expect("visited");
            while let Some(idx) = w.work.pop() {
                if !w.seen.insert(idx) {
                    continue;
                }
                match step(f, idx, &mut out) {
                    Step::Exit => w.exits = true,
                    Step::Next => w.work.extend(&out),
                    Step::Call(t) => {
                        if !w.callees.contains(&t) {
                            w.callees.push(t);
                        }
                        if graph.returning.contains(&t) {
                            w.work.extend(&out);
                        } else if !finished.contains(&t) {
                            waiting.entry(t).or_default().push((f, out.clone()));
                        }
                    }
                }
            }
            // Its next callee.
            let next = w.callees.get(w.followed).copied();
            let (index, low, at) = (w.index, w.low, w.at);
            if let Some(t) = next {
                w.followed += 1;
                match walked.get(&t).map(|c| c.index) {
                    None => {
                        visit(t, &mut walked, &mut stack);
                        dfs.push(t);
                    }
                    Some(index) if !finished.contains(&t) => {
                        let w = walked.get_mut(&f).expect("visited");
                        w.low = w.low.min(index);
                    }
                    Some(_) => {}
                }
                continue;
            }
            if low < index {
                // In a component rooted further down the stack.
                dfs.pop();
                if let Some(&u) = dfs.last() {
                    let u = walked.get_mut(&u).expect("visited");
                    u.low = u.low.min(low);
                }
                continue;
            }
            // `f` roots a component: the functions on the stack from it up. Those reaching an exit
            // return, and the code after calls to them goes on.
            let members = stack[at..].to_vec();
            for &m in &members {
                if walked[&m].exits && graph.returning.insert(m) {
                    for (caller, after) in waiting.remove(&m).unwrap_or_default() {
                        walked.get_mut(&caller).expect("visited").work.extend(after);
                    }
                }
            }
            let busy: Vec<usize> = members
                .iter()
                .copied()
                .filter(|m| {
                    let w = &walked[m];
                    !w.work.is_empty() || w.followed < w.callees.len()
                })
                .collect();
            if !busy.is_empty() {
                dfs.extend(busy.into_iter().filter(|&m| m != f));
                continue;
            }
            // Settled: those that do not return never will, and the code after calls to them is
            // never reached.
            stack.truncate(at);
            for &m in &members {
                finished.insert(m);
                waiting.remove(&m);
            }
            let cyclic = members.len() > 1 || walked[&f].callees.contains(&f);
            let mut members = members;
            members.sort_unstable();
            graph.components.push((members, cyclic));
            dfs.pop();
        }
    }
    graph.callees = walked.into_iter().map(|(f, w)| (f, w.callees)).collect();
    graph
}

/// The components of the call graph `callees` between `nodes`, callees before their callers, each
/// with whether it is a cycle: as `walk` finds them, for a graph given rather than code.
#[cfg(test)]
pub fn components(
    nodes: &BTreeSet<usize>,
    callees: &FxHashMap<usize, Vec<usize>>,
) -> Vec<(Vec<usize>, bool)> {
    // Each node exits before its calls, which it makes one after another: every call is found.
    const EXIT: usize = usize::MAX;
    let nth_call = |k: usize| usize::MAX - 1 - k;
    let no_callees = Vec::new();
    walk(nodes, &|f, idx, out| {
        out.clear();
        let called = callees.get(&f).unwrap_or(&no_callees);
        if idx == EXIT {
            return Step::Exit;
        }
        if idx == f {
            out.extend([EXIT, nth_call(0)]);
            return Step::Next;
        }
        let k = usize::MAX - 1 - idx;
        match called.get(k) {
            Some(&t) => {
                out.push(nth_call(k + 1));
                Step::Call(t)
            }
            None => Step::Next,
        }
    })
    .components
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbpf::{
        self, Code, RelocCalls, classify_calls,
        syscalls::{hash_table, syscall_hash},
    };

    #[test]
    fn components_come_callee_first() {
        // 0 -> 1 -> 2 -> 1 (a cycle), 0 -> 3, 3 -> 3 (calls itself), 4 alone.
        let callees: FxHashMap<usize, Vec<usize>> =
            [(0, vec![1, 3]), (1, vec![2]), (2, vec![1]), (3, vec![3])]
                .into_iter()
                .collect();
        let got = components(&(0..=4).collect(), &callees);
        assert_eq!(
            got,
            [
                (vec![1, 2], true),
                (vec![3], true),
                (vec![0], false),
                (vec![4], false),
            ]
        );
    }

    fn instr(opc: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let [a, b] = off.to_le_bytes();
        let [c, d, e, f] = imm.to_le_bytes();
        [opc, src << 4, a, b, c, d, e, f]
    }
    /// Internal call from `slot` to `target`.
    fn call(slot: usize, target: usize) -> [u8; 8] {
        instr(sbpf::OP_CALL, 1, 0, target as i32 - slot as i32 - 1)
    }
    fn panic() -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 0, syscall_hash("sol_panic_") as i32)
    }
    fn exit() -> [u8; 8] {
        instr(sbpf::OP_EXIT, 0, 0, 0)
    }
    fn jeq(off: i16) -> [u8; 8] {
        instr(0x15, 0, off, 0)
    }

    /// The call graph of `prog`, with functions entered at `entries`, and its calls that never
    /// return.
    fn walked(prog: &[[u8; 8]], entries: &[usize]) -> (CallGraph, BTreeSet<usize>) {
        let code = Code::decode(&prog.concat(), 0, 0);
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let semantics = Semantics::agave_default();
        let graph = of_code(
            &code,
            &calls,
            &entries.iter().copied().collect(),
            &semantics,
        );
        let stops = graph.stops(&calls, &semantics).into_iter().collect();
        (graph, stops)
    }

    #[test]
    fn a_call_to_a_function_that_only_panics_does_not_return() {
        // 0: call 3; 1: call 5; 2: exit. 3: panic (never returns). 5: exit.
        let prog = [call(0, 3), call(1, 5), exit(), panic(), exit(), exit()];
        // The panic at 3 and the call to 3 stop, so 0 never reaches its call to 5.
        let (graph, stops) = walked(&prog, &[0, 3, 5]);
        assert_eq!(stops, [0, 3].into());
        assert_eq!(graph.callees[&0], [3]);
    }

    #[test]
    fn a_function_returns_if_some_path_exits() {
        // 0: call 2; 1: exit. 2: if r0 == 0 goto 4; 3: panic; 4: exit.
        let prog = [call(0, 2), exit(), jeq(1), panic(), exit()];
        let (graph, stops) = walked(&prog, &[0, 2]);
        assert_eq!(stops, [3].into());
        assert_eq!(graph.returning, [0, 2].into_iter().collect());
    }

    #[test]
    fn a_recursion_that_never_exits_does_not_return() {
        // 0: call 2; 1: exit. 2: r0 = 0; 3: call 2 (itself); 4: exit, reached only past the call.
        let prog = [call(0, 2), exit(), instr(0xb7, 0, 0, 0), call(3, 2), exit()];
        assert_eq!(walked(&prog, &[0, 2]).1, [0, 3].into());
        // With a way out before the call, it returns.
        let prog = [call(0, 2), exit(), jeq(1), call(3, 2), exit()];
        assert!(walked(&prog, &[0, 2]).1.is_empty());
    }

    #[test]
    fn code_after_a_call_into_the_cycle_is_walked_once_the_cycle_returns() {
        // 0: call 3; 1: call 6; 2: exit. 3: if r0 == 0 goto 5; 4: call 0; 5: exit. 6: exit.
        // 0 and 3 call each other; 3 returns, so 0's call to 3 returns and 0 goes on to call 6,
        // found only then.
        let prog = [
            call(0, 3),
            call(1, 6),
            exit(),
            jeq(1),
            call(4, 0),
            exit(),
            exit(),
        ];
        let (graph, stops) = walked(&prog, &[0]);
        assert!(stops.is_empty());
        assert_eq!(graph.callees[&0], [3, 6]);
        assert_eq!(graph.components, [(vec![6], false), (vec![0, 3], true)]);
    }

    #[test]
    fn indirect_calls_are_taken_to_return() {
        // 0: callx r1; 1: exit.
        let prog = [instr(sbpf::OP_CALLX, 0, 0, 1), exit()];
        let (graph, stops) = walked(&prog, &[0]);
        assert!(stops.is_empty());
        assert!(graph.returning.contains(&0));
    }
}
