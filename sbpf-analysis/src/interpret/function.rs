//! One function analysed: the states entering its blocks, to a fixpoint (`block_states`), then each
//! block walked once more, showing each instruction's states to an observer, and recording what
//! the analysis keeps of them (`analyze_function`).

use crate::{
    domain::{
        closed::Val,
        join::Merge,
        runs::Runs,
        symbolic::{Affine, Base, Ident},
        value::Value,
        wrapped::Wrapped,
        zone::Zone,
    },
    effects::{
        self, Effects,
        memory::ArgMemory,
        returns::Returns,
        summaries::{body_effects, written_by_store},
    },
    flow::{blocks, loops},
    interpret::{
        call::RawCall,
        state::{PerState, State, States, push_new},
        transfer::{refined, transfer},
    },
    observe::{Observer, StateView},
    sbpf::{
        self, Call, Calls, Code, Stops,
        registers::{R0, R10, Reg, Regs},
        store_size,
    },
    semantics::Semantics,
};
use imbl::OrdMap;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// One function analysed: what its observer recorded (`facts`), and what the analysis keeps.
#[derive(Debug)]
pub struct FnInfo<F> {
    /// What the observer recorded.
    pub facts: F,
    /// What each call is given, once per state reaching it, still in terms of this function's
    /// parameters (resolved across callers by `interpret::entry`).
    pub calls: BTreeMap<usize, PerState<RawCall>>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// What memory it is given holds at its exits, by the result it returns where that tells them
    /// apart (see `effects::Returns`); none where it has none.
    pub returns: Option<Returns>,
    /// The numbers `r0` may be at its exits, read unsigned (`Value::bounds`); none where it has
    /// none.
    pub r0_within: Option<Wrapped>,
    /// The memory it compares on some path to an exit, or to a call that does not return
    /// (`State::compared_memory`).
    pub compared: BTreeSet<ArgMemory>,
    /// The effects its own body shows (see `body_effects`).
    pub body_effects: Effects,
}

/// The state on entry to a function: r1 to r5 as given, r10 the frame pointer, each the value it
/// is.
pub(super) fn entry_state() -> State {
    let mut regs: Regs<Value> = Regs::default();
    for r in Reg::inputs() {
        regs[r] = Value::of(Ident::Affine(Affine::of(Base::entry(r))));
    }
    regs[R10] = Value::of(Ident::Affine(Affine::of(Base::Frame)));
    State {
        regs: Arc::new(regs),
        frame: OrdMap::new(),
        store: Runs::default(),
        compared: Runs::default(),
        zone: Zone::default(),
    }
}

/// The function entered at `entry`'s blocks, a call in `branching` ending one (see
/// `blocks::blocks`), and the states on entry to each, to a fixpoint: each of a block's states on
/// exit, after `step` through its instructions, added to its successors' (see `States::add`), on
/// a conditional jump's two edges with what each means, none where nothing takes it (`refined`);
/// blocks taken in reverse postorder. Merged by widening where a backward edge enters, so that
/// every cycle ends; joined elsewhere, whatever order the paths arrive in.
pub(super) fn block_states(
    code: &Code,
    stops: &Stops,
    branching: &dyn Fn(usize) -> bool,
    entry: usize,
    step: &dyn Fn(usize, &State) -> PerState<State>,
) -> (blocks::Blocks, Vec<States>) {
    let cfg = blocks::blocks(code, stops, branching, entry);
    let mut state: Vec<States> = vec![States::default(); cfg.blocks.len()];
    state[0].add(&entry_state(), Merge::Join, 0);
    let mut work = BTreeSet::from([0]);
    while let Some(b) = work.pop_first() {
        let block = &cfg.blocks[b];
        let last = &code.instrs[*block.instrs.last().expect("a block has an instruction")];
        // A jump to the next instruction has one successor block, and means nothing on it.
        let branches = code.is_cond_jump(last.opc) && block.succs.len() == 2;
        for start in state[b].0.clone() {
            let outs = block
                .instrs
                .iter()
                .fold(PerState::from_elem(start, 1), |sts, &idx| {
                    sts.iter().flat_map(|st| step(idx, st)).collect()
                });
            // A conditional jump's successors: the target first, then the next instruction.
            for (e, &n) in block.succs.iter().enumerate() {
                let how = if cfg.blocks[n].entered_backward {
                    Merge::Widen
                } else {
                    Merge::Join
                };
                for out in &outs {
                    let on_edge = match branches {
                        true => refined(out, last, e == 0),
                        false => Some(Cow::Borrowed(out)),
                    };
                    if let Some(on_edge) = on_edge
                        && state[n].add(&on_edge, how, n as u32)
                    {
                        work.insert(n);
                    }
                }
            }
        }
    }
    (cfg, state)
}

/// Analyse the function entered at `entry`, execution not going on after the calls in `stops`,
/// showing `observer` the states before each instruction. `semantics` gives what a syscall does,
/// and `internal` what an internal callee does, where known.
pub fn analyze_function<'a, O: Observer>(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    entry: usize,
    semantics: &'a Semantics,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
    mut observer: O,
) -> FnInfo<O::Facts> {
    let step = |idx: usize, st: &State| {
        let call = calls.get(&idx);
        transfer(
            idx,
            &code.instrs[idx],
            st,
            code,
            call,
            effects_at(call, semantics, internal),
            semantics.addressing,
        )
    };
    // A call returning by cases ends a block, as its states are kept apart as a jump's edges are.
    let branching = |idx: usize| {
        let returns = calls
            .get(&idx)
            .map(|c| effects_at(Some(c), semantics, internal).must().returns());
        matches!(returns, Some(Some(Returns::By { .. })))
    };
    let (cfg, state) = block_states(code, stops, &branching, entry, &step);

    // Each block once more from each of its entry states, showing the observer the state before
    // each instruction, and keeping what each call is given and what each store writes.
    let mut calls_given: BTreeMap<usize, PerState<RawCall>> = BTreeMap::new();
    let mut written = BTreeSet::new();
    let mut compared = BTreeSet::new();
    let mut exits = Vec::new();
    let mut r0_within: Option<Wrapped> = None;
    for (b, block) in cfg.blocks.iter().enumerate() {
        let instrs = &block.instrs;
        for start in state[b].0.iter() {
            let mut sts = PerState::from_elem(start.clone(), 1);
            for (n, &idx) in instrs.iter().enumerate() {
                let i = &code.instrs[idx];
                for st in &sts {
                    let view = StateView::of(st);
                    observer.before(idx, &view);
                    if calls.contains_key(&idx) {
                        push_new(calls_given.entry(idx).or_default(), view.call());
                    } else if code.model_alu
                        && let Some(size) = store_size(i.opc)
                    {
                        let addr = Reg::new(i.dst).map_or(Val::Unknown, |r| view.reg(r));
                        let off = i64::from(i.off);
                        written.extend(written_by_store(&addr, off, size, semantics.addressing));
                    }
                    let returns = matches!(i.opc, sbpf::OP_EXIT | sbpf::OP_RETURN);
                    if returns {
                        exits.push(st.exit());
                        let here = st.regs[R0].bounds();
                        r0_within = Some(r0_within.map_or(here, |kept| kept.hull(here)));
                    }
                    if returns || stops.contains(&idx) {
                        compared.extend(st.compared_memory());
                    }
                }
                if n + 1 < instrs.len() {
                    sts = sts.iter().flat_map(|st| step(idx, st)).collect();
                }
            }
        }
    }
    FnInfo {
        facts: observer.finish(),
        calls: calls_given,
        loops: loops::natural_loops(&cfg),
        // By the result that tells exits apart, if one does (`effects::Returns::of_exits`).
        returns: Returns::of_exits(&exits),
        r0_within,
        body_effects: body_effects(&compared, &written, code.model_alu),
        compared,
    }
}

/// The effects of the call `call`: a syscall's, by `semantics`, an internal callee's from
/// `internal`, and for a callee not analysed, an indirect or an unresolved call, that it may write
/// memory not told apart (`effects::unknown`).
pub(super) fn effects_at<'a>(
    call: Option<&Call>,
    semantics: &'a Semantics,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    match call {
        Some(Call::Syscall { name, .. }) => semantics.syscall_effects(name),
        Some(Call::Internal(t)) => internal(*t).unwrap_or(effects::unknown()),
        _ => effects::unknown(),
    }
}
