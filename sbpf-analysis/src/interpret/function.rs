//! One function analysed: the states entering its blocks, to a fixpoint (`block_states`), then each
//! block walked once more, recording what each instruction sees (`analyze_function`).

use crate::{
    domain::{
        closed::Val,
        join::Merge,
        runs::Runs,
        symbolic::{Affine, Base, Ident},
        value::Value,
        zone::Zone,
    },
    effects::{
        self, Effects, memory::ArgMemory, returns::Returns, summaries::body_effects,
        syscalls::syscall_effects,
    },
    flow::{blocks, loops},
    interpret::{
        snapshot::{PerState, RawSnapshots, record},
        state::{State, States},
        transfer::{refined, transfer},
    },
    sbpf::{
        self, Call, Calls, Code, Stops,
        registers::{R10, Reg, Regs},
    },
};
use imbl::OrdMap;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

pub struct FnInfo {
    pub reached: BTreeSet<usize>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// (call instruction, callee entry, registers at the call), once per state reaching the call
    pub call_args: Vec<(usize, usize, Regs<Val>)>,
    /// Register values just before selected instructions, still in terms of this function's
    /// parameters (resolved across callers in `analyze_range`).
    pub raw: RawSnapshots,
    /// What memory it is given holds at its exits, by the result it returns where that tells them
    /// apart (see `effects::Returns`); none where it has none.
    pub returns: Option<Returns>,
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
        regs,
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

/// Analyse the function entered at `entry`, execution not going on after the calls in `stops`.
/// `internal` gives what an internal callee writes through its arguments, where known.
pub fn analyze_function<'a>(
    code: &Code,
    calls: &Calls,
    stops: &Stops,
    entry: usize,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
) -> FnInfo {
    let step = |idx: usize, st: &State| {
        let call = calls.get(&idx);
        transfer(
            idx,
            &code.instrs[idx],
            st,
            code,
            call,
            effects_at(call, internal),
        )
    };
    // A call returning by cases ends a block, as its states are kept apart as a jump's edges are.
    let branching = |idx: usize| {
        let returns = calls
            .get(&idx)
            .map(|c| effects_at(Some(c), internal).must().returns());
        matches!(returns, Some(Some(Returns::By { .. })))
    };
    let (cfg, state) = block_states(code, stops, &branching, entry, &step);

    let mut info = FnInfo {
        reached: BTreeSet::new(),
        loops: BTreeMap::new(),
        call_args: Vec::new(),
        raw: Default::default(),
        returns: None,
        compared: BTreeSet::new(),
        body_effects: Effects::new(),
    };
    // Each block once more from each of its entry states, recording the state before each
    // instruction.
    let mut exits = Vec::new();
    for (b, block) in cfg.blocks.iter().enumerate() {
        let instrs = &block.instrs;
        for start in state[b].0.iter() {
            let mut sts = PerState::from_elem(start.clone(), 1);
            for (n, &idx) in instrs.iter().enumerate() {
                for st in &sts {
                    record(code, calls, idx, st, &mut info.raw);
                    if let Some(Call::Internal(t)) = calls.get(&idx) {
                        let mut regs = Regs::default();
                        for r in Reg::all() {
                            regs[r] = st.regs[r].closed(&st.zone);
                        }
                        info.call_args.push((idx, *t, regs));
                    }
                    let returns = matches!(code.instrs[idx].opc, sbpf::OP_EXIT | sbpf::OP_RETURN);
                    if returns {
                        exits.push(st.exit());
                    }
                    if returns || stops.contains(&idx) {
                        info.compared.extend(st.compared_memory());
                    }
                }
                if n + 1 < instrs.len() {
                    sts = sts.iter().flat_map(|st| step(idx, st)).collect();
                }
            }
        }
    }
    // By the result that tells exits apart, if one does (`effects::Returns::of_exits`).
    info.returns = Returns::of_exits(&exits);
    info.reached = cfg.reached;
    info.loops = loops::natural_loops(code, stops, entry, &info.reached);
    info.body_effects = body_effects(&info.raw, &info.compared, code.model_alu);
    info
}

/// The effects of the call `call`: a syscall's (`syscall_effects`), an internal callee's
/// from `internal`, and for a callee not analysed, an indirect or an unresolved call, that it may
/// write memory not told apart (`effects::unknown`).
pub(super) fn effects_at<'a>(
    call: Option<&Call>,
    internal: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    match call {
        Some(Call::Syscall { name, .. }) => syscall_effects(name),
        Some(Call::Internal(t)) => internal(*t).unwrap_or(effects::unknown()),
        _ => effects::unknown(),
    }
}
