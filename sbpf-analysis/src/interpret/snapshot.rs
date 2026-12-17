//! What rules read of the analysis: per instruction, what each state reaching it shows, in closed
//! terms (`domain::closed`), with a function's parameters resolved through every caller.

use crate::{
    domain::{
        closed::{Place, Slots, Val},
        offset::Offset,
        pointers::Pointers,
        value::{ConstSet, MAX_SET, Value},
    },
    effects::Effects,
    interpret::state::State,
    sbpf::{
        self, Calls, Code, OP_XOR64_IMM, OP_XOR64_REG, load_size,
        registers::{R10, Reg, Regs},
        store_size,
    },
};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet};

/// What an instruction shows on each set of paths reaching it, one per state there (see
/// `MAX_STATES`), equal ones once. Inline for the usual single state.
pub type PerState<T> = SmallVec<[T; 1]>;

/// What an instruction shows where one state reaches it, for tests.
#[cfg(test)]
pub fn one<T: std::fmt::Debug>(states: &PerState<T>) -> &T {
    assert_eq!(states.len(), 1, "one state expected: {states:?}");
    &states[0]
}

/// Add `x` to `seen` unless it is there already.
pub(super) fn push_new<T: PartialEq>(seen: &mut PerState<T>, x: T) {
    if !seen.contains(&x) {
        seen.push(x);
    }
}

/// What a call is given on one set of paths, before resolving parameters, so that `Val::Entry(r)`
/// ("this function's own r on entry") stays visible: what effects are translated through.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RawCall {
    /// The registers.
    pub regs: Regs<Val>,
    /// The known 8-byte slots of the calling function's frame, wherever the callee reads them.
    pub slots: Slots,
}

impl RawCall {
    /// What the 8-byte stack slot at `place` holds, if known.
    pub fn slot(&self, place: Place) -> Option<Val> {
        self.slots.get(&place.frame_at()?).cloned()
    }
}

/// The value register `r` is given.
impl std::ops::Index<Reg> for RawCall {
    type Output = Val;

    fn index(&self, r: Reg) -> &Val {
        &self.regs[r]
    }
}

/// Values recorded within one function, before resolving parameters: per instruction, one per
/// state reaching it (see `PerState`).
#[derive(Debug, Default)]
pub struct RawSnapshots {
    /// Every call: what it is given.
    pub calls: BTreeMap<usize, PerState<RawCall>>,
    /// Every conditional jump: its two operands (dst; src register or immediate).
    pub jumps: BTreeMap<usize, PerState<[Val; 2]>>,
    /// 64-bit xor (register or immediate): its two operands.
    pub xors: BTreeMap<usize, PerState<[Val; 2]>>,
    /// Every store: address (base + offset), stored value, size in bytes.
    pub stores: BTreeMap<usize, PerState<(Val, Val, u8)>>,
    /// Value of every `lddw`: relocations already applied by the caller.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, PerState<Val>>,
}

/// What a call is given on one set of paths, in a reachable function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AtCall {
    /// What the call is given before parameters are resolved.
    pub raw: RawCall,
    /// The registers, parameters resolved: a set of constants, or None.
    pub regs: Regs<Option<ConstSet>>,
}

impl AtCall {
    /// What the 8-byte stack slot at `place` holds, if known.
    pub fn slot(&self, place: Place) -> Option<Val> {
        self.raw.slot(place)
    }

    /// The 32-byte key in the stack slots from frame offset `k`: four 8-byte slots, each holding
    /// one known constant.
    pub fn key_on_stack(&self, k: i64) -> Option<[u8; 32]> {
        let mut key = [0u8; 32];
        for (i, word) in key.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let slot = self.slot(Place::Frame(Offset::at(k + 8 * i as i64)))?;
            word.copy_from_slice(&slot.single()?.to_le_bytes());
        }
        Some(key)
    }
}

/// Values recorded within one reachable function, parameters resolved: per instruction, one per
/// state reaching it (see `PerState`); a set of constants, or None where that state gives a
/// non-constant value.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FnSnapshots {
    /// Every call: what it is given.
    pub calls: BTreeMap<usize, PerState<AtCall>>,
    pub jumps: BTreeMap<usize, PerState<[Option<ConstSet>; 2]>>,
    pub xors: BTreeMap<usize, PerState<[Option<ConstSet>; 2]>>,
    pub stores: BTreeMap<usize, PerState<Store>>,
    /// Value of every `lddw` in the function.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, PerState<Option<ConstSet>>>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// The effects this function's own body shows (see `body_effects`): the argument
    /// pairs it compares, and what its stores write. Those of the calls it makes are added in
    /// `RangeResult::effects`.
    pub body_effects: Effects,
}

impl FnSnapshots {
    /// How many loops contain instruction `idx`: its loop nesting depth.
    pub fn loops_around(&self, idx: usize) -> usize {
        self.loops
            .values()
            .filter(|body| body.contains(&idx))
            .count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    pub addr: Option<ConstSet>,
    pub value: Option<ConstSet>,
    pub size: u8,
    pub place: Option<(Place, Val)>,
}

/// Record the values `raw` keeps for instruction `idx`, from the state `st` just before it
/// executes, closed (`Value::closed`).
pub(super) fn record(code: &Code, calls: &Calls, idx: usize, st: &State, raw: &mut RawSnapshots) {
    let i = &code.instrs[idx];
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
    let closed = |v: Value| v.closed(&st.zone);
    let src_operand = || {
        if i.opc & 0x08 != 0 {
            value(i.src)
        } else {
            Value::number(i64::from(i.imm))
        }
    };
    if calls.contains_key(&idx) {
        // r10 is not passed: the callee gets a frame of its own. All the known slots are kept:
        // what the callee reads through the addresses it is given is not known until its effects
        // are.
        let mut regs = Regs::default();
        for r in Reg::all() {
            regs[r] = st.regs[r].closed(&st.zone);
        }
        let call = RawCall {
            regs: regs.with(R10, Val::Unknown),
            slots: st
                .frame
                .iter()
                .filter(|(k, _)| k.width == 8)
                .map(|(k, v)| (k.offset, closed(v.clone())))
                .collect(),
        };
        push_new(raw.calls.entry(idx).or_default(), call);
    } else if i.opc == sbpf::OP_LDDW && i.len == 2 {
        raw.lddws.insert(idx, i.imm64);
    } else if sbpf::is_cond_jump(i.opc) {
        let operands = [closed(value(i.dst)), closed(src_operand())];
        push_new(raw.jumps.entry(idx).or_default(), operands);
    } else if code.is_cond_jump(i.opc) {
        // 32-bit compares: not recorded, as the rules compare 64-bit values.
    } else if !code.model_alu {
        // Store and xor encodings differ in V2; record nothing rather than guess.
    } else if matches!(i.opc, OP_XOR64_IMM | OP_XOR64_REG) {
        let operands = [closed(value(i.dst)), closed(src_operand())];
        push_new(raw.xors.entry(idx).or_default(), operands);
    } else if let Some(size) = store_size(i.opc) {
        let addr = closed(value(i.dst).plus(i64::from(i.off)));
        let stored = if sbpf::stores_register(i.opc) {
            value(i.src)
        } else {
            Value::number(i64::from(i.imm))
        };
        push_new(
            raw.stores.entry(idx).or_default(),
            (addr, closed(stored), size),
        );
    } else if load_size(i.opc).is_some() {
        let address = closed(value(i.src).plus(i64::from(i.off)));
        push_new(raw.mem_loads.entry(idx).or_default(), address);
    }
}

/// `f` of what each state shows at each instruction, equal results once; an instruction where `f`
/// gives None for every state is left out.
pub(super) fn each_state<T, U: PartialEq>(
    recorded: &BTreeMap<usize, PerState<T>>,
    f: impl Fn(&T) -> Option<U>,
) -> BTreeMap<usize, PerState<U>> {
    recorded
        .iter()
        .filter_map(|(&k, states)| {
            let mut out = PerState::new();
            for u in states.iter().filter_map(&f) {
                push_new(&mut out, u);
            }
            (!out.is_empty()).then_some((k, out))
        })
        .collect()
}

/// Unknown entry values are None; Some(set) is the union so far.
pub(super) type EntryVals = Regs<Option<ConstSet>>;

pub(super) fn resolve(v: &Val, ev: &EntryVals) -> Option<ConstSet> {
    match v {
        Val::Consts(s) => Some(s.clone()),
        Val::Entry(r, Pointers::NONE, Offset::ZERO) => ev[*r].clone(),
        // An argument plus an offset could resolve to the callers' constants plus the offset.
        // Left unresolved for now, so that existing results do not change.
        Val::Entry(..) => None,
        // A stack address is not a constant: it depends on where the frame is.
        Val::Stack(_) | Val::Loaded(..) | Val::Unknown => None,
    }
}

pub(super) fn merge(a: &Option<ConstSet>, b: &Option<ConstSet>) -> Option<ConstSet> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let u: ConstSet = x | y;
            (u.len() <= MAX_SET).then_some(u)
        }
        _ => None,
    }
}
