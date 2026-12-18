//! The ready-made observer (`Snapshots`): per instruction, what each state reaching it shows of the
//! operands rules commonly read, in closed terms (`domain::closed`): conditional jumps', xors',
//! stores', `lddw` values and load addresses; and, with what calls are given, those of each
//! reachable function resolved through every caller, as rules read them (`RangeSnapshots`).

use crate::{
    domain::{
        call::RawCall,
        closed::{Place, Val, consts},
    },
    effects::Effects,
    interpret::{
        entry::{EntryVals, resolve},
        observer::{Observer, StateView},
        range::Analysis,
        state::{PerState, push_new},
        summaries::at_call,
    },
    lattice::{const_set::ConstSet, offset::Offset},
    program::code::{Calls, Code},
    sbpf::{
        self, OP_XOR64_IMM, OP_XOR64_REG, load_size,
        registers::{Reg, Regs},
        store_size,
    },
    semantics::Semantics,
};
use std::collections::{BTreeMap, BTreeSet};

/// Values recorded within one function, before resolving parameters: per instruction, one per
/// state reaching it (see `PerState`). What each call is given, the analysis keeps itself
/// (`interpret::function::FnInfo::calls`).
#[derive(Debug, Default)]
pub struct RawSnapshots {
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

/// The observer recording `RawSnapshots` in a function of `code`, whose calls are `calls`.
pub struct Snapshots<'a> {
    code: &'a Code,
    calls: &'a Calls,
    raw: RawSnapshots,
}

impl<'a> Snapshots<'a> {
    pub fn new(code: &'a Code, calls: &'a Calls) -> Snapshots<'a> {
        Snapshots {
            code,
            calls,
            raw: RawSnapshots::default(),
        }
    }
}

impl Observer for Snapshots<'_> {
    type Facts = RawSnapshots;

    /// Record the values `RawSnapshots` keeps for instruction `idx`, as `state` shows them.
    fn before(&mut self, idx: usize, state: &StateView<'_>) {
        let (code, raw) = (self.code, &mut self.raw);
        let i = &code.instrs[idx];
        let reg = |n: u8| Reg::new(n).map_or(Val::Unknown, |r| state.reg(r));
        let address =
            |n: u8| Reg::new(n).map_or(Val::Unknown, |r| state.reg_plus(r, i64::from(i.off)));
        let src_operand = || {
            if i.opc & 0x08 != 0 {
                reg(i.src)
            } else {
                consts(i64::from(i.imm))
            }
        };
        if self.calls.contains_key(&idx) {
            // What a call is given, the analysis keeps.
        } else if i.opc == sbpf::OP_LDDW && i.len == 2 {
            raw.lddws.insert(idx, i.imm64);
        } else if sbpf::is_cond_jump(i.opc) {
            push_new(
                raw.jumps.entry(idx).or_default(),
                [reg(i.dst), src_operand()],
            );
        } else if code.is_cond_jump(i.opc) {
            // 32-bit compares: not recorded, as the rules compare 64-bit values.
        } else if !code.model_alu {
            // Store and xor encodings differ in V2; record nothing rather than guess.
        } else if matches!(i.opc, OP_XOR64_IMM | OP_XOR64_REG) {
            push_new(
                raw.xors.entry(idx).or_default(),
                [reg(i.dst), src_operand()],
            );
        } else if let Some(size) = store_size(i.opc) {
            let stored = if sbpf::stores_register(i.opc) {
                reg(i.src)
            } else {
                consts(i64::from(i.imm))
            };
            push_new(
                raw.stores.entry(idx).or_default(),
                (address(i.dst), stored, size),
            );
        } else if load_size(i.opc).is_some() {
            push_new(raw.mem_loads.entry(idx).or_default(), address(i.src));
        }
    }

    fn finish(self) -> RawSnapshots {
        self.raw
    }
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
    /// `RangeSnapshots::effects`.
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

/// `f` of what each state shows at each instruction, equal results once; an instruction where `f`
/// gives None for every state is left out.
fn each_state<T, U: PartialEq>(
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

/// An executable range analysed with `Snapshots`, as rules read it: its code and calls, what the
/// syscalls do, and each reachable function's snapshots and effects.
pub struct RangeSnapshots<'a> {
    pub code: &'a Code,
    pub calls: &'a Calls,
    pub semantics: &'a Semantics,
    /// The snapshots of each reachable function, by its entry instruction (see `resolved`).
    pub snapshots: BTreeMap<usize, FnSnapshots>,
    /// What each reachable function does, where it does anything (`Analysis::effects`).
    pub effects: BTreeMap<usize, Effects>,
}

impl<'a> RangeSnapshots<'a> {
    /// The range of `code`, whose calls are `calls`, as `analysis` found it given `semantics`.
    pub fn of(
        code: &'a Code,
        calls: &'a Calls,
        semantics: &'a Semantics,
        analysis: &Analysis<RawSnapshots>,
    ) -> RangeSnapshots<'a> {
        RangeSnapshots {
            code,
            calls,
            semantics,
            snapshots: resolved(analysis),
            effects: analysis.effects.clone(),
        }
    }

    /// The effects of the call at `site`, in the callee's terms (`interpret::summaries::at_call`).
    pub fn effects_at(&self, site: usize) -> &Effects {
        at_call(self.semantics, self.calls, &self.effects, site)
    }
}

/// The snapshots of each function of `analysis` reachable from its roots, parameters resolved
/// through every caller (`interpret::entry`): what the analysis keeps of the function, and what
/// `Snapshots` recorded in it. A parameter no caller gives a constant is unknown.
fn resolved(analysis: &Analysis<RawSnapshots>) -> BTreeMap<usize, FnSnapshots> {
    let res = |v: &Val, e: &EntryVals| resolve(v, e).filter(|s| !s.is_empty());
    analysis
        .reachable
        .iter()
        .map(|f| {
            let (info, e) = (&analysis.functions[f], &analysis.entry_values[f]);
            let raw = &info.facts;
            let operands = |[a, b]: &[Val; 2]| Some([res(a, e), res(b, e)]);
            let snap = FnSnapshots {
                calls: each_state(&info.calls, |c| {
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
                loops: info.loops.clone(),
                body_effects: info.body_effects.clone(),
            };
            (*f, snap)
        })
        .collect()
}
