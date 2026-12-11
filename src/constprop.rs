//! Constant propagation over the control-flow graph, within and across
//! functions, to resolve the selector argument (r1) of curve and BN254
//! syscalls.
//!
//! Each register holds one of: a small set of known constants, "the value this
//! register had on entry to the current function", or unknown. Within a
//! function, values are propagated forward to a fixpoint, merging at joins
//! (set union; anything else becomes unknown). Across functions, a parameter's
//! possible values are the union of the values passed at every direct call
//! site, iterated to a fixpoint.
//!
//! Soundness assumptions, stated rather than hidden:
//! - Functions that may be entered other than by a direct call (the entry
//!   point, exported symbols, functions whose address is taken) are roots:
//!   their parameters are unknown. If address-taken functions are missed,
//!   their selector sets may be incomplete; `indirect_calls` flags programs
//!   where that could matter.
//! - A selector is reported as known only if every path that reaches the
//!   syscall yields a constant; otherwise the site counts as unknown.

use crate::{
    forwarding::{self, ComparedArgs},
    loops,
    sbpf::{self, Call, Calls, Code, Instr},
};
use imbl::{OrdMap, ordmap::DiffItem};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Larger constant sets collapse to unknown.
pub const MAX_SET: usize = 16;

pub type ConstSet = BTreeSet<i64>;

/// An address the function can name.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// Address in the function's own stack frame.
    Frame(i64),
    /// Address in the memory one of function's arguments points to.
    Arg(u8, i64),
}

impl Place {
    /// The same base, `delta` bytes further.
    pub fn offset(self, delta: i64) -> Place {
        match self {
            Place::Frame(k) => Place::Frame(k.wrapping_add(delta)),
            Place::Arg(i, k) => Place::Arg(i, k.wrapping_add(delta)),
        }
    }

    /// Whether this place is one of the `len` bytes from `start`: the same base, and an offset
    /// in range.
    pub fn within(self, start: Place, len: i64) -> bool {
        match (self, start) {
            (Place::Frame(k), Place::Frame(s)) => (s..s + len).contains(&k),
            (Place::Arg(i, k), Place::Arg(j, s)) => i == j && (s..s + len).contains(&k),
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Val {
    Unknown,
    Consts(ConstSet),
    /// Register r_i on entry to the current function, plus this offset.
    Entry(u8, i64),
    /// An address in the function's own stack frame: r10 on entry, plus this offset.
    Stack(i64),
    /// The value read from this place.
    Loaded(Place),
}

impl Val {
    /// The place this value points to, when it is used as an address.
    pub fn place(&self) -> Option<Place> {
        match self {
            Val::Stack(k) => Some(Place::Frame(*k)),
            Val::Entry(i, k) => Some(Place::Arg(*i, *k)),
            _ => None,
        }
    }

    pub fn single(&self) -> Option<i64> {
        match self {
            Val::Consts(s) if s.len() == 1 => s.first().copied(),
            _ => None,
        }
    }
}

/// `v + delta`: every constant shifts, and a stack address moves within its frame.
fn offset(v: &Val, delta: i64) -> Val {
    match v {
        Val::Consts(set) => Val::Consts(set.iter().map(|&c| c.wrapping_add(delta)).collect()),
        Val::Stack(k) => Val::Stack(k.wrapping_add(delta)),
        Val::Entry(i, k) => Val::Entry(*i, k.wrapping_add(delta)),
        _ => Val::Unknown,
    }
}

fn consts(c: i64) -> Val {
    Val::Consts(ConstSet::from([c]))
}

fn join(a: &Val, b: &Val) -> Val {
    match (a, b) {
        (Val::Consts(x), Val::Consts(y)) => {
            let u: ConstSet = x | y;
            if u.len() > MAX_SET {
                Val::Unknown
            } else {
                Val::Consts(u)
            }
        }
        _ if a == b => a.clone(),
        _ => Val::Unknown,
    }
}

type Regs = Vec<Val>; // r0..=r10

type Slots = OrdMap<i64, Val>;

/// The abstract state before an instruction: r0..=r10, and the values of the 8-byte stack
/// slots that are known there (frame offset and value).
#[derive(Clone, Debug, PartialEq)]
struct State {
    regs: Regs,
    slots: Slots,
}

impl State {
    /// Join `new` into `cur`: registers joined, and only the slots known, with a known value, on
    /// both paths kept. Returns whether `cur` changed.
    fn join_into(&mut self, new: &State) -> bool {
        let mut changed = false;
        for (a, b) in self.regs.iter_mut().zip(&new.regs) {
            if a != b {
                let j = join(a, b);
                if j != *a {
                    *a = j;
                    changed = true;
                }
            }
        }
        // Only the entries that differ; subtrees both maps share are skipped.
        let mut drop = Vec::new();
        let mut widen = Vec::new();
        for item in self.slots.diff(&new.slots) {
            match item {
                // Known on `new`'s path only: stays unknown here.
                DiffItem::Add(..) => {}
                DiffItem::Remove(&k, _) => drop.push(k),
                DiffItem::Update {
                    old: (&k, a),
                    new: (_, b),
                } => match join(a, b) {
                    Val::Unknown => drop.push(k),
                    j if j != *a => widen.push((k, j)),
                    _ => {}
                },
            }
        }
        changed |= !drop.is_empty() || !widen.is_empty();
        for k in drop {
            self.slots.remove(&k);
        }
        for (k, v) in widen {
            self.slots.insert(k, v);
        }
        changed
    }
}

/// Forget the slots overlapping `len` bytes from frame offset `start`, or, with no length,
/// everything from `start` up.
fn forget(slots: &mut Slots, start: i64, len: Option<i64>) {
    // A slot at `k` covers `k..k + 8`, so it overlaps when it starts less than 8 bytes before
    // `start`, and before the end.
    let end = len.map_or(i64::MAX, |n| start.saturating_add(n));
    let overlapping: Vec<i64> = slots
        .range(start.saturating_sub(7)..end)
        .map(|(&k, _)| k)
        .collect();
    for k in overlapping {
        slots.remove(&k);
    }
}

/// The stack memory a call may write, as `forget` arguments: a hash's 32-byte output, a
/// memcpy's, memmove's or memset's destination, and for any other call everything from each
/// stack address it is passed. A callee has its own frame, so it reaches the caller's only through
/// those.
fn call_writes(call: Option<&Call>, regs: &Regs) -> Vec<(i64, Option<i64>)> {
    let stack = |r: usize| match regs[r] {
        Val::Stack(k) => Some(k),
        _ => None,
    };
    match call {
        Some(Call::Syscall { name, .. }) if forwarding::HASH.syscalls.contains(&name.as_str()) => {
            stack(3).map(|k| (k, Some(32))).into_iter().collect()
        }
        Some(Call::Syscall { name, .. })
            if matches!(
                name.as_str(),
                "sol_memcpy_" | "sol_memmove_" | "sol_memset_"
            ) =>
        {
            stack(1)
                .map(|k| (k, regs[3].single()))
                .into_iter()
                .collect()
        }
        _ => (1..=5).filter_map(stack).map(|k| (k, None)).collect(),
    }
}

fn transfer(i: &Instr, st: &State, code: &Code, call: Option<&Call>) -> State {
    let model_alu = code.model_alu;
    let s = &st.regs;
    let mut out = st.clone();
    let (o, slots) = (&mut out.regs, &mut out.slots);
    let d = i.dst as usize;
    let src = i.src as usize;
    let writable = d <= 9;
    match i.opc {
        sbpf::OP_LDDW if writable => o[d] = consts(i.imm64),
        sbpf::OP_MOV64_IMM if writable => o[d] = consts(i64::from(i.imm)),
        sbpf::OP_MOV32_IMM if writable => o[d] = consts(i64::from(i.imm as u32)),
        sbpf::OP_MOV64_REG if writable => o[d] = s.get(src).cloned().unwrap_or(Val::Unknown),
        sbpf::OP_MOV32_REG if writable => {
            o[d] = match s.get(src) {
                Some(Val::Consts(set)) => {
                    Val::Consts(set.iter().map(|c| i64::from(*c as u32)).collect())
                }
                _ => Val::Unknown,
            }
        }
        sbpf::OP_CALL | sbpf::OP_CALLX => {
            for (start, len) in call_writes(call, s) {
                forget(slots, start, len);
            }
            o[0..=5].fill(Val::Unknown)
        }
        sbpf::OP_EXIT | sbpf::OP_RETURN | sbpf::OP_JA => {}
        // 64-bit add/sub; the 32-bit immediate is sign-extended (sbpf interpreter: `i.imm as
        // u64` with a sign-extended imm).
        // r10 too: with dynamic stack frames (SBPF V1 and V2 only, SIMD-0166), a function moves its own
        // frame pointer. Source: sbpf `program.rs`, `manual_stack_frame_bump`.
        sbpf::OP_ADD64_IMM if (writable || d == 10) && model_alu => {
            o[d] = offset(&s[d], i64::from(i.imm))
        }
        sbpf::OP_SUB64_IMM if writable && model_alu => o[d] = offset(&s[d], -i64::from(i.imm)),
        // Not modelled (V2): stack offsets after this would be wrong, so drop the frame pointer.
        sbpf::OP_ADD64_IMM if d == 10 => o[10] = Val::Unknown,
        sbpf::OP_ADD64_REG if writable && model_alu => {
            o[d] = add_sets(&s[d], s.get(src).unwrap_or(&Val::Unknown))
        }
        opc if code.is_cond_jump(opc) => {}
        // A store to the stack sets an 8-byte slot, or forgets those a narrower store overlaps.
        opc if sbpf::is_store(opc) => {
            if let (true, Some(size), Val::Stack(k)) =
                (model_alu, store_size(opc), offset(&s[d], i64::from(i.off)))
            {
                forget(slots, k, Some(i64::from(size)));
                if size == 8 {
                    let value = if sbpf::stores_register(opc) {
                        s.get(src).cloned().unwrap_or(Val::Unknown)
                    } else {
                        consts(i64::from(i.imm))
                    };
                    slots.insert(k, value);
                }
            }
        }
        // A load gives what is known to be in the slot, such as a spilled register, or else the
        // place it was read from.
        opc if writable && model_alu && load_size(opc).is_some() => {
            let place = offset(&s[src], i64::from(i.off)).place();
            o[d] = match (place, load_size(opc)) {
                (Some(Place::Frame(k)), Some(8)) if slots.contains_key(&k) => slots[&k].clone(),
                (Some(p), _) => Val::Loaded(p),
                (None, _) => Val::Unknown,
            }
        }
        _ if writable => o[d] = Val::Unknown,
        _ => {}
    }
    out
}

pub struct FnInfo {
    pub reached: BTreeSet<usize>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// (call instruction, callee entry, r1..=r5 at the call)
    pub call_args: Vec<(usize, usize, Vec<Val>)>,
    /// (syscall instruction, r1 at the call)
    // FIXME: now duplicates calls[..][0] for syscalls and needs code cleanup
    pub syscall_r1: HashMap<usize, Val>,
    /// Register values just before selected instructions, still in terms of this function's
    /// parameters (resolved across callers in `analyze_range`).
    pub raw: RawSnapshots,
}

/// Values recorded within one function, before resolving parameters.
#[derive(Debug, Default)]
pub struct RawSnapshots {
    /// Every call: r1, r2, r3.
    pub calls: BTreeMap<usize, [Val; 5]>,
    /// Every conditional jump: its two operands (dst; src register or immediate).
    pub jumps: BTreeMap<usize, [Val; 2]>,
    /// 64-bit xor (register or immediate): its two operands.
    pub xors: BTreeMap<usize, [Val; 2]>,
    /// Every store: address (base + offset), stored value, size in bytes.
    pub stores: BTreeMap<usize, (Val, Val, u8)>,
    /// Value of every `lddw`: relocations already applied by the caller.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, Val>,
    /// At each call whose r1 is a stack address: the known 8-byte slots from there up, within
    /// `CALL_MEMORY` bytes (frame offset and value).
    pub call_slots: BTreeMap<usize, BTreeMap<i64, Val>>,
}

/// How much of the stack above a call's r1 is recorded: enough for 32 slices of a hash call.
const CALL_MEMORY: i64 = 32 * 16;
/// How much of the stack above r2 or r3 is recorded: one 32-byte key.
const KEY_MEMORY: i64 = 32;

/// Values recorded within one reachable function, parameters resolved: a set
/// of constants, or None where some path gives a non-constant value.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FnSnapshots {
    pub calls: BTreeMap<usize, [Option<ConstSet>; 5]>,
    pub jumps: BTreeMap<usize, [Option<ConstSet>; 2]>,
    pub xors: BTreeMap<usize, [Option<ConstSet>; 2]>,
    pub stores: BTreeMap<usize, Store>,
    /// Value of every `lddw` in the function.
    pub lddws: BTreeMap<usize, i64>,
    /// Address of every load from memory: base + offset.
    pub mem_loads: BTreeMap<usize, Option<ConstSet>>,
    /// r1..r3 at every call before parameters are resolved, so that `Val::Entry(i)` ("this
    /// function's own i-th argument") stays visible.  Argument-forwarding wrappers are recognised
    /// from these.
    pub raw_calls: BTreeMap<usize, [Val; 5]>,
    /// Stores to places this function can name: place, stored value, size in bytes.
    pub place_stores: BTreeMap<usize, (Place, Val, u8)>,
    /// Natural loops: header and body.
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    /// At each call whose r1 is a stack address: the known 8-byte slots from there up.
    pub call_slots: BTreeMap<usize, BTreeMap<i64, Val>>,
    /// The arguments this function's own body compares: 8-byte loads at the same offsets through
    /// two of them, compared as jump or xor operands, at offsets i·8 with no gaps. Each of the two
    /// counts, with no pointer loads. Comparisons made through calls are added by
    /// `forwarding::comparators`.
    pub compares_args: ComparedArgs,
}

impl FnSnapshots {
    /// How many loops contain instruction `idx`: its loop nesting depth.
    pub fn loops_around(&self, idx: usize) -> usize {
        self.loops
            .values()
            .filter(|body| body.contains(&idx))
            .count()
    }

    /// What the 8-byte stack slot at `place` holds just before call `site`, if known there.
    pub fn slot_at_call(&self, site: usize, place: Place) -> Option<Val> {
        match place {
            Place::Frame(k) => self.call_slots.get(&site)?.get(&k).cloned(),
            Place::Arg(..) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    pub addr: Option<ConstSet>,
    pub value: Option<ConstSet>,
    pub size: u8,
}

const OP_XOR64_IMM: u8 = 0xa7;
const OP_XOR64_REG: u8 = 0xaf;

/// Size in bytes of a plain load from memory (LDX, BPF_MEM mode), or None.  0x61 w, 0x69 h, 0x71 b,
/// 0x79 dw.
fn load_size(opc: u8) -> Option<u8> {
    match opc {
        0x61 => Some(4),
        0x69 => Some(2),
        0x71 => Some(1),
        0x79 => Some(8),
        _ => None,
    }
}

/// Size in bytes of a plain store (BPF_MEM mode), or None for any other opcode.  ST (immediate
/// value): 0x62 w, 0x6a h, 0x72 b, 0x7a dw; STX (register value): 0x63, 0x6b, 0x73, 0x7b. Atomic
/// and other modes are not stores here.
fn store_size(opc: u8) -> Option<u8> {
    match opc {
        0x62 | 0x63 => Some(4),
        0x6a | 0x6b => Some(2),
        0x72 | 0x73 => Some(1),
        0x7a | 0x7b => Some(8),
        _ => None,
    }
}

/// Record the values `raw` keeps for instruction `idx`, from the state `s` just before it executes.
fn record(code: &Code, calls: &Calls, idx: usize, st: &State, raw: &mut RawSnapshots) {
    let i = &code.instrs[idx];
    let s = &st.regs;
    let reg = |r: u8| s.get(r as usize).cloned().unwrap_or(Val::Unknown);
    let src_operand = || {
        if i.opc & 0x08 != 0 {
            reg(i.src)
        } else {
            consts(i64::from(i.imm))
        }
    };
    if calls.contains_key(&idx) {
        let args: [Val; 5] = std::array::from_fn(|i| reg(i as u8 + 1));
        // The known slots above each stack address passed: hash slices above r1, a key (such as an
        // ID built on the stack) above r2 to r5.
        let mut known = BTreeMap::new();
        for (i, v) in args.iter().enumerate() {
            if let Val::Stack(k) = *v {
                let window = if i == 0 { CALL_MEMORY } else { KEY_MEMORY };
                known.extend(st.slots.range(k..k + window).map(|(&k, v)| (k, v.clone())));
            }
        }
        // One level deeper: the key a recorded slot points to, for arguments passed as a pointer to
        // a pointer (`&&Pubkey`).
        let pointed: Vec<i64> = known
            .values()
            .filter_map(|v| match v {
                Val::Stack(k) => Some(*k),
                _ => None,
            })
            .collect();
        for k in pointed {
            known.extend(
                st.slots
                    .range(k..k + KEY_MEMORY)
                    .map(|(&k, v)| (k, v.clone())),
            );
        }
        if !known.is_empty() {
            raw.call_slots.insert(idx, known);
        }
        raw.calls.insert(idx, args);
    } else if i.opc == sbpf::OP_LDDW && i.len == 2 {
        raw.lddws.insert(idx, i.imm64);
    } else if sbpf::is_cond_jump(i.opc) {
        raw.jumps.insert(idx, [reg(i.dst), src_operand()]);
    } else if code.is_cond_jump(i.opc) {
        // 32-bit compares: not recorded, as the rules compare 64-bit values.
    } else if !code.model_alu {
        // Store and xor encodings differ in V2; record nothing rather than guess.
    } else if matches!(i.opc, OP_XOR64_IMM | OP_XOR64_REG) {
        raw.xors.insert(idx, [reg(i.dst), src_operand()]);
    } else if let Some(size) = store_size(i.opc) {
        let addr = offset(&reg(i.dst), i64::from(i.off));
        let value = if sbpf::stores_register(i.opc) {
            reg(i.src)
        } else {
            consts(i64::from(i.imm))
        };
        raw.stores.insert(idx, (addr, value, size));
    } else if load_size(i.opc).is_some() {
        raw.mem_loads
            .insert(idx, offset(&reg(i.src), i64::from(i.off)));
    }
}

pub fn analyze_function(code: &Code, calls: &Calls, entry: usize) -> FnInfo {
    let mut init = vec![Val::Unknown; 11];
    for (r, v) in init.iter_mut().enumerate().take(6).skip(1) {
        *v = Val::Entry(r as u8, 0);
    }
    init[10] = Val::Stack(0);
    let init = State {
        regs: init,
        slots: OrdMap::new(),
    };
    let mut state: FxHashMap<usize, State> = [(entry, init)].into_iter().collect();
    let mut succ = Vec::new();
    let mut work = BTreeSet::from([entry]);
    while let Some(idx) = work.pop_first() {
        let out = transfer(&code.instrs[idx], &state[&idx], code, calls.get(&idx));
        sbpf::successors(code, idx, &mut succ);
        for &n in &succ {
            match state.get_mut(&n) {
                None => {
                    state.insert(n, out.clone());
                    work.insert(n);
                }
                Some(cur) => {
                    if cur.join_into(&out) {
                        work.insert(n);
                    }
                }
            }
        }
    }
    let mut info = FnInfo {
        reached: BTreeSet::new(),
        loops: BTreeMap::new(),
        call_args: Vec::new(),
        syscall_r1: HashMap::new(),
        raw: Default::default(),
    };
    for (&idx, s) in &state {
        info.reached.insert(idx);
        record(code, calls, idx, s, &mut info.raw);
        match calls.get(&idx) {
            Some(Call::Syscall { .. }) => {
                info.syscall_r1.insert(idx, s.regs[1].clone());
            }
            Some(Call::Internal(t)) => info.call_args.push((idx, *t, s.regs[1..=5].to_vec())),
            _ => {}
        }
    }
    info.loops = loops::natural_loops(code, entry, &info.reached);
    info
}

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
}

/// Unknown entry values are None; Some(set) is the union so far.
type EntryVals = Vec<Option<ConstSet>>; // index = register 0..=5

fn resolve(v: &Val, ev: &EntryVals) -> Option<ConstSet> {
    match v {
        Val::Consts(s) => Some(s.clone()),
        Val::Entry(i, 0) => ev.get(*i as usize).cloned().flatten(),
        // An argument plus an offset could resolve to the callers' constants plus the offset.
        // Left unresolved for now, so that existing results do not change.
        Val::Entry(_, _) => None,
        // A stack address is not a constant: it depends on where the frame is.
        Val::Stack(_) | Val::Loaded(_) | Val::Unknown => None,
    }
}

fn merge(a: &Option<ConstSet>, b: &Option<ConstSet>) -> Option<ConstSet> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let u: ConstSet = x | y;
            (u.len() <= MAX_SET).then_some(u)
        }
        _ => None,
    }
}

pub fn analyze_range(code: &Code, calls: &Calls, roots: &BTreeSet<usize>) -> RangeResult {
    let mut entries = roots.clone();
    entries.extend(calls.values().filter_map(|c| match c {
        Call::Internal(t) => Some(*t),
        _ => None,
    }));
    let fns: BTreeMap<usize, FnInfo> = entries
        .par_iter()
        .map(|&e| (e, analyze_function(code, calls, e)))
        .collect();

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
                    vec![None; 6]
                } else {
                    vec![Some(ConstSet::new()); 6]
                },
            )
        })
        .collect();
    loop {
        let mut updates: Vec<(usize, usize, Option<ConstSet>)> = Vec::new();
        for (f, info) in &fns {
            for (_, callee, args) in &info.call_args {
                if roots.contains(callee) {
                    continue;
                }
                for r in 1..=5 {
                    updates.push((*callee, r, resolve(&args[r - 1], &ev[f])));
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

    let mut out = RangeResult {
        functions: fns.len(),
        ..Default::default()
    };
    // Snapshots of reachable functions, with parameters resolved through the values their callers
    // pass. An empty set (no caller contributes) is unknown.
    let res = |v: &Val, e: &EntryVals| resolve(v, e).filter(|s| !s.is_empty());
    for f in &reachable_fns {
        let (raw, e) = (&fns[f].raw, &ev[f]);
        let snap = FnSnapshots {
            calls: raw
                .calls
                .iter()
                .map(|(&k, [v, w, x, y, z])| {
                    (k, [res(v, e), res(w, e), res(x, e), res(y, e), res(z, e)])
                })
                .collect(),
            jumps: raw
                .jumps
                .iter()
                .map(|(&k, [a, b])| (k, [res(a, e), res(b, e)]))
                .collect(),
            xors: raw
                .xors
                .iter()
                .map(|(&k, [a, b])| (k, [res(a, e), res(b, e)]))
                .collect(),
            stores: raw
                .stores
                .iter()
                .map(|(&k, (a, v, size))| {
                    (
                        k,
                        Store {
                            addr: res(a, e),
                            value: res(v, e),
                            size: *size,
                        },
                    )
                })
                .collect(),
            lddws: raw.lddws.clone(),
            mem_loads: raw.mem_loads.iter().map(|(&k, a)| (k, res(a, e))).collect(),
            raw_calls: raw.calls.clone(),
            place_stores: raw
                .stores
                .iter()
                .filter_map(|(&k, (addr, value, size))| {
                    addr.place().map(|p| (k, (p, value.clone(), *size)))
                })
                .collect(),
            loops: fns[f].loops.clone(),
            call_slots: raw.call_slots.clone(),
            compares_args: forwarding::compared_args(raw),
        };
        out.snapshots.insert(*f, snap);
    }
    for (&idx, call) in calls {
        match call {
            Call::Syscall { name, via_reloc } => {
                let mut selectors: Option<ConstSet> = Some(ConstSet::new());
                let (mut attributed, mut reachable) = (false, false);
                for (f, info) in &fns {
                    if let Some(v) = info.syscall_r1.get(&idx) {
                        attributed = true;
                        reachable |= reachable_fns.contains(f);
                        selectors = merge(&selectors, &resolve(v, &ev[f]));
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

/// All pairwise sums of two constant sets, or a stack address or an argument plus one
/// constant; otherwise unknown, including when the result would exceed `MAX_SET`.
fn add_sets(a: &Val, b: &Val) -> Val {
    match (a, b) {
        (base @ (Val::Stack(_) | Val::Entry(..)), Val::Consts(c))
        | (Val::Consts(c), base @ (Val::Stack(_) | Val::Entry(..)))
            if c.len() == 1 =>
        {
            c.first().map_or(Val::Unknown, |&d| offset(base, d))
        }
        (Val::Consts(x), Val::Consts(y)) if x.len() * y.len() <= MAX_SET => Val::Consts(
            x.iter()
                .flat_map(|&p| y.iter().map(move |&q| p.wrapping_add(q)))
                .collect(),
        ),
        _ => Val::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forwarding::{ComparedArg, Len};
    use crate::sbpf::{Code, RelocCalls, classify_calls};
    use crate::syscalls::{hash_table, syscall_hash};

    const CURVE: &str = "sol_curve_group_op";

    fn instr(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = (src << 4) | (dst & 0x0f);
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }
    fn mov(dst: u8, imm: i32) -> [u8; 8] {
        instr(sbpf::OP_MOV64_IMM, dst, 0, 0, imm)
    }
    fn syscall(name: &str) -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 0, 0, syscall_hash(name) as i32)
    }
    /// Internal call (src = 1) from `slot` to `target`.
    fn call_to(slot: usize, target: usize) -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 1, 0, target as i32 - slot as i32 - 1)
    }
    fn exit() -> [u8; 8] {
        instr(sbpf::OP_EXIT, 0, 0, 0, 0)
    }

    fn run(prog: &[[u8; 8]], root_slots: &[usize]) -> RangeResult {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let roots = root_slots
            .iter()
            .map(|s| code.idx_at_slot(*s as i64).unwrap())
            .collect();
        analyze_range(&code, &calls, &roots)
    }

    fn selectors_of(r: &RangeResult) -> Vec<Option<Vec<i64>>> {
        r.sites
            .iter()
            .filter(|s| s.name == CURVE)
            .map(|s| s.selectors.as_ref().map(|x| x.iter().copied().collect()))
            .collect()
    }

    #[test]
    fn straight_line_constant() {
        let r = run(&[mov(1, 1), mov(2, 7), syscall(CURVE), exit()], &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![1])]);
        assert!(r.sites.iter().all(|s| s.reachable));
    }

    #[test]
    fn branch_merges_both_constants() {
        // 0: if r2 == 0 goto 3; 1: r1 = 1; 2: goto 4; 3: r1 = 0; 4: call curve
        // The last mov in file order is r1 = 0; the old linear sweep reported
        // only {0}. Both paths must be reported.
        let prog = [
            instr(0x15, 2, 0, 2, 0), // jeq r2, 0: target 0 + 1 + 2 = 3
            mov(1, 1),
            instr(sbpf::OP_JA, 0, 0, 1, 0), // target 2 + 1 + 1 = 4
            mov(1, 0),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
    }

    #[test]
    fn value_from_unknown_source_is_unknown() {
        // r1 loaded from memory (ldxdw r1, [r2+0]) -> unknown, not the earlier mov
        let prog = [mov(1, 1), instr(0x79, 1, 2, 0, 0), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn selector_through_non_inlined_wrapper() {
        // root: r1 = 1; call W; r1 = 0; call W; exit
        // W (slot 5): call curve(r1); exit
        let prog = [
            mov(1, 1),
            call_to(1, 5),
            mov(1, 0),
            call_to(3, 5),
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![Some(vec![0, 1])]);
        assert!(r.sites[0].reachable);
    }

    #[test]
    fn wrapper_that_is_also_a_root_is_unknown() {
        // Same as above, but W is exported (a root): external callers may pass anything.
        let prog = [
            mov(1, 1),
            call_to(1, 5),
            mov(1, 0),
            call_to(3, 5),
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let r = run(&prog, &[0, 5]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn calls_clobber_argument_registers() {
        // r1 = 1; call sol_log_ (clobbers r1); call curve -> unknown
        let prog = [mov(1, 1), syscall("sol_log_"), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        assert_eq!(selectors_of(&r), vec![None]);
    }

    #[test]
    fn unreachable_site_is_flagged() {
        // root exits immediately; the curve call after it is never reached
        let prog = [mov(0, 0), exit(), mov(1, 1), syscall(CURVE), exit()];
        let r = run(&prog, &[0]);
        let site = r.sites.iter().find(|s| s.name == CURVE).unwrap();
        assert!(!site.reachable);
        assert_eq!(site.selectors, None);
    }

    #[test]
    fn lddw_is_two_slots_and_jump_targets_count_them() {
        // slots 0-1: lddw r3, X; 2: if r2 == 0 goto 4; 3: r1 = 1; 4: r1 = 2; 5: call curve
        let mut lddw = Vec::new();
        lddw.extend_from_slice(&instr(sbpf::OP_LDDW, 3, 0, 0, 5));
        lddw.extend_from_slice(&[0u8; 8]);
        let mut text = lddw;
        for i in [
            instr(0x15, 2, 0, 1, 0),
            mov(1, 1),
            mov(1, 2),
            syscall(CURVE),
            exit(),
        ] {
            text.extend_from_slice(&i);
        }
        let code = Code::decode(&text, 0, 0);
        assert_eq!(code.instrs.len(), 6);
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &BTreeSet::from([0]));
        // jump from slot 2 skips slot 3 and lands on slot 4 (r1 = 2): both paths give 2
        assert_eq!(selectors_of(&r), vec![Some(vec![2])]);
    }

    #[test]
    fn unknown_hash_and_indirect_calls_are_counted() {
        let prog = [
            instr(
                sbpf::OP_CALL,
                0,
                0,
                0,
                syscall_hash("sol_future_syscall") as i32,
            ),
            instr(sbpf::OP_CALLX, 0, 2, 0, 0),
            exit(),
        ];
        let r = run(&prog, &[0]);
        assert_eq!(r.unresolved.len(), 1);
        assert_eq!(r.indirect_calls, 1);
    }

    /// `lddw dst, v` as its two slots.
    fn lddw(dst: u8, v: i64) -> [[u8; 8]; 2] {
        let mut hi = [0u8; 8];
        hi[4..8].copy_from_slice(&((v >> 32) as i32).to_le_bytes());
        [instr(sbpf::OP_LDDW, dst, 0, 0, v as i32), hi]
    }

    /// r1 at a curve call appended after `prog`, with add/sub modelled or not.
    fn r1_with(prog: &[[u8; 8]], model_alu: bool) -> Option<Vec<i64>> {
        let mut text: Vec<u8> = prog.concat();
        text.extend_from_slice(&syscall(CURVE));
        text.extend_from_slice(&exit());
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = model_alu;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let r = analyze_range(&code, &calls, &BTreeSet::from([0]));
        r.sites[0]
            .selectors
            .as_ref()
            .map(|s| s.iter().copied().collect())
    }

    /// A typical synthetic address (section 4, offset 0x100): above 32 bits.
    const X: i64 = 0x4_0000_0100;

    #[test]
    fn add_immediate_to_constant() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
        assert_eq!(r1_with(&prog, true), Some(vec![X + 0x20]));
    }

    #[test]
    fn add_immediate_is_sign_extended() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8)];
        assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
    }

    #[test]
    fn sub_immediate_only_where_modelled() {
        let [a, b] = lddw(1, X);
        let prog = [a, b, instr(sbpf::OP_SUB64_IMM, 1, 0, 0, 8)];
        assert_eq!(r1_with(&prog, true), Some(vec![X - 8]));
        assert_eq!(r1_with(&prog, false), None);
    }

    #[test]
    fn add_register_gives_pairwise_sums() {
        // r3 is 0 or 32 depending on a branch; then r1 = X + r3.
        let [a, b] = lddw(1, X);
        let prog = [
            a, // slots 0-1: lddw r1, X
            b,
            instr(0x15, 2, 0, 2, 0),        // slot 2: if r2 == 0 goto 5
            mov(3, 32),                     // slot 3
            instr(sbpf::OP_JA, 0, 0, 1, 0), // slot 4: goto 6
            mov(3, 0),                      // slot 5
            instr(sbpf::OP_ADD64_REG, 1, 3, 0, 0), // slot 6: r1 += r3
        ];
        assert_eq!(r1_with(&prog, true), Some(vec![X, X + 32]));
    }

    #[test]
    fn add_to_parameter_is_unknown() {
        // r1 on entry is a parameter of the root function (Entry(1)), not a constant.
        let prog = [instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20)];
        assert_eq!(r1_with(&prog, true), None);
    }

    #[test]
    fn sbpf_versions_with_v0_alu_semantics() {
        for v in [0, 1, 3, 4] {
            assert!(sbpf::models_alu(v), "e_flags {v}");
        }
        for v in [2, 5, 0x20] {
            assert!(!sbpf::models_alu(v), "e_flags {v}");
        }
    }

    #[test]
    fn sbpf_versions_with_32_bit_jumps() {
        let with: Vec<u32> = (0..6).filter(|&v| sbpf::has_jmp32(v)).collect();
        assert_eq!(with, [3, 4]);
    }

    /// r1 at the call in a program that reaches it only through a 32-bit jump.
    fn r1_behind_jmp32(jmp32: bool) -> Option<Val> {
        let prog = [
            mov(1, 7),
            instr(0x56, 1, 0, 1, 0), // if w1 != 0 goto 3
            exit(),
            syscall(CURVE),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        code.jmp32 = jmp32;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, 0);
        info.raw.calls.get(&3).map(|regs| regs[0].clone())
    }

    #[test]
    fn jumps_32_bit_are_followed_where_the_version_has_them() {
        assert_eq!(r1_behind_jmp32(true), Some(consts(7)));
        assert_eq!(r1_behind_jmp32(false), None);
    }

    const MEMCMP: &str = "sol_memcmp_";

    /// Analyse `prog` with roots at `root_slots`.
    fn snaps(prog: &[[u8; 8]], root_slots: &[usize], model_alu: bool) -> (Code, RangeResult) {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = model_alu;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let roots = root_slots
            .iter()
            .map(|s| code.idx_at_slot(*s as i64).unwrap())
            .collect();
        let r = analyze_range(&code, &calls, &roots);
        (code, r)
    }

    fn set(v: &[i64]) -> Option<ConstSet> {
        Some(v.iter().copied().collect())
    }

    fn at_slot(code: &Code, slot: usize) -> usize {
        code.idx_at_slot(slot as i64).unwrap()
    }

    #[test]
    fn call_records_r1_to_r3() {
        let [a, b] = lddw(2, X);
        // slots 0-1: lddw r2, X; 2: r3 = 32; 3: call sol_memcmp_; 4: exit
        let prog = [a, b, mov(3, 32), syscall(MEMCMP), exit()];
        let (code, r) = snaps(&prog, &[0], true);
        let calls = &r.snapshots[&0].calls;
        // r1 is a parameter of the exported root, so unknown.
        assert_eq!(
            calls[&at_slot(&code, 3)],
            [None, set(&[X]), set(&[32]), None, None]
        );
    }

    #[test]
    fn parameter_resolved_through_caller() {
        // root: lddw r1, X; call W; exit.  W (slot 4): r3 = 32; call sol_memcmp_; exit
        let [a, b] = lddw(1, X);
        let prog = [
            a,
            b,
            call_to(2, 4),
            exit(),
            mov(3, 32),
            syscall(MEMCMP),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 4)];
        assert_eq!(w.calls[&at_slot(&code, 5)][0], set(&[X]));
    }

    #[test]
    fn conditional_jump_operands_immediate_and_register() {
        let [a, b] = lddw(2, X);
        // 0: if r1 == 7 goto 1; 1-2: lddw r2, X; 3: if r1 != r2 goto 4; 4: exit
        let prog = [
            instr(0x15, 1, 0, 0, 7),
            a,
            b,
            instr(0x5d, 1, 2, 0, 0),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let jumps = &r.snapshots[&0].jumps;
        assert_eq!(jumps[&at_slot(&code, 0)], [None, set(&[7])]);
        assert_eq!(jumps[&at_slot(&code, 3)], [None, set(&[X])]);
    }

    #[test]
    fn xor_operands() {
        let [a, b] = lddw(2, X);
        // 0-1: lddw r2, X; 2: r1 ^= r2; 3: exit
        let prog = [a, b, instr(OP_XOR64_REG, 1, 2, 0, 0), exit()];
        let (code, r) = snaps(&prog, &[0], true);
        assert_eq!(r.snapshots[&0].xors[&at_slot(&code, 2)], [None, set(&[X])]);
    }

    #[test]
    fn stores_record_address_value_and_size() {
        let [a, b] = lddw(1, X);
        // 0-1: lddw r1, X; 2: r2 = 5; 3: *(u64 *)(r1 + 8) = r2; 4: *(u32 *)(r1 + 0) = 9; 5: exit
        let prog = [
            a,
            b,
            mov(2, 5),
            instr(0x7b, 1, 2, 8, 0),
            instr(0x62, 1, 0, 0, 9),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let stores = &r.snapshots[&0].stores;
        assert_eq!(
            stores[&at_slot(&code, 3)],
            Store {
                addr: set(&[X + 8]),
                value: set(&[5]),
                size: 8
            }
        );
        assert_eq!(
            stores[&at_slot(&code, 4)],
            Store {
                addr: set(&[X]),
                value: set(&[9]),
                size: 4
            }
        );
    }

    #[test]
    fn stores_and_xors_not_recorded_where_encodings_differ() {
        let [a, b] = lddw(1, X);
        let prog = [
            a,
            b,
            instr(0x7b, 1, 2, 8, 0),
            instr(OP_XOR64_REG, 1, 2, 0, 0),
            instr(0x15, 1, 0, 0, 7),
            exit(),
        ];
        let (_, r) = snaps(&prog, &[0], false);
        let s = &r.snapshots[&0];
        assert!(s.stores.is_empty() && s.xors.is_empty());
        assert_eq!(s.jumps.len(), 1, "jumps are still recorded");
    }

    #[test]
    fn unreachable_function_has_no_snapshots() {
        // root exits at once; slots 2-4 are never reached
        let prog = [mov(0, 0), exit(), mov(3, 32), syscall(MEMCMP), exit()];
        let (_, r) = snaps(&prog, &[0], true);
        assert_eq!(r.snapshots.keys().copied().collect::<Vec<_>>(), vec![0]);
        assert!(r.snapshots[&0].calls.is_empty());
    }

    // --- lddw values, load addresses, unresolved call arguments ---

    #[test]
    fn lddw_values_and_load_addresses() {
        let [a, b] = lddw(1, X);
        // 0-1: lddw r1, X; 2: r1 += 0x20; 3: r2 = *(u64 *)(r1 + 8); 4: exit
        let prog = [
            a,
            b,
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, 0x20),
            instr(0x79, 2, 1, 8, 0),
            exit(),
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let s = &r.snapshots[&0];
        assert_eq!(s.lddws, BTreeMap::from([(at_slot(&code, 0), X)]));
        assert_eq!(s.mem_loads[&at_slot(&code, 3)], set(&[X + 0x28]));
    }

    #[test]
    fn raw_call_arguments_keep_entry_values() {
        // W (slot 4) forwards its own r1..r3 to sol_memcmp_ after saving r2 in r8
        // and putting it back, as the toolchain's memcmp does.
        // root: lddw r2, X; r3 = 32; call W; exit
        let [a, b] = lddw(2, X);
        let prog = [
            a,
            b,                                     // slots 0-1
            mov(3, 32),                            // 2
            call_to(3, 5),                         // 3
            exit(),                                // 4
            instr(sbpf::OP_MOV64_REG, 8, 2, 0, 0), // 5: r8 = r2
            mov(2, 0),                             // 6: r2 clobbered
            instr(sbpf::OP_MOV64_REG, 2, 8, 0, 0), // 7: r2 = r8
            syscall(MEMCMP),                       // 8
            exit(),                                // 9
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 5)];
        assert_eq!(
            w.raw_calls[&at_slot(&code, 8)],
            [
                Val::Entry(1, 0),
                Val::Entry(2, 0),
                Val::Entry(3, 0),
                Val::Entry(4, 0),
                Val::Entry(5, 0)
            ]
        );
        // Resolved through the caller, r2 and r3 are the constants it passed.
        assert_eq!(w.calls[&at_slot(&code, 8)][1..3], [set(&[X]), set(&[32])]);
        // The caller's own call to W carries the values the rules read.
        let root = &r.snapshots[&0];
        assert_eq!(
            root.calls[&at_slot(&code, 3)][1..3],
            [set(&[X]), set(&[32])]
        );
    }

    #[test]
    fn rearranged_argument_is_not_an_entry_value() {
        // W changes r2 before the syscall: r2 = r2 + 8. No longer Entry(2).
        let prog = [
            call_to(0, 2),                         // 0: call W
            exit(),                                // 1
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, 8), // 2: r2 += 8
            syscall(MEMCMP),                       // 3
            exit(),                                // 4
        ];
        let (code, r) = snaps(&prog, &[0], true);
        let w = &r.snapshots[&at_slot(&code, 2)];
        assert_eq!(
            w.raw_calls[&at_slot(&code, 3)],
            [
                Val::Entry(1, 0),
                Val::Entry(2, 8),
                Val::Entry(3, 0),
                Val::Entry(4, 0),
                Val::Entry(5, 0)
            ]
        );
    }

    /// The raw value of `reg` (1 to 3) at the call that ends `prog`, analysed as one function.
    fn raw_before_last(prog: &[[u8; 8]], reg: usize) -> Val {
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, 0);
        let last = code.instrs.len() - 1;
        info.raw.calls[&last][reg - 1].clone()
    }

    #[test]
    fn frame_pointer_gives_stack_addresses() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            mov(4, 16),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_REG, 2, 4, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, 1), Val::Stack(-64));
        assert_eq!(raw_before_last(&prog, 2), Val::Stack(16));
    }

    #[test]
    fn moving_the_frame_pointer_moves_stack_addresses() {
        let prog = [
            instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
        ];
        assert_eq!(raw_before_last(&prog, 1), Val::Stack(-32));
    }

    #[test]
    fn unmodelled_frame_pointer_move_loses_stack_addresses() {
        let prog = [
            instr(sbpf::OP_ADD64_IMM, 10, 0, 0, -32),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
        ];
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = false;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, 0);
        assert_eq!(info.raw.calls[&2][0], Val::Unknown);
    }

    #[test]
    fn different_stack_addresses_join_to_unknown() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0), // 0
            instr(0x15, 2, 0, 1, 0),                // 1: if r2 == 0 goto 3
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -8), // 2
            syscall(CURVE),                         // 3
        ];
        assert_eq!(raw_before_last(&prog, 1), Val::Unknown);
    }

    #[test]
    fn stores_to_the_stack_record_stack_addresses() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -32),
            instr(0x7b, 10, 2, -48, 0), // stxdw [r10 - 48], r2
            exit(),
        ];
        let text: Vec<u8> = prog.concat();
        let mut code = Code::decode(&text, 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let info = analyze_function(&code, &calls, 0);
        assert_eq!(info.raw.stores[&2], (Val::Stack(-48), Val::Stack(-32), 8));
    }

    #[test]
    fn stack_addresses_are_not_constants() {
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            syscall(CURVE),
            exit(),
        ];
        assert_eq!(selectors_of(&run(&prog, &[0])), vec![None]);
    }

    #[test]
    fn values_loaded_from_places_are_stored_as_loaded() {
        let prog = [
            instr(0x71, 1, 10, -72, 0), // r1 = *(u8 *)(r10 - 72): the frame
            instr(0x73, 10, 1, -15, 0), // *(u8 *)(r10 - 15) = r1
            instr(0x71, 2, 3, 4, 0),    // r2 = *(u8 *)(r3 + 4): memory an argument points to
            instr(0x73, 10, 2, -14, 0), // *(u8 *)(r10 - 14) = r2
            instr(0x71, 4, 0, 0, 0),    // r4 = *(u8 *)(r0 + 0): r0 is unknown on entry
            instr(0x73, 10, 4, -13, 0), // *(u8 *)(r10 - 13) = r4
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let stores = analyze_function(&code, &calls, 0).raw.stores;
        assert_eq!(
            stores[&1],
            (Val::Stack(-15), Val::Loaded(Place::Frame(-72)), 1)
        );
        assert_eq!(
            stores[&3],
            (Val::Stack(-14), Val::Loaded(Place::Arg(3, 4)), 1)
        );
        assert_eq!(stores[&5], (Val::Stack(-13), Val::Unknown, 1));
    }

    #[test]
    fn stores_take_register_or_immediate_by_class() {
        let prog = [
            mov(1, 7),
            instr(0x63, 10, 1, -8, 0),  // stxw [r10 - 8], r1
            instr(0x73, 10, 1, -9, 0),  // stxb [r10 - 9], r1
            instr(0x6a, 10, 0, -12, 5), // sth  [r10 - 12], 5
            instr(0x7a, 10, 0, -24, 6), // stdw [r10 - 24], 6
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let stores = analyze_function(&code, &calls, 0).raw.stores;
        let values: Vec<Val> = (1..=4).map(|i| stores[&i].1.clone()).collect();
        assert_eq!(values, [consts(7), consts(7), consts(5), consts(6)]);
    }

    /// r1..r3 at the call that ends `prog`, and the stack slots recorded there.
    fn at_last_call(prog: &[[u8; 8]]) -> ([Val; 5], BTreeMap<i64, Val>) {
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let raw = analyze_function(&code, &calls, 0).raw;
        let last = code.instrs.len() - 1;
        let slots = raw.call_slots.get(&last).cloned().unwrap_or_default();
        (raw.calls[&last].clone(), slots)
    }

    const STXDW: u8 = 0x7b;
    const LDXDW: u8 = 0x79;

    #[test]
    fn slots_behind_a_recorded_pointer_are_recorded() {
        // *(r10 - 64) = 7; *(r10 - 8) = r10 - 64; r2 = r10 - 8; call: r2 is a pointer to a
        // pointer, and the slot it reaches is recorded too.
        let (regs, slots) = at_last_call(&[
            mov(1, 7),
            instr(STXDW, 10, 1, -64, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            instr(STXDW, 10, 1, -8, 0),
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -8),
            mov(1, 0),
            syscall(CURVE),
        ]);
        assert_eq!(regs[1], Val::Stack(-8));
        assert_eq!(slots[&-8], Val::Stack(-64));
        assert_eq!(slots[&-64], consts(7));
    }

    #[test]
    fn a_spilled_register_reloads_as_its_value() {
        let (regs, _) = at_last_call(&[
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -64),
            instr(STXDW, 10, 1, -8, 0), // spill r1 = r10 - 64
            mov(1, 0),
            instr(LDXDW, 2, 10, -8, 0), // reload into r2
            syscall(CURVE),
        ]);
        assert_eq!(regs[1], Val::Stack(-64));
    }

    #[test]
    fn a_narrower_store_forgets_the_slot_it_overlaps() {
        let (regs, _) = at_last_call(&[
            mov(1, 7),
            instr(STXDW, 10, 1, -8, 0),
            instr(0x72, 10, 0, -5, 9), // stb [r10 - 5], 9: inside the slot at -8
            instr(LDXDW, 2, 10, -8, 0),
            syscall(CURVE),
        ]);
        assert_eq!(regs[1], Val::Loaded(Place::Frame(-8)));
    }

    #[test]
    fn a_slot_known_on_one_path_only_is_not_known_after_they_meet() {
        let (regs, _) = at_last_call(&[
            mov(1, 7),                  // 0
            instr(0x15, 3, 0, 1, 0),    // 1: if r3 == 0 goto 3
            instr(STXDW, 10, 1, -8, 0), // 2
            instr(LDXDW, 2, 10, -8, 0), // 3
            syscall(CURVE),             // 4
        ]);
        assert_eq!(regs[1], Val::Loaded(Place::Frame(-8)));
    }

    #[test]
    fn a_hash_forgets_only_its_output() {
        // Slots at -64 and -24, then sol_sha256 writing 32 bytes at r10 - 40: the slot at -24 is
        // inside the output, the one at -64 is not.
        let prog = [
            mov(1, 7),
            instr(STXDW, 10, 1, -64, 0),
            instr(STXDW, 10, 1, -24, 0),
            instr(sbpf::OP_MOV64_REG, 3, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 3, 0, 0, -40),
            syscall("sol_sha256"),
            instr(LDXDW, 1, 10, -64, 0),
            instr(LDXDW, 2, 10, -24, 0),
            syscall(CURVE),
        ];
        let (regs, _) = at_last_call(&prog);
        assert_eq!(regs[0], consts(7));
        assert_eq!(regs[1], Val::Loaded(Place::Frame(-24)));
    }

    #[test]
    fn an_internal_call_forgets_the_stack_it_is_passed() {
        // r1 = r10 - 32 is passed: the slot at -16 (above it) may be written, the one at -48
        // (below it) may not.
        let prog = [
            mov(2, 7),
            instr(STXDW, 10, 2, -48, 0),
            instr(STXDW, 10, 2, -16, 0),
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            call_to(5, 9),
            instr(LDXDW, 1, 10, -48, 0),
            instr(LDXDW, 2, 10, -16, 0),
            syscall(CURVE),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let raw = analyze_function(&code, &calls, 0).raw;
        assert_eq!(
            raw.calls[&8][..2],
            [consts(7), Val::Loaded(Place::Frame(-16))]
        );
    }

    #[test]
    fn a_call_records_the_slots_above_its_r1() {
        let (_, slots) = at_last_call(&[
            instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -64),
            instr(STXDW, 10, 2, -32, 0), // a slice's address
            instr(0x7a, 10, 0, -24, 32), // stdw [r10 - 24], 32: its length
            instr(0x7a, 10, 0, -72, 5),  // below r1: not recorded
            instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0),
            instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -32),
            syscall("sol_sha256"),
        ]);
        assert_eq!(slots, [(-32, Val::Stack(-64)), (-24, consts(32))].into());
    }

    /// A state with `regs` set (register, value), the rest unknown, and `slots` known.
    fn state(regs: &[(usize, Val)], slots: &[(i64, Val)]) -> State {
        let mut r = vec![Val::Unknown; 11];
        for (i, v) in regs {
            r[*i] = v.clone();
        }
        State {
            regs: r,
            slots: slots.iter().cloned().collect(),
        }
    }

    fn consts_of(values: &[i64]) -> Val {
        Val::Consts(values.iter().copied().collect())
    }

    #[test]
    fn joining_a_state_that_shares_everything_changes_nothing() {
        let mut cur = state(
            &[(1, consts(7))],
            &[(-8, consts(1)), (-16, Val::Stack(-64))],
        );
        let new = State {
            regs: cur.regs.clone(),
            slots: cur.slots.clone(),
        };
        assert!(!cur.join_into(&new));
    }

    #[test]
    fn equal_slots_in_separate_maps_change_nothing() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.join_into(&new));
        assert_eq!(cur.slots.len(), 2);
    }

    #[test]
    fn registers_are_joined() {
        let mut cur = state(&[(1, consts(1)), (2, Val::Stack(-8))], &[]);
        let new = state(&[(1, consts(2)), (2, Val::Stack(-16))], &[]);
        assert!(cur.join_into(&new));
        assert_eq!(cur.regs[1], consts_of(&[1, 2]));
        assert_eq!(cur.regs[2], Val::Unknown);
    }

    #[test]
    fn a_slot_known_on_this_path_only_is_dropped() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        let new = state(&[], &[(-8, consts(1))]);
        assert!(cur.join_into(&new));
        assert_eq!(cur.slots, state(&[], &[(-8, consts(1))]).slots);
    }

    #[test]
    fn a_slot_known_on_the_other_path_only_is_not_added() {
        let mut cur = state(&[], &[(-8, consts(1))]);
        let new = state(&[], &[(-8, consts(1)), (-16, consts(2))]);
        assert!(!cur.join_into(&new));
        assert_eq!(cur.slots, state(&[], &[(-8, consts(1))]).slots);
    }

    #[test]
    fn differing_slots_are_joined_or_dropped() {
        let mut cur = state(&[], &[(-8, consts(1)), (-16, Val::Stack(-64))]);
        let new = state(&[], &[(-8, consts(2)), (-16, Val::Stack(-72))]);
        assert!(cur.join_into(&new));
        // Constants join into a set; two different addresses join to unknown, so that slot goes.
        assert_eq!(cur.slots, state(&[], &[(-8, consts_of(&[1, 2]))]).slots);
    }

    #[test]
    fn joining_the_same_state_again_changes_nothing() {
        // After the first join, the slot holds {1, 2} and the register {3, 4}: joining the same
        // incoming state again leaves both as they are, so the fixpoint loop can stop.
        let mut cur = state(&[(1, consts(3))], &[(-8, consts(1))]);
        let new = state(&[(1, consts(4))], &[(-8, consts(2))]);
        assert!(cur.join_into(&new));
        assert!(!cur.join_into(&new));
        assert_eq!(cur.regs[1], consts_of(&[3, 4]));
        assert_eq!(cur.slots, state(&[], &[(-8, consts_of(&[1, 2]))]).slots);
    }

    /// The arguments compared in a one-function program.
    fn compares(prog: &[[u8; 8]]) -> ComparedArgs {
        let (_, r) = snaps(prog, &[0], true);
        r.snapshots[&0].compares_args.clone()
    }

    #[test]
    fn xored_pairs_are_a_comparison() {
        // r3 = *r1 ^ *r2; r4 = *(r1 + 8) ^ *(r2 + 8); r3 |= r4; if r3 != 0 goto exit
        let prog = [
            instr(LDXDW, 3, 1, 0, 0),
            instr(LDXDW, 4, 2, 0, 0),
            instr(OP_XOR64_REG, 3, 4, 0, 0),
            instr(LDXDW, 4, 1, 8, 0),
            instr(LDXDW, 5, 2, 8, 0),
            instr(OP_XOR64_REG, 4, 5, 0, 0),
            instr(0x4f, 3, 4, 0, 0),
            instr(0x55, 3, 0, 0, 0),
            exit(),
        ];
        assert_eq!(
            compares(&prog),
            [1, 2]
                .map(|reg| ComparedArg {
                    reg,
                    derefs: 0,
                    len: Len::Fixed(16)
                })
                .into()
        );
    }
}
