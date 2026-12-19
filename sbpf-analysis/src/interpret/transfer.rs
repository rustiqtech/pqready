//! What an instruction does to a state (`transfer`): arithmetic, loads and stores, and calls,
//! through the callee's effects (`called`); and what each edge out of a conditional jump says
//! (`refined`).

use crate::{
    domain::{
        facts::{Comparison, Fact, of_and, of_comparison},
        frame::Slot,
        memory::{ArgMemory, CallerMemory, Len, Memory, Pointer, follow},
        pointers::{Pointers, Step},
        runs::{Held, Overwrite, Run, Runs, forget_bytes, held_by, insert_run, overwrite},
        store::{Contents, PartialStore, Word},
        symbolic::{Affine, Base, Block, Def, Ident, Loc, Sym, Term},
        value::{Equalities, Value, added, names_one, offset_in},
    },
    effects::{
        Effects, MayEffect,
        returns::{Outcome, ResultAt, Returns},
    },
    interpret::state::{PerState, State, forget_from},
    lattice::{const_set::ConstSet, offset::Offset, wrapped::Wrapped},
    program::{
        code::{Call, Code},
        regions::ReadOnly,
    },
    sbpf::{
        self, Instr, OP_AND64_IMM, OP_AND64_REG, OP_LSH64_IMM, OP_MUL64_IMM, OP_OR64_REG,
        OP_RSH64_IMM, OP_SUB64_REG, OP_XOR64_IMM, OP_XOR64_REG, load_size,
        registers::{R0, R10, Reg},
        store_size,
    },
    semantics::Semantics,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Forget what a call may write, from its callee's `effects` (see `MayEffect::written`) with what it
/// is given in `st`: the frame slots in the memory written, and what the runs say there
/// (`forget_bytes`), as a store there does. A callee has its own frame, so it reaches the caller's
/// only through what it is given, from there up. Memory written behind pointers is where the
/// caller's own frame and memory lead (`caller_address`); where they do not lead anywhere known, or
/// where the callee may write memory not told apart, everything from each frame address it is
/// given, and every run. Through an address at offsets with no lower bound, everything from where
/// it points. A write through an address neither in the frame nor in memory reached from a register
/// may be into any argument's memory, as may a write outside the stack, which reaches no frame; one
/// into a block the caller was handed, only what such a block may be
/// (`State::forget_fresh_write`). The allocator's cursor is forgotten at every call: the callee may
/// allocate.
pub(super) fn call_forgets(out: &mut State, effects: &Effects, st: &State) {
    out.cursor = None;
    let written = || effects.may().filter_map(MayEffect::written);
    let address = |m: &ArgMemory| caller_address(st, m.reg, m.pointers, 0);
    let anywhere = |m: &Memory| match m {
        Memory::Arg(m) => !m.pointers.is_none() && address(m).is_none(),
        Memory::OffStack => false,
        Memory::Unknown => true,
    };
    if written().any(|m| anywhere(&m)) {
        for r in Reg::inputs() {
            if let Some(a) = st.regs[r].address().filter(|a| a.base == Base::Frame) {
                forget_from(&mut out.frame, offset_in(a, &st.zone), None);
            }
        }
        out.forget_anywhere();
        return;
    }
    for m in written() {
        let Memory::Arg(m) = m else {
            out.forget_anywhere();
            continue;
        };
        let len = match m.len {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => st.regs[r]
                .consts
                .as_ref()
                .filter(|c| c.len() == 1)
                .and_then(|c| c.first().copied()),
            Len::Unbounded => None,
        }
        .filter(|&n| n >= 0);
        let offset = match m.offset.lo() {
            Some(_) => m.offset,
            None => Offset::between(Some(0), m.offset.hi()).unwrap_or(m.offset),
        };
        match address(&m) {
            Some(a) if a.base == Base::Frame => {
                forget_from(&mut out.frame, offset_in(a, &st.zone) + offset, len);
            }
            Some(a) if matches!(a.base, Base::Arg { .. }) => {
                let bytes = (offset_in(a, &st.zone) + offset).bytes(len);
                forget_bytes(&mut out.store, &st.zone, a.base, bytes);
                overwrite(&mut out.overwritten, Overwrite::Through(a.base));
            }
            Some(a) if matches!(a.base, Base::Fresh(_)) => out.forget_fresh_write(),
            _ => out.forget_anywhere(),
        }
    }
}

/// The address a callee's argument memory starting at `offset` bytes on from where `reg` points,
/// through `pointers`, is in the caller's state `st` (`follow`): where the register points, then
/// each pointer read on the way, from the caller's frame or from memory it is given, as the
/// caller's state holds it; past a pointer it does not hold at a known offset of memory it is
/// given, that memory's path, the pointers left after it.
pub(super) fn caller_address(
    st: &State,
    reg: Reg,
    pointers: Pointers,
    offset: i64,
) -> Option<Affine> {
    let (held, left) = follow(st, reg, pointers)?;
    let at = held.address()?;
    let at = match at.base {
        _ if left.is_none() => at,
        Base::Arg { reg, pointers } => {
            let moved = (at.term == Term::None).then_some(at.k);
            let pointers = pointers.then_all(left.moved(moved)?);
            Affine::of(Base::Arg { reg, pointers })
        }
        _ => return None,
    };
    at.plus(offset)
}

impl CallerMemory for State {
    type Value = Value;

    fn passed(&self, reg: Reg) -> Value {
        self.regs[reg].clone()
    }

    /// In the caller's frame, the slot known there; in memory it is given, what it holds there, as
    /// a load reads it (`State::load`), at a known offset, and else named by the path; elsewhere,
    /// none.
    fn pointer(&self, held: &Value, step: Step) -> Option<Pointer<Value>> {
        let at = held.address()?;
        match (at.base, step.exact()) {
            (Base::Frame, Some(k)) => self.slot(at.plus(k)?).cloned().map(Pointer::Held),
            (Base::Arg { .. }, Some(k)) => Some(Pointer::Held(self.load(at.plus(k)?, 8))),
            (Base::Arg { .. }, None) => Some(Pointer::Named),
            _ => None,
        }
    }
}

/// Bytes of the VM's stack: 64 frames of 4 KiB (sbpf `Config::stack_size`).
pub(super) const STACK_SIZE: i64 = 64 * 4096;

/// What a callee returning with a partial store leaves the caller: frame slots, and runs of memory
/// the caller is given.
#[derive(Default)]
pub(super) struct Returned {
    pub(super) slots: Vec<(Slot, Value)>,
    pub(super) runs: Vec<Run>,
}

/// What a callee returning with partial store `returned` leaves its caller, whose state just before
/// the call is `st`, naming the blocks the callee hands out as `named` does. Each run opens in the
/// caller's terms: where it is, through the caller's registers (`caller_address`); its length,
/// fixed, or what the register it is taken from holds at the call; a copy's source likewise, where
/// it is what the callee copied (`copy_source`), the value on entry to the callee being the
/// caller's at the call. In the caller's frame, unit by unit and of a known length, each unit a
/// slot (`unit_at_call`); slots past the VM's stack (`STACK_SIZE`) cannot be. In memory the caller
/// is given, a run of its own: constants, a word, a copy of its frame word by word, or of memory it
/// is given where its own runs say nothing of that memory (a copy of what they say is read word by
/// word). A copy of data the VM maps read-only (`read_only`) is what the data holds there, unit by
/// unit, in the frame and in memory the caller is given alike (`loaded`). Elsewhere, nothing: what
/// the callee may write is forgotten.
pub(super) fn returned_with(
    returned: &PartialStore,
    st: &State,
    named: &BTreeMap<Block, Block>,
    read_only: &ReadOnly,
    callee: &Effects,
) -> Returned {
    let mut out = Returned::default();
    for (m, contents) in returned {
        let Some(to) = m
            .offset
            .exact()
            .and_then(|k| caller_address(st, m.reg, m.pointers, k))
        else {
            continue;
        };
        let len = match m.len {
            Len::Fixed(n) => Some(Affine::number(n)),
            Len::Reg(r) => st.regs[r].affine().filter(|a| a.term != Term::Unknown),
            Len::Unbounded => None,
        };
        let Some(len) = len.filter(|len| len.constant().is_none_or(|n| n >= 0)) else {
            continue;
        };
        let source = copy_source(contents, m.len, len, st, read_only, callee);
        let width = match *contents {
            Contents::Constant { width, .. } => width,
            Contents::Word(_) | Contents::CopyOf(_) => 8,
        };
        let w = i64::from(width);
        let units = len
            .constant()
            .filter(|n| (0..=STACK_SIZE).contains(n))
            .map(|n| (0..n / w).map(move |j| w * j));
        let unit = |j: i64| unit_at_call(contents, j, source, to.plus(j), st, named, read_only);
        match to.base {
            Base::Frame if to.term == Term::None => {
                for j in units.into_iter().flatten() {
                    let (Some(v), Some(offset)) = (unit(j), to.k.checked_add(j)) else {
                        break;
                    };
                    out.slots.push((Slot { offset, width }, v));
                }
            }
            Base::Arg { .. } => match (contents, source) {
                (Contents::Constant { width, values }, _) => out.runs.push(Run {
                    start: to,
                    len,
                    held: Held::Constant {
                        width: *width,
                        values: values.clone(),
                    },
                }),
                (Contents::Word(word), _) => {
                    if let Some(held) = held_by(&word_at_call(word, st, named, Some(to)), 8) {
                        out.runs.push(Run {
                            start: to,
                            len,
                            held,
                        });
                    }
                }
                (Contents::CopyOf(_), Some(from))
                    if from.base == Base::Frame
                        || all_read_only(from, len, read_only)
                        || st.store.iter().any(|run| run.start.base == from.base) =>
                {
                    for j in units.into_iter().flatten() {
                        let held = unit(j).and_then(|v| held_by(&v, 8));
                        if let (Some(held), Some(start)) = (held, to.plus(j)) {
                            out.runs.push(Run {
                                start,
                                len: Affine::number(8),
                                held,
                            });
                        }
                    }
                }
                (Contents::CopyOf(_), Some(from)) if matches!(from.base, Base::Arg { .. }) => {
                    out.runs.push(Run {
                        start: to,
                        len,
                        held: Held::Copy(from),
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
    out
}

/// Where contents `c`, a callee's, `copied` bytes in its terms and `len` in its caller's, copy from
/// in its caller, whose state just before the call is `st`, where it is a copy of what that memory
/// held on entry to the callee: through the caller's registers (`caller_address`). The callee
/// copied what the memory held when it read it (`summaries::settle`): what it held on entry where
/// nothing the callee may do (`callee`) writes it. Data the VM maps read-only (`read_only`), all of
/// it, nothing writes. Elsewhere, the callee writes none of the memory through the register and
/// pointers it copies from, nor memory not told apart (`Effects::may_write`); and where it writes
/// outside the stack, the memory is in the caller's frame, which no such write reaches.
fn copy_source(
    c: &Contents,
    copied: Len,
    len: Affine,
    st: &State,
    read_only: &ReadOnly,
    callee: &Effects,
) -> Option<Affine> {
    let Contents::CopyOf(from) = *c else {
        return None;
    };
    let off_stack = callee.may().any(|e| e.written() == Some(Memory::OffStack));
    let unwritten =
        |a: Affine| !callee.may_write(from.memory(copied)) && (!off_stack || a.base == Base::Frame);
    caller_address(st, from.reg, from.pointers, from.offset)
        .filter(|&a| all_read_only(a, len, read_only) || unwritten(a))
}

/// Whether the `len` bytes at address `a` are all data the VM maps read-only (`read_only`).
fn all_read_only(a: Affine, len: Affine, read_only: &ReadOnly) -> bool {
    a.constant()
        .zip(len.constant())
        .is_some_and(|(k, n)| read_only.holds(k as u64, n as u64))
}

/// The value unit `j` bytes into contents `c`, a callee's, is in its caller, whose state just
/// before the call is `st`, the unit being at address `to` there (none: yielded): one of the
/// constants; a word as the caller reads it (`word_at_call`); or what a load of the memory copied
/// reads, `j` bytes on from where it starts (`source`).
fn unit_at_call(
    c: &Contents,
    j: i64,
    source: Option<Affine>,
    to: Option<Affine>,
    st: &State,
    named: &BTreeMap<Block, Block>,
    read_only: &ReadOnly,
) -> Option<Value> {
    match c {
        Contents::Constant { values, .. } => Some(Value::one_of(values.clone())),
        Contents::Word(word) => Some(word_at_call(word, st, named, to)),
        Contents::CopyOf(_) => Some(loaded(st, read_only, source?.plus(j)?, 8)),
    }
}

/// The value word `word`, a callee's, is in its caller, whose state just before the call is `st`
/// (`Word::read`), the word being at address `at` there (none: yielded): what a register held on
/// entry is what the caller passed in it, an address behind pointers from it is where the caller's
/// memory leads (`caller_address`), a block the callee handed out is the caller's as `named` names
/// it, and what the memory held on entry is what a load there reads before the call.
fn word_at_call(
    word: &Word,
    st: &State,
    named: &BTreeMap<Block, Block>,
    at: Option<Affine>,
) -> Value {
    let passed = |a: Affine| match a.base {
        Base::Arg { reg, pointers } if pointers.is_none() => st.regs[reg].plus(a.k),
        Base::Arg { reg, pointers } => caller_address(st, reg, pointers, a.k)
            .map_or_else(Value::default, |a| Value::of(Ident::Affine(a))),
        _ => Value::default(),
    };
    let before = || at.map_or_else(Value::default, |a| st.load(a, 8));
    word.read(passed, |b| named.get(&b).copied(), before)
        .unwrap_or_default()
}

/// What a load of `size` bytes at address `a` reads, in `st`: at a constant address in data the VM
/// maps read-only (`Code::read_only`), the number the data holds there, which no write changes;
/// elsewhere what the state follows (`State::load`).
pub(super) fn loaded(st: &State, read_only: &ReadOnly, a: Affine, size: u8) -> Value {
    let fixed = a.constant().and_then(|k| read_only.read(k as u64, size));
    fixed.map_or_else(|| st.load(a, size), Value::number)
}

/// The value instruction `at` computes into `r`, named by nothing else (`Def::Computed`).
pub(super) fn computed(at: usize, r: Reg) -> Option<Ident> {
    let sym = Sym {
        at: Def::Computed(at as u32),
        loc: Loc::Reg(r),
        earlier: false,
    };
    Some(Ident::Affine(Affine::sym(sym)))
}

/// The states after the call at index `at` from `st` before it, where `call` is what it calls and
/// `callee` that callee's effects: one for each way the callee returns (`effects::Returns`), by the
/// constants its result is, then where it is none of them, each with what memory holds then
/// (`returned_with`; a copy of data the VM maps read-only, `read_only`, reads it), and the result
/// its constant, or none of them (`Value::excluded`); as a jump's edges, they are kept apart where
/// the states allow (`States::add`). What the callee may write is forgotten first (`call_forgets`).
/// The VM hands a syscall r1 to r5 by value and sets only r0. After an internal call, r0 to r5 are
/// what the callee left; r6 to r9 and r10 are restored (sbpf interpreter: `push_frame` and `EXIT`).
/// r0 is what the callee yields then, as the caller reads it (`word_at_call`), but where it is the
/// result's constant; the value the call computed where nothing names it, of the numbers it may
/// be. Each block the callee hands out, yielded or left in memory, is a block of the call's, one
/// for each of the callee's (`Block::nth`), so that two blocks are never taken for one; a call
/// handing out blocks hands out new ones each time it is made (`State::reallocated`).
pub(super) fn called(
    at: usize,
    st: &State,
    call: Option<&Call>,
    callee: &Effects,
    read_only: &ReadOnly,
) -> PerState<State> {
    let nothing = Outcome::default();
    let mut constants = ConstSet::new();
    let (result, cases): (Option<ResultAt>, Vec<(Option<i64>, &Outcome)>) =
        match callee.must().returns() {
            None => (None, vec![(None, &nothing)]),
            Some(Returns::Always(outcome)) => (None, vec![(None, outcome)]),
            Some(Returns::By {
                result,
                cases,
                otherwise,
            }) => {
                let each = cases.iter().map(|(&c, outcome)| (Some(c), outcome));
                constants = cases.keys().copied().collect();
                let rest = otherwise.iter().map(|outcome| (None, outcome));
                (Some(*result), each.chain(rest).collect())
            }
        };
    let mut forgotten = st.clone();
    call_forgets(&mut forgotten, callee, st);
    let site = at as u32;
    let handed: BTreeSet<Block> = cases.iter().flat_map(|(_, o)| o.blocks()).collect();
    let named: BTreeMap<Block, Block> = handed
        .into_iter()
        .zip(0..)
        .map(|(block, nth)| (block, Block { site, nth }))
        .collect();
    if !named.is_empty() {
        forgotten.reallocated(site);
    }
    match call {
        Some(Call::Syscall { .. }) => {}
        _ => {
            Reg::changed_by_internal_call().for_each(|r| forgotten.regs_mut()[r] = Value::default())
        }
    }
    let computed = Ident::Affine(Affine::sym(Sym {
        at: Def::Computed(site),
        loc: Loc::Reg(R0),
        earlier: false,
    }));
    cases
        .into_iter()
        .map(|(constant, outcome)| {
            let mut out = forgotten.clone();
            let yielded = outcome.yields.as_ref().and_then(|c| {
                let source =
                    copy_source(c, Len::Fixed(8), Affine::number(8), st, read_only, callee);
                unit_at_call(c, 0, source, None, st, &named, read_only)
            });
            let yielded = yielded.unwrap_or_default();
            out.regs_mut()[R0] = match yielded.ident {
                Some(_) => yielded,
                None => Value {
                    ident: Some(computed),
                    ..yielded
                },
            };
            let store = &outcome.store;
            let returned = match store.is_empty() {
                true => Returned::default(),
                false => returned_with(store, st, &named, read_only, callee),
            };
            for (slot, v) in returned.slots {
                let a = Affine::of(Base::Frame)
                    .plus(slot.offset)
                    .expect("in the frame");
                out.store(Some(a), slot.width, v);
            }
            let runs = Arc::make_mut(&mut out.store);
            for run in returned.runs.into_iter().filter(Run::is_singular) {
                insert_run(runs, run, &out.zone);
            }
            let excluded = Some(constants.clone()).filter(|set| !set.is_empty());
            let held = match constant {
                Some(c) => Value::number(c),
                None => Value {
                    excluded,
                    ..Value::default()
                },
            };
            match result {
                Some(ResultAt::R0) if constant.is_some() => out.regs_mut()[R0] = held,
                Some(ResultAt::R0) => out.regs_mut()[R0].excluded = held.excluded,
                Some(ResultAt::Memory(m)) => {
                    let to = m
                        .offset
                        .exact()
                        .and_then(|k| caller_address(st, m.reg, m.pointers, k));
                    if let (Some(to), Len::Fixed(n @ (1 | 2 | 4 | 8))) = (to, m.len) {
                        out.learn(to, n as u8, &held);
                    }
                }
                None => {}
            }
            out
        })
        .collect()
}

/// The states after instruction `i`, at index `at`, from `st` before it: one, but after a call
/// (`called`). If `i` is a call, `call` is what it calls, and `callee` that callee's effects. A
/// register an instruction sets to a value with no other identity holds the value it computed
/// (`computed`). A number added to a value moves the numbers it may be as `semantics` takes an
/// address moved (`Value::moved`, `added`). An and is at most each operand, read unsigned
/// (`facts::of_and`). Where `semantics` takes an allocator (`model::allocator::Allocator`), the cursor is a
/// location the state follows: a load of it reads what the state says it holds, or else a value
/// of its own, one of the numbers it may hold (`Allocator::held`), which the cursor then holds;
/// a store to it is no write to memory a function is given, and hands out the block starting at
/// the value stored (`State::handed_out`).
pub(super) fn transfer(
    at: usize,
    i: &Instr,
    st: &State,
    code: &Code,
    call: Option<&Call>,
    callee: &Effects,
    semantics: &Semantics,
) -> PerState<State> {
    let (addressing, allocator) = (semantics.addressing, semantics.allocator);
    if matches!(i.opc, sbpf::OP_CALL | sbpf::OP_CALLX) {
        return called(at, st, call, callee, &code.read_only);
    }
    let model_alu = code.model_alu;
    let mut out = st.clone();
    let computed = |r: Reg| computed(at, r);
    let value = |n: u8| st.operand(n);
    let cursor = allocator.filter(|a| a.access(i, |n| st.constant_address(n)).is_some());
    // `d` is meaningful where `writable` (r0 to r9) or `fp` (r10, the frame pointer) holds.
    let (d, writable, fp) = match Reg::new(i.dst) {
        Some(R10) => (R10, false, true),
        Some(r) => (r, true, false),
        None => (R0, false, false),
    };
    match i.opc {
        sbpf::OP_LDDW if writable => out.regs_mut()[d] = Value::number(i.imm64),
        sbpf::OP_MOV64_IMM if writable => out.regs_mut()[d] = Value::number(i64::from(i.imm)),
        sbpf::OP_MOV32_IMM if writable => {
            out.regs_mut()[d] = Value::number(i64::from(i.imm as u32))
        }
        sbpf::OP_MOV64_REG if writable => out.regs_mut()[d] = value(i.src),
        sbpf::OP_MOV32_REG if writable => {
            out.regs_mut()[d] = match value(i.src).consts {
                Some(set) => Value::one_of(set.iter().map(|&c| i64::from(c as u32)).collect()),
                None => Value::default(),
            }
        }
        sbpf::OP_EXIT | sbpf::OP_RETURN | sbpf::OP_JA => {}
        // 64-bit add/sub; the 32-bit immediate is sign-extended (sbpf interpreter: `i.imm as
        // u64` with a sign-extended imm).
        sbpf::OP_ADD64_IMM if writable && model_alu => {
            out.regs_mut()[d] = st.regs[d].moved(i64::from(i.imm), addressing)
        }
        // r10 too: with dynamic stack frames (SBPF V1 and V2 only, SIMD-0166), a function moves its
        // own frame pointer. Source: sbpf `program.rs`, `manual_stack_frame_bump`.
        sbpf::OP_ADD64_IMM if fp && model_alu => {
            out.regs_mut()[R10] = st.regs[R10].plus(i64::from(i.imm))
        }
        sbpf::OP_SUB64_IMM if writable && model_alu => {
            out.regs_mut()[d] = st.regs[d].moved(-i64::from(i.imm), addressing)
        }
        // Not modelled (V2): stack offsets after this would be wrong, so drop the frame pointer.
        sbpf::OP_ADD64_IMM if fp => out.regs_mut()[R10] = Value::default(),
        sbpf::OP_ADD64_REG if writable && model_alu => {
            out.regs_mut()[d] = added(&st.regs[d], &value(i.src), addressing)
        }
        // A comparison of two values loaded (see `State::compare`).
        opc if sbpf::is_cond_jump(opc) => {
            if opc & 0x08 != 0 {
                out.compare(&value(i.dst), &value(i.src));
            }
        }
        opc if code.is_cond_jump(opc) => {}
        // Other arithmetic (ALU and ALU64 classes; V2 uses them for memory instructions, and is not
        // modelled): a difference of affine values, and a number times a constant, by
        // multiplication or a shift left, are followed; an xor of two values loaded compares them,
        // as an unrolled comparison does, and is zero where they are equal (`equal_when_zero`), as
        // an or of such values is where all are. An and with a constant is at most the constant,
        // and a shift right by a constant below 2^(64 - shift), read unsigned (`within`).
        opc if writable && model_alu && matches!(opc & 0x07, 0x04 | 0x07) => {
            if opc == OP_XOR64_REG {
                out.compare(&st.regs[d], &value(i.src));
            }
            let other = match opc {
                OP_XOR64_IMM => Value::number(i64::from(i.imm)),
                _ => value(i.src),
            };
            let equal_when_zero = match opc {
                OP_XOR64_REG | OP_XOR64_IMM => xored(&st.regs[d], &other),
                OP_OR64_REG => ored(&st.regs[d], &other),
                _ => Equalities::default(),
            };
            let within = match opc {
                OP_AND64_IMM => match rounding_down(i64::from(i.imm)) {
                    // Rounding down is monotone: the operand's ends, rounded down.
                    Some(_) => match st.regs[d].bounds().bounds() {
                        (lo, hi) if lo <= hi => {
                            let mask = i64::from(i.imm) as u64;
                            Wrapped::from_to(lo & mask, hi & mask)
                        }
                        _ => Wrapped::ALL,
                    },
                    None => Wrapped::from_to(0, i64::from(i.imm) as u64),
                },
                OP_RSH64_IMM if (1..64).contains(&i.imm) => Wrapped::from_to(0, u64::MAX >> i.imm),
                _ => Wrapped::ALL,
            };
            let factor = match opc {
                OP_MUL64_IMM => Some(i64::from(i.imm)),
                OP_LSH64_IMM => (0..63).contains(&i.imm).then(|| 1_i64 << i.imm),
                _ => None,
            };
            out.regs_mut()[d] = match (opc, factor) {
                // A difference naming no single number is a number of its own (`computed`).
                (OP_SUB64_REG, _) => Value {
                    ident: st.regs[d]
                        .affine()
                        .zip(value(i.src).affine())
                        .and_then(|(a, b)| Affine::subtracted(a, b))
                        .filter(|a| a.base != Base::Zero || a.term != Term::Unknown)
                        .map(Ident::Affine),
                    ..Value::default()
                },
                (_, Some(factor)) => Value {
                    ident: st.regs[d]
                        .affine()
                        .and_then(|a| a.scaled(factor))
                        .map(Ident::Affine),
                    consts: st.regs[d]
                        .consts
                        .as_ref()
                        .map(|set| set.iter().map(|&c| c.wrapping_mul(factor)).collect()),
                    ..Value::default()
                },
                _ => Value {
                    equal_when_zero,
                    within,
                    ..Value::default()
                },
            };
        }
        opc if sbpf::is_store(opc) => match store_size(opc).filter(|_| model_alu) {
            Some(size) => {
                let stored = st.stored(i);
                let dst = value(i.dst);
                let to = dst.address().and_then(|a| a.plus(i64::from(i.off)));
                let among = || {
                    let alts = dst.alts.as_ref()?.plus(i64::from(i.off))?;
                    alts.addresses()
                };
                match (cursor, to) {
                    (Some(_), _) => {
                        let holding = Reg::new(i.src).filter(|_| sbpf::stores_register(opc));
                        out.cursor = Some(stored.clone());
                        out.handed_out(at, &stored, holding);
                    }
                    (None, None) if let Some(addresses) = among() => {
                        out.store_among(&addresses, size)
                    }
                    (None, to) => out.store(to, size, stored),
                }
            }
            None => out.store = Runs::default(),
        },
        opc if writable
            && model_alu
            && let Some(size) = load_size(opc) =>
        {
            let from = value(i.src)
                .address()
                .and_then(|a| a.plus(i64::from(i.off)));
            out.regs_mut()[d] = match (cursor, from) {
                (Some(allocator), _) => match &st.cursor {
                    Some(held) => held.clone(),
                    None => {
                        let held = Value {
                            ident: computed(d),
                            within: allocator.held(),
                            ..Value::default()
                        };
                        // The zone bounds it as its numbers are, none past `i64::MAX`.
                        let (lo, hi) = allocator.held().bounds();
                        if let Some(a) = held.affine() {
                            let lowest = Fact::less_eq(Affine::number(lo as i64), a, 0);
                            let highest = Fact::less_eq(a, Affine::number(hi as i64), 0);
                            if out.assume(&lowest).and(out.assume(&highest)).is_none() {
                                return PerState::new();
                            }
                        }
                        out.cursor = Some(held.clone());
                        held
                    }
                },
                (None, Some(a)) => loaded(st, &code.read_only, a, size),
                (None, None) => Value::default(),
            };
        }
        _ if writable => out.regs_mut()[d] = Value::default(),
        _ => {}
    }
    // Every class but stores and jumps sets its destination.
    let sets_register = model_alu && matches!(i.opc & 0x07, 0x00 | 0x01 | 0x04 | 0x07);
    if writable && sets_register && out.regs[d].ident.is_none() {
        out.regs_mut()[d].ident = computed(d);
    }
    if writable && model_alu && matches!(i.opc, OP_AND64_IMM | OP_AND64_REG) {
        let mask = match i.opc {
            OP_AND64_IMM => Value::number(i64::from(i.imm)),
            _ => value(i.src),
        };
        let result = out.regs[d].clone();
        let mut facts = of_and(&result, [&st.regs[d], &mask], &st.zone);
        // Rounding down by `step` moves the operand down by less than `step`.
        let step = (i.opc == OP_AND64_IMM)
            .then(|| rounding_down(i64::from(i.imm)))
            .flatten();
        if let (Some(step), Some(x), Some(r)) = (step, st.regs[d].affine(), result.affine()) {
            facts.push(Fact::less_eq(x, r, step - 1));
        }
        for fact in facts {
            if out.assume(&fact).is_none() {
                return PerState::new();
            }
        }
    }
    smallvec::smallvec![out]
}

/// The step an and with `mask` rounds down to, where it does: a mask of the high bits only, from
/// some bit up, is `-step` for `step` a power of two.
fn rounding_down(mask: i64) -> Option<i64> {
    let step = mask.checked_neg()?;
    (step > 0 && step.count_ones() == 1).then_some(step)
}

/// The values equal where `a ^ b` is zero: `a` and `b`, where one is loaded and the other a value
/// named, as an unrolled comparison of memory with memory or a constant has them.
pub(super) fn xored(a: &Value, b: &Value) -> Equalities {
    match (a.ident, b.ident) {
        (Some(x), Some(y))
            if names_one(x)
                && names_one(y)
                && (matches!(x, Ident::Loaded(..)) || matches!(y, Ident::Loaded(..))) =>
        {
            [(x, y)].into_iter().collect()
        }
        _ => Equalities::default(),
    }
}

/// The values equal where `a | b` is zero: those where `a` is and those where `b` is, where both
/// have some.
pub(super) fn ored(a: &Value, b: &Value) -> Equalities {
    let (x, y) = (&a.equal_when_zero, &b.equal_when_zero);
    if x.is_empty() || y.is_empty() {
        return Equalities::default();
    }
    x.iter().chain(y.iter()).copied().collect()
}

/// `st`, on the edge out of conditional jump `i` it takes (`taken`) or falls through: with what the
/// comparison it makes says, or the one its falling through means (`facts::of_comparison`), each
/// fact the state does not entail yet taken in (`State::assume`). Comparisons of 32 bits are not
/// followed. None where the facts contradict one another or the state: no execution takes the
/// edge.
pub(super) fn refined<'a>(st: &'a State, i: &Instr, taken: bool) -> Option<Cow<'a, State>> {
    if !sbpf::is_cond_jump(i.opc) {
        return Some(Cow::Borrowed(st));
    }
    let registers = i.opc & 0x08 != 0;
    let value = |n: u8| st.operand(n);
    let (left, right) = match registers {
        true => (value(i.dst), value(i.src)),
        false => (value(i.dst), Value::number(i64::from(i.imm))),
    };
    // The comparison on this edge, and whether it is signed.
    use Comparison::*;
    let (comparison, signed) = match (i.opc & 0xf0, taken) {
        (0x10, true) | (0x50, false) => (Equal, true),
        (0x20, true) | (0xb0, false) => (Above, false),
        (0x30, true) | (0xa0, false) => (AtLeast, false),
        (0xa0, true) | (0x30, false) => (Below, false),
        (0xb0, true) | (0x20, false) => (AtMost, false),
        (0x60, true) | (0xd0, false) => (Above, true),
        (0x70, true) | (0xc0, false) => (AtLeast, true),
        (0xc0, true) | (0x70, false) => (Below, true),
        (0xd0, true) | (0x60, false) => (AtMost, true),
        _ => return Some(Cow::Borrowed(st)),
    };
    let holding = [Reg::new(i.dst), Reg::new(i.src).filter(|_| registers)];
    let mut out = Cow::Borrowed(st);
    for fact in of_comparison(&left, &right, comparison, signed, holding)? {
        // Equalities and ranges reach every location holding the value, so they are always taken.
        let known = matches!(fact, Fact::LessEq { .. }) && out.entails(&fact);
        if !known {
            out.to_mut().assume(&fact)?;
        }
    }
    Some(out)
}
