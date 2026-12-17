//! What an instruction does to a state (`transfer`): arithmetic, loads and stores, and calls,
//! through the callee's effects (`called`); and what each edge out of a conditional jump says
//! (`refined`).

use crate::{
    domain::{
        const_set::ConstSet,
        offset::Offset,
        pointers::Pointers,
        runs::{Held, Run, Runs, forget_bytes, held_by, insert_run},
        symbolic::{Affine, Base, Def, Ident, Loc, Sym, Term, Var},
        value::{Equalities, Value, added, names_one, offset_in},
    },
    effects::{
        Effects, MayEffect,
        memory::{Len, Memory},
        returns::{ResultAt, Returns},
        store::{Contents, PartialStore},
    },
    interpret::state::{PerState, Slot, State, forget_from},
    program::regions::ReadOnly,
    sbpf::{
        self, Call, Code, Instr, OP_LSH64_IMM, OP_MUL64_IMM, OP_OR64_REG, OP_SUB64_REG,
        OP_XOR64_IMM, OP_XOR64_REG, load_size,
        registers::{R0, R10, Reg},
        store_size,
    },
    semantics::addressing::Addressing,
};
use std::borrow::Cow;
use std::sync::Arc;

/// Forget what a call may write, from its callee's `effects` (see `MayEffect::written`) with what it
/// is given in `st`: the frame slots in the memory written, and what the runs say there
/// (`forget_bytes`), as a store there does. A callee has its own frame, so it reaches the caller's
/// only through what it is given, from there up: where it may write memory not told apart, or
/// behind a pointer, everything from each frame address it is given, and every run; through a
/// register at offsets with no lower bound, everything from where the register points. A write
/// through an address neither in the frame nor in memory reached from a register may be into any
/// argument's memory, as may a write outside the stack, which reaches no frame.
pub(super) fn call_forgets(out: &mut State, effects: &Effects, st: &State) {
    let written = || effects.may().filter_map(MayEffect::written);
    let address = |r: Reg| st.regs[r].address();
    let anywhere = |m: &Memory| match m {
        Memory::Arg(m) => !m.pointers.is_none(),
        Memory::OffStack => false,
        Memory::Unknown => true,
    };
    if written().any(|m| anywhere(&m)) {
        for r in Reg::inputs() {
            if let Some(a) = address(r).filter(|a| a.base == Base::Frame) {
                forget_from(&mut out.frame, offset_in(a, &st.zone), None);
            }
        }
        out.store = Runs::default();
        return;
    }
    for m in written() {
        let Memory::Arg(m) = m else {
            out.store = Runs::default();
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
        match address(m.reg) {
            Some(a) if a.base == Base::Frame => {
                forget_from(&mut out.frame, offset_in(a, &st.zone) + offset, len);
            }
            Some(a) if matches!(a.base, Base::Arg { .. }) => {
                let bytes = (offset_in(a, &st.zone) + offset).bytes(len);
                forget_bytes(&mut out.store, &st.zone, a.base, bytes);
            }
            _ => out.store = Runs::default(),
        }
    }
}

/// The address a callee's argument memory starting at `m` is, in the caller's state `st`: where
/// the register points, then each pointer read on the way, from the caller's frame or from memory
/// it is given (`Ident::as_address`).
pub(super) fn caller_address(
    st: &State,
    reg: Reg,
    pointers: Pointers,
    offset: i64,
) -> Option<Affine> {
    let mut at = st.regs[reg].address()?;
    for &p in pointers.as_slice() {
        let word = at.plus(i64::from(p))?;
        at = match word.base {
            Base::Frame => st.slot(word)?.address()?,
            Base::Arg { .. } => Ident::Loaded(word, 8).as_address()?,
            Base::Zero => return None,
        };
    }
    at.plus(offset)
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
/// the call is `st`. Each run opens in the caller's terms: where it is, through the caller's
/// registers (`caller_address`); its length, fixed, or what the register it is taken from holds
/// at the call; a copy's source likewise, the value on entry to the callee being the caller's at
/// the call. In the caller's frame, unit by unit and of a known length: constants, each unit a
/// slot, a word's numbers, or what a load of the memory copied reads (`State::load`), word by word;
/// slots past the VM's stack (`STACK_SIZE`) cannot be.
/// In memory the caller is given, a run of its own: constants, a word's numbers, a copy of its
/// frame word by word, or of memory
/// it is given where its own runs say nothing of that memory (a copy of what they say is read
/// word by word). A copy of data the VM maps read-only (`read_only`) is what the data holds there,
/// unit by unit, in the frame and in memory the caller is given alike (`loaded`). Elsewhere,
/// nothing: what the callee may write is forgotten. Where the callee may write outside the stack
/// (`off_stack`), a copy only of the caller's frame or of read-only data, which no such write
/// reaches: memory elsewhere may have been written before the callee copied it (see
/// `summaries::settle`).
pub(super) fn returned_with(
    returned: &PartialStore,
    st: &State,
    read_only: &ReadOnly,
    off_stack: bool,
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
        // A copy's source in read-only data, all of it.
        let fixed = |a: Affine| {
            a.constant()
                .zip(len.constant())
                .is_some_and(|(k, n)| read_only.holds(k as u64, n as u64))
        };
        let (source, width) = match *contents {
            Contents::CopyOf(from) => {
                let source = caller_address(st, from.reg, from.pointers, from.offset)
                    .filter(|&a| !off_stack || a.base == Base::Frame || fixed(a));
                (source, 8)
            }
            Contents::Constant { width, .. } => (None, width),
            Contents::Within(_) => (None, 8),
        };
        let w = i64::from(width);
        let units = len
            .constant()
            .filter(|n| (0..=STACK_SIZE).contains(n))
            .map(|n| (0..n / w).map(move |j| w * j));
        let unit = |j: i64| -> Option<Value> {
            match contents {
                Contents::Constant { values, .. } => Some(Value::one_of(values.clone())),
                Contents::Within(within) => Some(Value {
                    within: *within,
                    ..Value::default()
                }),
                Contents::CopyOf(_) => Some(loaded(st, read_only, source?.plus(j)?, 8)),
            }
        };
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
                (Contents::Within(within), _) => out.runs.push(Run {
                    start: to,
                    len,
                    held: Held::Within(*within),
                }),
                (Contents::CopyOf(_), Some(from))
                    if from.base == Base::Frame
                        || fixed(from)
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
/// r0 is the value the call computed, one of the numbers the callee returns
/// (`MustEffects::r0_within`), but where it is the result's constant.
pub(super) fn called(
    at: usize,
    st: &State,
    call: Option<&Call>,
    callee: &Effects,
    read_only: &ReadOnly,
) -> PerState<State> {
    let empty = PartialStore::new();
    let mut constants = ConstSet::new();
    let (result, cases): (Option<ResultAt>, Vec<(Option<i64>, &PartialStore)>) =
        match callee.must().returns() {
            None => (None, vec![(None, &empty)]),
            Some(Returns::Always(store)) => (None, vec![(None, store)]),
            Some(Returns::By {
                result,
                cases,
                otherwise,
            }) => {
                let each = cases.iter().map(|(&c, store)| (Some(c), store));
                constants = cases.keys().copied().collect();
                let rest = otherwise.iter().map(|store| (None, store));
                (Some(*result), each.chain(rest).collect())
            }
        };
    let off_stack = callee.may().any(|e| e.written() == Some(Memory::OffStack));
    let mut forgotten = st.clone();
    call_forgets(&mut forgotten, callee, st);
    match call {
        Some(Call::Syscall { .. }) => {}
        _ => {
            Reg::changed_by_internal_call().for_each(|r| forgotten.regs_mut()[r] = Value::default())
        }
    }
    forgotten.regs_mut()[R0] = Value {
        ident: computed(at, R0),
        within: callee.must().r0_within(),
        ..Value::default()
    };
    cases
        .into_iter()
        .map(|(constant, store)| {
            let mut out = forgotten.clone();
            let returned = match store.is_empty() {
                true => Returned::default(),
                false => returned_with(store, st, read_only, off_stack),
            };
            for (slot, v) in returned.slots {
                let a = Affine::of(Base::Frame)
                    .plus(slot.offset)
                    .expect("in the frame");
                out.store(Some(a), slot.width, v);
            }
            let runs = Arc::make_mut(&mut out.store);
            for run in returned.runs {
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
/// (`computed`). A number added to a value moves the numbers it may be as `addressing` takes an
/// address moved (`Value::moved`, `added`).
pub(super) fn transfer(
    at: usize,
    i: &Instr,
    st: &State,
    code: &Code,
    call: Option<&Call>,
    callee: &Effects,
    addressing: Addressing,
) -> PerState<State> {
    if matches!(i.opc, sbpf::OP_CALL | sbpf::OP_CALLX) {
        return called(at, st, call, callee, &code.read_only);
    }
    let model_alu = code.model_alu;
    let mut out = st.clone();
    let computed = |r: Reg| computed(at, r);
    // Registers an instruction names but that do not exist hold nothing known.
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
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
        // an or of such values is where all are.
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
            let factor = match opc {
                OP_MUL64_IMM => Some(i64::from(i.imm)),
                OP_LSH64_IMM => (0..63).contains(&i.imm).then(|| 1_i64 << i.imm),
                _ => None,
            };
            out.regs_mut()[d] = match (opc, factor) {
                (OP_SUB64_REG, _) => Value {
                    ident: st.regs[d]
                        .affine()
                        .zip(value(i.src).affine())
                        .and_then(|(a, b)| Affine::subtracted(a, b))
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
                    ..Value::default()
                },
            };
        }
        opc if sbpf::is_store(opc) => match store_size(opc).filter(|_| model_alu) {
            Some(size) => {
                let stored = if sbpf::stores_register(opc) {
                    value(i.src)
                } else {
                    Value::number(i64::from(i.imm))
                };
                let at = value(i.dst)
                    .address()
                    .and_then(|a| a.plus(i64::from(i.off)));
                out.store(at, size, stored);
            }
            None => out.store = Runs::default(),
        },
        opc if writable
            && model_alu
            && let Some(size) = load_size(opc) =>
        {
            let at = value(i.src)
                .address()
                .and_then(|a| a.plus(i64::from(i.off)));
            out.regs_mut()[d] =
                at.map_or(Value::default(), |a| loaded(st, &code.read_only, a, size));
        }
        _ if writable => out.regs_mut()[d] = Value::default(),
        _ => {}
    }
    // Every class but stores and jumps sets its destination.
    let sets_register = model_alu && matches!(i.opc & 0x07, 0x00 | 0x01 | 0x04 | 0x07);
    if writable && sets_register && out.regs[d].ident.is_none() {
        out.regs_mut()[d].ident = computed(d);
    }
    smallvec::smallvec![out]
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

/// How a conditional jump's first operand compares with its second on an edge out of it.
#[derive(Clone, Copy)]
pub(super) enum Comparison {
    Above,
    AtLeast,
    Below,
    AtMost,
    Equal,
}

/// `st`, on the edge out of conditional jump `i` it takes (`taken`) or falls through: with the
/// comparison it makes, or the one its falling through means, added to the bounds, where both
/// operands are affine (see `symbolic`) and the comparison gives one; and where it proves its
/// operands equal, with what that says (`State::equal`), and, where one is zero, what the other's
/// being zero does (`Value::equal_when_zero`). Signed comparisons give bounds as they are; an
/// unsigned one only under a constant no less than zero, which it bounds the other operand by from
/// both sides. An unsigned comparison with a constant bounds the other operand's numbers, read
/// unsigned (`State::bounded`). Comparisons of 32 bits are not followed. None where these
/// contradict one another: no execution takes the edge.
pub(super) fn refined<'a>(st: &'a State, i: &Instr, taken: bool) -> Option<Cow<'a, State>> {
    if !sbpf::is_cond_jump(i.opc) {
        return Some(Cow::Borrowed(st));
    }
    let value = |n: u8| Reg::new(n).map_or(Value::default(), |r| st.regs[r].clone());
    let (left, right) = match i.opc & 0x08 != 0 {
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
    let mut out = Cow::Borrowed(st);
    if let Equal = comparison {
        let zero = |v: &Value| {
            v.consts
                .as_ref()
                .is_some_and(|c| c.len() == 1 && c.contains(&0))
        };
        let holding: Vec<Reg> = [i.dst]
            .into_iter()
            .chain((i.opc & 0x08 != 0).then_some(i.src))
            .filter_map(Reg::new)
            .collect();
        let mut equal = vec![(left.clone(), right.clone(), holding)];
        for (v, other) in [(&left, &right), (&right, &left)] {
            if zero(other) {
                let pairs = v.equal_when_zero.iter();
                equal.extend(pairs.map(|&(a, b)| (Value::of(a), Value::of(b), Vec::new())));
            }
        }
        let known = out.to_mut();
        for (a, b, holding) in equal {
            known.equal(&a, &b, &holding)?;
        }
    }
    if !signed && !matches!(comparison, Equal) {
        let single = |v: &Value| v.consts.as_ref().filter(|c| c.len() == 1)?.first().copied();
        let operands = [
            (Reg::new(i.dst), &left, single(&right), false),
            (
                Reg::new(i.src).filter(|_| i.opc & 0x08 != 0),
                &right,
                single(&left),
                true,
            ),
        ];
        for (reg, v, constant, flipped) in operands {
            let Some(c) = constant.map(|c| c as u64) else {
                continue;
            };
            // How `v` compares with `c`: as the jump has it, or with the sides swapped.
            let on_v = match (comparison, flipped) {
                (Above, false) | (Below, true) => Above,
                (AtLeast, false) | (AtMost, true) => AtLeast,
                (Below, false) | (Above, true) => Below,
                _ => AtMost,
            };
            let (lo, hi) = match on_v {
                Above => (c.checked_add(1)?, u64::MAX),
                AtLeast => (c, u64::MAX),
                Below => (0, c.checked_sub(1)?),
                _ => (0, c),
            };
            let holding: Vec<Reg> = reg.into_iter().collect();
            out.to_mut().bounded(v, &holding, lo, hi)?;
        }
    }
    let (Some(a), Some(b)) = (left.affine(), right.affine()) else {
        return Some(out);
    };
    // As `x - y ≤ c` bounds on affine forms.
    let mut bounds: Vec<(Affine, Affine, i64)> = Vec::new();
    match (comparison, signed) {
        (Equal, _) => bounds.extend([(a, b, 0), (b, a, 0)]),
        (Above, true) => bounds.push((b, a, -1)),
        (AtLeast, true) => bounds.push((b, a, 0)),
        (Below, true) => bounds.push((a, b, -1)),
        (AtMost, true) => bounds.push((a, b, 0)),
        (comparison, false) => {
            // Under a constant c ≥ 0, unsigned: from 0 up, below or up to c.
            let constant = |x: Affine| x.constant().is_some_and(|k| k >= 0);
            let (low, high, below) = match comparison {
                Below if constant(b) => (a, b, true),
                AtMost if constant(b) => (a, b, false),
                Above if constant(a) => (b, a, true),
                AtLeast if constant(a) => (b, a, false),
                _ => return Some(out),
            };
            bounds.push((low, high, if below { -1 } else { 0 }));
            bounds.push((Affine::number(0), low, 0));
        }
    }
    let mut zone = out.zone.clone();
    for (x, y, c) in bounds {
        let Some((p, n, k)) = Affine::difference(x, y) else {
            continue;
        };
        let Some(c) = c.checked_sub(k) else {
            continue;
        };
        let holds = match (p, n) {
            (Var::Zero, Var::Zero) => c >= 0,
            (p, n) => zone.add(p, n, c),
        };
        holds.then_some(())?;
    }
    if !zone.same(&out.zone) {
        out.to_mut().zone = zone;
    }
    Some(out)
}
