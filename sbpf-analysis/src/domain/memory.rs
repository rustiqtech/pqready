//! Memory an effect acts on, named in a function's own terms (`ArgMemory`): from where a register
//! points on entry, through pointers read on the way, at an offset, of a length. Translated through
//! a call into the caller's terms (`ArgMemory::through_call`) by following its pointers through
//! what the caller holds (`follow`, the one such mapping, over the caller's state while it is
//! analysed or what is known at the call after), and at a call as a place the caller names
//! (`place_at`); what it holds at an observed call is `observe::memory`'s.

use crate::{
    domain::{
        call::RawCall,
        closed::{Place, Val},
        pointers::{Pointers, Step},
    },
    lattice::{
        join::{Join, Merge},
        offset::Offset,
    },
    model::addressing::Addressing,
    sbpf::registers::Reg,
};
use std::fmt;

/// Memory an effect acts on, as the function sees it: memory it reaches from one of its registers,
/// or memory it cannot tell apart, which may be any it reaches; or, for memory written, memory not
/// told apart but at an address known not to be in the stack (`memory_map::STACK_ADDRESSES`),
/// which may be any memory but a stack frame, as an allocator's heap is (`located`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Memory {
    Arg(ArgMemory),
    OffStack,
    Unknown,
}

/// Memory a function reaches through a register it is given: `offset` bytes on from where the
/// register points on entry, after following `pointers`; `len` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArgMemory {
    pub reg: Reg,
    pub pointers: Pointers,
    pub offset: Offset,
    pub len: Len,
}

impl fmt::Display for ArgMemory {
    /// `r1[48]`: 48 bytes into r1's memory; `r2[0]->[8]`: 8 bytes on from the pointer at the start
    /// of r2's memory; `r2[0]->[16]->[0]` through two pointers.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.reg)?;
        for step in self.pointers.steps() {
            write!(f, "[{step}]->")?;
        }
        write!(f, "[{:?}]", self.offset)
    }
}

/// How many bytes argument memory covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Len {
    /// Fixed in the body: 8 bytes per unrolled pair.
    Fixed(i64),
    /// Taken from a register on entry, as a comparison syscall takes its length
    /// (`effects::syscalls::comparing`).
    Reg(Reg),
    /// Everything from the start up: written memory only.
    Unbounded,
}

impl Memory {
    /// This memory and `other` as one, where they differ only in offsets (see
    /// `ArgMemory::widened`).
    pub(crate) fn widened(self, other: Memory) -> Option<Memory> {
        match (self, other) {
            (Memory::Arg(a), Memory::Arg(b)) => a.widened(b).map(Memory::Arg),
            (Memory::OffStack, Memory::OffStack) => Some(Memory::OffStack),
            (Memory::Unknown, Memory::Unknown) => Some(Memory::Unknown),
            _ => None,
        }
    }

    /// This memory and `other`, found for it on a later pass, as one, where they differ only in
    /// offsets, or where `other` is reached through pointers that went on growing past this
    /// memory's (`ArgMemory::widened_path`).
    pub(crate) fn widened_any(self, other: Memory) -> Option<Memory> {
        match (self, other) {
            (Memory::Arg(a), Memory::Arg(b)) => a.widened_path(b).map(Memory::Arg),
            _ => self.widened(other),
        }
    }

    /// Memory a callee reads, in the calling function's terms (`ArgMemory::through_call`).
    pub(crate) fn through_call(self, c: &RawCall) -> Option<Memory> {
        match self {
            Memory::Arg(m) => m.through_call(c),
            Memory::OffStack => Some(Memory::OffStack),
            Memory::Unknown => Some(Memory::Unknown),
        }
    }

    /// Memory a callee writes or locates, in the calling function's terms
    /// (`ArgMemory::located_through`).
    pub(crate) fn located_through(self, c: &RawCall, addressing: Addressing) -> Option<Memory> {
        match self {
            Memory::Arg(m) => m.located_through(c, addressing),
            Memory::OffStack => Some(Memory::OffStack),
            Memory::Unknown => Some(Memory::Unknown),
        }
    }
}

/// Where memory a function is given starts: `offset` bytes on from where `reg` points on entry,
/// after following `pointers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArgStart {
    pub reg: Reg,
    pub pointers: Pointers,
    pub offset: i64,
}

impl ArgStart {
    /// The `len` bytes from here.
    pub fn memory(self, len: Len) -> ArgMemory {
        ArgMemory {
            reg: self.reg,
            pointers: self.pointers,
            offset: Offset::at(self.offset),
            len,
        }
    }
}

impl ArgMemory {
    /// The 8 bytes `offset` bytes on from where register `reg` points, after following `pointers`.
    #[cfg(test)]
    pub fn word(reg: Reg, pointers: Pointers, offset: i64) -> ArgMemory {
        ArgMemory {
            reg,
            pointers,
            offset: Offset::at(offset),
            len: Len::Fixed(8),
        }
    }

    /// This memory and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s.
    pub(crate) fn widened(self, other: ArgMemory) -> Option<ArgMemory> {
        let same = (self.reg, self.pointers, self.len) == (other.reg, other.pointers, other.len);
        same.then(|| ArgMemory {
            offset: self.offset.merged(&other.offset, Merge::Widen),
            ..self
        })
    }

    /// This memory and `other`, found for it on a later pass, as one: where they differ only in
    /// offsets, `widened`; where `other`'s pointers went on growing past these, through the same
    /// register and of the same length, through the pointers both start with and any beyond
    /// (`Pointers::widened`), at offsets widened; None otherwise.
    pub(crate) fn widened_path(self, other: ArgMemory) -> Option<ArgMemory> {
        if self.pointers == other.pointers {
            return self.widened(other);
        }
        if (self.reg, self.len) != (other.reg, other.len) {
            return None;
        }
        let pointers = other.pointers.widened(self.pointers)?;
        Some(ArgMemory {
            pointers,
            offset: self.offset.merged(&other.offset, Merge::Widen),
            ..self
        })
    }

    /// This memory, a callee's, as the calling function sees it, given what call `c` is given
    /// (`followed`): memory the caller reaches from its own registers (`behind`), or a copy of such
    /// memory the caller keeps in its own frame (`copied_from`); None where it is otherwise the
    /// caller's own, in its frame or at a constant address, which its callers do not see; memory
    /// not told apart otherwise. The length is fixed, a constant at the call, another of the
    /// caller's registers, or unbounded (`Len::through_call`).
    pub fn through_call(self, c: &RawCall) -> Option<Memory> {
        let len = self.len.through_call(c);
        let Some((held, pointers)) = self.followed(c) else {
            return Some(Memory::Unknown);
        };
        match (&held, pointers.is_none()) {
            (Val::Stack(k), true) => {
                let (reg, pointers, offset) = self.copied_from(c, k.exact()?)?;
                Some(Memory::Arg(ArgMemory {
                    reg,
                    pointers,
                    offset,
                    len,
                }))
            }
            (Val::Consts(_), true) => None,
            _ => Some(arg_or_unknown(behind(&held, pointers, self.offset), len)),
        }
    }

    /// This memory, a callee's, as the calling function sees it, where only the address matters,
    /// not what the memory holds when the call is made: memory written, or the descriptors of
    /// memory hashed. As `through_call`, but a copy in the caller's frame is not the memory copied,
    /// a block the caller was handed is its own, as its frame is, and memory not told apart may be
    /// told outside the stack, as `addressing` takes addresses moved (`located`).
    pub(crate) fn located_through(self, c: &RawCall, addressing: Addressing) -> Option<Memory> {
        let len = self.len.through_call(c);
        let Some((held, pointers)) = self.followed(c) else {
            return Some(Memory::Unknown);
        };
        match (&held, pointers.is_none()) {
            (Val::Stack(_) | Val::Consts(_) | Val::Fresh(_), true) => None,
            _ => Some(located(&held, pointers, self.offset, len, addressing)),
        }
    }

    /// What this memory's register holds at call `c`, and the pointers left to follow from there
    /// (`follow`): those the caller keeps in its own frame read from the slots known at the call.
    pub(crate) fn followed(self, c: &RawCall) -> Option<(Val, Pointers)> {
        follow(c, self.reg, self.pointers)
    }

    /// The memory this one copies, where it is the caller's frame from offset `k`: 8-byte slots
    /// each holding 8 bytes the caller loaded from consecutive offsets of memory it reaches from
    /// one register, over the whole fixed length. The memory is then that one, as it was when
    /// loaded.
    pub(crate) fn copied_from(self, c: &RawCall, k: i64) -> Option<(Reg, Pointers, Offset)> {
        let Len::Fixed(n) = self.len else {
            return None;
        };
        if n <= 0 || n % 8 != 0 {
            return None;
        }
        let start = k.checked_add(self.offset.exact()?)?;
        // Where slot j was copied from, less 8·j: the same for every slot of a copy.
        let copied = |j: i64| match c.slot(Place::Frame(Offset::at(start + 8 * j)))? {
            Val::Loaded(
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                8,
            ) => Some((reg, pointers, offset.exact()? - 8 * j)),
            _ => None,
        };
        let (reg, pointers, from) = copied(0)?;
        (1..n / 8)
            .all(|j| copied(j) == Some((reg, pointers, from)))
            .then_some((reg, pointers, Offset::at(from)))
    }
}

/// What a caller holds at a call, through which a callee's paths are followed into the caller's
/// terms (`follow`): the state it is in while it is analysed (`interpret::transfer`), or what is
/// known of it at the call once analysed (`RawCall`). The one mapping of a callee's memory onto its
/// caller's, as a compositional analysis maps a callee's nodes onto its caller's (Whaley and
/// Rinard, "Compositional Pointer and Escape Analysis for Java Programs", OOPSLA 1999).
pub(crate) trait CallerMemory {
    type Value;

    /// What register `reg` holds at the call.
    fn passed(&self, reg: Reg) -> Self::Value;

    /// The 8-byte pointer the caller holds at `step` from address `held`: one it holds (`Held`);
    /// one it names only by the path there, in memory it was given (`Named`); None where it is not
    /// known, as in a slot of its frame not known, or where `held` is no address it follows.
    fn pointer(&self, held: &Self::Value, step: Step) -> Option<Pointer<Self::Value>>;
}

/// A pointer in a caller's memory (`CallerMemory::pointer`): one it holds, or one it names only by
/// the path to it.
pub(crate) enum Pointer<V> {
    Held(V),
    Named,
}

/// `pointers` followed from what register `reg` holds at a call, through the caller's memory `c`:
/// what is reached, and the pointers left, which name memory from it, where the caller names a
/// pointer only by the path to it; None where a pointer on the way is not known.
pub(crate) fn follow<C: CallerMemory>(
    c: &C,
    reg: Reg,
    pointers: Pointers,
) -> Option<(C::Value, Pointers)> {
    let (mut held, mut left) = (c.passed(reg), pointers);
    while let Some((first, rest)) = left.split_first() {
        match c.pointer(&held, first)? {
            Pointer::Held(v) => (held, left) = (v, rest),
            Pointer::Named => break,
        }
    }
    Some((held, left))
}

impl CallerMemory for RawCall {
    type Value = Val;

    fn passed(&self, reg: Reg) -> Val {
        self[reg].clone()
    }

    /// In the caller's frame, the slot known at the call; elsewhere, named by the path.
    fn pointer(&self, held: &Val, step: Step) -> Option<Pointer<Val>> {
        match held {
            Val::Stack(k) => {
                let slot = k.exact()?.checked_add(step.exact()?)?;
                self.slot(Place::Frame(Offset::at(slot))).map(Pointer::Held)
            }
            _ => Some(Pointer::Named),
        }
    }
}

/// The memory `offset` bytes on from address `held`, after following `pointers`, `len` bytes, where
/// it is written: memory reached from one of the function's registers (`behind`); else, where
/// `held` is a number the offset leaves out of the stack as `addressing` takes it moved
/// (`Addressing::off_stack`), memory outside it, as the VM has every access within one region of
/// its memory map; else memory not told apart.
pub(crate) fn located(
    held: &Val,
    pointers: Pointers,
    offset: Offset,
    len: Len,
    addressing: Addressing,
) -> Memory {
    if let Some((reg, pointers, offset)) = behind(held, pointers, offset) {
        return Memory::Arg(ArgMemory {
            reg,
            pointers,
            offset,
            len,
        });
    }
    match held {
        Val::Within(within)
            if pointers.is_none() && addressing.off_stack(*within, offset.lo(), offset.hi()) =>
        {
            Memory::OffStack
        }
        _ => Memory::Unknown,
    }
}

/// Memory reached from register, pointers and offset `reached`, `len` bytes; not told apart where
/// it is not reached.
pub(crate) fn arg_or_unknown(reached: Option<(Reg, Pointers, Offset)>, len: Len) -> Memory {
    reached.map_or(Memory::Unknown, |(reg, pointers, offset)| {
        Memory::Arg(ArgMemory {
            reg,
            pointers,
            offset,
            len,
        })
    })
}

/// The memory `offset` bytes on from address `held`, after following `pointers`, as the caller's
/// register, pointers and offset: `held` is an address in memory the caller reaches from one of
/// its registers, which moves the memory or, with pointers, where the first is; or a pointer the
/// caller read from such memory, followed by `pointers`. None for any other address.
pub(crate) fn behind(
    held: &Val,
    pointers: Pointers,
    offset: Offset,
) -> Option<(Reg, Pointers, Offset)> {
    match held {
        Val::Entry(i, before, moved) if pointers.is_none() => Some((*i, *before, offset + *moved)),
        Val::Entry(i, before, moved) => {
            Some((*i, before.then_all(pointers.moved(moved.exact())?), offset))
        }
        Val::Loaded(
            Place::Arg {
                reg,
                pointers: before,
                offset: at,
            },
            8,
        ) => Some((*reg, before.then(Step::at(*at)).then_all(pointers), offset)),
        _ => None,
    }
}

impl Len {
    /// This length, a callee's, in terms of the calling function's own registers: fixed, a
    /// constant at call `c`, another of the caller's registers, or unbounded where it is none of
    /// those.
    pub fn through_call(self, c: &RawCall) -> Len {
        match self {
            Len::Reg(r) => match &c[r] {
                Val::Entry(i, Pointers::NONE, Offset::ZERO) => Len::Reg(*i),
                v => v
                    .single()
                    .filter(|&n| n >= 0)
                    .map_or(Len::Unbounded, Len::Fixed),
            },
            len => len,
        }
    }

    /// This length, a callee's, at call `c`: fixed, or the one constant its register holds.
    pub fn at(self, c: &RawCall) -> Option<i64> {
        match self {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => c[r].single(),
            Len::Unbounded => None,
        }
    }
}

/// A number an effect names, as a length is named (`Len`): while it is the function's argument,
/// what a register holds on entry, or the 8 bytes of memory it is given; once a call passes it no
/// further up, what it was found to be there (`Found`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Number {
    Reg(Reg),
    Word(ArgMemory),
    Found(Found),
}

/// Whether a number found at a call is zero: on every path there, on none, on some only, as the
/// constants it may be tell; or not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Found {
    Zero,
    NonZero,
    Either,
    Unknown,
}

impl Number {
    /// This number, a callee's, in terms of the calling function's own, given what call `c` is
    /// given: still its argument, where the caller is given it in turn (`ArgMemory::through_call`
    /// for a word); otherwise found from what the caller holds, or reads from its own frame.
    pub fn through_call(self, c: &RawCall) -> Number {
        match self {
            Number::Reg(r) => Number::held(&c[r]),
            Number::Word(m) => match m.through_call(c) {
                Some(Memory::Arg(m)) => Number::Word(m),
                Some(_) => Number::Found(Found::Unknown),
                None => match place_at(c, m).and_then(|p| c.slot(p)) {
                    Some(v) => Number::held(&v),
                    None => Number::Found(Found::Unknown),
                },
            },
            found => found,
        }
    }

    /// The number value `v` is, as a caller holds it: a register it was given, 8 bytes it read from
    /// memory it was given, or found.
    fn held(v: &Val) -> Number {
        match v {
            Val::Entry(i, Pointers::NONE, Offset::ZERO) => Number::Reg(*i),
            Val::Loaded(
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                8,
            ) => Number::Word(ArgMemory {
                reg: *reg,
                pointers: *pointers,
                offset: *offset,
                len: Len::Fixed(8),
            }),
            Val::Consts(s) if !s.is_empty() => {
                let zero = s.contains(&0);
                Number::Found(match (zero, s.len() > 1) {
                    (true, false) => Found::Zero,
                    (true, true) => Found::Either,
                    (false, _) => Found::NonZero,
                })
            }
            _ => Number::Found(Found::Unknown),
        }
    }

    /// The memory this number is, while it is a word of the function's argument.
    pub fn memory(self) -> Option<ArgMemory> {
        match self {
            Number::Word(m) => Some(m),
            _ => None,
        }
    }
}

/// Where argument memory `m`, a callee's, starts at call `c`, at a known offset, as a place the
/// calling function names: in its own frame, or in memory it reaches from its registers
/// (`ArgMemory::followed`, `behind`).
pub fn place_at(c: &RawCall, m: ArgMemory) -> Option<Place> {
    let offset = Offset::at(m.offset.exact()?);
    match m.followed(c)? {
        (Val::Stack(k), Pointers::NONE) => Some(Place::Frame(k + offset)),
        (held, pointers) => {
            let (reg, pointers, offset) = behind(&held, pointers, offset)?;
            Some(Place::Arg {
                reg,
                pointers,
                offset,
            })
        }
    }
}
