//! Memory an effect acts on, named in a function's own terms (`ArgMemory`): from where a register
//! points on entry, through pointers read on the way, at an offset, of a length. Translated through
//! a call into the caller's terms (`ArgMemory::through_call`), and read at a call (`keys_at`).

use crate::{
    domain::{
        closed::{Place, Val},
        const_set::ConstSet,
        join::{Join, Merge},
        offset::Offset,
        pointers::Pointers,
    },
    interpret::call::RawCall,
    observe::snapshots::AtCall,
    program::regions::{self, DataRegion},
    sbpf::registers::Reg,
    semantics::addressing::Addressing,
};
use std::collections::BTreeSet;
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
        for at in self.pointers.as_slice() {
            write!(f, "[{at}]->")?;
        }
        write!(f, "[{:?}]", self.offset)
    }
}

/// How many bytes argument memory covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Len {
    /// Fixed in the body: 8 bytes per unrolled pair.
    Fixed(i64),
    /// Taken from a register on entry, as r3 for sol_memcmp_.
    Reg(Reg),
    /// Everything from the start up: written memory only.
    Unbounded,
}

impl Memory {
    /// This memory and `other` as one, where they differ only in offsets (see
    /// `ArgMemory::widened`).
    pub(super) fn widened(self, other: Memory) -> Option<Memory> {
        match (self, other) {
            (Memory::Arg(a), Memory::Arg(b)) => a.widened(b).map(Memory::Arg),
            (Memory::OffStack, Memory::OffStack) => Some(Memory::OffStack),
            (Memory::Unknown, Memory::Unknown) => Some(Memory::Unknown),
            _ => None,
        }
    }

    /// Memory a callee reads, in the calling function's terms (`ArgMemory::through_call`).
    pub(super) fn through_call(self, c: &RawCall) -> Option<Memory> {
        match self {
            Memory::Arg(m) => m.through_call(c),
            Memory::OffStack => Some(Memory::OffStack),
            Memory::Unknown => Some(Memory::Unknown),
        }
    }

    /// Memory a callee writes or locates, in the calling function's terms
    /// (`ArgMemory::located_through`).
    pub(super) fn located_through(self, c: &RawCall, addressing: Addressing) -> Option<Memory> {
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
    pub(super) fn widened(self, other: ArgMemory) -> Option<ArgMemory> {
        let same = (self.reg, self.pointers, self.len) == (other.reg, other.pointers, other.len);
        same.then(|| ArgMemory {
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
    pub(super) fn located_through(self, c: &RawCall, addressing: Addressing) -> Option<Memory> {
        let len = self.len.through_call(c);
        let Some((held, pointers)) = self.followed(c) else {
            return Some(Memory::Unknown);
        };
        match (&held, pointers.is_none()) {
            (Val::Stack(_) | Val::Consts(_) | Val::Fresh(_), true) => None,
            _ => Some(located(&held, pointers, self.offset, len, addressing)),
        }
    }

    /// What this memory's register holds at call `c`, and the pointers left to follow from there:
    /// those the caller keeps in its own frame read from the slots known at the call. None where
    /// such a slot is not known.
    pub(super) fn followed(self, c: &RawCall) -> Option<(Val, Pointers)> {
        let (mut held, mut pointers) = (c[self.reg].clone(), self.pointers);
        while let (Val::Stack(k), Some((first, rest))) = (&held, pointers.split_first()) {
            let slot = k.exact()?.checked_add(first)?;
            held = c.slot(Place::Frame(Offset::at(slot)))?;
            pointers = rest;
        }
        Some((held, pointers))
    }

    /// The memory this one copies, where it is the caller's frame from offset `k`: 8-byte slots
    /// each holding 8 bytes the caller loaded from consecutive offsets of memory it reaches from
    /// one register, over the whole fixed length. The memory is then that one, as it was when
    /// loaded.
    pub(super) fn copied_from(self, c: &RawCall, k: i64) -> Option<(Reg, Pointers, Offset)> {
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

/// The memory `offset` bytes on from address `held`, after following `pointers`, `len` bytes, where
/// it is written: memory reached from one of the function's registers (`behind`); else, where
/// `held` is a number the offset leaves out of the stack as `addressing` takes it moved
/// (`Addressing::off_stack`), memory outside it, as the VM has every access within one region of
/// its memory map; else memory not told apart.
pub(super) fn located(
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
pub(super) fn arg_or_unknown(reached: Option<(Reg, Pointers, Offset)>, len: Len) -> Memory {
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
/// caller read from such memory, followed by `pointers`. None for any other address, or past the pointers
/// a path holds.
pub(super) fn behind(
    held: &Val,
    pointers: Pointers,
    offset: Offset,
) -> Option<(Reg, Pointers, Offset)> {
    match held {
        Val::Entry(i, before, moved) if pointers.is_none() => Some((*i, *before, offset + *moved)),
        Val::Entry(i, before, moved) => Some((
            *i,
            before.then_all(pointers.moved(moved.exact()?)?)?,
            offset,
        )),
        Val::Loaded(
            Place::Arg {
                reg,
                pointers: before,
                offset: at,
            },
            8,
        ) => Some((*reg, before.then(at.exact()?)?.then_all(pointers)?, offset)),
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

/// Where argument memory starts at a call, in the calling function's terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Start {
    /// At this offset in the calling function's frame.
    Frame(i64),
    /// At one of these addresses, in the program's data or elsewhere.
    Data(ConstSet),
}

/// Where argument memory `m` starts given what call `c` is given, where the analysis knows its
/// offset: the register's stack address or addresses. With one pointer, the register is a stack
/// address whose slot that far on holds such an address.
pub fn start_at(c: &AtCall, m: ArgMemory) -> Option<Start> {
    let offset = m.offset.exact()?;
    let pointer = m.pointers.split_first();
    let base = match (pointer, c.raw[m.reg].stack_at()) {
        (None, Some(k)) => Start::Frame(k),
        (None, None) => Start::Data(c.regs[m.reg].clone()?),
        (Some((at, Pointers::NONE)), Some(k)) => {
            match c.slot(Place::Frame(Offset::at(k.checked_add(at)?)))? {
                Val::Consts(s) => Start::Data(s),
                v => Start::Frame(v.stack_at()?),
            }
        }
        _ => return None,
    };
    Some(match base {
        Start::Frame(k) => Start::Frame(k.checked_add(offset)?),
        Start::Data(s) => Start::Data(s.iter().filter_map(|a| a.checked_add(offset)).collect()),
    })
}

/// The 32-byte keys argument memory `m` can hold given what call `c` is given, where the analysis
/// knows where it starts (`start_at`) and its bytes: four known 8-byte stack slots, or 32 bytes of
/// the program's data.
pub fn keys_at(c: &AtCall, m: ArgMemory, regions: &[DataRegion]) -> BTreeSet<[u8; 32]> {
    match start_at(c, m) {
        Some(Start::Frame(k)) => c.key_on_stack(k).into_iter().collect(),
        Some(Start::Data(addresses)) => addresses
            .into_iter()
            .filter_map(|a| regions::entry_at(regions, u64::try_from(a).ok()?))
            .collect(),
        None => BTreeSet::new(),
    }
}
