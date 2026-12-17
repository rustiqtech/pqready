//! Closed forms: what rules see of a value (`Val`) and of an address (`Place`), the symbols of a
//! function's own state resolved away; and what a call is given, so (`RawCall`).

use crate::{
    domain::{const_set::ConstSet, offset::Offset, pointers::Pointers},
    sbpf::registers::{Reg, Regs},
};
use imbl::OrdMap;
use std::fmt;

/// An address the function can name.
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Place {
    /// Address in the function's own stack frame.
    Frame(Offset),
    /// Address `offset` bytes on from where register `reg` points on entry to the function, after
    /// following `pointers`.
    Arg {
        reg: Reg,
        pointers: Pointers,
        offset: Offset,
    },
}

impl fmt::Debug for Place {
    /// `Frame(-8)`; `Arg(r2, 8)`, 8 bytes into r2's memory; `Arg(r2[0], 8)`, 8 bytes on from the
    /// pointer at the start of r2's memory.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Place::Frame(o) => write!(f, "Frame({o:?})"),
            Place::Arg {
                reg,
                pointers,
                offset,
            } => {
                write!(f, "Arg({reg:?}")?;
                for at in pointers.as_slice() {
                    write!(f, "[{at}]")?;
                }
                write!(f, ", {offset:?})")
            }
        }
    }
}

impl Place {
    /// Address `offset` bytes into the memory register `reg` points to on entry.
    #[cfg(any(test, feature = "testing"))]
    pub const fn arg(reg: Reg, offset: Offset) -> Place {
        Place::Arg {
            reg,
            pointers: Pointers::NONE,
            offset,
        }
    }

    /// The offset past the base.
    pub(crate) const fn base_offset(self) -> Offset {
        match self {
            Place::Frame(o) | Place::Arg { offset: o, .. } => o,
        }
    }

    /// The same base, `delta` bytes further.
    pub fn offset(self, delta: i64) -> Place {
        match self {
            Place::Frame(o) => Place::Frame(o + delta),
            Place::Arg {
                reg,
                pointers,
                offset,
            } => Place::Arg {
                reg,
                pointers,
                offset: offset + delta,
            },
        }
    }

    /// The offset past the base, if known.
    #[inline]
    pub const fn offset_at(self) -> Option<i64> {
        self.base_offset().exact()
    }

    /// Whether the offset is known.
    #[inline]
    pub const fn has_known_offset(self) -> bool {
        self.offset_at().is_some()
    }

    /// The frame offset, if this is a place in the frame at a known offset.
    #[inline]
    pub const fn frame_at(self) -> Option<i64> {
        match self {
            Place::Frame(o) => o.exact(),
            Place::Arg { .. } => None,
        }
    }

    /// Whether both are in the same memory: the frame, or the memory reached from the same
    /// register by the same pointers.
    pub(crate) fn same_base(self, other: Place) -> bool {
        match (self, other) {
            (Place::Frame(_), Place::Frame(_)) => true,
            (
                Place::Arg {
                    reg: r,
                    pointers: p,
                    ..
                },
                Place::Arg {
                    reg: s,
                    pointers: q,
                    ..
                },
            ) => (r, p) == (s, q),
            _ => false,
        }
    }

    /// How many bytes this place is past `start`: the same base, and both offsets known.
    pub fn distance_from(self, start: Place) -> Option<i64> {
        let (k, s) = (self.offset_at()?, start.offset_at()?);
        self.same_base(start).then(|| k - s)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Val {
    #[default]
    Unknown,
    Consts(ConstSet),
    /// An address in memory reached from a register on entry to the current function: where it
    /// points, or after following pointers (see `Pointers`), plus an offset.
    Entry(Reg, Pointers, Offset),
    /// An address in the function's own stack frame: r10 on entry, plus an offset.
    Stack(Offset),
    /// The value read from this place: 1, 2, 4 or 8 bytes.
    Loaded(Place, u8),
}

impl Val {
    /// The place this value points to, when it is used as an address.
    pub fn place(&self) -> Option<Place> {
        match self {
            Val::Stack(o) => Some(Place::Frame(*o)),
            Val::Entry(reg, pointers, offset) => Some(Place::Arg {
                reg: *reg,
                pointers: *pointers,
                offset: *offset,
            }),
            // A pointer read from a known offset of memory reached from a register: one pointer
            // more to follow, where the path allows.
            Val::Loaded(
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                8,
            ) => Some(Place::Arg {
                reg: *reg,
                pointers: pointers.then(offset.exact()?)?,
                offset: Offset::ZERO,
            }),
            _ => None,
        }
    }

    /// The frame offset, if this is a stack address at a known offset.
    #[inline]
    pub const fn stack_at(&self) -> Option<i64> {
        match self {
            Val::Stack(o) => o.exact(),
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

/// The value that is the number `c`.
pub fn consts(c: i64) -> Val {
    Val::Consts(ConstSet::from([c]))
}

/// The known 8-byte slots of a function's own stack frame, closed (`Value::closed`): frame offset
/// and value. Persistent, so that keeping a copy at every call shares what the copies have in
/// common.
pub type Slots = OrdMap<i64, Val>;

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
