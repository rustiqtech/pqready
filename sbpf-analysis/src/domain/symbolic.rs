//! Which value a location holds: its identity. Two locations with the same identity hold the same
//! value, so a store through `r6 + r1` and a load through `r2 + r1` are known to use the same index
//! however far `r1` ranges.
//!
//! An identity is an affine form (`Affine`): a base (zero, memory reached from a register on
//! entry, through pointers read on the way, or the frame pointer), plus a term (a symbol, or a
//! number not known), plus a constant; or the value loaded from such an address (`Ident::Loaded`).
//! A symbol (`Sym`) names a value as SSA does (Cytron et al., "Efficiently Computing Static Single
//! Assignment Form and the Control Dependence Graph", 1991): the value a location held when control
//! last reached a join where the paths disagree on it, its φ; or the value an instruction computed
//! the last time it ran, where the state follows no other identity for it. A term is a symbol times
//! a factor, as a pointer stepping 8 bytes for each round of a counter is: a derived induction
//! variable (Allen, Cocke and Kennedy, "Reduction of Operator Strength", 1981). The numbers
//! identities name are compared in a zone (`zone::Zone`).

use crate::{
    domain::pointers::{Pointers, Step},
    sbpf::registers::Reg,
};

/// A location a function's state follows: a register, the 8-byte slot of its own frame at this
/// offset, or the word an allocator keeps its cursor in (`model::allocator::Allocator`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Loc {
    Reg(Reg),
    Slot(i32),
    Cursor,
}

/// Where a symbol's value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Def {
    /// The join at the block at this position.
    Join(u32),
    /// The instruction at this index.
    Computed(u32),
}

/// The value location `loc` held when control last reached a join (`Def::Join`), or, `earlier`,
/// when it reached it the time before, while a state coming back to the block is being joined
/// there; or the value the instruction at `at` (`Def::Computed`) last left in `loc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sym {
    pub at: Def,
    pub loc: Loc,
    pub earlier: bool,
}

impl Sym {
    /// Whether it is a φ of the block at position `at`.
    pub fn joined_at(self, at: u32) -> bool {
        self.at == Def::Join(at)
    }

    /// Whether an instruction computed it.
    pub fn is_computed(self) -> bool {
        matches!(self.at, Def::Computed(_))
    }
}

/// A block an allocator hands out, as a function names it: by the instruction that hands it out
/// there (`site`), a store to the cursor or a call, and which of the blocks one call there hands out
/// it is (`nth`), as a callee may yield one block and leave others in memory; 0 for a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Block {
    pub site: u32,
    pub nth: u32,
}

impl Block {
    /// The block a store to the cursor at instruction `site` hands out.
    pub const fn stored_at(site: u32) -> Block {
        Block { site, nth: 0 }
    }
}

/// A number a function's state names: zero, a register's value on entry, the frame pointer on
/// entry, the start of the block an allocator last handed out at an instruction (`Base::Fresh`), a
/// symbol, or a symbol times a factor of 2 or more, a number of its own whose bounds are derived
/// from the symbol's where it first appears (see `zone::Zone`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Var {
    Zero,
    Entry(Reg),
    Frame,
    Fresh(Block),
    Sym(Sym),
    Times(Sym, i64),
}

impl Var {
    /// The symbol it is, or is a multiple of.
    pub fn sym(self) -> Option<Sym> {
        match self {
            Var::Sym(s) | Var::Times(s, _) => Some(s),
            _ => None,
        }
    }

    /// `v` times `factor`, where that is a number a zone names: `v` itself for 1, and a symbol's
    /// multiple for more.
    fn times(v: Var, factor: i64) -> Option<Var> {
        match (v, factor) {
            (v, 1) => Some(v),
            (Var::Sym(s), f) if f >= 2 => Some(Var::Times(s, f)),
            _ => None,
        }
    }

    /// This number with `rename` applied to its symbol.
    pub fn renamed(self, rename: impl Fn(Sym) -> Sym) -> Var {
        match self {
            Var::Sym(s) => Var::Sym(rename(s)),
            Var::Times(s, f) => Var::Times(rename(s), f),
            v => v,
        }
    }
}

/// What an affine form is counted from: zero; memory reached from register `reg` on entry,
/// following `pointers`, each the 8 bytes at an offset into the memory before (none: where the
/// register points); the frame pointer on entry; or the start of a block an allocator last handed
/// out (`Block`), by a store to its cursor or a call yielding it or leaving it in memory
/// (`model::allocator::Allocator`), which no memory the function reached before then is part of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Base {
    Zero,
    Arg { reg: Reg, pointers: Pointers },
    Frame,
    Fresh(Block),
}

impl Base {
    /// Register `reg`'s value on entry, or where it points.
    pub const fn entry(reg: Reg) -> Base {
        Base::Arg {
            reg,
            pointers: Pointers::NONE,
        }
    }

    /// Whether it names one memory: reached from a register through a path naming one
    /// (`Pointers::is_singular`), or not reached through pointers at all.
    pub fn is_singular(self) -> bool {
        match self {
            Base::Arg { pointers, .. } => pointers.is_singular(),
            Base::Zero | Base::Frame | Base::Fresh(_) => true,
        }
    }

    /// The number this base is in a zone; none for a pointer read from memory.
    pub fn var(self) -> Option<Var> {
        match self {
            Base::Zero => Some(Var::Zero),
            Base::Arg {
                reg,
                pointers: Pointers::NONE,
            } => Some(Var::Entry(reg)),
            Base::Arg { .. } => None,
            Base::Frame => Some(Var::Frame),
            Base::Fresh(block) => Some(Var::Fresh(block)),
        }
    }
}

/// What an affine form adds to its base besides a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Term {
    None,
    /// A symbol times a factor, never 0.
    Sym(Sym, i64),
    /// A number not known, as an index into memory may be: no two are the same value.
    Unknown,
}

/// `base + term + k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Affine {
    pub base: Base,
    pub term: Term,
    pub k: i64,
}

impl Affine {
    /// The constant `k`.
    pub const fn number(k: i64) -> Affine {
        Affine {
            base: Base::Zero,
            term: Term::None,
            k,
        }
    }

    /// `base`'s value.
    pub const fn of(base: Base) -> Affine {
        Affine {
            base,
            term: Term::None,
            k: 0,
        }
    }

    /// The symbol `sym`.
    pub const fn sym(sym: Sym) -> Affine {
        Affine {
            base: Base::Zero,
            term: Term::Sym(sym, 1),
            k: 0,
        }
    }

    /// This value plus `k`.
    pub fn plus(self, k: i64) -> Option<Affine> {
        Some(Affine {
            k: self.k.checked_add(k)?,
            ..self
        })
    }

    /// The constant this is, if it is one.
    pub fn constant(self) -> Option<i64> {
        (self.base == Base::Zero && self.term == Term::None).then_some(self.k)
    }

    /// `a + b`: at most one base between them, but an argument added to a frame address, which is
    /// an index into the frame; and the terms added, those of two symbols giving a number not
    /// known.
    pub fn added(a: Affine, b: Affine) -> Option<Affine> {
        let (base, indexed) = match (a.base, b.base) {
            (Base::Zero, base) | (base, Base::Zero) => (base, false),
            (Base::Frame, Base::Arg { .. }) | (Base::Arg { .. }, Base::Frame) => {
                (Base::Frame, true)
            }
            _ => return None,
        };
        let term = if indexed {
            Term::Unknown
        } else {
            Term::sum(a.term, b.term)
        };
        Some(Affine {
            base,
            term,
            k: a.k.checked_add(b.k)?,
        })
    }

    /// `a - b`: `b`'s base, if any, is `a`'s, and cancels; the terms subtracted.
    pub fn subtracted(a: Affine, b: Affine) -> Option<Affine> {
        let base = match (a.base, b.base) {
            (base, Base::Zero) => base,
            (x, y) if x == y => Base::Zero,
            _ => return None,
        };
        Some(Affine {
            base,
            term: Term::sum(a.term, b.term.negated()),
            k: a.k.checked_sub(b.k)?,
        })
    }

    /// This number times `factor`; none for an address.
    pub fn scaled(self, factor: i64) -> Option<Affine> {
        if self.base != Base::Zero {
            return None;
        }
        let term = match self.term {
            _ if factor == 0 => Term::None,
            Term::Sym(s, f) => Term::Sym(s, f.checked_mul(factor)?),
            term => term,
        };
        Some(Affine {
            base: Base::Zero,
            term,
            k: self.k.checked_mul(factor)?,
        })
    }

    /// This value's term and constant: the number it is past its base.
    pub fn past_base(self) -> Affine {
        Affine {
            base: Base::Zero,
            ..self
        }
    }

    /// `a - b` as `x - y + k`, two numbers and a constant, where it is one: what is left once the
    /// terms both have cancel is at most one number added and one taken away, a symbol's multiple
    /// being a number of its own (`Var::Times`). Either may be zero. None where a factor overflows.
    pub fn difference(a: Affine, b: Affine) -> Option<(Var, Var, i64)> {
        let (added, taken, k) = Affine::sum(a, b)?;
        match (added.as_slice(), taken.as_slice()) {
            ([], []) => Some((Var::Zero, Var::Zero, k)),
            ([x], []) => Some((*x, Var::Zero, k)),
            ([], [y]) => Some((Var::Zero, *y, k)),
            ([x], [y]) => Some((*x, *y, k)),
            _ => None,
        }
    }

    /// `a - b` as numbers added, numbers taken away and a constant, each number once, a symbol's
    /// multiple being a number of its own (`Var::Times`), where the terms both have cancel. None
    /// where a number is not known (`Term::Unknown`), a base names none, or a factor overflows.
    pub fn sum(a: Affine, b: Affine) -> Option<(Vec<Var>, Vec<Var>, i64)> {
        let mut terms: Vec<(Var, i64)> = Vec::new();
        let mut add = |v: Var, by: i64| -> Option<()> {
            if v == Var::Zero {
                return Some(());
            }
            match terms.iter_mut().find(|(w, _)| *w == v) {
                Some((_, n)) => *n = n.checked_add(by)?,
                None => terms.push((v, by)),
            }
            Some(())
        };
        if a.base != b.base {
            add(a.base.var()?, 1)?;
            add(b.base.var()?, -1)?;
        }
        for (term, by) in [(a.term, 1), (b.term, -1)] {
            match term {
                Term::None => {}
                Term::Sym(s, f) => add(Var::Sym(s), f.checked_mul(by)?)?,
                Term::Unknown => return None,
            }
        }
        terms.retain(|&(_, n)| n != 0);
        let (mut added, mut taken) = (Vec::new(), Vec::new());
        for (v, n) in terms {
            match n {
                n if n > 0 => added.push(Var::times(v, n)?),
                n => taken.push(Var::times(v, n.checked_neg()?)?),
            }
        }
        Some((added, taken, a.k.checked_sub(b.k)?))
    }

    /// The symbol it names, if any.
    pub fn named(self) -> Option<Sym> {
        match self.term {
            Term::Sym(s, _) => Some(s),
            _ => None,
        }
    }

    /// The number this value's term is, as a zone names it: zero, its symbol or the symbol's
    /// multiple; none where it is not known, or a negative multiple.
    pub fn term_var(self) -> Option<Var> {
        match self.term {
            Term::None => Some(Var::Zero),
            Term::Sym(s, f) => Var::times(Var::Sym(s), f),
            Term::Unknown => None,
        }
    }

    /// This value with every symbol joined at `at` from the visit before (see `Sym::earlier`).
    pub fn earlier_at(self, at: u32) -> Affine {
        match self.term {
            Term::Sym(s, f) if s.joined_at(at) => Affine {
                term: Term::Sym(Sym { earlier: true, ..s }, f),
                ..self
            },
            _ => self,
        }
    }

    /// Whether it names a symbol from the visit before.
    pub fn is_earlier(self) -> bool {
        self.named().is_some_and(|s| s.earlier)
    }
}

impl Term {
    /// `a + b`: a symbol's multiples add up, to none where they cancel; two symbols are a number
    /// not known.
    fn sum(a: Term, b: Term) -> Term {
        match (a, b) {
            (Term::None, t) | (t, Term::None) => t,
            (Term::Sym(x, f), Term::Sym(y, g)) if x == y => match f.checked_add(g) {
                Some(0) => Term::None,
                Some(h) => Term::Sym(x, h),
                None => Term::Unknown,
            },
            _ => Term::Unknown,
        }
    }

    /// `-t`.
    fn negated(self) -> Term {
        match self {
            Term::Sym(s, f) => f.checked_neg().map_or(Term::Unknown, |g| Term::Sym(s, g)),
            t => t,
        }
    }
}

/// Which value a location holds: an affine form, or the value loaded from an address, `size`
/// bytes of it. A value loaded is known by where it was loaded from, as a provenance: two loads
/// from one address with a store between have the same identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ident {
    Affine(Affine),
    Loaded(Affine, u8),
}

impl Ident {
    /// The symbol it names, if any.
    pub fn named(self) -> Option<Sym> {
        match self {
            Ident::Affine(a) | Ident::Loaded(a, _) => a.named(),
        }
    }

    /// This identity with every symbol joined at `at` from the visit before.
    pub fn earlier_at(self, at: u32) -> Ident {
        match self {
            Ident::Affine(a) => Ident::Affine(a.earlier_at(at)),
            Ident::Loaded(a, size) => Ident::Loaded(a.earlier_at(at), size),
        }
    }

    /// Whether it names a symbol from the visit before.
    pub fn is_earlier(self) -> bool {
        self.named().is_some_and(|s| s.earlier)
    }

    /// The address this value is, used as one: an affine form, or an 8-byte pointer loaded from
    /// memory reached from a register, one pointer more to follow (`Pointers`), at the offset it
    /// was loaded from where that is known.
    pub fn as_address(self) -> Option<Affine> {
        match self {
            Ident::Affine(a) => Some(a),
            Ident::Loaded(
                Affine {
                    base: Base::Arg { reg, pointers },
                    term,
                    k,
                },
                8,
            ) => {
                let step = match term {
                    Term::None => Step::Exact(k),
                    Term::Sym(..) | Term::Unknown => Step::Inexact,
                };
                Some(Affine::of(Base::Arg {
                    reg,
                    pointers: pointers.then(step),
                }))
            }
            Ident::Loaded(..) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::pointers::Pointers;
    use crate::sbpf::registers::*;

    fn sym(loc: Loc) -> Sym {
        Sym {
            at: Def::Join(1),
            loc,
            earlier: false,
        }
    }

    #[test]
    fn an_index_added_to_an_address_keeps_both() {
        let r1 = Affine::of(Base::entry(R1));
        let index = Affine::sym(sym(Loc::Reg(R1)));
        let address = Affine::added(r1, index).and_then(|a| a.plus(8));
        let expected = Affine {
            base: Base::entry(R1),
            term: Term::Sym(sym(Loc::Reg(R1)), 1),
            k: 8,
        };
        assert_eq!(address, Some(expected));
        // Two addresses do not add up to one; two indices add up to an index not known.
        assert_eq!(Affine::added(r1, r1), None);
        let other = Affine::sym(sym(Loc::Reg(R2)));
        assert_eq!(
            Affine::added(index, other).map(|a| a.term),
            Some(Term::Unknown)
        );
        // One symbol added to itself is its multiple.
        let twice = Term::Sym(sym(Loc::Reg(R1)), 2);
        assert_eq!(Affine::added(index, index).map(|a| a.term), Some(twice));
        // An argument added to a frame address is an index into the frame.
        let frame = Affine::added(Affine::of(Base::Frame), r1).unwrap();
        assert_eq!((frame.base, frame.term), (Base::Frame, Term::Unknown));
        // What two values share cancels.
        assert_eq!(Affine::subtracted(expected, r1), index.plus(8));
    }

    #[test]
    fn a_difference_is_two_numbers_and_a_constant() {
        let s = sym(Loc::Reg(R1));
        let index = Affine::sym(s).plus(1).unwrap();
        let length = Affine::of(Base::entry(R3));
        assert_eq!(
            Affine::difference(index, length),
            Some((Var::Sym(s), Var::Entry(R3), 1))
        );
        // r1 + s against r1 + 8: the base cancels, even behind a pointer.
        let behind = Base::Arg {
            reg: R1,
            pointers: Pointers::at(0),
        };
        let at = |k| Affine {
            base: behind,
            term: Term::Sym(s, 1),
            k,
        };
        let eight = Affine::of(behind).plus(8).unwrap();
        assert_eq!(
            Affine::difference(at(0), eight),
            Some((Var::Sym(s), Var::Zero, -8))
        );
        // A number not known has no difference.
        let unknown = Affine {
            term: Term::Unknown,
            ..length
        };
        assert_eq!(Affine::difference(unknown, length), None);
    }

    #[test]
    fn a_multiple_of_a_symbol_is_a_number_of_its_own() {
        // r3 - 8·s: the multiple is a number in the zone; with r3 - s the factors differ.
        let s = sym(Loc::Reg(R6));
        let eight = Affine::sym(s).scaled(8).unwrap();
        let length = Affine::of(Base::entry(R3));
        assert_eq!(
            Affine::difference(length, eight),
            Some((Var::Entry(R3), Var::Times(s, 8), 0))
        );
        // A length less what was compared: r3 - 8·s, its multiple negated.
        let left = Affine::subtracted(length, eight).unwrap();
        assert_eq!(left.term, Term::Sym(s, -8));
        assert_eq!(
            Affine::difference(left, Affine::number(0)),
            Some((Var::Entry(R3), Var::Times(s, 8), 0))
        );
        // Two different multiples of one symbol leave no difference of two numbers.
        let three = Affine::sym(s).scaled(3).unwrap();
        assert_eq!(
            Affine::difference(eight, three).map(|(x, ..)| x),
            Some(Var::Times(s, 5))
        );
        assert_eq!(Affine::number(4).scaled(8), Some(Affine::number(32)));
        // A factor whose negation overflows leaves no difference, rather than overflowing.
        let least = Affine {
            term: Term::Sym(s, i64::MIN),
            ..Affine::number(0)
        };
        assert_eq!(Affine::difference(Affine::number(0), least), None);
        assert_eq!(Affine::of(Base::Frame).scaled(2), None);
    }

    #[test]
    fn a_pointer_loaded_is_an_address_one_pointer_further() {
        let loaded = Ident::Loaded(Affine::of(Base::entry(R2)).plus(8).unwrap(), 8);
        let expected = Affine::of(Base::Arg {
            reg: R2,
            pointers: Pointers::at(8),
        });
        assert_eq!(loaded.as_address(), Some(expected));
        // Fewer than 8 bytes are not a pointer.
        let byte = Ident::Loaded(Affine::of(Base::entry(R2)), 1);
        assert_eq!(byte.as_address(), None);
    }
}
