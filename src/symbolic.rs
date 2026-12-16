//! Which value a location holds, beyond what it is (`constprop::Val`): an identity. Two locations
//! with the same identity hold the same value, so a store through `r6 + r1` and a load through
//! `r2 + r1` are known to use the same index even where what `r1` is has been widened to a range.
//!
//! An identity is an affine form (`Affine`): a base (zero, a register's value on entry, or the
//! frame pointer), plus a symbol, plus a constant. A symbol (`Sym`) is the value a location held
//! when control last reached a join where the paths disagree on it, as SSA's φ names it; the
//! numbers identities name are compared in a zone (`zone::Zone`). A value loaded from memory is
//! known by the address it was loaded from (`Ident::Loaded`), until the next join.

use crate::registers::Reg;

/// A location a function's state follows: a register, or the 8-byte slot of its own frame at this
/// offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Loc {
    Reg(Reg),
    Slot(i32),
}

/// The value location `loc` held when control last reached the block at position `at`, a join; or,
/// `earlier`, when it reached it the time before, while a state coming back to the block is being
/// joined there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sym {
    pub at: u32,
    pub loc: Loc,
    pub earlier: bool,
}

/// A number a function's state names: zero, a register's value on entry, the frame pointer on
/// entry, or a symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Var {
    Zero,
    Entry(Reg),
    Frame,
    Sym(Sym),
}

/// What an affine form is counted from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Base {
    Zero,
    Entry(Reg),
    Frame,
}

impl Base {
    /// The number this base is.
    pub fn var(self) -> Var {
        match self {
            Base::Zero => Var::Zero,
            Base::Entry(r) => Var::Entry(r),
            Base::Frame => Var::Frame,
        }
    }
}

/// `base + sym + k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Affine {
    pub base: Base,
    pub sym: Option<Sym>,
    pub k: i64,
}

impl Affine {
    /// The constant `k`.
    pub const fn number(k: i64) -> Affine {
        Affine {
            base: Base::Zero,
            sym: None,
            k,
        }
    }

    /// `base`'s value.
    pub const fn of(base: Base) -> Affine {
        Affine {
            base,
            sym: None,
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

    /// `a + b`, where it is affine: at most one base and one symbol between them.
    pub fn added(a: Affine, b: Affine) -> Option<Affine> {
        let base = match (a.base, b.base) {
            (Base::Zero, base) | (base, Base::Zero) => base,
            _ => return None,
        };
        let sym = match (a.sym, b.sym) {
            (None, sym) | (sym, None) => sym,
            _ => return None,
        };
        Some(Affine {
            base,
            sym,
            k: a.k.checked_add(b.k)?,
        })
    }

    /// `a - b`, where it is affine: `b`'s base and symbol, if any, are `a`'s, and cancel.
    pub fn subtracted(a: Affine, b: Affine) -> Option<Affine> {
        let base = match (a.base, b.base) {
            (base, Base::Zero) => base,
            (x, y) if x == y => Base::Zero,
            _ => return None,
        };
        let sym = match (a.sym, b.sym) {
            (sym, None) => sym,
            (x, y) if x == y => None,
            _ => return None,
        };
        Some(Affine {
            base,
            sym,
            k: a.k.checked_sub(b.k)?,
        })
    }

    /// `a - b` as `x - y + k`, two numbers and a constant, where it is one: what is left once the
    /// terms both have cancel is at most one number added and one taken away. Either may be zero.
    pub fn difference(a: Affine, b: Affine) -> Option<(Var, Var, i64)> {
        let mut terms: Vec<(Var, i64)> = Vec::new();
        let mut add = |v: Var, by: i64| {
            if v == Var::Zero {
                return;
            }
            match terms.iter_mut().find(|(w, _)| *w == v) {
                Some((_, n)) => *n += by,
                None => terms.push((v, by)),
            }
        };
        add(a.base.var(), 1);
        add(b.base.var(), -1);
        if let Some(s) = a.sym {
            add(Var::Sym(s), 1);
        }
        if let Some(s) = b.sym {
            add(Var::Sym(s), -1);
        }
        terms.retain(|&(_, n)| n != 0);
        let (mut x, mut y) = (Var::Zero, Var::Zero);
        for (v, n) in terms {
            match n {
                1 if x == Var::Zero => x = v,
                -1 if y == Var::Zero => y = v,
                _ => return None,
            }
        }
        Some((x, y, a.k.checked_sub(b.k)?))
    }

    /// The number this value is past its base: its symbol, or zero.
    pub fn sym_var(self) -> Var {
        self.sym.map_or(Var::Zero, Var::Sym)
    }
}

/// Which value a location holds: an affine form, or the value loaded from an address, `size`
/// bytes of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ident {
    Affine(Affine),
    Loaded(Affine, u8),
}

impl Ident {
    /// The symbol it names, if any.
    pub fn sym(self) -> Option<Sym> {
        match self {
            Ident::Affine(a) | Ident::Loaded(a, _) => a.sym,
        }
    }

    /// This identity with every symbol joined at `at` marked as from the visit before (see
    /// `Sym::earlier`).
    pub fn earlier_at(self, at: u32) -> Ident {
        let mark = |a: Affine| Affine {
            sym: a.sym.map(|s| Sym {
                earlier: s.earlier || s.at == at,
                ..s
            }),
            ..a
        };
        match self {
            Ident::Affine(a) => Ident::Affine(mark(a)),
            Ident::Loaded(a, size) => Ident::Loaded(mark(a), size),
        }
    }

    /// Whether it names a symbol from the visit before.
    pub fn is_earlier(self) -> bool {
        self.sym().is_some_and(|s| s.earlier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registers::*;

    fn sym(loc: Loc) -> Sym {
        Sym {
            at: 1,
            loc,
            earlier: false,
        }
    }

    #[test]
    fn an_index_added_to_an_address_keeps_both() {
        let r1 = Affine::of(Base::Entry(R1));
        let index = Affine {
            sym: Some(sym(Loc::Reg(R1))),
            ..Affine::number(0)
        };
        let address = Affine::added(r1, index).and_then(|a| a.plus(8));
        let expected = Affine {
            base: Base::Entry(R1),
            sym: Some(sym(Loc::Reg(R1))),
            k: 8,
        };
        assert_eq!(address, Some(expected));
        // Two addresses or two indices do not add up to one affine form.
        assert_eq!(Affine::added(r1, r1), None);
        assert_eq!(Affine::added(index, index), None);
        // What two values share cancels.
        assert_eq!(
            Affine::subtracted(expected, r1),
            index.plus(8),
            "an address less its base"
        );
    }

    #[test]
    fn a_difference_is_two_numbers_and_a_constant() {
        let s = sym(Loc::Reg(R1));
        let index = Affine {
            sym: Some(s),
            ..Affine::number(1)
        };
        let length = Affine::of(Base::Entry(R3));
        assert_eq!(
            Affine::difference(index, length),
            Some((Var::Sym(s), Var::Entry(R3), 1))
        );
        // r1 + s against r1 + 8: the base cancels.
        let at = |k| Affine {
            base: Base::Entry(R1),
            sym: Some(s),
            k,
        };
        assert_eq!(
            Affine::difference(at(0), Affine::of(Base::Entry(R1)).plus(8).unwrap()),
            Some((Var::Sym(s), Var::Zero, -8))
        );
        // Two numbers taken away: no difference of two.
        let two = Affine::difference(Affine::number(0), Affine::added(index, length).unwrap());
        assert_eq!(two, None);
    }
}
