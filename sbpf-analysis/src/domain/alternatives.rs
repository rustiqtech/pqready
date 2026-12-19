//! What a location may be where no one identity names it: one of a few identities, or one of some
//! numbers. Where the identities are addresses this is a points-to set (Andersen, "Program Analysis
//! and Specialization for the C Programming Language", 1994), each address naming the memory it
//! points into as the value-set analysis of binaries does (Balakrishnan and Reps, "WYSINWYX: What
//! You See Is Not What You eXecute", TOPLAS 2010). A value keeps them where paths with different
//! bases join (`value::Value::alts`); a word a function leaves its callers is them in its own terms
//! (`store::Word`).

use crate::{
    domain::symbolic::{Affine, Base, Block, Ident, Term},
    lattice::wrapped::Wrapped,
};
use smallvec::SmallVec;

/// The most identities kept; one more and only the numbers they may be are.
pub const MAX_ALTERNATIVES: usize = 16;

/// One of `idents`, identities naming no symbol, each once and in order; or one of `numbers`, read
/// unsigned (none: only the identities). Empty: nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Alternatives {
    idents: SmallVec<[Ident; 1]>,
    pub numbers: Option<Wrapped>,
}

impl Alternatives {
    /// Identity `ident`, which names no symbol.
    pub fn ident(ident: Ident) -> Alternatives {
        debug_assert!(ident.named().is_none());
        Alternatives {
            idents: [ident].into_iter().collect(),
            numbers: None,
        }
    }

    /// One of `numbers`.
    pub fn numbers(numbers: Wrapped) -> Alternatives {
        Alternatives {
            idents: SmallVec::new(),
            numbers: Some(numbers),
        }
    }

    /// The identities, in order.
    pub fn idents(&self) -> &[Ident] {
        &self.idents
    }

    /// The one identity, where it is that and no numbers.
    pub fn only(&self) -> Option<Ident> {
        match (self.idents.as_slice(), self.numbers) {
            ([ident], None) => Some(*ident),
            _ => None,
        }
    }

    /// The blocks handed out it may be the start of.
    pub fn blocks(&self) -> impl Iterator<Item = Block> + '_ {
        self.idents.iter().filter_map(|i| match i {
            Ident::Affine(Affine {
                base: Base::Fresh(block),
                term: Term::None,
                k: 0,
            }) => Some(*block),
            _ => None,
        })
    }

    /// What either may be: the identities of both, up to `MAX_ALTERNATIVES`, and the smallest arc
    /// holding either's numbers; None past that many, or where the numbers may be any.
    pub fn either(&self, other: &Alternatives) -> Option<Alternatives> {
        let mut idents = self.idents.clone();
        for &i in &other.idents {
            if let Err(at) = idents.binary_search(&i) {
                idents.insert(at, i);
            }
        }
        let numbers = match (self.numbers, other.numbers) {
            (Some(a), Some(b)) => Some(a.hull(b)),
            (a, b) => a.or(b),
        };
        let bounded = numbers.is_none_or(|n| !n.is_all());
        (idents.len() <= MAX_ALTERNATIVES && bounded).then_some(Alternatives { idents, numbers })
    }

    /// Each as `f` takes it, where it takes each; the numbers kept.
    pub fn mapped(&self, f: impl Fn(Ident) -> Option<Ident>) -> Option<Alternatives> {
        let mut out = Alternatives {
            idents: SmallVec::new(),
            numbers: self.numbers,
        };
        for &i in &self.idents {
            out = out.either(&Alternatives::ident(f(i)?))?;
        }
        Some(out)
    }

    /// The same without the identities `gone` takes, as where they no longer name what they did.
    pub fn without(&self, gone: impl Fn(Ident) -> bool) -> Alternatives {
        Alternatives {
            idents: self.idents.iter().copied().filter(|&i| !gone(i)).collect(),
            numbers: self.numbers,
        }
    }

    /// The addresses it may be, where it is only addresses (`Ident::as_address`).
    pub fn addresses(&self) -> Option<SmallVec<[Affine; 4]>> {
        if self.numbers.is_some() {
            return None;
        }
        self.idents.iter().map(|i| i.as_address()).collect()
    }

    /// Each plus `k`: each address moved, and the numbers; None where one is not an address.
    pub fn plus(&self, k: i64) -> Option<Alternatives> {
        let moved = self.mapped(|i| i.as_address()?.plus(k).map(Ident::Affine))?;
        Some(Alternatives {
            numbers: self.numbers.map(|n| n.plus(k)),
            ..moved
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbpf::registers::{R1, R2};

    fn entry(reg: crate::sbpf::registers::Reg, k: i64) -> Ident {
        Ident::Affine(Affine::of(Base::entry(reg)).plus(k).unwrap())
    }

    #[test]
    fn either_holds_each_identity_once_in_one_order() {
        let (a, b) = (
            Alternatives::ident(entry(R1, 0)),
            Alternatives::ident(entry(R2, 8)),
        );
        let ab = a.either(&b).unwrap();
        assert_eq!(ab, b.either(&a).unwrap());
        assert_eq!(ab.either(&a).unwrap(), ab);
        assert_eq!(ab.idents().len(), 2);
        assert_eq!(ab.only(), None);
        assert_eq!(a.only(), Some(entry(R1, 0)));
    }

    #[test]
    fn past_the_most_identities_nothing_is_kept() {
        let one = |k: i64| Alternatives::ident(entry(R1, 8 * k));
        let most = (1..MAX_ALTERNATIVES as i64).fold(one(0), |s, k| s.either(&one(k)).unwrap());
        assert!(most.either(&one(MAX_ALTERNATIVES as i64)).is_none());
        let any = Alternatives::numbers(Wrapped::ALL);
        assert!(one(0).either(&any).is_none());
    }

    #[test]
    fn moving_moves_each_address_and_the_numbers() {
        let both = Alternatives::ident(entry(R1, 0))
            .either(&Alternatives::numbers(Wrapped::from_to(16, 32)))
            .unwrap();
        let moved = both.plus(8).unwrap();
        assert_eq!(moved.idents(), [entry(R1, 8)]);
        assert_eq!(moved.numbers, Some(Wrapped::from_to(24, 40)));
        assert_eq!(moved.addresses(), None);
    }
}
