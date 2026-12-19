//! What a location holds as a function's state follows it (`Value`): its identity, the constants it
//! may be, or those it is not and the numbers it may be, and the values equal where it is zero;
//! with the arithmetic on values the interpreter follows.

use crate::{
    domain::{
        alternatives::Alternatives,
        closed::{Place, Val, consts},
        symbolic::{Affine, Base, Ident, Sym, Term, Var},
        zone::Zone,
    },
    lattice::{const_set::ConstSet, join::Merge, offset::Offset, wrapped::Wrapped},
    model::addressing::Addressing,
};
use std::sync::Arc;

/// Larger constant sets collapse to unknown.
pub const MAX_SET: usize = 16;

/// What a location holds, as a function's state follows it: which value it is (`symbolic::Ident`),
/// where known, and the constants it may be, where they are few (`MAX_SET`), or else those it is
/// not (`excluded`), as a call's result is where it is none of its cases' (`called`), and the
/// numbers it may be, read unsigned (`within`), as unsigned comparisons and a callee's result
/// bound them (every number where its constants are known: see `bounds`); and, for a value an
/// exclusive or and an or of values compute, the values equal where it is zero
/// (`equal_when_zero`), as an unrolled comparison tests them. A zone bounds the numbers identities
/// name (`zone::Zone`); what the rules see of a value is its closed form, a `Val`
/// (`Value::closed`). Where its identity is not known, as where two paths' values of different
/// bases join, what it may be is kept where it is few things (`alts`, `alternatives`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Value {
    pub(crate) ident: Option<Ident>,
    pub(crate) consts: Option<ConstSet>,
    pub(crate) excluded: Option<ConstSet>,
    pub(crate) within: Wrapped,
    pub(crate) equal_when_zero: Equalities,
    pub(crate) alts: Option<Arc<Alternatives>>,
}

/// What `a` and `b`, two paths' values of one location, may be where their join's identity is not
/// known (`Alternatives::either`, `Value::alternatives`): at a loop's head (`Merge::Widen`), only where that is what `a`
/// may be already, so that the rounds end.
pub(crate) fn joined_alts(a: &Value, b: &Value, how: Merge) -> Option<Arc<Alternatives>> {
    let mine = a.alternatives()?;
    let either = mine.either(&b.alternatives()?)?;
    let kept = how == Merge::Join || either == mine;
    // Only numbers, or one identity, a value says without alternatives.
    let more = either.idents().len() > 1 || !either.idents().is_empty() && either.numbers.is_some();
    (kept && more).then(|| Arc::new(either))
}

/// Pairs of values, each equal to the other where a value is zero (`Value::equal_when_zero`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Equalities(pub(crate) Option<Arc<[(Ident, Ident)]>>);

impl Equalities {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &(Ident, Ident)> {
        self.0.iter().flat_map(|pairs| pairs.iter())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl FromIterator<(Ident, Ident)> for Equalities {
    fn from_iter<I: IntoIterator<Item = (Ident, Ident)>>(pairs: I) -> Equalities {
        let pairs: Vec<(Ident, Ident)> = pairs.into_iter().collect();
        Equalities((!pairs.is_empty()).then(|| pairs.into()))
    }
}

impl Value {
    /// The constant `k`.
    pub(crate) fn number(k: i64) -> Value {
        Value {
            ident: Some(Ident::Affine(Affine::number(k))),
            consts: Some(ConstSet::from([k])),
            ..Value::default()
        }
    }

    /// The value with identity `ident`: a constant where it is one; else no constants known.
    pub(crate) fn of(ident: Ident) -> Value {
        match ident {
            Ident::Affine(a) if let Some(k) = a.constant() => Value::number(k),
            _ => Value {
                ident: Some(ident),
                ..Value::default()
            },
        }
    }

    /// One of the constants `set`, which value not known beyond that unless it is one.
    pub(crate) fn one_of(set: ConstSet) -> Value {
        Value {
            ident: (set.len() == 1)
                .then(|| set.first().map(|&k| Ident::Affine(Affine::number(k))))
                .flatten(),
            consts: Some(set),
            ..Value::default()
        }
    }

    /// What a load of `width` bytes reads where this value is stored in them: the low `width`
    /// bytes, its constants cut to them, and its identity where it fits, as a value loaded from as
    /// many bytes or fewer does.
    pub(crate) fn truncated(&self, width: u8) -> Value {
        if width >= 8 {
            return self.clone();
        }
        let fits = matches!(self.ident, Some(Ident::Loaded(_, n)) if n <= width);
        let consts = self.consts.as_ref().map(|set| fitting(set, width));
        match (fits, consts) {
            (true, consts) => Value {
                ident: self.ident,
                consts,
                ..Value::default()
            },
            (false, Some(set)) => Value::one_of(set),
            (false, None) => Value::default(),
        }
    }

    /// The symbols it names: its identity's, and those of the values equal where it is zero.
    pub(crate) fn named(&self) -> impl Iterator<Item = Sym> + '_ {
        let pairs = self.equal_when_zero.iter().flat_map(|&(a, b)| [a, b]);
        self.ident.into_iter().chain(pairs).filter_map(Ident::named)
    }

    /// Its identity, where it is an affine form.
    pub(crate) fn affine(&self) -> Option<Affine> {
        match self.ident {
            Some(Ident::Affine(a)) => Some(a),
            _ => None,
        }
    }

    /// The address this value is, used as one (`Ident::as_address`).
    pub(crate) fn address(&self) -> Option<Affine> {
        self.ident?.as_address()
    }

    /// Whether anything is known of it.
    pub(crate) fn is_known(&self) -> bool {
        self.ident.is_some()
            || self.consts.is_some()
            || self.excluded.is_some()
            || !self.within.is_all()
            || self.alts.is_some()
    }

    /// What it may be, as alternatives: its own; the numbers its constants are on; its identity
    /// where it names no symbol; or else the numbers it may be, where bounded; None where it may be
    /// anything.
    pub(crate) fn alternatives(&self) -> Option<Alternatives> {
        if let Some(alts) = &self.alts {
            return Some((**alts).clone());
        }
        match self.ident {
            Some(i) if self.consts.is_none() && i.named().is_none() => Some(Alternatives::ident(i)),
            _ => Some(self.bounds())
                .filter(|b| !b.is_all())
                .map(Alternatives::numbers),
        }
    }

    /// The numbers it may be, read unsigned: those its constants are on, or else `within`.
    pub(crate) fn bounds(&self) -> Wrapped {
        match &self.consts {
            Some(set) => Wrapped::holding(set.iter().copied()).unwrap_or(Wrapped::ALL),
            None => self.within,
        }
    }

    /// This value plus `k`.
    pub(crate) fn plus(&self, k: i64) -> Value {
        if k == 0 {
            return self.clone();
        }
        Value {
            ident: self
                .affine()
                .and_then(|a| a.plus(k))
                .map(Ident::Affine)
                .or_else(|| self.address().and_then(|a| a.plus(k)).map(Ident::Affine)),
            consts: self
                .consts
                .as_ref()
                .map(|set| set.iter().map(|&c| c.wrapping_add(k)).collect()),
            within: match self.consts {
                Some(_) => Wrapped::ALL,
                None => self.within.plus(k),
            },
            alts: self
                .alts
                .as_ref()
                .and_then(|alts| alts.plus(k))
                .map(Arc::new),
            ..Value::default()
        }
    }

    /// This value plus `k`, the numbers it may be moved as `addressing` takes an address moved
    /// (`Addressing::moved`).
    pub(crate) fn moved(&self, k: i64, addressing: Addressing) -> Value {
        let mut moved = self.plus(k);
        if moved.consts.is_none() {
            moved.within = addressing.moved(self.bounds(), moved.within);
        }
        moved
    }

    /// What the rules see of this value (`Val`), its offsets bounded by `zone`: its constants; an
    /// address in the frame, in memory reached from a register on entry, or in a block handed out;
    /// or a value loaded from a place; failing those, the numbers it may be, where bounded.
    pub(crate) fn closed(&self, zone: &Zone) -> Val {
        if let Some(c) = &self.consts {
            return Val::Consts(c.clone());
        }
        let unknown = || match self.within.is_all() {
            true => Val::Unknown,
            false => Val::Within(self.within),
        };
        match self.ident {
            Some(Ident::Affine(a)) => match a.base {
                Base::Frame => Val::Stack(offset_in(a, zone)),
                Base::Arg { reg, pointers } => Val::Entry(reg, pointers, offset_in(a, zone)),
                Base::Fresh(_) => Val::Fresh(offset_in(a, zone)),
                Base::Zero if a.term == Term::None => consts(a.k),
                _ => unknown(),
            },
            Some(Ident::Loaded(a, size)) => {
                place_in(a, zone).map_or_else(unknown, |p| Val::Loaded(p, size))
            }
            None => unknown(),
        }
    }
}

#[cfg(any(test, feature = "testing"))]
impl Value {
    /// The value whose closed form is `v`, for tests that make up values: constants, an address
    /// at an exact offset, or a value loaded from one.
    pub(crate) fn closing_to(v: &Val) -> Value {
        let at = |place: &Place| {
            let (base, offset) = match *place {
                Place::Frame(o) => (Base::Frame, o),
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                } => (Base::Arg { reg, pointers }, offset),
            };
            let exact = offset.exact().expect("an exact offset");
            Affine::of(base).plus(exact).expect("an offset in range")
        };
        match v {
            Val::Unknown => Value::default(),
            Val::Within(within) => Value {
                within: *within,
                ..Value::default()
            },
            Val::Consts(set) => Value::one_of(set.clone()),
            Val::Loaded(place, size) => Value::of(Ident::Loaded(at(place), *size)),
            v => Value::of(Ident::Affine(at(&v.place().expect("an address")))),
        }
    }
}

/// The least and greatest number `a` may be past its base, as `zone` bounds its term.
pub(crate) fn bounds_past_base(a: Affine, zone: &Zone) -> (Option<i64>, Option<i64>) {
    let Some((x, y, k)) = Affine::difference(a.past_base(), Affine::number(0)) else {
        return (None, None);
    };
    let add = |b: Option<i64>| b.and_then(|b| k.checked_add(b));
    let sub = |b: Option<i64>| b.and_then(|b| k.checked_sub(b));
    match (x, y) {
        (Var::Zero, Var::Zero) => (Some(k), Some(k)),
        (x, Var::Zero) => (sub(zone.bound(Var::Zero, x)), add(zone.bound(x, Var::Zero))),
        (Var::Zero, y) => (sub(zone.bound(y, Var::Zero)), add(zone.bound(Var::Zero, y))),
        _ => (None, None),
    }
}

/// The offset `a` is past its base, as far as `zone` bounds its term.
pub(crate) fn offset_in(a: Affine, zone: &Zone) -> Offset {
    match a.term {
        Term::None => Offset::at(a.k),
        _ => {
            let (lo, hi) = bounds_past_base(a, zone);
            Offset::between(lo, hi).unwrap_or(Offset::ANY)
        }
    }
}

/// The place address `a` is, as far as `zone` bounds it: none for a constant address or one in a
/// block handed out.
pub(crate) fn place_in(a: Affine, zone: &Zone) -> Option<Place> {
    let offset = offset_in(a, zone);
    match a.base {
        Base::Frame => Some(Place::Frame(offset)),
        Base::Arg { reg, pointers } => Some(Place::Arg {
            reg,
            pointers,
            offset,
        }),
        Base::Zero | Base::Fresh(_) => None,
    }
}

/// `a + b`: constants pairwise (unknown past `MAX_SET`); identities as affine forms add
/// (`Affine::added`); an address and a number not affine, the address plus a number not known, as
/// an index into its memory; a number and a pointer read from memory, an address behind it. The
/// numbers one may be, plus the other's one constant, moved as `addressing` takes an address moved
/// (`Addressing::moved`): of two operands, one a single constant, the other it takes as the
/// address, the constant being how far it moves; else the first, failing that the second.
pub(crate) fn added(a: &Value, b: &Value, addressing: Addressing) -> Value {
    let consts = match (&a.consts, &b.consts) {
        (Some(x), Some(y)) if x.len() * y.len() <= MAX_SET => Some(
            x.iter()
                .flat_map(|&p| y.iter().map(move |&q| p.wrapping_add(q)))
                .collect(),
        ),
        _ => None,
    };
    let ident = match (a.affine(), b.affine()) {
        (Some(x), Some(y)) => Affine::added(x, y),
        (Some(x), None) | (None, Some(x)) => {
            let other = if a.affine().is_some() { b } else { a };
            if x.base != Base::Zero {
                Some(Affine {
                    term: Term::Unknown,
                    k: 0,
                    ..x
                })
            } else {
                other.address().and_then(|p| Affine::added(p, x))
            }
        }
        (None, None) => None,
    };
    let single = |v: &Value| v.consts.as_ref().filter(|c| c.len() == 1)?.first().copied();
    let exact = match (single(a), single(b)) {
        (Some(k), None) => b.within.plus(k),
        (None, Some(k)) => a.within.plus(k),
        _ => Wrapped::ALL,
    };
    let within = match (&consts, single(a), single(b)) {
        (Some(_), _, _) => Wrapped::ALL,
        (None, Some(_), None) => addressing.moved(b.bounds(), exact),
        (None, None, Some(_)) => addressing.moved(a.bounds(), exact),
        (None, _, _) => match addressing.moved(a.bounds(), exact) {
            from_a if from_a != exact => from_a,
            _ => addressing.moved(b.bounds(), exact),
        },
    };
    Value {
        ident: ident.map(Ident::Affine),
        consts,
        within,
        ..Value::default()
    }
}

/// What two paths' values `a` and `b`, joined, are not, where their constants joined (`consts`)
/// are not known: what each is not, by its exclusions, or as it is none but its constants.
pub(crate) fn joined_excluded(a: &Value, b: &Value, consts: &Option<ConstSet>) -> Option<ConstSet> {
    if consts.is_some() {
        return None;
    }
    let set = match ((&a.excluded, &a.consts), (&b.excluded, &b.consts)) {
        ((Some(x), _), (Some(y), _)) => x & y,
        ((Some(x), _), (None, Some(c))) | ((None, Some(c)), (Some(x), _)) => x - c,
        _ => return None,
    };
    Some(set).filter(|set| !set.is_empty())
}

/// The numbers two paths' values `a` and `b`, joined, may be, where their constants joined
/// (`consts`) are not known: the smallest arc holding both's (`Value::bounds`), or, merged as
/// `Merge::Widen` has it, every number where that is more than `a`'s, so that a bound moving at a
/// loop's head ends.
pub(crate) fn joined_within(
    a: &Value,
    b: &Value,
    consts: &Option<ConstSet>,
    how: Merge,
) -> Wrapped {
    if consts.is_some() {
        return Wrapped::ALL;
    }
    let hull = a.bounds().hull(b.bounds());
    match how {
        Merge::Widen if hull != a.bounds() => Wrapped::ALL,
        _ => hull,
    }
}

/// The constants in `set` cut to their low `width` bytes, as a load of that many bytes reads them
/// (zero-extended).
pub(crate) fn fitting(set: &ConstSet, width: u8) -> ConstSet {
    match width {
        8.. => set.clone(),
        w => set.iter().map(|&c| c & ((1_i64 << (8 * w)) - 1)).collect(),
    }
}

/// The constants a load of `size` bytes reads `from` bytes into `width` bytes each holding one of
/// `set`, little-endian: none past them.
pub(crate) fn part_of(set: &ConstSet, width: u8, from: i64, size: u8) -> Option<ConstSet> {
    let fits = from >= 0 && from + i64::from(size) <= i64::from(width);
    fits.then(|| fitting(&set.iter().map(|&c| c >> (8 * from)).collect(), size))
}

/// Whether `ident` names one value: not an address or a value loaded from one at an offset not
/// known (`Term::Unknown`), or in memory named among many (`Base::is_singular`), which may be any
/// of many.
pub(crate) fn names_one(ident: Ident) -> bool {
    match ident {
        Ident::Affine(a) | Ident::Loaded(a, _) => a.term != Term::Unknown && a.base.is_singular(),
    }
}
