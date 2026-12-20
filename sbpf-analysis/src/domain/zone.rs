//! A zone: what is known of how the numbers a function's state names compare (`symbolic::Var`),
//! as bounds on their differences, `x - y ≤ c` (Miné, "A New Numerical Abstract Domain Based on
//! Difference-Bound Matrices", 2001). A bound on one number alone is one against zero.
//!
//! The bounds are closed through every number but zero: a bound through zero is composed when it is
//! asked for. Numbers bounded only against zero, as most are, then need no bound on each pair of
//! them, which a matrix closed through zero would hold.
//!
//! A symbol's multiple (`Var::Times`) is a number of its own, as a two-variables-per-inequality
//! domain would relate it (Simon, King and Howe, "Two Variables per Linear Inequality as an
//! Abstract Domain", 2002): where it first appears, it is given the symbol's bounds against zero,
//! and against each symbol whose multiple by the same factor is there, times the factor.

use crate::domain::{
    symbolic::{Affine, Base, Var},
    value::bounds_past_base,
};
use std::borrow::Cow;
use std::sync::Arc;

/// Bounds `x - y ≤ c`, closed through every number but zero: each the tightest the others imply on a
/// path not through zero. Sorted by `(x, y)`, and shared, as a function's state keeps one before
/// every instruction and a zone is small.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Zone {
    bounds: Arc<Vec<((Var, Var), i64)>>,
}

impl Zone {
    /// A zone of `bounds`, in any order, each pair once.
    fn of(mut bounds: Vec<((Var, Var), i64)>) -> Zone {
        if !bounds.is_sorted_by_key(|&(pair, _)| pair) {
            bounds.sort_unstable_by_key(|&(pair, _)| pair);
        }
        Zone {
            bounds: Arc::new(bounds),
        }
    }

    /// The bound on `x - y` the zone holds, if any: 0 for a number against itself.
    fn stored(&self, x: Var, y: Var) -> Option<i64> {
        if x == y {
            return Some(0);
        }
        let at = self.bounds.binary_search_by_key(&(x, y), |&(pair, _)| pair);
        at.ok().map(|i| self.bounds[i].1)
    }

    /// The bound on `x - y` the bounds imply: held, or through zero.
    fn closed_bound(&self, x: Var, y: Var) -> Option<i64> {
        let held = self.stored(x, y);
        if x == Var::Zero || y == Var::Zero || x == y {
            return held;
        }
        let through = self
            .stored(x, Var::Zero)
            .zip(self.stored(Var::Zero, y))
            .and_then(|(a, b)| a.checked_add(b));
        match (held, through) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The bound on `x - y`, if any: 0 for a number against itself. A symbol's multiple not there
    /// yet is given its bounds first (see the module's documentation).
    pub fn bound(&self, x: Var, y: Var) -> Option<i64> {
        let missing = |v: Var| matches!(v, Var::Times(..)) && !self.bounds_any(|w| w == v);
        if !missing(x) && !missing(y) {
            return self.closed_bound(x, y);
        }
        let mut viewed = Cow::Borrowed(self);
        for v in [x, y] {
            if missing(v) {
                viewed.to_mut().view(v);
            }
        }
        viewed.closed_bound(x, y)
    }

    /// Whether `x - y ≤ c` is known.
    pub fn proves(&self, x: Var, y: Var, c: i64) -> bool {
        self.bound(x, y).is_some_and(|b| b <= c)
    }

    /// `v`, a symbol's multiple not there yet, given the symbol's bounds times its factor: against
    /// zero, and against each symbol whose multiple by the same factor is there.
    fn view(&mut self, v: Var) {
        let Var::Times(s, factor) = v else {
            return;
        };
        if self.bounds_any(|w| w == v) {
            return;
        }
        let mut others = vec![(Var::Zero, Var::Zero)];
        others.extend(
            self.bounds
                .iter()
                .flat_map(|&((x, y), _)| [x, y])
                .filter_map(|w| match w {
                    Var::Times(t, f) if f == factor && t != s => Some((w, Var::Sym(t))),
                    _ => None,
                }),
        );
        others.sort_unstable();
        others.dedup();
        let symbol = Var::Sym(s);
        let derived: Vec<(Var, Var, i64)> = others
            .into_iter()
            .flat_map(|(w, unit)| {
                let times = |b: Option<i64>| b.and_then(|b| b.checked_mul(factor));
                [
                    times(self.closed_bound(symbol, unit)).map(|c| (v, w, c)),
                    times(self.closed_bound(unit, symbol)).map(|c| (w, v, c)),
                ]
            })
            .flatten()
            .collect();
        for (x, y, c) in derived {
            self.closed_with(x, y, c);
        }
    }

    /// `x - y ≤ c` added, and every bound tightened through it, so the zone stays closed. False
    /// where it contradicts the bounds there, as on an edge no execution takes; the zone is then
    /// left as it was.
    pub fn add(&mut self, x: Var, y: Var, c: i64) -> bool {
        self.view(x);
        self.view(y);
        self.closed_with(x, y, c)
    }

    /// `x - y ≤ c` added as `add` does, its numbers already there or plain.
    fn closed_with(&mut self, x: Var, y: Var, c: i64) -> bool {
        if self.closed_bound(x, y).is_some_and(|b| b <= c) {
            return true;
        }
        if self
            .closed_bound(y, x)
            .is_some_and(|b| b.checked_add(c).is_none_or(|cycle| cycle < 0))
        {
            return false;
        }
        // The bounds into `x` and out of `y`, themselves included.
        let (mut into_x, mut from_y) = (vec![(x, 0)], vec![(y, 0)]);
        for &((i, j), b) in self.bounds.iter() {
            if j == x {
                into_x.push((i, b));
            }
            if i == y {
                from_y.push((j, b));
            }
        }
        let mut bounds = (*self.bounds).clone();
        let mut added = Vec::new();
        for &(i, a) in &into_x {
            for &(j, b) in &from_y {
                let Some(through) = a.checked_add(c).and_then(|ac| ac.checked_add(b)) else {
                    continue;
                };
                // Not through zero: that bound is composed when asked for.
                let through_zero = (i != x && x == Var::Zero) || (j != y && y == Var::Zero);
                if i == j || through_zero {
                    continue;
                }
                match bounds.binary_search_by_key(&(i, j), |&(pair, _)| pair) {
                    Ok(at) => bounds[at].1 = bounds[at].1.min(through),
                    Err(_) => added.push(((i, j), through)),
                }
            }
        }
        if !added.is_empty() {
            // The tightest of each pair added; duplicates sort together.
            added.sort_unstable();
            added.dedup_by_key(|&mut (pair, _)| pair);
            bounds.extend(added);
            bounds.sort_unstable_by_key(|&(pair, _)| pair);
        }
        self.bounds = Arc::new(bounds);
        true
    }

    /// `x = y + k`, `x` a number with no bounds yet: `y`'s bounds, moved by `k`, so the zone stays
    /// closed. Where `x` has bounds, as `equate` adds them.
    pub fn define(&mut self, x: Var, y: Var, k: i64) {
        self.view(y);
        if x == y || self.bounds_any(|v| v == x) {
            self.equate(x, y, k);
            return;
        }
        let Some(minus) = k.checked_neg() else {
            return;
        };
        let mut bounds = (*self.bounds).clone();
        bounds.extend([((x, y), k), ((y, x), minus)]);
        for &((i, j), c) in self.bounds.iter() {
            // x - j = (y - j) + k; i - x = (i - y) - k; through zero, composed when asked for.
            if y == Var::Zero {
                continue;
            }
            if i == y
                && let Some(c) = c.checked_add(k)
            {
                bounds.push(((x, j), c));
            }
            if j == y
                && let Some(c) = c.checked_sub(k)
            {
                bounds.push(((i, x), c));
            }
        }
        *self = Zone::of(bounds);
    }

    /// This zone with each `x = y + k` of `defined`, as `define` adds it, at once: the numbers
    /// defined have no bounds yet, nor are among those they are defined from.
    pub fn defined(&self, defined: &[(Var, Var, i64)]) -> Zone {
        if defined.is_empty() {
            return self.clone();
        }
        let mut zone = self.clone();
        for &(_, y, _) in defined {
            zone.view(y);
        }
        let fresh =
            |x: Var| !zone.bounds_any(|v| v == x) && defined.iter().all(|&(_, y, _)| y != x);
        let (at_once, one_by_one): (Vec<_>, Vec<_>) = defined
            .iter()
            .copied()
            .partition(|&(x, y, _)| x != y && fresh(x));
        let at_once: Vec<_> = at_once
            .into_iter()
            .filter(|&(_, _, k)| k.checked_neg().is_some())
            .collect();
        // `v` itself, and each number defined from it, with how far past it each is; through
        // zero, `v` alone, as a bound through zero is composed when asked for.
        let named = |v: Var| {
            let defined = at_once
                .iter()
                .filter(move |&&(_, y, _)| y == v && v != Var::Zero)
                .map(|&(x, _, k)| (x, k));
            std::iter::once((v, 0)).chain(defined)
        };
        let mut bounds = Vec::new();
        // Each defined number against what it is defined from, and against each other number
        // defined from the same.
        for &(x, y, k) in &at_once {
            let apart = named(y).filter(|&(w, _)| w != x);
            bounds.extend(apart.filter_map(|(w, j)| Some(((x, w), k.checked_sub(j)?))));
            bounds.push(((y, x), -k));
        }
        // Each bound `i - j ≤ c`, carried to every pair of the numbers `i` and `j` name:
        // `(i + a) - (j + b) ≤ c + a - b`.
        for &((i, j), c) in zone.bounds.iter() {
            for (x, a) in named(i) {
                let carried =
                    named(j).filter_map(|(y, b)| Some(((x, y), c.checked_add(a)?.checked_sub(b)?)));
                bounds.extend(carried.filter(|&((x, y), _)| x != y));
            }
        }
        bounds.sort_unstable();
        bounds.dedup_by_key(|&mut (pair, _)| pair);
        let mut zone = Zone::of(bounds);
        for (x, y, k) in one_by_one {
            zone.define(x, y, k);
        }
        zone
    }

    /// `x - y = k`: both bounds.
    pub fn equate(&mut self, x: Var, y: Var, k: i64) -> bool {
        k.checked_neg()
            .is_some_and(|minus| self.add(x, y, k) && self.add(y, x, minus))
    }

    /// Whether both are the same bounds, shared or not.
    pub fn same(&self, other: &Zone) -> bool {
        Arc::ptr_eq(&self.bounds, &other.bounds) || self.bounds == other.bounds
    }

    /// Whether any bound is on a number `on` holds to.
    pub fn bounds_any(&self, on: impl Fn(Var) -> bool) -> bool {
        self.bounds.iter().any(|&((x, y), _)| on(x) || on(y))
    }

    /// The bounds both zones imply, each the weaker of the two: what holds on either path, on each
    /// pair either holds, so that one implied through zero on one path is kept where the other
    /// holds it. Closed, as both are.
    pub fn join(&self, other: &Zone) -> Zone {
        if self.same(other) {
            return self.clone();
        }
        let mut pairs: Vec<(Var, Var)> = self
            .bounds
            .iter()
            .chain(other.bounds.iter())
            .map(|&(pair, _)| pair)
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let bounds = pairs
            .into_iter()
            .filter_map(|(x, y)| {
                let weaker = self.closed_bound(x, y)?.max(other.closed_bound(x, y)?);
                Some(((x, y), weaker))
            })
            .collect();
        Zone::of(bounds)
    }

    /// This zone, at a loop's head, widened by `next`, what the paths coming back to it give
    /// joined with it: only the bounds `next` keeps no weaker, so that a bound loosening on
    /// every round is dropped and the rounds end.
    pub fn widened(&self, next: &Zone) -> Zone {
        if self.same(next) {
            return self.clone();
        }
        let bounds = self
            .bounds
            .iter()
            .filter(|&&((x, y), a)| next.closed_bound(x, y).is_some_and(|b| b <= a))
            .copied()
            .collect();
        Zone::of(bounds)
    }

    /// Only the bounds between numbers `keep` holds to.
    pub fn projected(&self, keep: impl Fn(Var) -> bool) -> Zone {
        if !self.bounds_any(|v| !keep(v)) {
            return self.clone();
        }
        let bounds = self
            .bounds
            .iter()
            .filter(|&&((x, y), _)| keep(x) && keep(y))
            .copied()
            .collect();
        Zone::of(bounds)
    }

    /// Each number renamed by `rename`, one to one.
    pub fn renamed(&self, rename: impl Fn(Var) -> Var) -> Zone {
        let bounds = self
            .bounds
            .iter()
            .map(|&((x, y), c)| ((rename(x), rename(y)), c))
            .collect();
        Zone::of(bounds)
    }
}

/// The lowest and highest number `a` may be, as `zone` bounds it.
pub(crate) fn hull(zone: &Zone, a: Affine) -> (Option<i64>, Option<i64>) {
    if a.base != Base::Zero {
        return (None, None);
    }
    bounds_past_base(a, zone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::symbolic::{Def, Loc, Sym, Var};
    use crate::sbpf::registers::*;

    fn sym(n: u32) -> Sym {
        Sym {
            at: Def::Join(n),
            loc: Loc::Reg(R1),
            earlier: false,
        }
    }

    fn s(n: u32) -> Var {
        Var::Sym(sym(n))
    }

    #[test]
    fn bounds_close_through_one_another() {
        // s1 - r3 ≤ -1 and s2 - s1 ≤ 4: s2 - r3 ≤ 3.
        let mut z = Zone::default();
        assert!(z.add(s(1), Var::Entry(R3), -1));
        assert!(z.add(s(2), s(1), 4));
        assert_eq!(z.bound(s(2), Var::Entry(R3)), Some(3));
        // A looser bound adds nothing; a tighter one tightens what goes through it.
        assert!(z.add(s(2), s(1), 9));
        assert_eq!(z.bound(s(2), Var::Entry(R3)), Some(3));
        assert!(z.add(s(2), s(1), 0));
        assert_eq!(z.bound(s(2), Var::Entry(R3)), Some(-1));
    }

    #[test]
    fn a_number_defined_by_another_takes_its_bounds() {
        // 0 ≤ s1 ≤ 8 and s1 - r3 ≤ -1; s2 = s1 + 4.
        let mut z = Zone::default();
        z.add(s(1), Var::Zero, 8);
        z.add(Var::Zero, s(1), 0);
        z.add(s(1), Var::Entry(R3), -1);
        let mut by_closure = z.clone();
        z.define(s(2), s(1), 4);
        by_closure.equate(s(2), s(1), 4);
        assert_eq!(z, by_closure);
        assert_eq!(z.bound(s(2), Var::Zero), Some(12));
        assert_eq!(z.bound(Var::Zero, s(2)), Some(-4));
        assert_eq!(z.bound(s(2), Var::Entry(R3)), Some(3));
    }

    #[test]
    fn numbers_defined_at_once_are_bounded_against_one_another_as_one_by_one() {
        // s1 - s2 ≤ 0 and 0 ≤ s2 ≤ 8; s3 = s1, s4 = s2 + 4, s5 = s2 - 1.
        let mut z = Zone::default();
        z.add(s(1), s(2), 0);
        z.add(s(2), Var::Zero, 8);
        z.add(Var::Zero, s(2), 0);
        let defined = [(s(3), s(1), 0), (s(4), s(2), 4), (s(5), s(2), -1)];
        let at_once = z.defined(&defined);
        let mut one_by_one = z.clone();
        for (x, y, k) in defined {
            one_by_one.define(x, y, k);
        }
        assert_eq!(at_once, one_by_one);
        // With what they were defined from projected away, as a join renames the numbers each
        // path names.
        let renamed = at_once.projected(|v| ![s(1), s(2)].contains(&v));
        assert_eq!(renamed.bound(s(3), s(4)), Some(-4));
        assert_eq!(renamed.bound(s(5), s(4)), Some(-5));
        assert_eq!(renamed.bound(s(4), Var::Zero), Some(12));
    }

    #[test]
    fn a_contradiction_is_refused() {
        // s ≥ 8, then s ≤ 4.
        let mut z = Zone::default();
        assert!(z.add(Var::Zero, s(1), -8));
        let before = z.clone();
        assert!(!z.add(s(1), Var::Zero, 4));
        assert_eq!(z, before);
    }

    #[test]
    fn a_join_keeps_the_weaker_bound_both_have() {
        let mut a = Zone::default();
        a.equate(s(1), Var::Zero, 0);
        let mut b = Zone::default();
        b.equate(s(1), Var::Zero, 8);
        b.add(s(2), Var::Zero, 1);
        let j = a.join(&b);
        // 0 ≤ s1 ≤ 8; nothing of s2, which only one has.
        assert_eq!(j.bound(s(1), Var::Zero), Some(8));
        assert_eq!(j.bound(Var::Zero, s(1)), Some(0));
        assert_eq!(j.bound(s(2), Var::Zero), None);
    }

    #[test]
    fn widening_drops_a_bound_that_loosens() {
        // s1 = 0, then 0 ≤ s1 ≤ 8: the lower bound holds, the upper does not.
        let mut first = Zone::default();
        first.equate(s(1), Var::Zero, 0);
        let mut next = Zone::default();
        next.add(s(1), Var::Zero, 8);
        next.add(Var::Zero, s(1), 0);
        let w = first.widened(&first.join(&next));
        assert_eq!(w.bound(Var::Zero, s(1)), Some(0));
        assert_eq!(w.bound(s(1), Var::Zero), None);
    }

    #[test]
    fn projection_and_renaming_keep_what_they_are_asked_to() {
        let mut z = Zone::default();
        z.add(s(1), Var::Entry(R3), 0);
        z.add(s(2), Var::Zero, 5);
        let p = z.projected(|v| v != s(2));
        assert_eq!(p.bound(s(2), Var::Zero), None);
        assert_eq!(p.bound(s(1), Var::Entry(R3)), Some(0));
        let r = z.renamed(|v| if v == s(1) { s(3) } else { v });
        assert_eq!(r.bound(s(3), Var::Entry(R3)), Some(0));
    }

    #[test]
    fn a_multiple_is_bounded_as_its_symbol_is() {
        // 0 ≤ s1 and s2 - s1 ≤ 1: 8·s2 - 8·s1 ≤ 8, so r3 ≤ 8·s2 gives r3 - 8·s1 ≤ 8.
        let mut z = Zone::default();
        assert!(z.add(Var::Zero, s(1), 0));
        assert!(z.add(s(2), s(1), 1));
        assert!(z.add(Var::Entry(R3), Var::Times(sym(2), 8), 0));
        assert_eq!(z.bound(Var::Zero, Var::Times(sym(2), 8)), None);
        assert_eq!(z.bound(Var::Entry(R3), Var::Times(sym(1), 8)), Some(8));
        assert_eq!(z.bound(Var::Zero, Var::Times(sym(1), 8)), Some(0));
    }

    #[test]
    fn a_join_keeps_a_bound_one_side_implies_through_zero_and_the_other_holds() {
        // s1 = 0 ≤ s2 on one path; s1 = s2 - 8 on the other: s1 ≤ s2 on both, whichever comes
        // first.
        let mut zero = Zone::default();
        zero.equate(s(1), Var::Zero, 0);
        zero.add(Var::Zero, s(2), 0);
        let mut below = Zone::default();
        below.equate(s(1), s(2), -8);
        for joined in [zero.join(&below), below.join(&zero)] {
            assert_eq!(joined.bound(s(1), s(2)), Some(0));
        }
    }
}
