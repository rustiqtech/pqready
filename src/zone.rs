//! A zone: what is known of how the numbers a function's state names compare (`symbolic::Var`),
//! as bounds on their differences, `x - y ≤ c` (Miné, "A New Numerical Abstract Domain Based on
//! Difference-Bound Matrices", 2001). A bound on one number alone is one against zero.

use crate::symbolic::Var;
use std::sync::Arc;

/// Bounds `x - y ≤ c`, closed: each the tightest the others imply. Sorted by `(x, y)`, and
/// shared, as a function's state keeps one before every instruction and a zone is small.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Zone {
    bounds: Arc<Vec<((Var, Var), i64)>>,
}

impl Zone {
    /// A zone of `bounds`, in any order, each pair once.
    fn of(mut bounds: Vec<((Var, Var), i64)>) -> Zone {
        bounds.sort_unstable_by_key(|&(pair, _)| pair);
        Zone {
            bounds: Arc::new(bounds),
        }
    }

    /// The bound on `x - y`, if any: 0 for a number against itself.
    pub fn bound(&self, x: Var, y: Var) -> Option<i64> {
        if x == y {
            return Some(0);
        }
        let at = self.bounds.binary_search_by_key(&(x, y), |&(pair, _)| pair);
        at.ok().map(|i| self.bounds[i].1)
    }

    /// Whether `x - y ≤ c` is known.
    pub fn proves(&self, x: Var, y: Var, c: i64) -> bool {
        self.bound(x, y).is_some_and(|b| b <= c)
    }

    /// `x - y ≤ c` added, and every bound tightened through it, so the zone stays closed. False
    /// where it contradicts the bounds there, as on an edge no execution takes; the zone is then
    /// left as it was.
    pub fn add(&mut self, x: Var, y: Var, c: i64) -> bool {
        if self.proves(x, y, c) {
            return true;
        }
        if self
            .bound(y, x)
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
        for &(i, a) in &into_x {
            for &(j, b) in &from_y {
                let Some(through) = a.checked_add(c).and_then(|ac| ac.checked_add(b)) else {
                    continue;
                };
                if i == j {
                    continue;
                }
                match bounds.iter_mut().find(|(pair, _)| *pair == (i, j)) {
                    Some((_, old)) => *old = (*old).min(through),
                    None => bounds.push(((i, j), through)),
                }
            }
        }
        *self = Zone::of(bounds);
        true
    }

    /// `x = y + k`, `x` a number with no bounds yet: `y`'s bounds, moved by `k`, so the zone stays
    /// closed. Where `x` has bounds, as `equate` adds them.
    pub fn define(&mut self, x: Var, y: Var, k: i64) {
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
            // x - j = (y - j) + k; i - x = (i - y) - k.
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

    /// The bounds both zones have, each the weaker of the two: what holds on either path. Closed,
    /// as both are.
    pub fn join(&self, other: &Zone) -> Zone {
        if self.same(other) {
            return self.clone();
        }
        let bounds = self
            .bounds
            .iter()
            .filter_map(|&((x, y), a)| Some(((x, y), a.max(other.bound(x, y)?))))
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
            .filter(|&&((x, y), a)| next.proves(x, y, a))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registers::*;
    use crate::symbolic::{Loc, Sym};

    fn s(n: u32) -> Var {
        Var::Sym(Sym {
            at: n,
            loc: Loc::Reg(R1),
            earlier: false,
        })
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
}
