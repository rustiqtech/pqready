//! A set of constants (`ConstSet`), as small as the sets the interpreter keeps: none, one, or a few
//! shared. Values are cloned at every step of the interpreter, and most hold one constant, so a set
//! of one is kept inline and a larger one shared, rather than allocated anew for each clone as a
//! `BTreeSet` is. Ordered, compared and printed as a `BTreeSet<i64>` is.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{BitAnd, BitOr, Bound, RangeBounds, Sub};
use std::sync::Arc;

/// A set of constants. Each set has one form: no constants, one, or two or more, sorted.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ConstSet(Repr);

#[derive(Clone, Default, PartialEq, Eq)]
enum Repr {
    #[default]
    Empty,
    One(i64),
    Many(Arc<[i64]>),
}

impl ConstSet {
    /// The empty set.
    pub const fn new() -> ConstSet {
        ConstSet(Repr::Empty)
    }

    /// The set of `sorted`, ascending without repeats.
    fn of_sorted(sorted: Vec<i64>) -> ConstSet {
        debug_assert!(sorted.is_sorted_by(|a, b| a < b));
        ConstSet(match sorted[..] {
            [] => Repr::Empty,
            [k] => Repr::One(k),
            _ => Repr::Many(sorted.into()),
        })
    }

    /// Its constants, ascending.
    pub fn as_slice(&self) -> &[i64] {
        match &self.0 {
            Repr::Empty => &[],
            Repr::One(k) => std::slice::from_ref(k),
            Repr::Many(ks) => ks,
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        matches!(self.0, Repr::Empty)
    }

    /// Its constants, ascending.
    pub fn iter(&self) -> std::slice::Iter<'_, i64> {
        self.as_slice().iter()
    }

    pub fn contains(&self, k: &i64) -> bool {
        self.as_slice().binary_search(k).is_ok()
    }

    /// The least of its constants.
    pub fn first(&self) -> Option<&i64> {
        self.as_slice().first()
    }

    /// The greatest of its constants.
    pub fn last(&self) -> Option<&i64> {
        self.as_slice().last()
    }

    /// Its constants within `range`, ascending.
    pub fn range(&self, range: impl RangeBounds<i64>) -> std::slice::Iter<'_, i64> {
        let ks = self.as_slice();
        let from = match range.start_bound() {
            Bound::Included(k) => ks.partition_point(|x| x < k),
            Bound::Excluded(k) => ks.partition_point(|x| x <= k),
            Bound::Unbounded => 0,
        };
        let to = match range.end_bound() {
            Bound::Included(k) => ks.partition_point(|x| x <= k),
            Bound::Excluded(k) => ks.partition_point(|x| x < k),
            Bound::Unbounded => ks.len(),
        };
        ks[from..to.max(from)].iter()
    }

    /// Whether each of its constants is one of `other`'s.
    pub fn is_subset(&self, other: &ConstSet) -> bool {
        let theirs = other.as_slice();
        self.len() <= theirs.len() && self.iter().all(|k| theirs.binary_search(k).is_ok())
    }

    /// Whether `other` has each of its constants.
    pub fn is_superset(&self, other: &ConstSet) -> bool {
        other.is_subset(self)
    }

    /// Whether none of its constants is one of `other`'s.
    pub fn is_disjoint(&self, other: &ConstSet) -> bool {
        let (small, large) = match self.len() <= other.len() {
            true => (self.as_slice(), other.as_slice()),
            false => (other.as_slice(), self.as_slice()),
        };
        small.iter().all(|k| large.binary_search(k).is_err())
    }

    /// Its constants that are `other`'s too, ascending.
    pub fn intersection<'a>(&'a self, other: &'a ConstSet) -> impl Iterator<Item = &'a i64> {
        self.iter().filter(|k| other.contains(k))
    }

    /// Add `k`; whether it was not there.
    pub fn insert(&mut self, k: i64) -> bool {
        let ks = self.as_slice();
        let Err(at) = ks.binary_search(&k) else {
            return false;
        };
        let mut added = Vec::with_capacity(ks.len() + 1);
        added.extend_from_slice(&ks[..at]);
        added.push(k);
        added.extend_from_slice(&ks[at..]);
        *self = ConstSet::of_sorted(added);
        true
    }

    /// Keep the constants `keep` holds of.
    pub fn retain(&mut self, mut keep: impl FnMut(&i64) -> bool) {
        if !self.iter().all(&mut keep) {
            *self = ConstSet::of_sorted(self.iter().copied().filter(|k| keep(k)).collect());
        }
    }
}

/// The union: one of the two where it holds the other, as joining values on two paths mostly finds.
impl BitOr for &ConstSet {
    type Output = ConstSet;

    fn bitor(self, other: &ConstSet) -> ConstSet {
        if other.is_subset(self) {
            return self.clone();
        }
        if self.is_subset(other) {
            return other.clone();
        }
        let (a, b) = (self.as_slice(), other.as_slice());
        let (mut i, mut j) = (0, 0);
        let mut union = Vec::with_capacity(a.len() + b.len());
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Less => (union.push(a[i]), i += 1),
                Ordering::Greater => (union.push(b[j]), j += 1),
                Ordering::Equal => (union.push(a[i]), (i, j) = (i + 1, j + 1)),
            };
        }
        union.extend_from_slice(&a[i..]);
        union.extend_from_slice(&b[j..]);
        ConstSet::of_sorted(union)
    }
}

/// The intersection: this one where it is within the other.
impl BitAnd for &ConstSet {
    type Output = ConstSet;

    fn bitand(self, other: &ConstSet) -> ConstSet {
        if self.is_subset(other) {
            return self.clone();
        }
        ConstSet::of_sorted(self.iter().copied().filter(|k| other.contains(k)).collect())
    }
}

/// The difference: this one where none of the other's is in it.
impl Sub for &ConstSet {
    type Output = ConstSet;

    fn sub(self, other: &ConstSet) -> ConstSet {
        if self.is_disjoint(other) {
            return self.clone();
        }
        ConstSet::of_sorted(
            self.iter()
                .copied()
                .filter(|k| !other.contains(k))
                .collect(),
        )
    }
}

impl FromIterator<i64> for ConstSet {
    fn from_iter<I: IntoIterator<Item = i64>>(ks: I) -> ConstSet {
        let mut ks: Vec<i64> = ks.into_iter().collect();
        ks.sort_unstable();
        ks.dedup();
        ConstSet::of_sorted(ks)
    }
}

impl<'a> FromIterator<&'a i64> for ConstSet {
    fn from_iter<I: IntoIterator<Item = &'a i64>>(ks: I) -> ConstSet {
        ks.into_iter().copied().collect()
    }
}

impl<const N: usize> From<[i64; N]> for ConstSet {
    fn from(ks: [i64; N]) -> ConstSet {
        ks.into_iter().collect()
    }
}

impl Extend<i64> for ConstSet {
    fn extend<I: IntoIterator<Item = i64>>(&mut self, ks: I) {
        let added: ConstSet = ks.into_iter().collect();
        *self = &*self | &added;
    }
}

impl<'a> IntoIterator for &'a ConstSet {
    type Item = &'a i64;
    type IntoIter = std::slice::Iter<'a, i64>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for ConstSet {
    type Item = i64;
    type IntoIter = IntoIter;

    fn into_iter(self) -> IntoIter {
        IntoIter { set: self, at: 0 }
    }
}

/// The constants of a set, ascending, the set taken.
pub struct IntoIter {
    set: ConstSet,
    at: usize,
}

impl Iterator for IntoIter {
    type Item = i64;

    fn next(&mut self) -> Option<i64> {
        let k = self.set.as_slice().get(self.at).copied();
        self.at += 1;
        k
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.set.len().saturating_sub(self.at);
        (left, Some(left))
    }
}

/// As a `BTreeSet` orders: by its constants, ascending, in turn.
impl Ord for ConstSet {
    fn cmp(&self, other: &ConstSet) -> Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl PartialOrd for ConstSet {
    fn partial_cmp(&self, other: &ConstSet) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for ConstSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// As a `BTreeSet` prints: `{1, 2}`.
impl fmt::Debug for ConstSet {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Sets of up to three constants from a few, as a `BTreeSet` and a `ConstSet`.
    fn sets() -> Vec<(BTreeSet<i64>, ConstSet)> {
        let ks = [-3, 0, 2, 7];
        let mut out = vec![(BTreeSet::new(), ConstSet::new())];
        for (i, &a) in ks.iter().enumerate() {
            out.push(([a].into(), [a].into()));
            for (j, &b) in ks.iter().enumerate().skip(i + 1) {
                out.push(([a, b].into(), [b, a].into()));
                for &c in &ks[j + 1..] {
                    out.push(([a, b, c].into(), [c, a, b, a].into()));
                }
            }
        }
        out
    }

    #[test]
    fn it_does_what_a_btree_set_does() {
        for (x, a) in sets() {
            assert_eq!(
                a.iter().copied().collect::<Vec<_>>(),
                Vec::from_iter(x.clone())
            );
            assert_eq!(format!("{a:?}"), format!("{x:?}"));
            assert_eq!(
                (a.len(), a.first(), a.last()),
                (x.len(), x.first(), x.last())
            );
            let within: Vec<i64> = a.range(0..7).copied().collect();
            assert_eq!(within, Vec::from_iter(x.range(0..7).copied()));
            let mut inserted = (a.clone(), x.clone());
            assert_eq!(inserted.0.insert(2), inserted.1.insert(2));
            assert_eq!(Vec::from_iter(inserted.0), Vec::from_iter(inserted.1));
            for (y, b) in sets() {
                let union: Vec<i64> = (&a | &b).into_iter().collect();
                assert_eq!(union, Vec::from_iter(&x | &y));
                let both: Vec<i64> = (&a & &b).into_iter().collect();
                assert_eq!(both, Vec::from_iter(&x & &y));
                let common: Vec<&i64> = a.intersection(&b).collect();
                assert_eq!(common, Vec::from_iter(x.intersection(&y)));
                let left: Vec<i64> = (&a - &b).into_iter().collect();
                assert_eq!(left, Vec::from_iter(&x - &y));
                assert_eq!(a.is_subset(&b), x.is_subset(&y));
                assert_eq!(a.is_disjoint(&b), x.is_disjoint(&y));
                assert_eq!(a.cmp(&b), x.cmp(&y));
                assert_eq!(a == b, x == y);
            }
        }
    }
}
