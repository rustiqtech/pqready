//! The few states kept apart at a block's entry (`States`), partitioned by what the block's later
//! tests decide: states its later branches tell apart are kept apart, up to a ceiling, and those
//! they do not are joined, as trace partitioning keeps apart the paths a later test tells apart
//! (Mauborgne and Rival, "Trace Partitioning in Abstract Interpretation Based Static Analyzers",
//! ESOP 2005). The registers a block's later tests decide on are found backwards
//! (`flow::liveness::tested_in`).

use crate::{
    flow::liveness::RegSet,
    interpret::state::State,
    lattice::{const_set::ConstSet, join::Merge},
    sbpf::registers::Reg,
};
use smallvec::SmallVec;

/// How many states a block keeps on entry, each from a different set of paths, before joining
/// those its later tests do not tell apart. With 1, one state is joined from every path.
pub(super) const MAX_STATES: usize = 4;

/// How many states a block keeps on entry at most, however its later tests tell them apart: past
/// it, the two nearest are joined (`nearest_pair`), which the analysis counts (`Ceiling`).
pub(super) const CEILING: usize = 16;

/// The states on entry to a block, each from a different set of paths; none covers another. Where
/// a backward edge enters, one: widening it ends the cycle.
#[derive(Clone, Debug, Default)]
pub(super) struct States(pub(super) SmallVec<[State; 1]>, pub(super) Ceiling);

/// How often a block's states were joined though its later tests tell them apart, more paths
/// reaching it than it keeps apart (`CEILING`): a measure of the precision the analysis gives up.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ceiling(pub(super) u32);

impl States {
    /// Add `new`, the state on one more path into the block at position `at`, merged as `how`
    /// says; whether the states changed. Widened into the one state there; otherwise kept apart
    /// unless a state already covers it, dropping those it covers. Past `MAX_STATES`, two states
    /// the block's later tests do not tell apart (`alike`; `tested`, the registers they test) are
    /// joined, the nearest such pair; where every pair is told apart, they are kept apart up to
    /// `CEILING`, and past it the two nearest are joined (`nearest_pair`).
    pub(super) fn add(&mut self, new: &State, how: Merge, at: u32, tested: RegSet) -> bool {
        let new = new.entering(at);
        if self.0.is_empty() {
            self.0.push(new.into_owned().without_earlier());
            return true;
        }
        if how == Merge::Widen || MAX_STATES == 1 {
            return self.0[0].merge(&new, how, at);
        }
        if self.0.iter().any(|s| s.covers(&new, at)) {
            return false;
        }
        let new = new.into_owned().without_earlier();
        self.0.retain(|s| !new.covers(s, at));
        self.0.push(new);
        if self.0.len() > MAX_STATES {
            let pair = match nearest_alike(&self.0, tested) {
                Some(pair) => Some(pair),
                None if self.0.len() <= CEILING => None,
                None => {
                    self.1.0 += 1;
                    Some(nearest_pair(&self.0))
                }
            };
            if let Some((i, j)) = pair {
                let other = self.0.remove(j);
                self.0[i].merge(&other, Merge::Join, at);
            }
        }
        true
    }
}

/// Whether a block's later tests, of registers `tested`, cannot tell states `a` and `b` apart:
/// each register tested holds the same constants on both, or is not known to be any, and none is
/// known not to be others on one only; and the allocator's cursor holds zero on both or neither.
fn alike(a: &State, b: &State, tested: RegSet) -> bool {
    cursor_zero(a) == cursor_zero(b)
        && Reg::all().filter(|&r| tested.contains(r)).all(|r| {
            let (x, y) = (&a.regs[r], &b.regs[r]);
            x.consts == y.consts && x.excluded == y.excluded
        })
}

/// The two of `states` nearest each other (`nearest_pair`) among those a block's later tests do
/// not tell apart (`alike`), by position; none where every pair is told apart.
fn nearest_alike(states: &[State], tested: RegSet) -> Option<(usize, usize)> {
    let pairs = (0..states.len()).flat_map(|i| (i + 1..states.len()).map(move |j| (i, j)));
    pairs
        .filter(|&(i, j)| alike(&states[i], &states[j], tested))
        .min_by_key(|&(i, j)| distance(&states[i], &states[j]))
}

/// The two of `states` to join where there are too many, by position, the second after the first:
/// those whose allocator's cursor holds zero alike, where two do, as an allocator's first
/// allocation and those after it are told apart by that, which its proof needs (`analysis::allocator::proof`);
/// then with the fewest registers holding a constant each other than the other's, as a flag a
/// later jump tests does, so that which path set it is lost last; then differing in the fewest
/// registers.
fn nearest_pair(states: &[State]) -> (usize, usize) {
    let pairs = (0..states.len()).flat_map(|i| (i + 1..states.len()).map(move |j| (i, j)));
    pairs
        .min_by_key(|&(i, j)| distance(&states[i], &states[j]))
        .expect("two states at least")
}

/// How far apart states `a` and `b` are, nearest first (see `nearest_pair`).
fn distance(a: &State, b: &State) -> (bool, usize, usize) {
    let conflicting = Reg::all()
        .filter(|&r| match (&a.regs[r].consts, &b.regs[r].consts) {
            (Some(x), Some(y)) => x != y,
            _ => false,
        })
        .count();
    let differing = Reg::all().filter(|&r| a.regs[r] != b.regs[r]).count();
    (cursor_zero(a) != cursor_zero(b), conflicting, differing)
}

/// Whether the allocator's cursor holds zero, as before its first allocation; none where the state
/// does not follow it.
fn cursor_zero(s: &State) -> Option<bool> {
    let cursor = s.cursor.as_ref();
    cursor.map(|c| c.consts == Some(ConstSet::from([0])))
}
