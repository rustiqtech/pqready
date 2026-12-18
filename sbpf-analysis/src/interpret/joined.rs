//! Two paths' states joined: affine identities that differ named by a symbol at the join
//! (`JoinedAffine`), the lengths of runs on both, and the steps of induction variables derived from
//! them.

use crate::{
    domain::{
        facts::{Fact, entails},
        runs::{Run, Runs},
        symbolic::{Affine, Base, Term},
        zone::{Zone, hull},
    },
    lattice::join::Merge,
};
use std::sync::Arc;

/// Two paths' affine identities of one location, joined (`State::merge`): the identity after the
/// join, written with a symbol, and the one on each path.
pub(super) struct JoinedAffine {
    pub(super) at_join: Affine,
    pub(super) on_paths: [Affine; 2],
}

/// What a run's length is read against at a join: the number a location holds (`len - L`), or
/// where the run ends, an address (`start + len - L`).
#[derive(Clone, Copy)]
pub(super) enum Against {
    Number,
    End,
}

/// A run from `start` with lengths `lens` on two paths into a join, whose bounds are `zones`, as
/// one length (None on a path without the run): the same; the shorter where both are constants;
/// or, where on each path it is one of the joined affines (`joined_affines`) plus one constant,
/// read as a number or as where the run ends (`Against`), that affine after the join plus the
/// constant. Failing that, where on each path it is such an affine plus at least some constant,
/// the lesser: a run says only what holds. A path without the run counts where its length
/// would be exactly zero, as what a loop has copied before its first round; or where the run's
/// length on the other path, in terms both share, is no more than zero on this one, as a copy of a
/// length no more than zero copies nothing.
pub(super) fn joined_len(
    start: Affine,
    lens: [Option<Affine>; 2],
    joined_affines: &[JoinedAffine],
    zones: [&Zone; 2],
) -> Option<Affine> {
    match lens {
        [Some(a), Some(b)] => {
            if a == b && !b.is_earlier() {
                return Some(a);
            }
            if let (Some(x), Some(y)) = (a.constant(), b.constant()) {
                return Some(Affine::number(x.min(y)));
            }
        }
        [Some(len), None] | [None, Some(len)] => {
            let without = usize::from(lens[0].is_some());
            if !len.is_earlier()
                && entails(zones[without], &Fact::less_eq(len, Affine::number(0), 0))
            {
                return Some(len);
            }
        }
        [None, None] => return None,
    }
    let read = |joined: &JoinedAffine, against: Against, bounded: bool| -> Option<Affine> {
        let mut least: Option<i64> = None;
        for path in 0..2 {
            let len = lens[path].unwrap_or(Affine::number(0));
            let from = match against {
                Against::Number => len,
                Against::End => Affine::added(start, len)?,
            };
            let past = Affine::subtracted(from, joined.on_paths[path])?;
            if past.base != Base::Zero {
                return None;
            }
            let c = match past.constant() {
                Some(c) => c,
                None if bounded && lens[path].is_some() => hull(zones[path], past).0?,
                None => return None,
            };
            if !bounded && least.is_some_and(|l| l != c) {
                return None;
            }
            least = Some(least.map_or(c, |l| l.min(c)));
        }
        let to = joined.at_join.plus(least?)?;
        let len = match against {
            Against::Number => to,
            Against::End => Affine::subtracted(to, start)?,
        };
        let usable = len.base == Base::Zero && len.term != Term::Unknown;
        (usable && len.constant().is_none_or(|n| n > 0)).then_some(len)
    };
    [false, true].into_iter().find_map(|bounded| {
        joined_affines.iter().find_map(|joined| {
            [Against::Number, Against::End]
                .into_iter()
                .find_map(|against| read(joined, against, bounded))
        })
    })
}

/// Two paths' runs into a join, as one (`joined_len`): those starting at the same address and
/// holding the same, or what both hold joined (`Held::joined`); or on one path
/// only where its length there would be zero. At a loop's head (`Merge::Widen`), a run the head
/// already holds keeps its length or goes, so that the rounds end.
pub(super) fn joined_runs(
    runs: [&Runs; 2],
    joined_affines: &[JoinedAffine],
    zones: [&Zone; 2],
    how: Merge,
) -> Runs {
    let [mine, theirs] = runs;
    if Arc::ptr_eq(mine, theirs) {
        return mine.clone();
    }
    // Each run once: runs held on both paths, or joined as the same, would otherwise be kept again
    // at every join after, doubling along a chain of them.
    let mut joined: Vec<Run> = Vec::new();
    let mut keep = |run: Run| {
        if !joined.contains(&run) {
            joined.push(run);
        }
    };
    let mut matched = vec![false; theirs.len()];
    for run in mine.iter() {
        // The same run on the other path, if it is there; else the first from the same start
        // holding what joins. `mine` names no symbol from the visit before, so neither does a run
        // holding the same.
        let same = theirs
            .iter()
            .position(|r| r == run)
            .map(|i| (i, run.held.clone()));
        let other = same.or_else(|| {
            theirs.iter().enumerate().find_map(|(i, r)| {
                let held = (r.start == run.start)
                    .then(|| run.held.joined(&r.held, how))
                    .flatten()?;
                Some((i, held))
            })
        });
        if let Some((i, _)) = other {
            matched[i] = true;
        }
        let lens = [Some(run.len), other.as_ref().map(|&(i, _)| theirs[i].len)];
        let len = joined_len(run.start, lens, joined_affines, zones);
        let len = len.filter(|&len| how == Merge::Join || len == run.len);
        let held = other.map_or_else(|| run.held.clone(), |(_, held)| held);
        if let Some(len) = len {
            keep(Run {
                start: run.start,
                len,
                held,
            });
        }
    }
    for (run, _) in theirs.iter().zip(matched).filter(|(_, m)| !m) {
        let fresh = !run.start.is_earlier() && run.held.address().is_none_or(|a| !a.is_earlier());
        let len =
            fresh.then(|| joined_len(run.start, [None, Some(run.len)], joined_affines, zones));
        if let Some(Some(len)) = len {
            keep(Run { len, ..run.clone() });
        }
    }
    Arc::new(joined)
}

/// Whether `v` is a value an instruction computed of which `zone` knows nothing: joined with
/// another, the symbol would be bounded by nothing on that path, so nothing at the join.
pub(super) fn unbounded_computed(v: Affine, zone: &Zone) -> bool {
    v.named()
        .is_some_and(|s| s.is_computed() && !zone.bounds_any(|w| w.sym() == Some(s)))
}

/// `n / d` where `d` divides `n` exactly; none for 0, or where the quotient overflows (`i64::MIN`
/// by -1).
pub(super) fn exact_quotient(n: i64, d: i64) -> Option<i64> {
    (n.checked_rem(d)? == 0).then(|| n.checked_div(d)).flatten()
}

/// `offsets`, a location's value past its base on two paths, as `factor` times `from`'s plus a
/// constant on both, where they are: from the symbols they name, or, both constants on both paths,
/// from how much each moves.
pub(super) fn derived(offsets: [Affine; 2], from: [Affine; 2]) -> Option<(i64, i64)> {
    let on = |o: Affine, f: Affine| match (o.term, f.term) {
        (Term::Sym(s, b), Term::Sym(t, a)) if s == t => {
            let factor = exact_quotient(b, a)?;
            Some(Some((factor, o.k.checked_sub(factor.checked_mul(f.k)?)?)))
        }
        (Term::None, Term::None) => Some(None),
        _ => None,
    };
    let fits = |(factor, c): (i64, i64), o: Affine, f: Affine| {
        factor.checked_mul(f.k).and_then(|m| m.checked_add(c)) == Some(o.k)
    };
    let found = match (on(offsets[0], from[0])?, on(offsets[1], from[1])?) {
        (Some(a), Some(b)) => (a == b).then_some(a)?,
        (Some(a), None) => fits(a, offsets[1], from[1]).then_some(a)?,
        (None, Some(b)) => fits(b, offsets[0], from[0]).then_some(b)?,
        (None, None) => {
            let moved = from[1].k.checked_sub(from[0].k)?;
            let by = offsets[1].k.checked_sub(offsets[0].k)?;
            let factor = exact_quotient(by, moved)?;
            (
                factor,
                offsets[0].k.checked_sub(factor.checked_mul(from[0].k)?)?,
            )
        }
    };
    (found.0 != 0).then_some(found)
}
