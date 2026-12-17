//! How a function returns (`Returns`): with what memory holds at every return, or by the result
//! that tells its returns apart.

use crate::{
    domain::{const_set::ConstSet, value::MAX_SET},
    effects::{
        memory::{ArgMemory, Len},
        store::{Contents, PartialStore, met},
    },
    sbpf::registers::Reg,
};
use std::collections::{BTreeMap, BTreeSet};

/// Where a function leaves the result its callers branch on: `r0`, or memory it is given, of 1,
/// 2, 4 or 8 bytes, as Rust returns a `Result` too large for a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResultAt {
    R0,
    Memory(ArgMemory),
}

/// What memory a function is given holds when it returns: at every return; or at every return
/// whose result (`ResultAt`) may be each constant, and where it is none of them (`otherwise`), as
/// a specification has one case for each way a function returns (JML's `normal_behavior` and
/// `exceptional_behavior`; Rust's `Ok` and `Err`). A return whose result is not known may return
/// any, so what it holds is in every case, each the meet over the returns that may give it, and
/// in `otherwise`, the meet over those returns alone; None where every result is known.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Returns {
    Always(PartialStore),
    By {
        result: ResultAt,
        cases: BTreeMap<i64, PartialStore>,
        otherwise: Option<PartialStore>,
    },
}

/// What one return shows of what a function returns with: what memory it is given holds, the
/// constants `r0` may be, where known, and the registers whose value on entry it proves at most
/// zero (`no_bytes`), so that a run of their length holds no bytes there.
pub struct Exit {
    pub store: PartialStore,
    pub r0: Option<ConstSet>,
    pub no_bytes: BTreeSet<Reg>,
}

impl Exit {
    /// Its store with each run of `exits` whose length is a register's it proves at most zero, as
    /// a run of no bytes holds whatever it says (as a join does, `joined_len`).
    pub(super) fn holding(&self, exits: &[Exit]) -> PartialStore {
        let mut store = self.store.clone();
        for (m, c) in exits.iter().flat_map(|e| &e.store) {
            let empty = matches!(m.len, Len::Reg(r) if self.no_bytes.contains(&r));
            if empty && !store.contains_key(m) {
                store.insert(*m, c.clone());
            }
        }
        store
    }
}

impl Returns {
    /// What memory holds at every return, whatever the result: the meet over the cases.
    pub(super) fn always(&self) -> PartialStore {
        match self {
            Returns::Always(store) => store.clone(),
            Returns::By {
                cases, otherwise, ..
            } => {
                let mut stores = cases.values().chain(otherwise);
                let first = stores.next().cloned().unwrap_or_default();
                stores.fold(first, |kept, here| met(&kept, here))
            }
        }
    }

    /// Each store, to be changed alike.
    pub(super) fn stores_mut(&mut self) -> Vec<&mut PartialStore> {
        match self {
            Returns::Always(store) => vec![store],
            Returns::By {
                cases, otherwise, ..
            } => cases.values_mut().chain(otherwise.as_mut()).collect(),
        }
    }

    /// What `self` and `other`, each from some of a function's returns, say of all of them: with
    /// the same result, each case the meet of both sides' (a side without it adds its `otherwise`,
    /// whose returns may give it, or nothing, having no return that does), while at most `MAX_SET`;
    /// otherwise what every return says (`always`).
    pub(super) fn met(&self, other: &Returns) -> Returns {
        match (self, other) {
            (
                Returns::By {
                    result,
                    cases,
                    otherwise,
                },
                Returns::By {
                    result: theirs,
                    cases: their_cases,
                    otherwise: their_otherwise,
                },
            ) if result == theirs
                && cases
                    .keys()
                    .chain(their_cases.keys())
                    .collect::<BTreeSet<_>>()
                    .len()
                    <= MAX_SET =>
            {
                let side =
                    |cases: &BTreeMap<i64, PartialStore>,
                     otherwise: &Option<PartialStore>,
                     c: &i64| { cases.get(c).or(otherwise.as_ref()).cloned() };
                let both = |a: Option<PartialStore>, b: Option<PartialStore>| match (a, b) {
                    (Some(a), Some(b)) => Some(met(&a, &b)),
                    (a, b) => a.or(b),
                };
                let keys: BTreeSet<i64> = cases.keys().chain(their_cases.keys()).copied().collect();
                let cases = keys
                    .into_iter()
                    .filter_map(|c| {
                        let store = both(
                            side(cases, otherwise, &c),
                            side(their_cases, their_otherwise, &c),
                        )?;
                        Some((c, store))
                    })
                    .collect();
                Returns::By {
                    result: *result,
                    cases,
                    otherwise: both(otherwise.clone(), their_otherwise.clone()),
                }
            }
            _ => Returns::Always(met(&self.always(), &other.always())),
        }
    }

    /// What a function's returns `exits` say. The result is the first, in `r0`, then memory by
    /// register, pointers and offset, that tells them apart: where each return's result is one of
    /// known constants, or not known, and the cases (`otherwise` too) do not all say the same.
    /// Over `MAX_SET` constants, or where no result tells returns apart, what every return says.
    /// Each return holds the runs of no bytes there (`Exit::holding`). None for no return.
    pub fn of_exits(exits: &[Exit]) -> Option<Returns> {
        let holding: Vec<PartialStore> = exits.iter().map(|e| e.holding(exits)).collect();
        let first = holding.first()?;
        let always = || {
            let rest = holding[1..].iter();
            Returns::Always(rest.fold(first.clone(), |kept, here| met(&kept, here)))
        };
        let mut candidates = vec![ResultAt::R0];
        let mut memory: BTreeSet<ArgMemory> = BTreeSet::new();
        for e in exits {
            for (m, c) in &e.store {
                if let Contents::Constant { width, .. } = c
                    && m.offset.exact().is_some()
                {
                    memory.insert(ArgMemory {
                        len: Len::Fixed(i64::from(*width)),
                        ..*m
                    });
                }
            }
        }
        candidates.extend(memory.into_iter().map(ResultAt::Memory));
        let result_of = |e: &Exit, at: ResultAt| -> Option<ConstSet> {
            match at {
                ResultAt::R0 => e.r0.clone(),
                ResultAt::Memory(m) => constants_at(&e.store, m),
            }
        };
        for at in candidates {
            let results: Vec<Option<ConstSet>> = exits.iter().map(|e| result_of(e, at)).collect();
            let keys: BTreeSet<i64> = results.iter().flatten().flatten().copied().collect();
            if keys.is_empty() || keys.len() > MAX_SET {
                continue;
            }
            let meet = |stores: &mut dyn Iterator<Item = &PartialStore>| {
                let first = stores.next()?.clone();
                Some(stores.fold(first, |kept, here| met(&kept, here)))
            };
            let cases: BTreeMap<i64, PartialStore> = keys
                .iter()
                .filter_map(|&c| {
                    let mut giving = holding.iter().zip(&results).filter_map(|(store, r)| {
                        r.as_ref()
                            .is_none_or(|set| set.contains(&c))
                            .then_some(store)
                    });
                    Some((c, meet(&mut giving)?))
                })
                .collect();
            let mut not_known = holding
                .iter()
                .zip(&results)
                .filter_map(|(store, r)| r.is_none().then_some(store));
            let otherwise = meet(&mut not_known);
            let stores: Vec<&PartialStore> = cases.values().chain(&otherwise).collect();
            if stores.iter().all(|&store| store == stores[0]) {
                continue;
            }
            return Some(Returns::By {
                result: at,
                cases,
                otherwise,
            });
        }
        Some(always())
    }
}

/// The constants `store` says memory `m` holds, as many bytes as `m`: within a run of constants of
/// that width, a whole number of them from its start.
pub(super) fn constants_at(store: &PartialStore, m: ArgMemory) -> Option<ConstSet> {
    let (Len::Fixed(len), Some(at)) = (m.len, m.offset.exact()) else {
        return None;
    };
    store.iter().find_map(|(run, c)| {
        let Contents::Constant { width, values } = c else {
            return None;
        };
        let (Len::Fixed(run_len), Some(start)) = (run.len, run.offset.exact()) else {
            return None;
        };
        let within = (run.reg, run.pointers) == (m.reg, m.pointers)
            && i64::from(*width) == len
            && start <= at
            && at + len <= start + run_len
            && (at - start) % len == 0;
        within.then(|| values.clone())
    })
}
