//! How a function returns (`Returns`): with what it yields and what memory holds (`Outcome`) at
//! every return, or by the result that tells its returns apart.

use crate::{
    domain::{
        memory::{ArgMemory, Len},
        store::{Contents, PartialStore, Word, met},
        symbolic::Block,
        value::MAX_SET,
    },
    lattice::const_set::ConstSet,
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

/// What holds at a function's returns: the value it yields, as its callers read it, where
/// anything is known of it; and what memory it is given holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Outcome {
    pub yields: Option<Word>,
    pub store: PartialStore,
}

impl Outcome {
    /// Memory holding `store`, with nothing known of what is yielded.
    pub fn holding(store: PartialStore) -> Outcome {
        Outcome {
            yields: None,
            store,
        }
    }

    /// What both imply: a word either may yield (`Word::either`), and what memory both hold
    /// (`store::met`).
    pub fn met(&self, other: &Outcome) -> Outcome {
        let yields = match (&self.yields, &other.yields) {
            (Some(a), Some(b)) => a.either(b),
            _ => None,
        };
        Outcome {
            yields,
            store: met(&self.store, &other.store),
        }
    }

    /// The blocks it says were handed out during the call: one it yields, and those memory holds.
    pub fn blocks(&self) -> impl Iterator<Item = Block> + '_ {
        let held = self.store.values().filter_map(|c| match c {
            Contents::Word(w) => w.fresh,
            _ => None,
        });
        self.yields.iter().filter_map(|w| w.fresh).chain(held)
    }
}

/// How a function returns (`Outcome`): at every return; or at every return whose result
/// (`ResultAt`) may be each constant, and where it is none of them (`otherwise`), as a
/// specification has one case for each way a function returns (JML's `normal_behavior` and
/// `exceptional_behavior`; Rust's `Ok` and `Err`). A return whose result is not known may return
/// any, so what it holds is in every case, each the meet over the returns that may give it, and
/// in `otherwise`, the meet over those returns alone; None where every result is known.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Returns {
    Always(Outcome),
    By {
        result: ResultAt,
        cases: BTreeMap<i64, Outcome>,
        otherwise: Option<Outcome>,
    },
}

/// What one return shows of what a function returns with: what memory it is given holds, what it
/// yields (`yields`), the constants `r0` may be, where known, and the registers whose value on
/// entry it proves at most zero (`no_bytes`), so that a run of their length holds no bytes there.
pub struct Exit {
    pub store: PartialStore,
    pub yields: Option<Word>,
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

/// What every one of `outcomes` implies (`Outcome::met`); None for none.
fn met_all<'a>(outcomes: impl IntoIterator<Item = &'a Outcome>) -> Option<Outcome> {
    let mut outcomes = outcomes.into_iter();
    let first = outcomes.next()?.clone();
    Some(outcomes.fold(first, |kept, here| kept.met(here)))
}

impl Returns {
    /// What holds at every return, whatever the result: the meet over the cases.
    pub fn always(&self) -> Outcome {
        met_all(self.outcomes()).unwrap_or_default()
    }

    /// The result that tells its returns apart, if one does.
    fn result(&self) -> Option<ResultAt> {
        match self {
            Returns::Always(_) => None,
            Returns::By { result, .. } => Some(*result),
        }
    }

    /// What holds at the returns that may give the result constant `c`: its case, or else
    /// `otherwise`, whose returns may give any; with `c` none, at those giving none of the cases'
    /// constants, `otherwise`. At every return, where no result tells them apart. None where no
    /// return gives it.
    fn case(&self, c: Option<i64>) -> Option<&Outcome> {
        match self {
            Returns::Always(outcome) => Some(outcome),
            Returns::By {
                cases, otherwise, ..
            } => c.and_then(|c| cases.get(&c)).or(otherwise.as_ref()),
        }
    }

    /// Each outcome: of every return, or of each case, `otherwise` last.
    pub fn outcomes(&self) -> Box<dyn Iterator<Item = &Outcome> + '_> {
        match self {
            Returns::Always(outcome) => Box::new(std::iter::once(outcome)),
            Returns::By {
                cases, otherwise, ..
            } => Box::new(cases.values().chain(otherwise)),
        }
    }

    /// Each outcome, with the constant its case is for (none: every return, or `otherwise`), to be
    /// changed.
    fn outcomes_mut(&mut self) -> Vec<(Option<i64>, &mut Outcome)> {
        match self {
            Returns::Always(outcome) => vec![(None, outcome)],
            Returns::By {
                cases, otherwise, ..
            } => cases
                .iter_mut()
                .map(|(&c, o)| (Some(c), o))
                .chain(otherwise.as_mut().map(|o| (None, o)))
                .collect(),
        }
    }

    /// Each store, to be changed alike.
    pub(super) fn stores_mut(&mut self) -> Vec<&mut PartialStore> {
        let outcomes = self.outcomes_mut().into_iter();
        outcomes.map(|(_, o)| &mut o.store).collect()
    }

    /// What it yields in each case as `last` had it, or nothing known where that has moved since,
    /// so that a cycle's passes end (see `summaries::grown`): its case in `last`, by the same
    /// result (`case`), or else what every return of `last` says. A case `last` did not have keeps
    /// it: there are at most `MAX_SET`.
    pub(super) fn widen_yields(&mut self, last: &Returns) {
        let same_result = self.result() == last.result();
        let every = last.always();
        for (c, o) in self.outcomes_mut() {
            let was = if same_result {
                last.case(c)
            } else {
                Some(&every)
            };
            if was.is_some_and(|was| was.yields != o.yields) {
                o.yields = None;
            }
        }
    }

    /// What `self` and `other`, each from some of a function's returns, say of all of them: with
    /// the same result, each case the meet of both sides' (a side without it adds its `otherwise`,
    /// whose returns may give it, or nothing, having no return that does), while at most `MAX_SET`;
    /// otherwise what every return says (`always`).
    pub(super) fn met(&self, other: &Returns) -> Returns {
        let keys = |r: &Returns| match r {
            Returns::Always(_) => BTreeSet::new(),
            Returns::By { cases, .. } => cases.keys().copied().collect(),
        };
        let keys: BTreeSet<i64> = keys(self).union(&keys(other)).copied().collect();
        match self.result().filter(|_| keys.len() <= MAX_SET) {
            Some(result) if other.result() == Some(result) => {
                let both = |c: Option<i64>| match (self.case(c), other.case(c)) {
                    (Some(a), Some(b)) => Some(a.met(b)),
                    (a, b) => a.or(b).cloned(),
                };
                Returns::By {
                    result,
                    cases: keys
                        .into_iter()
                        .filter_map(|c| Some((c, both(Some(c))?)))
                        .collect(),
                    otherwise: both(None),
                }
            }
            _ => Returns::Always(self.always().met(&other.always())),
        }
    }

    /// What a function's returns `exits` say. The result is the first, in `r0`, then memory by
    /// register, pointers and offset, that tells them apart: where each return's result is one of
    /// known constants, or not known, and the cases (`otherwise` too) do not all say the same.
    /// Over `MAX_SET` constants, or where no result tells returns apart, what every return says.
    /// The memory they hold tells cases apart; what each yields goes with it. Each return holds
    /// the runs of no bytes there (`Exit::holding`). None for no return.
    pub fn of_exits(exits: &[Exit]) -> Option<Returns> {
        let holding: Vec<Outcome> = exits
            .iter()
            .map(|e| Outcome {
                yields: e.yields.clone(),
                store: e.holding(exits),
            })
            .collect();
        if holding.is_empty() {
            return None;
        }
        let always = || Returns::Always(met_all(&holding).unwrap_or_default());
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
            let cases: BTreeMap<i64, Outcome> = keys
                .iter()
                .filter_map(|&c| {
                    let giving = holding.iter().zip(&results).filter_map(|(outcome, r)| {
                        r.as_ref()
                            .is_none_or(|set| set.contains(&c))
                            .then_some(outcome)
                    });
                    Some((c, met_all(giving)?))
                })
                .collect();
            let not_known = holding
                .iter()
                .zip(&results)
                .filter_map(|(outcome, r)| r.is_none().then_some(outcome));
            let otherwise = met_all(not_known);
            let stores: Vec<&PartialStore> =
                cases.values().chain(&otherwise).map(|o| &o.store).collect();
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
