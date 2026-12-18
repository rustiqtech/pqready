//! What memory a function is given holds when it returns, run by run (`PartialStore`): constants,
//! a word as its callers can read it, or copies of memory it is given; met over its returns.

use crate::{
    domain::{
        memory::{ArgMemory, ArgStart, Len},
        pointers::Pointers,
        symbolic::{Affine, Base, Block, Ident, Term},
        value::{MAX_SET, Value},
    },
    lattice::{const_set::ConstSet, offset::Offset, wrapped::Wrapped},
    sbpf::{memory_map, registers::Reg},
};
use imbl::OrdMap;
use std::collections::BTreeSet;

/// A partial store: what memory a function is given holds, as far as is known, in terms of its
/// registers on entry: where, and what. Each run of bytes is at an exact offset, and holds one
/// thing: the runs through one register and pointers are apart, and those going on from one
/// another are one (`insert_run`). (A store here is memory's contents, as in a program's state;
/// a store instruction changes it.) Persistent, as a function's state keeps one before every
/// instruction (see `interpret`).
pub type PartialStore = OrdMap<ArgMemory, Contents>;

/// What a run of a partial store holds.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Contents {
    /// Each `width` bytes (1, 2, 4 or 8) hold one of these constants (at most `MAX_SET`), each the
    /// value a load of that width reads: the run is of whole `width`-byte units.
    Constant { width: u8, values: ConstSet },
    /// 8 bytes, a word as its callers can read it (`Word`).
    Word(Word),
    /// What the same number of bytes from here held when the function read them: what they held on
    /// entry, where nothing the function may write reaches them (see `effects::summaries::settle`).
    CopyOf(ArgStart),
}

impl Contents {
    /// What 8 bytes holding this on one path and `other` on another hold: the same; one of either's
    /// constants of one width, up to `MAX_SET`; or else a word either holds (`Word::either`). None
    /// where nothing is known.
    pub fn either(&self, other: &Contents) -> Option<Contents> {
        match (self, other) {
            (a, b) if a == b => Some(a.clone()),
            (
                Contents::Constant { width, values },
                Contents::Constant {
                    width: theirs,
                    values: others,
                },
            ) if width == theirs && (values | others).len() <= MAX_SET => {
                Some(Contents::Constant {
                    width: *width,
                    values: values | others,
                })
            }
            _ => {
                let word = Word::of_contents(self)?.either(&Word::of_contents(other)?)?;
                Some(Contents::Word(word))
            }
        }
    }
}

/// An 8-byte word as callers of the function holding it can read it, in memory it leaves or as what
/// it yields: one of `numbers`, read unsigned, what one of `given`'s registers holds on entry plus
/// an offset, or the start of a block an allocator handed out during the function (`fresh`, as the
/// function names it: `symbolic::Block`), as an address a function stores there may be one it
/// allocated or one it was given. None of `numbers`: only the others. At most `MAX_SET` of
/// `given`. Whichever it is, it is one of `bounds`, read unsigned: what the function learned of
/// its numbers on the way, as a register's value it compared.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Word {
    pub numbers: Option<Wrapped>,
    pub given: BTreeSet<(Reg, i64)>,
    pub fresh: Option<Block>,
    pub bounds: Wrapped,
}

impl Word {
    /// One of `numbers`.
    pub fn numbers(numbers: Wrapped) -> Word {
        Word {
            numbers: Some(numbers),
            given: BTreeSet::new(),
            fresh: None,
            bounds: numbers,
        }
    }

    /// What `reg` holds on entry, plus `offset`.
    pub fn given(reg: Reg, offset: i64) -> Word {
        Word {
            numbers: None,
            given: [(reg, offset)].into(),
            fresh: None,
            bounds: Wrapped::ALL,
        }
    }

    /// The start of block `block`.
    pub fn fresh(block: Block) -> Word {
        Word {
            numbers: None,
            given: BTreeSet::new(),
            fresh: Some(block),
            bounds: Wrapped::ALL,
        }
    }

    /// This word within `bounds` too.
    pub fn within(self, bounds: Wrapped) -> Word {
        Word {
            bounds: self.bounds.meet(bounds).unwrap_or(self.bounds),
            ..self
        }
    }

    /// The word value `v` is, as callers of the function holding it read it: the numbers its
    /// constants are on; what a register held on entry plus a constant; the start of a block handed
    /// out; or else the numbers it may be, where bounded; each within the numbers `v` may be. None
    /// where nothing is known of it.
    pub(crate) fn of(v: &Value) -> Option<Word> {
        let bounds = v.bounds();
        let word = match (&v.consts, v.affine()) {
            (Some(_), _) => Word::numbers(bounds),
            (
                None,
                Some(Affine {
                    base: Base::Fresh(block),
                    term: Term::None,
                    k: 0,
                }),
            ) => Word::fresh(block),
            (
                None,
                Some(Affine {
                    base:
                        Base::Arg {
                            reg,
                            pointers: Pointers::NONE,
                        },
                    term: Term::None,
                    k,
                }),
            ) => Word::given(reg, k),
            _ if bounds.is_all() => return None,
            _ => Word::numbers(bounds),
        };
        Some(word.within(bounds))
    }

    /// The value this word is to a reader that has what a register held on entry plus an offset as
    /// `given` gives it, and names block `b` as `name` does (none: a block it does not tell apart):
    /// the start of the block, where the word is that or a number below the stack's region
    /// (`fresh_or_below_stack`); nothing known of a word that may be a block or something else;
    /// what the one register it names held plus the offset, where it names no numbers; else one of
    /// the numbers, or of those the registers it names may be plus the offsets; each within its
    /// bounds. None where nothing is known. The one reading of a word: by the function holding it
    /// (`runs::held_at`), and by its callers (`interpret::transfer`).
    pub(crate) fn read(
        &self,
        given: impl Fn(Reg, i64) -> Value,
        name: impl Fn(Block) -> Option<Block>,
    ) -> Option<Value> {
        let only = self.given.iter().next().filter(|_| self.given.len() == 1);
        let read = match (self.fresh_or_below_stack().and_then(name), self.fresh, only) {
            (Some(block), _, _) => Value::of(Ident::Affine(Affine::of(Base::Fresh(block)))),
            (None, Some(_), _) => Value::default(),
            (None, None, Some(&(reg, k))) if self.numbers.is_none() => given(reg, k),
            (None, None, _) => {
                let registers = self.given.iter().map(|&(reg, k)| given(reg, k).bounds());
                let within = registers.chain(self.numbers).reduce(Wrapped::hull);
                Value {
                    within: within.unwrap_or(Wrapped::ALL),
                    ..Value::default()
                }
            }
        };
        let read = Value {
            within: read.within.meet(self.bounds).unwrap_or(read.within),
            ..read
        };
        let known = read.ident.is_some() || read.consts.is_some() || !read.within.is_all();
        known.then_some(read)
    }

    /// Whether it is the start of a block handed out, or else a number below the stack's region,
    /// as a null or dangling pointer is (`memory_map::below_stack`): an address through which a
    /// write reaches no memory the function was given.
    pub fn fresh_or_below_stack(&self) -> Option<Block> {
        let below = self.numbers.is_none_or(memory_map::below_stack);
        self.fresh.filter(|_| below && self.given.is_empty())
    }

    /// What a word holding this or `other` holds: the smallest arc holding either's numbers,
    /// either's registers, and the block either was handed, within the smallest arc holding
    /// either's bounds; None past `MAX_SET` registers, or for two blocks.
    pub fn either(&self, other: &Word) -> Option<Word> {
        let numbers = match (self.numbers, other.numbers) {
            (Some(a), Some(b)) => Some(a.hull(b)),
            (a, b) => a.or(b),
        };
        let given: BTreeSet<(Reg, i64)> = self.given.union(&other.given).copied().collect();
        let fresh = match (self.fresh, other.fresh) {
            (Some(a), Some(b)) if a != b => return None,
            (a, b) => a.or(b),
        };
        (given.len() <= MAX_SET).then_some(Word {
            numbers,
            given,
            fresh,
            bounds: self.bounds.hull(other.bounds),
        })
    }

    /// The word 8 bytes holding one of `values` are.
    pub fn of_constants(values: &ConstSet) -> Option<Word> {
        Wrapped::holding(values.iter().copied()).map(Word::numbers)
    }

    /// The word a run of contents `c` holds, as one: a word's, or 8 bytes of one of constants.
    pub fn of_contents(c: &Contents) -> Option<Word> {
        match c {
            Contents::Word(word) => Some(word.clone()),
            Contents::Constant { width: 8, values } => Word::of_constants(values),
            _ => None,
        }
    }
}

/// `runs` as a partial store (`insert_run`).
pub fn merged_runs(runs: impl IntoIterator<Item = (ArgMemory, Contents)>) -> PartialStore {
    let mut store = PartialStore::new();
    for (m, c) in runs {
        insert_run(&mut store, m, c);
    }
    store
}

/// Run `m` holding `c` added to `store`, where it overlaps no run: joined with the run before it
/// and the run after it through the same register and pointers, where it goes on from one, or the
/// other from it, holding the same constants, or copying on from the same memory. Runs of a length
/// taken from a register stay apart.
pub fn insert_run(store: &mut PartialStore, mut m: ArgMemory, mut c: Contents) {
    if let Some((&before, held)) = store.get_prev(&m)
        && let Some(joined) = going_on((before, held), (m, &c))
    {
        c = held.clone();
        store.remove(&before);
        m = joined;
    }
    if let Some((&after, held)) = store.get_next(&m)
        && let Some(joined) = going_on((m, &c), (after, held))
    {
        store.remove(&after);
        m = joined;
    }
    store.insert(m, c);
}

/// The run `last` and the run `next` as one, where `next` goes on from it.
pub(super) fn going_on(
    (last, last_contents): (ArgMemory, &Contents),
    (next, contents): (ArgMemory, &Contents),
) -> Option<ArgMemory> {
    let (Len::Fixed(last_len), Len::Fixed(len)) = (last.len, next.len) else {
        return None;
    };
    let end = last.offset.exact()?.checked_add(last_len)?;
    if (last.reg, last.pointers) != (next.reg, next.pointers) || next.offset.exact()? != end {
        return None;
    }
    let goes_on = match (last_contents, contents) {
        (Contents::Constant { .. }, Contents::Constant { .. }) => last_contents == contents,
        (Contents::CopyOf(a), Contents::CopyOf(b)) => {
            (a.reg, a.pointers) == (b.reg, b.pointers)
                && a.offset.checked_add(last_len) == Some(b.offset)
        }
        _ => false,
    };
    goes_on.then(|| ArgMemory {
        len: Len::Fixed(last_len + len),
        ..last
    })
}

/// The strongest partial store both `a` and `b` imply: on the bytes runs of both cover, constants at
/// the same alignment, one of either's (up to `MAX_SET`), a word either holds (`Word::either`), or
/// copies of the same memory at the same distance from it. A run of a length taken from a register meets only the same run.
pub fn met(a: &PartialStore, b: &PartialStore) -> PartialStore {
    if a.ptr_eq(b) || a == b {
        return a.clone();
    }
    let both = a.iter().flat_map(|(ma, ca)| {
        b.iter()
            .filter_map(move |(mb, cb)| overlap((*ma, ca), (*mb, cb)))
    });
    merged_runs(both.collect::<Vec<_>>())
}

/// What runs `a` and `b` both imply: see `met`.
pub(super) fn overlap(
    a: (ArgMemory, &Contents),
    b: (ArgMemory, &Contents),
) -> Option<(ArgMemory, Contents)> {
    if a == b {
        return Some((a.0, a.1.clone()));
    }
    let ((ma, ca), (mb, cb)) = (a, b);
    let (Len::Fixed(len_a), Len::Fixed(len_b)) = (ma.len, mb.len) else {
        return None;
    };
    let (start_a, start_b) = (ma.offset.exact()?, mb.offset.exact()?);
    if (ma.reg, ma.pointers) != (mb.reg, mb.pointers) {
        return None;
    }
    let lo = start_a.max(start_b);
    let end = start_a.checked_add(len_a)?.min(start_b.checked_add(len_b)?);
    let (contents, end) = match (ca, cb) {
        (
            Contents::Constant { width, values: x },
            Contents::Constant {
                width: other,
                values: y,
            },
        ) if width == other && (start_a - start_b) % i64::from(*width) == 0 => {
            let either: ConstSet = x | y;
            if either.len() > MAX_SET {
                return None;
            }
            let w = i64::from(*width);
            let constants = Contents::Constant {
                width: *width,
                values: either,
            };
            (constants, lo + (end - lo) / w * w)
        }
        (Contents::Word(_), _) | (_, Contents::Word(_)) => {
            // One word, where each run holds it whole.
            let word = |start: i64, len: i64| start <= lo && lo + 8 <= start + len;
            let aligned = |c: &Contents, start: i64| match c {
                Contents::Constant { .. } => (lo - start) % 8 == 0,
                _ => lo == start,
            };
            let whole = word(start_a, len_a) && word(start_b, len_b);
            (whole && aligned(ca, start_a) && aligned(cb, start_b)).then_some(())?;
            (ca.either(cb)?, lo + 8)
        }
        (Contents::CopyOf(fa), Contents::CopyOf(fb))
            if (fa.reg, fa.pointers) == (fb.reg, fb.pointers)
                && fa.offset.checked_sub(start_a) == fb.offset.checked_sub(start_b) =>
        {
            let from = ArgStart {
                offset: fa.offset.checked_add(lo - start_a)?,
                ..*fa
            };
            (Contents::CopyOf(from), end)
        }
        _ => return None,
    };
    let memory = ArgMemory {
        offset: Offset::at(lo),
        len: Len::Fixed(end - lo),
        ..ma
    };
    (lo < end).then_some((memory, contents))
}
