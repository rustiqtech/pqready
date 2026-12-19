//! What memory a function is given holds when it returns, run by run (`PartialStore`): constants,
//! a word as its callers can read it, or copies of memory it is given; met over its returns.

use crate::{
    domain::{
        alternatives::Alternatives,
        memory::{ArgMemory, ArgStart, Len},
        symbolic::{Affine, Base, Block, Ident, Term},
        value::{MAX_SET, Value},
    },
    lattice::{const_set::ConstSet, offset::Offset, wrapped::Wrapped},
    sbpf::{memory_map, registers::Reg},
};
use imbl::OrdMap;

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
/// it yields: one of some alternatives in the function's own terms (`one_of`, `Alternatives`):
/// numbers, read unsigned; addresses from where registers point on entry, through pointers loaded
/// on the way (`Base::Arg`), as an address a function stores may be one it was given; or the start
/// of a block an allocator handed out during the function (`Base::Fresh`, as the function names
/// it: `symbolic::Block`), as it may be one it allocated. Whichever it is, it is one of `bounds`,
/// read unsigned: what the function learned of its numbers on the way, as a register's value it
/// compared. In memory, it may also be what the memory held on entry (`kept`), as where some
/// returns write it and others leave it be.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Word {
    pub one_of: Alternatives,
    pub kept: bool,
    pub bounds: Wrapped,
}

impl Word {
    /// One of `numbers`.
    pub fn numbers(numbers: Wrapped) -> Word {
        Word {
            one_of: Alternatives::numbers(numbers),
            kept: false,
            bounds: numbers,
        }
    }

    /// What `reg` holds on entry, plus `offset`.
    pub fn given(reg: Reg, offset: i64) -> Word {
        let at = Affine::of(Base::entry(reg)).plus(offset);
        Word::address(at.expect("an offset from an entry register's value"))
    }

    /// The start of block `block`.
    pub fn fresh(block: Block) -> Word {
        Word::address(Affine::of(Base::Fresh(block)))
    }

    /// Address `a`, from a register's value on entry or a block's start.
    fn address(a: Affine) -> Word {
        Word {
            one_of: Alternatives::ident(Ident::Affine(a)),
            kept: false,
            bounds: Wrapped::ALL,
        }
    }

    /// What the memory holding it held on entry, and nothing else.
    pub fn kept() -> Word {
        Word {
            one_of: Alternatives::default(),
            kept: true,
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
    /// constants are on; or what it may be (`Value::alternatives`), where callers can name each
    /// (`for_callers`); or else the numbers it may be, where bounded; each within the numbers `v`
    /// may be. None where nothing is known of it.
    pub(crate) fn of(v: &Value) -> Option<Word> {
        let bounds = v.bounds();
        let one_of = match v.consts {
            Some(_) => None,
            None => v
                .alternatives()
                .filter(|a| a.idents().iter().all(|&i| for_callers(i))),
        };
        let one_of = match one_of {
            Some(one_of) => one_of,
            None if bounds.is_all() => return None,
            None => Alternatives::numbers(bounds),
        };
        let word = Word {
            one_of,
            kept: false,
            bounds: Wrapped::ALL,
        };
        Some(word.within(bounds))
    }

    /// The value this word is to a reader that has an address from where a register points on
    /// entry as `entry` gives it, and names block `b` as `name` does (none: a block it does not tell
    /// apart): the start of the block, where the word is that or a number below the stack's region
    /// (`fresh_or_below_stack`); nothing known of a word that may be a block or something else;
    /// the address, where it is one and no numbers; else one of the numbers, or of those the
    /// addresses may be; each within its bounds. A word that may be what its memory held on entry
    /// is that, as `before` gives it, where it is nothing else, or else one of the numbers it or the
    /// others may be. None where nothing is known. The one reading of a word: by the function
    /// holding it (`runs::held_at`), and by its callers (`interpret::transfer`).
    pub(crate) fn read(
        &self,
        entry: impl Fn(Affine) -> Value,
        name: impl Fn(Block) -> Option<Block>,
        before: impl Fn() -> Value,
    ) -> Option<Value> {
        if self.kept {
            let before = before();
            if self.one_of == Alternatives::default() {
                return Some(before).filter(Value::is_known);
            }
            let rest = Word {
                kept: false,
                ..self.clone()
            };
            let within = rest
                .read(entry, name, Value::default)?
                .bounds()
                .hull(before.bounds());
            return Some(Value {
                within,
                ..Value::default()
            })
            .filter(|v| !v.within.is_all());
        }
        let block = self.fresh_or_below_stack();
        let read = match (block.and_then(name), block, self.one_of.only()) {
            (Some(block), _, _) => Value::of(Ident::Affine(Affine::of(Base::Fresh(block)))),
            _ if self.one_of.blocks().next().is_some() => Value::default(),
            (None, None, Some(Ident::Affine(a))) => entry(a),
            _ => {
                let addresses = self.one_of.idents().iter().filter_map(|i| i.as_address());
                let read = addresses.map(|a| entry(a).bounds());
                let within = read.chain(self.one_of.numbers).reduce(Wrapped::hull);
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

    /// Whether it is the start of one block handed out, or else a number below the stack's region,
    /// as a null or dangling pointer is (`memory_map::below_stack`): an address through which a
    /// write reaches no memory the function was given.
    pub fn fresh_or_below_stack(&self) -> Option<Block> {
        let below = self.one_of.numbers.is_none_or(memory_map::below_stack);
        let [block] = self.one_of.blocks().collect::<Vec<_>>()[..] else {
            return None;
        };
        (below && self.one_of.idents().len() == 1 && !self.kept).then_some(block)
    }

    /// What a word holding this or `other` holds: what either may be (`Alternatives::either`),
    /// within the smallest arc holding either's bounds; None where that is too many.
    pub fn either(&self, other: &Word) -> Option<Word> {
        Some(Word {
            one_of: self.one_of.either(&other.one_of)?,
            kept: self.kept || other.kept,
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

/// Whether callers of a function can name identity `i`, which it may leave in memory or yield: an
/// address from where a register points on entry, through pointers to one memory
/// (`Base::is_singular`), or a block's start.
fn for_callers(i: Ident) -> bool {
    match i {
        Ident::Affine(Affine {
            base: base @ Base::Arg { .. },
            term: Term::None,
            ..
        }) => base.is_singular(),
        Ident::Affine(Affine {
            base: Base::Fresh(_),
            term: Term::None,
            k: 0,
        }) => true,
        _ => false,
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
