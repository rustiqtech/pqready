//! What functions do with the memory their registers point to, in terms of the registers they are
//! given: their effects.
//!
//! A syscall's effects are known (`semantics`). A function's own body adds those it shows, and each
//! call passes its callee's effects up, translated through the registers at the call
//! (`domain::memory::ArgMemory::through_call`); `interpret::summaries` puts these together for the
//! functions of one component of the call graph, as `interpret` analyses them callee first, and
//! `summaries` widens and settles them.
//!
//! The effects are comparisons, which precompile ID checks are made of; invocations, by the
//! memory holding the invoked program's ID and the number of signers they add, each followed up
//! through calls until known (`Invocation`); hashing, of which hash chains are made; and writes, so
//! that a call forgets only what its callee can write (see `interpret`): what it may do on some
//! path (`MayEffect`). And returning, with what it yields and what memory it is given holds when it
//! does (`returns::Outcome`): constants, words as its callers read them, among them blocks an
//! allocator handed out during the call, and copies of memory it is given, by the result that
//! tells returns apart where one does (`returns`); what holds at every return (`MustEffect`). The
//! first are joined by union, the second by meet (`Effects`). A function's effects are all its
//! callers see of it.

pub mod returns;
pub mod summaries;
pub mod syscalls;
#[cfg(test)]
mod tests;

use crate::{
    domain::{
        call::RawCall,
        memory::{ArgMemory, Memory, Number},
    },
    effects::{
        returns::{Outcome, Returns},
        summaries::covered,
    },
    model::addressing::Addressing,
};
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// A hash of slices into a digest, as a runtime's hash syscalls take them (`syscalls::hashing`):
/// `slices` holds 16-byte descriptors, each a slice's address and length, and its `len` counts the
/// descriptors, not bytes; the digest is written to `output`. Which hash function computes it
/// (`function`) is the runtime's name for it, which the analysis does not read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest {
    pub function: &'static str,
    pub slices: Memory,
    pub output: Memory,
}

impl Digest {
    /// This digest and `other` as one, each memory as `widen` takes the two.
    fn widened_by(
        self,
        other: Digest,
        widen: impl Fn(Memory, Memory) -> Option<Memory>,
    ) -> Option<Digest> {
        if self.function != other.function {
            return None;
        }
        Some(Digest {
            slices: widen(self.slices, other.slices)?,
            output: widen(self.output, other.output)?,
            ..self
        })
    }
}

/// An invocation of a program, by the operands a runtime's invoke takes that the analysis follows:
/// the program's ID, and the number of signers the invocation adds. Each is the function's own
/// argument until a call passes it no further up (`through_call`): the ID is then read at that call
/// (`Id::ReadAt`), and the number found there (`Number::Found`). Once both are, the invocation is
/// told in full where they were, and the function's callers see no more of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Invocation {
    pub id: Id,
    pub signers: Number,
}

/// Where an invoked program's ID is: the 32 bytes of memory the function is given, or read at the
/// call at this instruction, where its memory stopped being an argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Id {
    Passed(ArgMemory),
    ReadAt(usize),
}

impl Invocation {
    /// This invocation, a callee's, in terms of the calling function's own registers given what the
    /// call at `site` is given: the ID read there where its memory is not the caller's argument
    /// (`ArgMemory::through_call`), the number of signers found there where it is not
    /// (`Number::through_call`); None once both are.
    pub fn through_call(self, site: usize, c: &RawCall) -> Option<Invocation> {
        let id = match self.id {
            Id::Passed(m) => match m.through_call(c) {
                Some(Memory::Arg(m)) => Id::Passed(m),
                _ => Id::ReadAt(site),
            },
            read => read,
        };
        let signers = self.signers.through_call(c);
        let told = matches!(id, Id::ReadAt(_)) && matches!(signers, Number::Found(_));
        (!told).then_some(Invocation { id, signers })
    }

    /// This invocation and `other` as one, where each operand is the same, or memory `widen` takes
    /// as one.
    fn widened_by(
        self,
        other: Invocation,
        widen: impl Fn(Memory, Memory) -> Option<Memory>,
    ) -> Option<Invocation> {
        let arg = |a: ArgMemory, b: ArgMemory| match widen(Memory::Arg(a), Memory::Arg(b))? {
            Memory::Arg(m) => Some(m),
            _ => None,
        };
        let id = match (self.id, other.id) {
            (Id::Passed(a), Id::Passed(b)) => Id::Passed(arg(a, b)?),
            (a, b) => (a == b).then_some(a)?,
        };
        let signers = match (self.signers, other.signers) {
            (Number::Word(a), Number::Word(b)) => Number::Word(arg(a, b)?),
            (a, b) => (a == b).then_some(a)?,
        };
        Some(Invocation { id, signers })
    }

    /// The memory the invocation names, its ID's first, while each is the function's argument.
    fn memory(self) -> Option<ArgMemory> {
        match self.id {
            Id::Passed(m) => Some(m),
            Id::ReadAt(_) => self.signers.memory(),
        }
    }
}

/// Something a function may do on some path from its entry.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MayEffect {
    /// Compares this memory with other memory.
    Compares(Memory),
    /// Invokes a program (`Invocation`).
    Invokes(Invocation),
    /// Hashes slices into a digest.
    Hashes(Digest),
    /// Writes this memory.
    Writes(Memory),
}

/// Something that holds at every return of a function.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MustEffect {
    /// Returns: some path from its entry reaches an exit; with what memory it is given holds on
    /// every path that does, by the result it returns where that tells exits apart (`Returns`). A
    /// function without it never returns, and execution does not go on after a call to it (see
    /// `callgraph`); nothing is said of what it would return with, as its callers' code after the
    /// call is not walked. Not passed up through a call: a callee returning is what lets the
    /// caller's paths go on past the call.
    Returns(Returns),
}

/// Something a function does: on some path, or at every return.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effect {
    May(MayEffect),
    Must(MustEffect),
}

impl From<MayEffect> for Effect {
    fn from(e: MayEffect) -> Effect {
        Effect::May(e)
    }
}

impl From<MustEffect> for Effect {
    fn from(e: MustEffect) -> Effect {
        Effect::Must(e)
    }
}

/// A function's effects: what it may do on some path, any number of them, joined by union; and
/// what holds at every return, one of each kind, joined by meet (`MustEffects`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Effects {
    may: BTreeSet<MayEffect>,
    must: MustEffects,
}

/// What holds at every return of a function, each kind at most once: absent where no return says
/// it, as for a function that never returns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MustEffects {
    returns: Option<Returns>,
}

impl MustEffects {
    /// What the function yields and what memory it is given holds when it returns, if it returns.
    pub fn returns(&self) -> Option<&Returns> {
        self.returns.as_ref()
    }

    /// `e` added: where its kind is already there, what both imply (`Returns::met`); one exit
    /// returning with `e` adds to what every exit says.
    fn add(&mut self, e: MustEffect) {
        match e {
            MustEffect::Returns(returns) => {
                self.returns = Some(match self.returns.take() {
                    Some(kept) => kept.met(&returns),
                    None => returns,
                });
            }
        }
    }

    /// What it yields as `last` had it, or nothing known where that has moved since
    /// (`Returns::widen_yields`).
    pub(super) fn widen_yields(&mut self, last: &MustEffects) {
        if let (Some(returns), Some(last)) = (self.returns.as_mut(), &last.returns) {
            returns.widen_yields(last);
        }
    }

    /// Each one there.
    fn iter(&self) -> impl Iterator<Item = MustEffect> + '_ {
        self.returns.iter().cloned().map(MustEffect::Returns)
    }
}

impl Effects {
    /// No effects: a function that does nothing with memory and never returns.
    pub const fn new() -> Effects {
        Effects {
            may: BTreeSet::new(),
            must: MustEffects { returns: None },
        }
    }

    /// `e` added: a may effect to those there, a must effect met with the one of its kind there
    /// (`MustEffects::add`).
    pub fn insert(&mut self, e: impl Into<Effect>) {
        match e.into() {
            Effect::May(e) => {
                self.may.insert(e);
            }
            Effect::Must(e) => self.must.add(e),
        }
    }

    /// `other`'s effects added, each as `insert` adds it.
    pub fn add(&mut self, other: Effects) {
        self.may.extend(other.may);
        for e in other.must.iter() {
            self.must.add(e);
        }
    }

    /// What it may do on some path.
    pub fn may(&self) -> impl Iterator<Item = &MayEffect> {
        self.may.iter()
    }

    /// Whether it may write any of memory `m`: memory not told apart, or bytes of `m` through the
    /// same register and pointers. Memory outside the stack is not counted: whether `m` is there is
    /// told only where the memory it starts at is known, at a call (see `interpret`).
    pub fn may_write(&self, m: ArgMemory) -> bool {
        let (base, (lo, end)) = covered(m);
        self.may().filter_map(|e| e.written()).any(|w| match w {
            Memory::Unknown => true,
            Memory::OffStack => false,
            Memory::Arg(w) => {
                let (written_base, (written_lo, written_end)) = covered(w);
                let before =
                    |lo: Option<i64>, end: Option<i64>| lo.zip(end).is_none_or(|(l, e)| l < e);
                written_base == base && before(lo, written_end) && before(written_lo, end)
            }
        })
    }

    /// What holds at every return.
    pub fn must(&self) -> &MustEffects {
        &self.must
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.may.is_empty() && self.must.returns.is_none()
    }
}

impl<E: Into<Effect>> Extend<E> for Effects {
    fn extend<I: IntoIterator<Item = E>>(&mut self, effects: I) {
        for e in effects {
            self.insert(e);
        }
    }
}

impl<E: Into<Effect>> FromIterator<E> for Effects {
    fn from_iter<I: IntoIterator<Item = E>>(effects: I) -> Effects {
        let mut all = Effects::new();
        all.extend(effects);
        all
    }
}

impl<E: Into<Effect>, const N: usize> From<[E; N]> for Effects {
    fn from(effects: [E; N]) -> Effects {
        effects.into_iter().collect()
    }
}

impl MayEffect {
    /// This effect and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s (see `Merge::Widen`). Writes are widened by what they cover (`widen_writes`).
    fn widened(&self, other: &MayEffect) -> Option<MayEffect> {
        self.widened_by(other, Memory::widened)
    }

    /// This effect and `other`, found on a later pass, as one, where they differ only in offsets
    /// or `other`'s memory is reached through pointers that went on growing past this one's
    /// (`Memory::widened_any`).
    fn widened_path(&self, other: &MayEffect) -> Option<MayEffect> {
        self.widened_by(other, Memory::widened_any)
    }

    /// This effect and `other` as one, each memory as `widen` takes the two.
    fn widened_by(
        &self,
        other: &MayEffect,
        widen: impl Fn(Memory, Memory) -> Option<Memory>,
    ) -> Option<MayEffect> {
        match (self, other) {
            (MayEffect::Compares(a), MayEffect::Compares(b)) => {
                widen(*a, *b).map(MayEffect::Compares)
            }
            (MayEffect::Invokes(a), MayEffect::Invokes(b)) => {
                a.widened_by(*b, &widen).map(MayEffect::Invokes)
            }
            (MayEffect::Hashes(a), MayEffect::Hashes(b)) => {
                a.widened_by(*b, &widen).map(MayEffect::Hashes)
            }
            _ => None,
        }
    }

    /// How near `other`'s memory is to this effect's: how many pointers the two share, where each
    /// concerns memory reached through the same register.
    pub(super) fn nearness(&self, other: &MayEffect) -> usize {
        let memory = |e: &MayEffect| match *e {
            MayEffect::Compares(m) | MayEffect::Writes(m) => Some(m),
            MayEffect::Invokes(i) => i.memory().map(Memory::Arg),
            MayEffect::Hashes(d) => Some(d.slices),
        };
        match (memory(self), memory(other)) {
            (Some(Memory::Arg(a)), Some(Memory::Arg(b))) if a.reg == b.reg => {
                a.pointers.shared(b.pointers)
            }
            _ => 0,
        }
    }

    /// This effect, a callee's, in terms of the calling function's own registers given what the call
    /// at `site` is given (`c`); None where its memory is the caller's own, which its callers do not
    /// see (see `ArgMemory::through_call`), or an invocation is told in full there
    /// (`Invocation::through_call`). A hash of the caller's own slices still writes its digest.
    /// Memory written or hashed into is located as `addressing` takes addresses moved.
    pub(crate) fn through_call(
        &self,
        site: usize,
        c: &RawCall,
        addressing: Addressing,
    ) -> Option<MayEffect> {
        match *self {
            MayEffect::Compares(m) => m.through_call(c).map(MayEffect::Compares),
            MayEffect::Invokes(i) => i.through_call(site, c).map(MayEffect::Invokes),
            MayEffect::Hashes(d) => {
                let output = d.output.located_through(c, addressing)?;
                Some(match d.slices.located_through(c, addressing) {
                    Some(slices) => MayEffect::Hashes(Digest {
                        slices,
                        output,
                        ..d
                    }),
                    None => MayEffect::Writes(output),
                })
            }
            MayEffect::Writes(m) => m.located_through(c, addressing).map(MayEffect::Writes),
        }
    }

    /// The memory this effect writes.
    pub fn written(&self) -> Option<Memory> {
        match *self {
            MayEffect::Writes(m) => Some(m),
            MayEffect::Hashes(d) => Some(d.output),
            _ => None,
        }
    }
}

/// Writing memory not told apart.
pub const WRITES_UNKNOWN: MayEffect = MayEffect::Writes(Memory::Unknown);

/// The effects of a call to anything not known: it may write memory not told apart, and is taken
/// to return, with nothing known of what memory holds then.
pub fn unknown() -> &'static Effects {
    &UNKNOWN
}

static UNKNOWN: LazyLock<Effects> = LazyLock::new(|| {
    let mut effects: Effects = [WRITES_UNKNOWN].into();
    effects.insert(MustEffect::Returns(Returns::Always(Outcome::default())));
    effects
});

/// The memory compared among `effects`, where it is told apart.
pub fn compared(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.may().filter_map(|e| match e {
        MayEffect::Compares(Memory::Arg(m)) => Some(*m),
        _ => None,
    })
}

/// The invocations among `effects`.
pub fn invocations(effects: &Effects) -> impl Iterator<Item = Invocation> + '_ {
    effects.may().filter_map(|e| match e {
        MayEffect::Invokes(i) => Some(*i),
        _ => None,
    })
}

/// The digests among `effects`.
pub fn hashed(effects: &Effects) -> impl Iterator<Item = Digest> + '_ {
    effects.may().filter_map(|e| match e {
        MayEffect::Hashes(d) => Some(*d),
        _ => None,
    })
}
