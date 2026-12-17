//! What functions do with the memory their registers point to, in terms of the registers they are
//! given: their effects.
//!
//! A syscall's effects are known (`semantics`). A function's own body adds those it shows, and each
//! call passes its callee's effects up, translated through the registers at the call
//! (`memory::ArgMemory::through_call`); `summaries` puts these together for the functions of one
//! component of the call graph, as `interpret` analyses them callee first. `memory::keys_at` reads
//! the keys argument memory holds at a call.
//!
//! The effects are comparisons, which precompile ID checks are made of; invocations, whose
//! memory holds the invoked program's ID; hashing, of which hash chains are made; and writes, so
//! that a call forgets only what its callee can write (see `interpret`): what it may do on some
//! path (`MayEffect`). And returning, with what memory it is given holds when it does
//! (`store::PartialStore`): constants, and copies of memory it is given, by the result that tells
//! returns apart where one does (`returns`); what holds at every return (`MustEffect`). The first
//! are joined by union, the second by meet (`Effects`). A function's effects are all its callers
//! see of it.

pub mod memory;
pub mod returns;
pub mod store;
pub mod summaries;
#[cfg(test)]
mod tests;

use crate::{
    domain::wrapped::Wrapped,
    effects::{
        memory::{ArgMemory, Memory},
        returns::Returns,
        store::PartialStore,
        summaries::covered,
    },
    interpret::call::RawCall,
    semantics::addressing::Addressing,
};
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// A hash function a syscall computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HashFunction {
    Sha256,
    Keccak256,
    Blake3,
}

impl HashFunction {
    /// Bytes of every hash function's output.
    pub const DIGEST_LEN: i64 = 32;

    /// Every hash function a syscall computes.
    pub const ALL: [HashFunction; 3] = [
        HashFunction::Sha256,
        HashFunction::Keccak256,
        HashFunction::Blake3,
    ];

    /// The syscall computing this hash function.
    pub const fn syscall(self) -> &'static str {
        match self {
            HashFunction::Sha256 => "sol_sha256",
            HashFunction::Keccak256 => "sol_keccak256",
            HashFunction::Blake3 => "sol_blake3",
        }
    }
}

/// A hash of slices into a digest, as the hash syscalls take them: `slices` holds 16-byte
/// descriptors, each a slice's address and length, and its `len` counts the descriptors, not
/// bytes; the digest is written to `output`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest {
    pub function: HashFunction,
    pub slices: Memory,
    pub output: Memory,
}

impl Digest {
    /// This digest and `other` as one, where they differ only in offsets.
    fn widened(self, other: Digest) -> Option<Digest> {
        if self.function != other.function {
            return None;
        }
        Some(Digest {
            slices: self.slices.widened(other.slices)?,
            output: self.output.widened(other.output)?,
            ..self
        })
    }
}

/// Something a function may do on some path from its entry.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MayEffect {
    /// Compares this memory with other memory.
    Compares(Memory),
    /// Invokes the program whose ID is this memory's 32 bytes.
    Invokes(Memory),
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
    /// Returns with `r0` one of these numbers, read unsigned, as an allocator returns zero or an
    /// address in the heap. Not passed up through a call: it is what the caller's `r0` is after it.
    R0Within(Wrapped),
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
/// it, as for a function that never returns, or, for `r0_within`, where none bounds `r0`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MustEffects {
    returns: Option<Returns>,
    r0_within: Option<Wrapped>,
}

impl MustEffects {
    /// What memory the function is given holds when it returns, if it returns.
    pub fn returns(&self) -> Option<&Returns> {
        self.returns.as_ref()
    }

    /// The numbers `r0` may be when the function returns, read unsigned: every number where no
    /// return bounds it.
    pub fn r0_within(&self) -> Wrapped {
        self.r0_within.unwrap_or(Wrapped::ALL)
    }

    /// `e` added: where its kind is already there, what both imply (`Returns::met`, and for `r0`
    /// the smallest arc holding both: `Wrapped::hull`); one exit returning with `e` adds to what
    /// every exit says.
    fn add(&mut self, e: MustEffect) {
        match e {
            MustEffect::Returns(returns) => {
                self.returns = Some(match self.returns.take() {
                    Some(kept) => kept.met(&returns),
                    None => returns,
                });
            }
            MustEffect::R0Within(within) => {
                self.r0_within = Some(self.r0_within.map_or(within, |kept| kept.hull(within)));
            }
        }
    }

    /// `r0`'s bounds as `last` had them, or every number where they have moved since, so that a
    /// cycle's passes end (see `summaries::grown`).
    pub(super) fn widen_r0(&mut self, last: &MustEffects) {
        if self.r0_within != last.r0_within && last.r0_within.is_some() {
            self.r0_within = Some(Wrapped::ALL);
        }
    }

    /// Each one there.
    fn iter(&self) -> impl Iterator<Item = MustEffect> + '_ {
        let returns = self.returns.iter().cloned().map(MustEffect::Returns);
        returns.chain(self.r0_within.map(MustEffect::R0Within))
    }
}

impl Effects {
    /// No effects: a function that does nothing with memory and never returns.
    pub const fn new() -> Effects {
        Effects {
            may: BTreeSet::new(),
            must: MustEffects {
                returns: None,
                r0_within: None,
            },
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

    /// What holds at every return.
    pub fn must(&self) -> &MustEffects {
        &self.must
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.may.is_empty() && self.must.returns.is_none() && self.must.r0_within.is_none()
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
        match (self, other) {
            (MayEffect::Compares(a), MayEffect::Compares(b)) => {
                a.widened(*b).map(MayEffect::Compares)
            }
            (MayEffect::Invokes(a), MayEffect::Invokes(b)) => a.widened(*b).map(MayEffect::Invokes),
            (MayEffect::Hashes(a), MayEffect::Hashes(b)) => a.widened(*b).map(MayEffect::Hashes),
            _ => None,
        }
    }

    /// This effect, a callee's, in terms of the calling function's own registers given what call
    /// `c` is given; None where its memory is the caller's own, which its callers do not see (see
    /// `ArgMemory::through_call`). A hash of the caller's own slices still writes its digest. Memory
    /// written or hashed into is located as `addressing` takes addresses moved.
    fn through_call(&self, c: &RawCall, addressing: Addressing) -> Option<MayEffect> {
        match *self {
            MayEffect::Compares(m) => m.through_call(c).map(MayEffect::Compares),
            MayEffect::Invokes(m) => m.through_call(c).map(MayEffect::Invokes),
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
    effects.insert(MustEffect::Returns(Returns::Always(PartialStore::new())));
    effects
});

/// Whether `effects` may write any of memory `m`: memory not told apart, or bytes of `m` through
/// the same register and pointers. Memory outside the stack is not counted: whether `m` is there
/// is told only where the memory it starts at is known, at a call (see `interpret`).
fn writes_over(effects: &BTreeSet<MayEffect>, m: ArgMemory) -> bool {
    let (base, (lo, end)) = covered(m);
    effects.iter().filter_map(|e| e.written()).any(|w| match w {
        Memory::Unknown => true,
        Memory::OffStack => false,
        Memory::Arg(w) => {
            let (written_base, (written_lo, written_end)) = covered(w);
            let before = |lo: Option<i64>, end: Option<i64>| lo.zip(end).is_none_or(|(l, e)| l < e);
            written_base == base && before(lo, written_end) && before(written_lo, end)
        }
    })
}

/// The memory compared among `effects`, where it is told apart.
pub fn compared(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.may().filter_map(|e| match e {
        MayEffect::Compares(Memory::Arg(m)) => Some(*m),
        _ => None,
    })
}

/// The memory holding invoked programs' IDs among `effects`, where it is told apart.
pub fn invoked(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.may().filter_map(|e| match e {
        MayEffect::Invokes(Memory::Arg(m)) => Some(*m),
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
