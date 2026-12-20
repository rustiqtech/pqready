//! What a runtime's syscalls do, in the shapes a runtime binds them to by name and register
//! (`semantics::Semantics::with_syscall`): copying memory (`copying`), filling it (`filling`),
//! comparing two memories (`comparing`), hashing slices into a digest (`hashing`), invoking a
//! program (`invoking`), returning and nothing else (`returning`), or never returning
//! (`stopping`). Each shape is written here once; which syscalls have which, and through which
//! registers, is the runtime's.

use crate::{
    domain::{
        memory::{ArgMemory, ArgStart, Len, Memory, Number},
        pointers::Pointers,
        store::{Contents, PartialStore},
    },
    effects::{
        Digest, Effects, Id, Invocation, MayEffect, MustEffect, WRITES_UNKNOWN,
        returns::{Outcome, ResultAt, Returns},
    },
    lattice::offset::Offset,
    sbpf::registers::Reg,
};
use std::collections::BTreeMap;

/// The `len` bytes from where `reg` points.
fn from_start(reg: Reg, len: Len) -> ArgMemory {
    ArgMemory {
        reg,
        pointers: Pointers::NONE,
        offset: Offset::ZERO,
        len,
    }
}

/// The bytes from where `dst` points holding a copy of those from where `src` points, as many as
/// register `len` holds.
fn copied(dst: Reg, src: Reg, len: Reg) -> PartialStore {
    let src = ArgStart {
        reg: src,
        pointers: Pointers::NONE,
        offset: 0,
    };
    PartialStore::unit(from_start(dst, Len::Reg(len)), Contents::CopyOf(src))
}

/// `effects` and returning, with `returns`.
fn and_returning(effects: impl IntoIterator<Item = MayEffect>, returns: Returns) -> Effects {
    let mut effects: Effects = effects.into_iter().collect();
    effects.insert(MustEffect::Returns(returns));
    effects
}

/// Copies as many bytes as register `len` holds from where `src` points to where `dst` points: it
/// writes them, and returns with them a copy of the source.
pub fn copying(dst: Reg, src: Reg, len: Reg) -> Effects {
    let writes = MayEffect::Writes(Memory::Arg(from_start(dst, Len::Reg(len))));
    let returns = Returns::Always(Outcome::holding(copied(dst, src, len)));
    and_returning([writes], returns)
}

/// Fills as many bytes as register `len` holds from where `dst` points: it writes them.
pub fn filling(dst: Reg, len: Reg) -> Effects {
    let writes = MayEffect::Writes(Memory::Arg(from_start(dst, Len::Reg(len))));
    and_returning([writes], Returns::Always(Outcome::default()))
}

/// Compares as many bytes as register `len` holds from where `a` and `b` point, writing a 4-byte
/// result where `result` points: where that is zero, the two hold the same, so `a`'s a copy of
/// `b`'s.
pub fn comparing(a: Reg, b: Reg, len: Reg, result: Reg) -> Effects {
    let compares = |reg| MayEffect::Compares(Memory::Arg(from_start(reg, Len::Reg(len))));
    let writes = MayEffect::Writes(Memory::Arg(from_start(result, Len::Fixed(4))));
    let returns = Returns::By {
        result: ResultAt::Memory(from_start(result, Len::Fixed(4))),
        cases: BTreeMap::from([(0, Outcome::holding(copied(a, b, len)))]),
        otherwise: Some(Outcome::default()),
    };
    and_returning([compares(a), compares(b), writes], returns)
}

/// Hashes slices with the hash function the runtime names `function`: the descriptors from where
/// `slices` points, as many as register `count` holds, into `output_len` bytes from where `output`
/// points (`Digest`).
pub fn hashing(
    function: &'static str,
    slices: Reg,
    count: Reg,
    output: Reg,
    output_len: i64,
) -> Effects {
    let digest = Digest {
        function,
        slices: Memory::Arg(from_start(slices, Len::Reg(count))),
        output: Memory::Arg(from_start(output, Len::Fixed(output_len))),
    };
    and_returning(
        [MayEffect::Hashes(digest)],
        Returns::Always(Outcome::default()),
    )
}

/// Invokes the program whose ID is the 32 bytes of `id`, adding as many signers as `signers` says,
/// which may write any memory it is passed, as the analysis does not follow it.
pub fn invoking(id: ArgMemory, signers: Number) -> Effects {
    let invokes = MayEffect::Invokes(Invocation {
        id: Id::Passed(id),
        signers,
    });
    and_returning(
        [invokes, WRITES_UNKNOWN],
        Returns::Always(Outcome::default()),
    )
}

/// Returns, and does nothing the analysis follows.
pub fn returning() -> Effects {
    and_returning([], Returns::Always(Outcome::default()))
}

/// Never returns: execution does not go on after it.
pub fn stopping() -> Effects {
    Effects::new()
}
