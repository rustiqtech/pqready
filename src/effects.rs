//! What functions do with the memory their registers point to, in terms of the registers they are
//! given: their effects.
//!
//! A syscall's effects are known (`syscall_effects`). A function's own body adds those it shows
//! (`body_effects`), and each call passes its callee's effects up, translated through the
//! registers at the call (`ArgMemory::through_call`). `of_component` puts these together for the
//! functions of one component of the call graph, as `constprop` analyses them callee first.
//! `keys_at` reads the keys argument memory holds at a call.
//!
//! The effects are comparisons, which precompile ID checks are made of; invocations, whose
//! memory holds the invoked program's ID; hashing, of which hash chains are made; and writes, so
//! that a call forgets only what its callee can write (see `constprop`); and returning, with what
//! memory it is given holds when it does (`PartialStore`): constants, and copies of memory it is
//! given. A function's effects are all its callers see of it.

use crate::{
    constprop::{AtCall, ConstSet, MAX_SET, Place, RawCall, RawSnapshots, Val},
    join::{Join, Merge},
    offset::Offset,
    pointers::Pointers,
    regions::{self, DataRegion},
    registers::{R1, R2, R3, R4, Reg},
    sbpf::{Call, Calls},
};
use imbl::OrdMap;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::LazyLock;

/// Memory an effect acts on, as the function sees it: memory it reaches from one of its registers,
/// or memory it cannot tell apart, which may be any it reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Memory {
    Arg(ArgMemory),
    Unknown,
}

/// Memory a function reaches through a register it is given: `offset` bytes on from where the
/// register points on entry, after following `pointers`; `len` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArgMemory {
    pub reg: Reg,
    pub pointers: Pointers,
    pub offset: Offset,
    pub len: Len,
}

impl fmt::Display for ArgMemory {
    /// `r1[48]`: 48 bytes into r1's memory; `r2[0]->[8]`: 8 bytes on from the pointer at the start
    /// of r2's memory; `r2[0]->[16]->[0]` through two pointers.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.reg)?;
        for at in self.pointers.as_slice() {
            write!(f, "[{at}]->")?;
        }
        write!(f, "[{:?}]", self.offset)
    }
}

/// How many bytes argument memory covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Len {
    /// Fixed in the body: 8 bytes per unrolled pair.
    Fixed(i64),
    /// Taken from a register on entry, as r3 for sol_memcmp_.
    Reg(Reg),
    /// Everything from the start up: written memory only.
    Unbounded,
}

/// The argument memory a function compares.
type ComparedArgs = BTreeSet<ArgMemory>;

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

/// Something a function does with memory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effect {
    /// Compares this memory with other memory.
    Compares(Memory),
    /// Invokes the program whose ID is this memory's 32 bytes.
    Invokes(Memory),
    /// Hashes slices into a digest.
    Hashes(Digest),
    /// May write this memory.
    Writes(Memory),
    /// Returns: some path from its entry reaches an exit; with what memory it is given holds on
    /// every path that does. A function without it never returns, and execution does not go on
    /// after a call to it (see `callgraph`); nothing is said of what it would return with, as its
    /// callers' code after the call is not walked. Not passed up through a call: a callee
    /// returning is what lets the caller's paths go on past the call.
    Returns(PartialStore),
}

/// A function's effects.
pub type Effects = BTreeSet<Effect>;

impl Effect {
    /// This effect and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s (see `Merge::Widen`). Writes are widened by what they cover (`widen_writes`).
    fn widened(&self, other: &Effect) -> Option<Effect> {
        match (self, other) {
            (Effect::Compares(a), Effect::Compares(b)) => a.widened(*b).map(Effect::Compares),
            (Effect::Invokes(a), Effect::Invokes(b)) => a.widened(*b).map(Effect::Invokes),
            (Effect::Hashes(a), Effect::Hashes(b)) => a.widened(*b).map(Effect::Hashes),
            _ => None,
        }
    }

    /// This effect, a callee's, in terms of the calling function's own registers given what call
    /// `c` is given; None where its memory is the caller's own, which its callers do not see (see
    /// `ArgMemory::through_call`). A hash of the caller's own slices still writes its digest.
    fn through_call(&self, c: &RawCall) -> Option<Effect> {
        match *self {
            Effect::Compares(m) => m.through_call(c).map(Effect::Compares),
            Effect::Invokes(m) => m.through_call(c).map(Effect::Invokes),
            Effect::Hashes(d) => {
                let output = d.output.located_through(c)?;
                Some(match d.slices.located_through(c) {
                    Some(slices) => Effect::Hashes(Digest {
                        slices,
                        output,
                        ..d
                    }),
                    None => Effect::Writes(output),
                })
            }
            Effect::Writes(m) => m.located_through(c).map(Effect::Writes),
            Effect::Returns(_) => None,
        }
    }

    /// The memory this effect writes.
    pub fn written(&self) -> Option<Memory> {
        match *self {
            Effect::Writes(m) => Some(m),
            Effect::Hashes(d) => Some(d.output),
            _ => None,
        }
    }
}

impl Memory {
    /// This memory and `other` as one, where they differ only in offsets (see
    /// `ArgMemory::widened`).
    fn widened(self, other: Memory) -> Option<Memory> {
        match (self, other) {
            (Memory::Arg(a), Memory::Arg(b)) => a.widened(b).map(Memory::Arg),
            (Memory::Unknown, Memory::Unknown) => Some(Memory::Unknown),
            _ => None,
        }
    }

    /// Memory a callee reads, in the calling function's terms (`ArgMemory::through_call`).
    fn through_call(self, c: &RawCall) -> Option<Memory> {
        match self {
            Memory::Arg(m) => m.through_call(c),
            Memory::Unknown => Some(Memory::Unknown),
        }
    }

    /// Memory a callee writes or locates, in the calling function's terms
    /// (`ArgMemory::located_through`).
    fn located_through(self, c: &RawCall) -> Option<Memory> {
        match self {
            Memory::Arg(m) => m.located_through(c),
            Memory::Unknown => Some(Memory::Unknown),
        }
    }
}

/// A partial store: what memory a function is given holds, as far as is known, in terms of its
/// registers on entry: where, and what. Each run of bytes is at an exact offset, and holds one
/// thing: the runs through one register and pointers are apart, and those going on from one
/// another are one (`insert_run`). (A store here is memory's contents, as in a program's state;
/// a store instruction changes it.) Persistent, as a function's state keeps one before every
/// instruction (see `constprop`).
pub type PartialStore = OrdMap<ArgMemory, Contents>;

/// What a run of a partial store holds.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Contents {
    /// Each 8 bytes hold one of these constants (at most `MAX_SET`), as a stack slot does: the run
    /// is of whole 8-byte words.
    Constant(ConstSet),
    /// What the same number of bytes from here held on entry.
    CopyOf(ArgStart),
}

/// Where memory a function is given starts: `offset` bytes on from where `reg` points on entry,
/// after following `pointers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArgStart {
    pub reg: Reg,
    pub pointers: Pointers,
    pub offset: i64,
}

impl ArgStart {
    /// `by` bytes on from here.
    pub fn moved(self, by: i64) -> Option<ArgStart> {
        Some(ArgStart {
            offset: self.offset.checked_add(by)?,
            ..self
        })
    }

    /// The `len` bytes from here.
    pub fn memory(self, len: Len) -> ArgMemory {
        ArgMemory {
            reg: self.reg,
            pointers: self.pointers,
            offset: Offset::at(self.offset),
            len,
        }
    }
}

/// Writing memory not told apart.
pub const WRITES_UNKNOWN: Effect = Effect::Writes(Memory::Unknown);

/// The effects of a call to anything not known: it may write memory not told apart, and is taken
/// to return, with nothing known of what memory holds then.
pub fn unknown() -> &'static Effects {
    &UNKNOWN
}

static UNKNOWN: LazyLock<Effects> =
    LazyLock::new(|| [WRITES_UNKNOWN, Effect::Returns(PartialStore::new())].into());

/// Whether a function with `effects` returns.
pub fn returns(effects: &Effects) -> bool {
    store_on_return(effects).is_some()
}

/// The partial store a function with `effects` returns with, if it returns.
pub fn store_on_return(effects: &Effects) -> Option<&PartialStore> {
    effects.iter().find_map(|e| match e {
        Effect::Returns(memory) => Some(memory),
        _ => None,
    })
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

/// What `store` holds of the `size` bytes `at`, within one run of a fixed length: one word of a
/// run of constants, or bytes of a copy.
pub fn held(store: &PartialStore, at: ArgStart, size: i64) -> Option<Contents> {
    let (m, c) = store.get_prev(&at.memory(Len::Unbounded))?;
    let (Len::Fixed(len), Some(start)) = (m.len, m.offset.exact()) else {
        return None;
    };
    let into = at.offset.checked_sub(start)?;
    if (m.reg, m.pointers) != (at.reg, at.pointers) || into < 0 || into.checked_add(size)? > len {
        return None;
    }
    match c {
        Contents::Constant(_) => (into % 8 == 0 && size == 8).then(|| c.clone()),
        Contents::CopyOf(from) => Some(Contents::CopyOf(from.moved(into)?)),
    }
}

/// Forget what `store` holds that a write may change: the bytes from `lo` to `end` (None: no
/// bound) through `base`, or, with no `base`, memory not told apart. That is every run through
/// another register or pointers, as their memory may be the same; and through `base`, the bytes
/// the write may cover: a run of a length taken from a register unless the write is wholly below
/// it, as where it ends is not known; and of the others, the bytes written, constants by whole
/// words from the run's start, as part of a word holds none of them.
pub fn forget(
    store: &mut PartialStore,
    base: Option<(Reg, Pointers)>,
    (lo, end): (Option<i64>, Option<i64>),
) {
    let Some(base) = base else {
        store.clear();
        return;
    };
    let runs: Vec<(ArgMemory, Contents)> = store.iter().map(|(m, c)| (*m, c.clone())).collect();
    for (m, c) in runs {
        if (m.reg, m.pointers) != base {
            store.remove(&m);
            continue;
        }
        let Some(start) = m.offset.exact() else {
            store.remove(&m);
            continue;
        };
        let below = end.is_some_and(|e| e <= start);
        let run_end = match m.len {
            Len::Fixed(n) => start.checked_add(n),
            _ => None,
        };
        let above = run_end.is_some_and(|re| lo.is_some_and(|l| l >= re));
        if below || above {
            continue;
        }
        store.remove(&m);
        let Some(run_end) = run_end else {
            continue;
        };
        // The bytes of the run before the write, and after it.
        let kept = [(Some(start), lo), (end, Some(run_end))];
        for (from, to) in kept {
            let (Some(from), Some(to)) = (from.map(|f| f.max(start)), to.map(|t| t.min(run_end)))
            else {
                continue;
            };
            if let Some(piece) = piece((m, &c), from, to) {
                store.insert(piece.0, piece.1);
            }
        }
    }
}

/// The bytes from `from` to `to` of run `m`, of a fixed length, holding `c`: constants by whole
/// words from the run's start.
fn piece((m, c): (ArgMemory, &Contents), from: i64, to: i64) -> Option<(ArgMemory, Contents)> {
    let start = m.offset.exact()?;
    let (from, to, c) = match c {
        Contents::Constant(_) => {
            let words = |at: i64, up: bool| {
                let into = at - start;
                start + (into.div_euclid(8) + i64::from(up && into.rem_euclid(8) != 0)) * 8
            };
            (words(from, true), words(to, false), c.clone())
        }
        Contents::CopyOf(source) => (from, to, Contents::CopyOf(source.moved(from - start)?)),
    };
    let piece = ArgMemory {
        offset: Offset::at(from),
        len: Len::Fixed(to - from),
        ..m
    };
    (from < to).then_some((piece, c))
}

/// What a copy of `len` bytes from `from` leaves at `to`, in a function whose partial store is
/// `store`: where the store holds runs over the bytes copied, those runs moved to `to` (`piece`);
/// where it holds nothing, a copy of `from` itself; bytes a run covers that make no whole word of
/// its constants, or that a run of a length taken from a register may cover, nothing. With a length
/// taken from a register, a copy of `from` only where the store holds nothing from there up.
pub fn copied(
    store: &PartialStore,
    from: ArgStart,
    to: ArgStart,
    len: Len,
) -> Vec<(ArgMemory, Contents)> {
    let same: Vec<(ArgMemory, &Contents)> = store
        .iter()
        .filter(|(m, _)| (m.reg, m.pointers) == (from.reg, from.pointers))
        .map(|(m, c)| (*m, c))
        .collect();
    let extent = |m: &ArgMemory| {
        let start = m.offset.exact();
        let end = match m.len {
            Len::Fixed(n) => start.and_then(|s| s.checked_add(n)),
            _ => None,
        };
        (start, end)
    };
    let n = match len {
        Len::Fixed(n) => n,
        Len::Reg(_) => {
            let clear = same
                .iter()
                .all(|(m, _)| extent(m).1.is_some_and(|e| e <= from.offset));
            return if clear {
                vec![(to.memory(len), Contents::CopyOf(from))]
            } else {
                vec![]
            };
        }
        Len::Unbounded => return vec![],
    };
    let Some(window_end) = from.offset.checked_add(n) else {
        return vec![];
    };
    let moved_to = |at: i64| to.offset.checked_add(at - from.offset);
    let mut found = Vec::new();
    // The bytes of the window some run covers, by where they start.
    let mut covered: Vec<(i64, i64)> = Vec::new();
    for (m, c) in same {
        let (Some(start), end) = extent(&m) else {
            covered.push((from.offset, window_end));
            continue;
        };
        let lo = start.max(from.offset);
        let hi = end.unwrap_or(window_end).min(window_end);
        if lo >= hi {
            continue;
        }
        covered.push((lo, hi));
        if end.is_none() {
            continue;
        }
        if let Some((p, held)) = piece((m, c), lo, hi)
            && let Some(at) = moved_to(p.offset.exact().unwrap_or(lo))
        {
            found.push((
                ArgMemory {
                    offset: Offset::at(at),
                    reg: to.reg,
                    pointers: to.pointers,
                    ..p
                },
                held,
            ));
        }
    }
    covered.sort();
    let mut at = from.offset;
    for (lo, hi) in covered.into_iter().chain([(window_end, window_end)]) {
        if lo > at
            && let (Some(source), Some(dest)) = (from.moved(at - from.offset), moved_to(at))
        {
            let gap = ArgMemory {
                offset: Offset::at(dest),
                len: Len::Fixed(lo - at),
                ..to.memory(Len::Fixed(0))
            };
            found.push((gap, Contents::CopyOf(source)));
        }
        at = at.max(hi);
    }
    found
}

/// The run `last` and the run `next` as one, where `next` goes on from it.
fn going_on(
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
        (Contents::Constant(a), Contents::Constant(b)) => a == b,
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
/// the same alignment, one of either's (up to `MAX_SET`), or copies of the same memory at the same
/// distance from it. A run of a length taken from a register meets only the same run.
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
fn overlap(a: (ArgMemory, &Contents), b: (ArgMemory, &Contents)) -> Option<(ArgMemory, Contents)> {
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
        (Contents::Constant(x), Contents::Constant(y)) if (start_a - start_b) % 8 == 0 => {
            let either: ConstSet = x | y;
            if either.len() > MAX_SET {
                return None;
            }
            (Contents::Constant(either), lo + (end - lo) / 8 * 8)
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

/// Whether `effects` may write any of memory `m`: memory not told apart, or bytes of `m` through
/// the same register and pointers.
fn writes_over(effects: &Effects, m: ArgMemory) -> bool {
    let (base, (lo, end)) = covered(m);
    effects.iter().filter_map(|e| e.written()).any(|w| match w {
        Memory::Unknown => true,
        Memory::Arg(w) => {
            let (written_base, (written_lo, written_end)) = covered(w);
            let before = |lo: Option<i64>, end: Option<i64>| lo.zip(end).is_none_or(|(l, e)| l < e);
            written_base == base && before(lo, written_end) && before(written_lo, end)
        }
    })
}

/// The memory compared among `effects`, where it is told apart.
pub fn compared(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.iter().filter_map(|e| match e {
        Effect::Compares(Memory::Arg(m)) => Some(*m),
        _ => None,
    })
}

/// The memory holding invoked programs' IDs among `effects`, where it is told apart.
pub fn invoked(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.iter().filter_map(|e| match e {
        Effect::Invokes(Memory::Arg(m)) => Some(*m),
        _ => None,
    })
}

/// The digests among `effects`.
pub fn hashed(effects: &Effects) -> impl Iterator<Item = Digest> + '_ {
    effects.iter().filter_map(|e| match e {
        Effect::Hashes(d) => Some(*d),
        _ => None,
    })
}

/// The memory holding the ID of the program an invoke syscall invokes. `sol_invoke_signed_rust`
/// takes a `StableInstruction` (`repr(C)`: two 24-byte vectors, then the ID itself) at r1; the C
/// ABI calls take a `SolInstruction`, whose first field points to the ID.
const RUST_INSTRUCTION_ID: ArgMemory = ArgMemory {
    reg: R1,
    pointers: Pointers::NONE,
    offset: Offset::at(48),
    len: Len::Fixed(32),
};
const C_INSTRUCTION_ID: ArgMemory = ArgMemory {
    reg: R1,
    pointers: Pointers::at(0),
    offset: Offset::ZERO,
    len: Len::Fixed(32),
};

/// A syscall's effects: those listed in `SYSCALLS`, and for any other, that it may write memory
/// not told apart.
pub fn syscall_effects(name: &str) -> &'static Effects {
    SYSCALLS.get(name).unwrap_or(&UNKNOWN)
}

/// The syscalls whose effects are known: `sol_memcmp_` compares r1 and r2 over r3 bytes and writes
/// its result at r4; the memory syscalls write r1's memory over r3 bytes, `sol_memcpy_` and
/// `sol_memmove_` returning with what r2's held there; the hash syscalls hash r2 slices described
/// at r1 into r3; logging writes nothing. The invoke syscalls invoke the program whose ID their
/// instruction holds, and may write memory not told apart, as the program invoked may. Each
/// returns, but `abort` and `sol_panic_`, which do nothing else.
static SYSCALLS: LazyLock<FxHashMap<&'static str, Effects>> = LazyLock::new(|| {
    let from_start = |reg, len| ArgMemory {
        reg,
        pointers: Pointers::NONE,
        offset: Offset::ZERO,
        len,
    };
    let at = |reg, len| Memory::Arg(from_start(reg, len));
    let hashes = HashFunction::ALL.map(|function| {
        let digest = Digest {
            function,
            slices: at(R1, Len::Reg(R2)),
            output: at(R3, Len::Fixed(HashFunction::DIGEST_LEN)),
        };
        (function.syscall(), vec![Effect::Hashes(digest)])
    });
    let memory = ["sol_memcpy_", "sol_memmove_", "sol_memset_"]
        .map(|name| (name, vec![Effect::Writes(at(R1, Len::Reg(R3)))]));
    let none = [
        "sol_log_",
        "sol_log_64_",
        "sol_log_pubkey",
        "sol_log_compute_units_",
        "sol_log_data",
    ]
    .map(|name| (name, vec![]));
    let others = [
        (
            "sol_memcmp_",
            vec![
                Effect::Compares(at(R1, Len::Reg(R3))),
                Effect::Compares(at(R2, Len::Reg(R3))),
                Effect::Writes(at(R4, Len::Fixed(4))),
            ],
        ),
        (
            "sol_invoke_signed_rust",
            vec![
                Effect::Invokes(Memory::Arg(RUST_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
        (
            "sol_invoke_signed_c",
            vec![
                Effect::Invokes(Memory::Arg(C_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
        (
            "sol_invoke_signed_v2",
            vec![
                Effect::Invokes(Memory::Arg(C_INSTRUCTION_ID)),
                WRITES_UNKNOWN,
            ],
        ),
    ];
    let r2 = ArgStart {
        reg: R2,
        pointers: Pointers::NONE,
        offset: 0,
    };
    let copied = PartialStore::unit(from_start(R1, Len::Reg(R3)), Contents::CopyOf(r2));
    let returning = hashes
        .into_iter()
        .chain(memory)
        .chain(none)
        .chain(others)
        .map(|(name, mut effects)| {
            let memory = match name {
                "sol_memcpy_" | "sol_memmove_" => copied.clone(),
                _ => PartialStore::new(),
            };
            effects.push(Effect::Returns(memory));
            (name, effects)
        });
    let stopping = ["sol_panic_", "abort"].map(|name| (name, vec![]));
    returning
        .chain(stopping)
        .map(|(name, effects)| {
            let mut effects = effects.into_iter().collect();
            settle(&mut effects);
            (name, effects)
        })
        .collect()
});

/// A function, as its effects are worked out: what its own body shows (`body_effects`), and each
/// call it makes, once per state reaching it: the call instruction and what the callee is given.
pub struct Function<'a> {
    pub entry: usize,
    pub body: &'a Effects,
    pub calls: Vec<(usize, &'a RawCall)>,
}

/// The effects of the functions of one component of the call graph (see `callgraph::walk`),
/// given those of the functions it calls (`done`): each one's own body's, and its calls' on any
/// path, translated through what each call is given (`Effect::through_call`), the memory written
/// settled (`settle_writes`). The functions of a cycle are worked out again until none changes,
/// each pass adding to what the last found (`grown`).
pub fn of_component<'a>(
    functions: &[Function],
    cyclic: bool,
    calls: &Calls,
    done: &dyn Fn(usize) -> Option<&'a Effects>,
) -> BTreeMap<usize, Effects> {
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for pass in 1.. {
        let mut changed = false;
        for f in functions {
            let callee = |t: usize| found.get(&t).or_else(|| done(t));
            let mut effects = own_and_passed(f, calls, &callee);
            if cyclic && let Some(last) = found.get(&f.entry) {
                effects = grown(last, effects, pass > functions.len());
            }
            if found.get(&f.entry) != Some(&effects) {
                found.insert(f.entry, effects);
                changed = true;
            }
        }
        if !cyclic || !changed {
            break;
        }
    }
    found
}

/// Every function's effects, worked out callee first as `constprop` does, from snapshots: for
/// tests that make up their functions.
#[cfg(test)]
pub fn summaries(
    snapshots: &BTreeMap<usize, crate::constprop::FnSnapshots>,
    calls: &Calls,
) -> BTreeMap<usize, Effects> {
    use crate::callgraph;
    let entries: BTreeSet<usize> = snapshots.keys().copied().collect();
    let callees: FxHashMap<usize, Vec<usize>> = snapshots
        .iter()
        .map(|(&e, fs)| {
            let called: BTreeSet<usize> = fs
                .calls
                .keys()
                .filter_map(|site| match calls.get(site) {
                    Some(Call::Internal(t)) if entries.contains(t) => Some(*t),
                    _ => None,
                })
                .collect();
            (e, called.into_iter().collect())
        })
        .collect();
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    for (members, cyclic) in callgraph::components(&entries, &callees) {
        let functions: Vec<Function> = members
            .iter()
            .map(|&entry| {
                let fs = &snapshots[&entry];
                Function {
                    entry,
                    body: &fs.body_effects,
                    calls: fs
                        .calls
                        .iter()
                        .flat_map(|(&site, states)| states.iter().map(move |c| (site, &c.raw)))
                        .collect(),
                }
            })
            .collect();
        let component = of_component(&functions, cyclic, calls, &|t| found.get(&t));
        found.extend(component);
    }
    found
}

/// `last`, the effects found on the last pass or round, with `found`'s added: as many passes as a
/// cycle has functions take every effect around it once, and past those (`widen`) a cycle can
/// move a pointer or write further every time, so each function keeps one effect per kind, memory
/// and length, widening offsets (`widen_into`), and the hull of what it writes through each base,
/// widened (`widen_writes`). That ends the passes: the registers, `MAX_POINTERS` and the lengths
/// seen are finite. The partial store returned with, what both imply (`settle`), only weakens, to
/// no more than `MAX_SET` constants a word.
pub fn grown(last: &Effects, found: Effects, widen: bool) -> Effects {
    let mut next = last.clone();
    if widen {
        widen_into(&mut next, found);
        settle(&mut next);
        widen_writes(last, &mut next);
    } else {
        next.extend(found);
        settle(&mut next);
    }
    next
}

/// `effects` added to `summary`, each widening the one there it differs from only in offsets, if
/// any: the one already there first, so that an offset moving on every pass loses that bound.
fn widen_into(summary: &mut Effects, effects: Effects) {
    for e in effects {
        let widened = summary
            .iter()
            .find_map(|s| Some((s.clone(), s.widened(&e)?)));
        if let Some((s, j)) = widened {
            summary.remove(&s);
            summary.insert(j);
        } else {
            summary.insert(e);
        }
    }
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, or an internal
/// function's from `summaries`.
pub fn at_call<'a>(
    calls: &Calls,
    summaries: &'a BTreeMap<usize, Effects>,
    site: usize,
) -> &'a Effects {
    callee_effects(calls, site, &|t| summaries.get(&t))
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, or an internal
/// function's from `callee`; for any other call, that it may write memory not told apart.
fn callee_effects<'a>(
    calls: &Calls,
    site: usize,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> &'a Effects {
    static NONE: Effects = Effects::new();
    match calls.get(&site) {
        Some(Call::Syscall { name, .. }) => syscall_effects(name),
        Some(Call::Internal(i)) => callee(*i).unwrap_or(&NONE),
        _ => unknown(),
    }
}

/// A function's effects: its body's, and its calls' on any path, in its own terms; `callee` gives
/// callees'.
fn own_and_passed<'a>(
    f: &Function,
    calls: &Calls,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> Effects {
    let mut effects = f.body.clone();
    for &(site, c) in &f.calls {
        let passed = callee_effects(calls, site, callee);
        effects.extend(passed.iter().filter_map(|e| e.through_call(c)));
    }
    settle(&mut effects);
    effects
}

/// What a write covers: from its lowest byte to its highest, through one register and pointers;
/// None for no bound that way.
type Covered = (Option<i64>, Option<i64>);

/// The bytes written memory `m` covers, through its register and pointers.
fn covered(m: ArgMemory) -> ((Reg, Pointers), Covered) {
    let fixed = match m.len {
        Len::Fixed(n) => Some(n),
        _ => None,
    };
    ((m.reg, m.pointers), m.offset.bytes(fixed))
}

/// Written memory covering `bytes` through `base`.
fn covering((reg, pointers): (Reg, Pointers), bytes: Covered) -> ArgMemory {
    let (offset, len) = match bytes {
        (Some(lo), Some(end)) => (Offset::at(lo), Len::Fixed(end - lo)),
        (Some(lo), None) => (Offset::at(lo), Len::Unbounded),
        (None, Some(end)) => (
            Offset::between(None, Some(end)).unwrap_or(Offset::ANY),
            Len::Fixed(0),
        ),
        (None, None) => (Offset::ANY, Len::Unbounded),
    };
    ArgMemory {
        reg,
        pointers,
        offset,
        len,
    }
}

/// `effects` settled: the memory they write (`settle_writes`), and one `Returns`, with what every
/// path returning implies memory holds (`met`), less what they may change: nothing where they write
/// memory not told apart, and no copy of memory they write (`writes_over`), as what was loaded
/// there may be what was written. Memory reached through different registers is taken to be
/// apart, as loads take it (see `constprop`).
pub fn settle(effects: &mut Effects) {
    settle_writes(effects);
    let (returned, others): (Effects, Effects) = std::mem::take(effects)
        .into_iter()
        .partition(|e| matches!(e, Effect::Returns(_)));
    *effects = others;
    let mut returned = returned.into_iter().filter_map(|e| match e {
        Effect::Returns(memory) => Some(memory),
        _ => None,
    });
    let Some(first) = returned.next() else {
        return;
    };
    let mut memory = returned.fold(first, |kept, here| met(&kept, &here));
    if effects.contains(&WRITES_UNKNOWN) {
        memory.clear();
    }
    let changed: Vec<ArgMemory> = memory
        .iter()
        .filter(|(m, c)| match **c {
            Contents::Constant(_) => false,
            Contents::CopyOf(from) => writes_over(effects, from.memory(m.len)),
        })
        .map(|(m, _)| *m)
        .collect();
    for m in changed {
        memory.remove(&m);
    }
    effects.insert(Effect::Returns(memory));
}

/// `effects` with the memory they write settled: only memory not told apart where they write
/// that; otherwise, through each register and pointers, the bytes covered (`covered`), those
/// overlapping or adjacent joined. A length taken from a register stays a write of its own.
fn settle_writes(effects: &mut Effects) {
    let written: Vec<Memory> = effects
        .iter()
        .filter_map(|e| match e {
            Effect::Writes(m) => Some(*m),
            _ => None,
        })
        .collect();
    effects.retain(|e| !matches!(e, Effect::Writes(_)));
    if written.contains(&Memory::Unknown) {
        effects.insert(WRITES_UNKNOWN);
        return;
    }
    let mut by_base: BTreeMap<(Reg, Pointers), Vec<Covered>> = BTreeMap::new();
    let mut lengths_in_registers = Vec::new();
    for m in written {
        let Memory::Arg(m) = m else { continue };
        if let Len::Reg(_) = m.len {
            lengths_in_registers.push(m);
            continue;
        }
        let (base, bytes) = covered(m);
        by_base.entry(base).or_default().push(bytes);
    }
    // Those not in what a write with no upper bound covers.
    for m in lengths_in_registers {
        let start = m.offset.bytes(None).0;
        let covered_above = by_base.get(&(m.reg, m.pointers)).is_some_and(|spans| {
            spans.iter().any(|&(lo, end)| {
                end.is_none() && lo.is_none_or(|lo| start.is_some_and(|s| lo <= s))
            })
        });
        if !covered_above {
            effects.insert(Effect::Writes(Memory::Arg(m)));
        }
    }
    for (base, mut spans) in by_base {
        // From the lowest start (None first), each joined into the last when they touch.
        spans.sort();
        let mut joined: Vec<Covered> = Vec::new();
        for (lo, end) in spans {
            match joined.last_mut() {
                Some((_, last_end)) if last_end.is_none_or(|e| lo.is_none_or(|l| l <= e)) => {
                    *last_end = last_end.zip(end).map(|(a, b)| a.max(b));
                }
                _ => joined.push((lo, end)),
            }
        }
        effects.extend(
            joined
                .into_iter()
                .map(|bytes| Effect::Writes(Memory::Arg(covering(base, bytes)))),
        );
    }
}

/// `next`'s writes, widened by `last`'s: through each register and pointers that wrote before,
/// where the bytes covered grow, their hull, with no bound on each side it grew.
fn widen_writes(last: &Effects, next: &mut Effects) {
    let hulls = |effects: &Effects| {
        let mut hull: BTreeMap<(Reg, Pointers), Covered> = BTreeMap::new();
        for e in effects {
            if let Effect::Writes(Memory::Arg(m)) = e
                && !matches!(m.len, Len::Reg(_))
            {
                let (base, (lo, end)) = covered(*m);
                hull.entry(base)
                    .and_modify(|(l, e)| {
                        *l = l.zip(lo).map(|(a, b)| a.min(b));
                        *e = e.zip(end).map(|(a, b)| a.max(b));
                    })
                    .or_insert((lo, end));
            }
        }
        hull
    };
    let (before, now) = (hulls(last), hulls(next));
    for (base, (lo, end)) in now {
        let Some(&(was_lo, was_end)) = before.get(&base) else {
            continue;
        };
        if (lo, end) == (was_lo, was_end) {
            continue;
        }
        let widened = (lo.filter(|_| lo == was_lo), end.filter(|_| end == was_end));
        next.retain(|e| {
            !matches!(e, Effect::Writes(Memory::Arg(m))
                if (m.reg, m.pointers) == base && !matches!(m.len, Len::Reg(_)))
        });
        next.insert(Effect::Writes(Memory::Arg(covering(base, widened))));
    }
}

impl ArgMemory {
    /// The 8 bytes `offset` bytes on from where register `reg` points, after following `pointers`.
    pub fn word(reg: Reg, pointers: Pointers, offset: i64) -> ArgMemory {
        ArgMemory {
            reg,
            pointers,
            offset: Offset::at(offset),
            len: Len::Fixed(8),
        }
    }

    /// This memory and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s.
    fn widened(self, other: ArgMemory) -> Option<ArgMemory> {
        let same = (self.reg, self.pointers, self.len) == (other.reg, other.pointers, other.len);
        same.then(|| ArgMemory {
            offset: self.offset.merged(&other.offset, Merge::Widen),
            ..self
        })
    }

    /// This memory, a callee's, as the calling function sees it, given what call `c` is given
    /// (`followed`): memory the caller reaches from its own registers (`behind`), or a copy of such
    /// memory the caller keeps in its own frame (`copied_from`); None where it is otherwise the
    /// caller's own, in its frame or at a constant address, which its callers do not see; memory
    /// not told apart otherwise. The length is fixed, a constant at the call, another of the
    /// caller's registers, or unbounded (`Len::through_call`).
    pub fn through_call(self, c: &RawCall) -> Option<Memory> {
        let len = self.len.through_call(c);
        let Some((held, pointers)) = self.followed(c) else {
            return Some(Memory::Unknown);
        };
        match (&held, pointers.is_none()) {
            (Val::Stack(k), true) => {
                let (reg, pointers, offset) = self.copied_from(c, k.exact()?)?;
                Some(Memory::Arg(ArgMemory {
                    reg,
                    pointers,
                    offset,
                    len,
                }))
            }
            (Val::Consts(_), true) => None,
            _ => Some(arg_or_unknown(behind(&held, pointers, self.offset), len)),
        }
    }

    /// This memory, a callee's, as the calling function sees it, where only the address matters,
    /// not what the memory holds when the call is made: memory written, or the descriptors of
    /// memory hashed. As `through_call`, but a copy in the caller's frame is not the memory copied.
    fn located_through(self, c: &RawCall) -> Option<Memory> {
        let len = self.len.through_call(c);
        let Some((held, pointers)) = self.followed(c) else {
            return Some(Memory::Unknown);
        };
        match (&held, pointers.is_none()) {
            (Val::Stack(_) | Val::Consts(_), true) => None,
            _ => Some(arg_or_unknown(behind(&held, pointers, self.offset), len)),
        }
    }

    /// What this memory's register holds at call `c`, and the pointers left to follow from there:
    /// those the caller keeps in its own frame read from the slots known at the call. None where
    /// such a slot is not known.
    fn followed(self, c: &RawCall) -> Option<(Val, Pointers)> {
        let (mut held, mut pointers) = (c[self.reg].clone(), self.pointers);
        while let (Val::Stack(k), Some((first, rest))) = (&held, pointers.split_first()) {
            let slot = k.exact()?.checked_add(first)?;
            held = c.slot(Place::Frame(Offset::at(slot)))?;
            pointers = rest;
        }
        Some((held, pointers))
    }

    /// The memory this one copies, where it is the caller's frame from offset `k`: 8-byte slots
    /// each holding 8 bytes the caller loaded from consecutive offsets of memory it reaches from
    /// one register, over the whole fixed length. The memory is then that one, as it was when
    /// loaded.
    fn copied_from(self, c: &RawCall, k: i64) -> Option<(Reg, Pointers, Offset)> {
        let Len::Fixed(n) = self.len else {
            return None;
        };
        if n <= 0 || n % 8 != 0 {
            return None;
        }
        let start = k.checked_add(self.offset.exact()?)?;
        // Where slot j was copied from, less 8·j: the same for every slot of a copy.
        let copied = |j: i64| match c.slot(Place::Frame(Offset::at(start + 8 * j)))? {
            Val::Loaded(
                Place::Arg {
                    reg,
                    pointers,
                    offset,
                },
                8,
            ) => Some((reg, pointers, offset.exact()? - 8 * j)),
            _ => None,
        };
        let (reg, pointers, from) = copied(0)?;
        (1..n / 8)
            .all(|j| copied(j) == Some((reg, pointers, from)))
            .then_some((reg, pointers, Offset::at(from)))
    }
}

/// Memory reached from register, pointers and offset `reached`, `len` bytes; not told apart where
/// it is not reached.
fn arg_or_unknown(reached: Option<(Reg, Pointers, Offset)>, len: Len) -> Memory {
    reached.map_or(Memory::Unknown, |(reg, pointers, offset)| {
        Memory::Arg(ArgMemory {
            reg,
            pointers,
            offset,
            len,
        })
    })
}

/// The memory `offset` bytes on from address `held`, after following `pointers`, as the caller's
/// register, pointers and offset: `held` is the caller's own register moved, which moves the memory
/// or, with pointers, where the first is; or a pointer the caller read from memory it reaches from
/// one of its registers, followed by `pointers`. None for any other address, or past the pointers
/// a path holds.
fn behind(held: &Val, pointers: Pointers, offset: Offset) -> Option<(Reg, Pointers, Offset)> {
    match held {
        Val::Entry(i, moved) if pointers.is_none() => Some((*i, Pointers::NONE, offset + *moved)),
        Val::Entry(i, moved) => Some((*i, pointers.moved(moved.exact()?)?, offset)),
        Val::Loaded(
            Place::Arg {
                reg,
                pointers: before,
                offset: at,
            },
            8,
        ) => Some((*reg, before.then(at.exact()?)?.then_all(pointers)?, offset)),
        _ => None,
    }
}

impl Len {
    /// This length, a callee's, in terms of the calling function's own registers: fixed, a
    /// constant at call `c`, another of the caller's registers, or unbounded where it is none of
    /// those.
    pub fn through_call(self, c: &RawCall) -> Len {
        match self {
            Len::Reg(r) => match &c[r] {
                Val::Entry(i, Offset::ZERO) => Len::Reg(*i),
                v => v
                    .single()
                    .filter(|&n| n >= 0)
                    .map_or(Len::Unbounded, Len::Fixed),
            },
            len => len,
        }
    }

    /// This length, a callee's, at call `c`: fixed, or the one constant its register holds.
    pub fn at(self, c: &RawCall) -> Option<i64> {
        match self {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => c[r].single(),
            Len::Unbounded => None,
        }
    }
}

/// Where argument memory `m`, a callee's, starts at call `c`, at a known offset, as a place the
/// calling function names: in its own frame, or in memory it reaches from its registers
/// (`ArgMemory::followed`, `behind`).
pub fn place_at(c: &RawCall, m: ArgMemory) -> Option<Place> {
    let offset = Offset::at(m.offset.exact()?);
    match m.followed(c)? {
        (Val::Stack(k), Pointers::NONE) => Some(Place::Frame(k + offset)),
        (held, pointers) => {
            let (reg, pointers, offset) = behind(&held, pointers, offset)?;
            Some(Place::Arg {
                reg,
                pointers,
                offset,
            })
        }
    }
}

/// Where argument memory starts at a call, in the calling function's terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Start {
    /// At this offset in the calling function's frame.
    Frame(i64),
    /// At one of these addresses, in the program's data or elsewhere.
    Data(ConstSet),
}

/// Where argument memory `m` starts given what call `c` is given, where the analysis knows its
/// offset: the register's stack address or addresses. With one pointer, the register is a stack
/// address whose slot that far on holds such an address.
pub fn start_at(c: &AtCall, m: ArgMemory) -> Option<Start> {
    let offset = m.offset.exact()?;
    let pointer = m.pointers.split_first();
    let base = match (pointer, c.raw[m.reg].stack_at()) {
        (None, Some(k)) => Start::Frame(k),
        (None, None) => Start::Data(c.regs[m.reg].clone()?),
        (Some((at, Pointers::NONE)), Some(k)) => {
            match c.slot(Place::Frame(Offset::at(k.checked_add(at)?)))? {
                Val::Consts(s) => Start::Data(s),
                v => Start::Frame(v.stack_at()?),
            }
        }
        _ => return None,
    };
    Some(match base {
        Start::Frame(k) => Start::Frame(k.checked_add(offset)?),
        Start::Data(s) => Start::Data(s.iter().filter_map(|a| a.checked_add(offset)).collect()),
    })
}

/// The 32-byte keys argument memory `m` can hold given what call `c` is given, where the analysis
/// knows where it starts (`start_at`) and its bytes: four known 8-byte stack slots, or 32 bytes of
/// the program's data.
pub fn keys_at(c: &AtCall, m: ArgMemory, regions: &[DataRegion]) -> BTreeSet<[u8; 32]> {
    match start_at(c, m) {
        Some(Start::Frame(k)) => c.key_on_stack(k).into_iter().collect(),
        Some(Start::Data(addresses)) => addresses
            .into_iter()
            .filter_map(|a| regions::entry_at(regions, u64::try_from(a).ok()?))
            .collect(),
        None => BTreeSet::new(),
    }
}

/// The effects a function's own body shows: every argument pair it compares, in unrolled 8-byte
/// steps from offset 0, or in a loop (see `loop_compared_args`); and what its stores write (see
/// `stores_written`), or memory not told apart where `stores_seen` is false and its stores are not
/// recorded.
/// `loops` are the function's natural loops.
pub fn body_effects(
    raw: &RawSnapshots,
    loops: &BTreeMap<usize, BTreeSet<usize>>,
    stores_seen: bool,
) -> Effects {
    let mut effects: Effects = compared_args(raw, loops)
        .into_iter()
        .map(|m| Effect::Compares(Memory::Arg(m)))
        .collect();
    if stores_seen {
        effects.extend(stores_written(raw));
    } else {
        effects.insert(WRITES_UNKNOWN);
    }
    effects
}

/// What a function's own stores write: memory it reaches from its registers (`behind`), none in its
/// own frame or at a constant address, and memory not told apart through any other address.
fn stores_written(raw: &RawSnapshots) -> impl Iterator<Item = Effect> + '_ {
    raw.stores
        .values()
        .flatten()
        .filter(|(addr, _, _)| !matches!(addr, Val::Stack(_) | Val::Consts(_)))
        .map(|(addr, _, size)| {
            let reached = behind(addr, Pointers::NONE, Offset::ZERO);
            Effect::Writes(arg_or_unknown(reached, Len::Fixed(i64::from(*size))))
        })
}

/// The argument memory a function's own body compares (see `body_effects`).
fn compared_args(raw: &RawSnapshots, loops: &BTreeMap<usize, BTreeSet<usize>>) -> ComparedArgs {
    let mut out = unrolled_compared_args(raw);
    out.extend(loop_compared_args(raw, loops));
    out
}

/// The register whose own memory `p` is in, with no pointer followed.
fn own(p: &Place) -> Option<Reg> {
    match p {
        Place::Arg {
            reg,
            pointers: Pointers::NONE,
            ..
        } => Some(*reg),
        _ => None,
    }
}

/// Argument pairs compared in a loop, as `memcmp` compiled into a program does: in one loop's
/// body, a jump comparing values loaded through two arguments, and jumps on numbers computed from
/// one other argument, the loop's bound and so the length. With more than one such other
/// argument, the length is not known, and the pair is left out.
fn loop_compared_args(
    raw: &RawSnapshots,
    loops: &BTreeMap<usize, BTreeSet<usize>>,
) -> ComparedArgs {
    let mut out = ComparedArgs::new();
    for body in loops.values() {
        let jumps: Vec<&[Val; 2]> = raw
            .jumps
            .iter()
            .filter(|(idx, _)| body.contains(idx))
            .flat_map(|(_, states)| states)
            .collect();
        let pairs: BTreeSet<(Reg, Reg)> = jumps
            .iter()
            .filter_map(|operands| match operands {
                [Val::Loaded(a, _), Val::Loaded(b, _)] => {
                    let (i, j) = (own(a)?, own(b)?);
                    (i != j).then(|| (i.min(j), i.max(j)))
                }
                _ => None,
            })
            .collect();
        for (i, j) in pairs {
            let bounds: BTreeSet<Reg> = jumps
                .iter()
                .flat_map(|operands| operands.iter())
                .filter_map(Val::derived_from)
                .filter(|&k| k != i && k != j)
                .collect();
            if let (1, Some(&k)) = (bounds.len(), bounds.first()) {
                out.extend([i, j].map(|reg| ArgMemory {
                    reg,
                    pointers: Pointers::NONE,
                    offset: Offset::ZERO,
                    len: Len::Reg(k),
                }));
            }
        }
    }
    out
}

/// Argument pairs compared in unrolled 8-byte steps from offset 0.
fn unrolled_compared_args(raw: &RawSnapshots) -> ComparedArgs {
    let mut offsets: BTreeMap<(Reg, Reg), BTreeSet<i64>> = BTreeMap::new();
    for [a, b] in raw.jumps.values().chain(raw.xors.values()).flatten() {
        if let (Val::Loaded(a, 8), Val::Loaded(b, 8)) = (a, b)
            && let (Some(i), Some(j)) = (own(a), own(b))
            && let (Some(x), Some(y)) = (a.offset_at(), b.offset_at())
            && i != j
            && x == y
        {
            offsets.entry((i.min(j), i.max(j))).or_default().insert(x);
        }
    }
    offsets
        .into_iter()
        .filter_map(|(regs, offs)| {
            let n = offs.len() as i64;
            offs.iter()
                .copied()
                .eq((0..n).map(|k| 8 * k))
                .then_some((regs, 8 * n))
        })
        .flat_map(|((a, b), len)| {
            [a, b].map(|reg| ArgMemory {
                reg,
                pointers: Pointers::NONE,
                offset: Offset::ZERO,
                len: Len::Fixed(len),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constprop::{ConstSet, FnSnapshots};
    use crate::offset::Offset;
    use crate::registers::*;
    use Val::Entry;

    /// r1 to r5 as on entry: a call forwarding all of them.
    /// Every function's effects other than writes, which these tests are not about, where it has
    /// any (see `super::summaries`).
    fn summaries(s: &BTreeMap<usize, FnSnapshots>, c: &Calls) -> BTreeMap<usize, Effects> {
        super::summaries(s, c)
            .into_iter()
            .map(|(f, effects)| {
                let others = effects
                    .into_iter()
                    .filter(|e| !matches!(e, Effect::Writes(_)));
                (f, others.collect::<Effects>())
            })
            .filter(|(_, effects)| !effects.is_empty())
            .collect()
    }

    fn forwards() -> Regs<Val> {
        regs![R1 => Entry(R1, Offset::at(0)), R2 => Entry(R2, Offset::at(0)), R3 => Entry(R3, Offset::at(0)), R4 => Entry(R4, Offset::at(0)), R5 => Entry(R5, Offset::at(0))]
    }

    fn memcmp() -> Call {
        Call::Syscall {
            name: "sol_memcmp_".into(),
            via_reloc: true,
        }
    }
    fn consts(v: i64) -> Val {
        Val::Consts(ConstSet::from([v]))
    }

    /// A function: its entry and, per call site, (site, callee, r1..r3).
    type Function<'a> = (usize, &'a [(usize, Call, Regs<Val>)]);

    fn region(fns: &[Function]) -> (BTreeMap<usize, FnSnapshots>, Calls) {
        let mut snapshots = BTreeMap::new();
        let mut calls = Calls::default();
        for (entry, sites) in fns {
            let mut f = FnSnapshots::default();
            for (site, callee, regs) in sites.iter().cloned() {
                let call = AtCall {
                    raw: RawCall {
                        regs,
                        ..RawCall::default()
                    },
                    ..AtCall::default()
                };
                f.calls.insert(site, [call].into());
                calls.insert(site, callee);
            }
            snapshots.insert(*entry, f);
        }
        (snapshots, calls)
    }

    /// A fact: argument `reg`, or the pointer at its start where `behind`, compared over `len`.
    fn fact(reg: Reg, behind: bool, len: Len) -> ArgMemory {
        ArgMemory {
            reg,
            pointers: if behind {
                Pointers::at(0)
            } else {
                Pointers::NONE
            },
            offset: Offset::ZERO,
            len,
        }
    }

    /// Comparisons of these facts, as effects.
    fn compares(facts: impl IntoIterator<Item = ArgMemory>) -> Effects {
        facts
            .into_iter()
            .map(|m| Effect::Compares(Memory::Arg(m)))
            .collect()
    }

    /// The effects found in a region whose function at `body_entry` compares r2 and r3 over 32
    /// bytes in its own body.
    fn comparators_with_body(fns: &[Function], body_entry: usize) -> BTreeMap<usize, Effects> {
        let (mut s, c) = region(fns);
        s.entry(body_entry).or_default().body_effects = compares([
            fact(R2, false, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32)),
        ]);
        summaries(&s, &c)
    }

    #[test]
    fn a_pointer_moved_before_the_call_moves_the_memory() {
        // memcmp(r1, r2 + 8, r3): r2's memory from 8 on.
        let moved = forwards().with(R2, Entry(R2, Offset::at(8)));
        let (s, c) = region(&[(10, &[(14, memcmp(), moved)])]);
        let at_8 = ArgMemory {
            offset: Offset::at(8),
            ..fact(R2, false, Len::Reg(R3))
        };
        assert_eq!(
            summaries(&s, &c)[&10],
            compares([fact(R1, false, Len::Reg(R3)), at_8])
        );
    }

    #[test]
    fn a_pointer_moved_before_a_load_moves_where_the_pointer_is() {
        // The callee compares the memory behind the pointer at the start of its r1; given r1 + 8,
        // that pointer is 8 bytes into the caller's r1.
        let (mut s, c) = region(&[
            (
                10,
                &[(
                    14,
                    Call::Internal(20),
                    forwards().with(R1, Entry(R1, Offset::at(8))),
                )],
            ),
            (20, &[]),
        ]);
        s.entry(20).or_default().body_effects = compares([fact(R1, true, Len::Fixed(32))]);
        let behind_8 = ArgMemory {
            pointers: Pointers::at(8),
            ..fact(R1, true, Len::Fixed(32))
        };
        assert_eq!(summaries(&s, &c)[&10], compares([behind_8]));
    }

    /// `fact` at `offset`.
    fn fact_at(reg: Reg, offset: Offset) -> ArgMemory {
        ArgMemory {
            offset,
            ..fact(reg, false, Len::Fixed(32))
        }
    }

    #[test]
    fn a_pointer_moved_by_a_range_moves_the_memory_by_it() {
        // 20 passes its r1 plus 0 to 8 bytes to 10's r2.
        let moved = Offset::between(Some(0), Some(8)).unwrap();
        let regs = regs![R2 => Entry(R1, moved), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(
            found[&20],
            compares([fact_at(R1, moved), fact(R3, false, Len::Fixed(32))])
        );
    }

    #[test]
    fn recursion_moving_a_pointer_widens_its_offset() {
        // 10 compares r2 and r3, and calls itself with r2 8 bytes on: from 0, every offset up.
        let regs = regs![R2 => Entry(R2, Offset::at(8)), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(&[(10, &[(14, Call::Internal(10), regs)])], 10);
        let from_0 = Offset::between(Some(0), None).unwrap();
        assert_eq!(
            found[&10],
            compares([fact_at(R2, from_0), fact(R3, false, Len::Fixed(32))])
        );
    }

    #[test]
    fn offsets_stay_apart_outside_a_cycle() {
        // 20 compares r2 and r3 itself, and passes them 32 bytes on to 10, which compares them.
        let regs = regs![R2 => Entry(R2, Offset::at(32)), R3 => Entry(R3, Offset::at(32))];
        let (mut s, c) = region(&[(20, &[(24, Call::Internal(10), regs)]), (10, &[])]);
        let both = compares([
            fact(R2, false, Len::Fixed(32)),
            fact(R3, false, Len::Fixed(32)),
        ]);
        s.entry(10).or_default().body_effects = both.clone();
        s.entry(20).or_default().body_effects = both;
        let at_32 = Offset::at(32);
        assert_eq!(
            summaries(&s, &c)[&20],
            compares([
                fact(R2, false, Len::Fixed(32)),
                fact(R3, false, Len::Fixed(32)),
                fact_at(R2, at_32),
                fact_at(R3, at_32),
            ])
        );
    }

    #[test]
    fn memcmp_wrapper_compares_r1_and_r2_over_r3() {
        let (s, c) = region(&[(10, &[(14, memcmp(), forwards())])]);
        assert_eq!(
            summaries(&s, &c)[&10],
            compares([fact(R1, false, Len::Reg(R3)), fact(R2, false, Len::Reg(R3))])
        );
    }

    fn sha256() -> Call {
        Call::Syscall {
            name: "sol_sha256".into(),
            via_reloc: true,
        }
    }

    #[test]
    fn a_hash_passes_up_through_a_function_moving_its_registers() {
        // sol_sha256(r2, r3, r1): the output first, as a Rust function returning a digest takes it.
        let regs = regs![R1 => Entry(R2, Offset::at(0)), R2 => Entry(R3, Offset::at(0)), R3 => Entry(R1, Offset::at(0))];
        let (s, c) = region(&[(10, &[(14, sha256(), regs)])]);
        let digest = Digest {
            function: HashFunction::Sha256,
            slices: Memory::Arg(fact(R2, false, Len::Reg(R3))),
            output: Memory::Arg(fact(R1, false, Len::Fixed(32))),
        };
        assert_eq!(summaries(&s, &c)[&10], [Effect::Hashes(digest)].into());
    }

    #[test]
    fn a_hash_of_slices_described_in_the_callers_frame_stays_at_the_call() {
        // The descriptors are the caller's own: nothing its callers give it is hashed, but the
        // digest is still written into its r3's memory.
        let regs = forwards().with(R1, Val::Stack(Offset::at(-48)));
        let (s, c) = region(&[(10, &[(14, sha256(), regs)])]);
        let output = Effect::Writes(Memory::Arg(fact(R3, false, Len::Fixed(32))));
        assert_eq!(super::summaries(&s, &c)[&10], [output].into());
    }

    /// The effects of function 10, calling `callee` at 14 with `regs` and `slots`.
    fn written_by_a_call(callee: Call, regs: Regs<Val>, slots: &[(i64, Val)]) -> Effects {
        let (mut s, c) = region(&[(10, &[(14, callee, regs)])]);
        let fs = s.get_mut(&10).unwrap();
        let call = &mut fs.calls.get_mut(&14).unwrap()[0];
        call.raw.slots = slots.iter().cloned().collect();
        super::summaries(&s, &c).remove(&10).unwrap_or_default()
    }

    fn memcpy() -> Call {
        Call::Syscall {
            name: "sol_memcpy_".into(),
            via_reloc: true,
        }
    }

    #[test]
    fn a_copy_into_an_argument_is_its_write() {
        // memcpy(r2 + 8, .., 16).
        let regs = regs![R1 => Entry(R2, Offset::at(8)), R3 => consts(16)];
        let at_8 = ArgMemory {
            offset: Offset::at(8),
            ..fact(R2, false, Len::Fixed(16))
        };
        assert_eq!(
            written_by_a_call(memcpy(), regs, &[]),
            [Effect::Writes(Memory::Arg(at_8))].into()
        );
    }

    #[test]
    fn a_copy_into_the_callers_own_frame_is_not_its_write() {
        let regs = regs![R1 => Val::Stack(Offset::at(-64)), R3 => consts(16)];
        assert!(written_by_a_call(memcpy(), regs, &[]).is_empty());
    }

    #[test]
    fn a_copy_of_a_length_not_known_writes_everything_from_its_start() {
        let regs = regs![R1 => Entry(R2, Offset::at(0)), R3 => Val::Unknown];
        assert_eq!(
            written_by_a_call(memcpy(), regs, &[]),
            [Effect::Writes(Memory::Arg(fact(R2, false, Len::Unbounded)))].into()
        );
    }

    #[test]
    fn a_copy_moved_by_a_range_writes_from_its_lowest_start_to_its_highest_end() {
        // memcpy(r2 + 0..=8, .., 16): bytes 0 to 24.
        let moved = Offset::between(Some(0), Some(8)).unwrap();
        let regs = regs![R1 => Entry(R2, moved), R3 => consts(16)];
        assert_eq!(
            written_by_a_call(memcpy(), regs, &[]),
            [Effect::Writes(Memory::Arg(fact(R2, false, Len::Fixed(24))))].into()
        );
    }

    #[test]
    fn a_copy_through_a_pointer_read_from_an_argument_is_written_behind_it() {
        // memcpy(*(r2 + 8), .., 16).
        let pointer = Val::Loaded(Place::arg(R2, Offset::at(8)), 8);
        let regs = regs![R1 => pointer, R3 => consts(16)];
        let behind = ArgMemory {
            pointers: Pointers::at(8),
            ..fact(R2, false, Len::Fixed(16))
        };
        assert_eq!(
            written_by_a_call(memcpy(), regs, &[]),
            [Effect::Writes(Memory::Arg(behind))].into()
        );
    }

    #[test]
    fn a_copy_through_an_address_not_known_writes_memory_not_told_apart() {
        let regs = regs![R1 => Val::Unknown, R3 => consts(16)];
        assert_eq!(
            written_by_a_call(memcpy(), regs, &[]),
            [WRITES_UNKNOWN].into()
        );
    }

    #[test]
    fn a_write_behind_a_pointer_in_the_callers_frame_reads_the_pointer_there() {
        // The callee writes behind the pointer at the start of its r1's memory; the caller gives
        // it r10 - 16, whose slot holds r2 + 8, or something not known.
        let callee = ArgMemory {
            pointers: Pointers::at(0),
            ..fact(R1, false, Len::Fixed(8))
        };
        let (mut s, c) = region(&[
            (
                10,
                &[(
                    14,
                    Call::Internal(20),
                    regs![R1 => Val::Stack(Offset::at(-16))],
                )],
            ),
            (20, &[]),
        ]);
        s.get_mut(&20).unwrap().body_effects = [Effect::Writes(Memory::Arg(callee))].into();
        let with_slot = |slot: Val| {
            let mut s = s.clone();
            s.get_mut(&10).unwrap().calls.get_mut(&14).unwrap()[0]
                .raw
                .slots = [(-16, slot)].into_iter().collect();
            super::summaries(&s, &c).remove(&10).unwrap_or_default()
        };
        let at_8 = ArgMemory {
            offset: Offset::at(8),
            ..fact(R2, false, Len::Fixed(8))
        };
        assert_eq!(
            with_slot(Entry(R2, Offset::at(8))),
            [Effect::Writes(Memory::Arg(at_8))].into()
        );
        assert_eq!(with_slot(Val::Unknown), [WRITES_UNKNOWN].into());
    }

    /// Writes of `len` bytes from `offset` through r1.
    fn r1_writes(writes: &[(i64, Len)]) -> Effects {
        writes
            .iter()
            .map(|&(offset, len)| {
                Effect::Writes(Memory::Arg(ArgMemory {
                    offset: Offset::at(offset),
                    ..fact(R1, false, len)
                }))
            })
            .collect()
    }

    /// `r1_writes`, settled.
    fn settled(writes: &[(i64, Len)]) -> Effects {
        let mut effects = r1_writes(writes);
        settle_writes(&mut effects);
        effects
    }

    #[test]
    fn touching_fixed_writes_are_joined() {
        assert_eq!(
            settled(&[
                (0, Len::Fixed(8)),
                (8, Len::Fixed(8)),
                (12, Len::Fixed(8)),
                (32, Len::Fixed(1)),
            ]),
            r1_writes(&[(0, Len::Fixed(20)), (32, Len::Fixed(1))])
        );
    }

    #[test]
    fn an_unbounded_write_covers_what_is_above_it() {
        assert_eq!(
            settled(&[
                (0, Len::Fixed(8)),
                (16, Len::Unbounded),
                (24, Len::Fixed(8)),
                (40, Len::Reg(R3)),
            ]),
            r1_writes(&[(0, Len::Fixed(8)), (16, Len::Unbounded)])
        );
    }

    /// A run of `len` bytes, `offset` bytes into `reg`'s memory, holding `contents`.
    fn run(reg: Reg, offset: i64, len: Len, contents: Contents) -> (ArgMemory, Contents) {
        let memory = ArgMemory {
            len,
            ..ArgMemory::word(reg, Pointers::NONE, offset)
        };
        (memory, contents)
    }

    /// Each 8 bytes one of `values`.
    fn constant<const N: usize>(values: [i64; N]) -> Contents {
        Contents::Constant(values.into())
    }

    /// A copy of what `reg`'s memory held `offset` bytes on, on entry.
    fn copy_of(reg: Reg, offset: i64) -> Contents {
        Contents::CopyOf(ArgStart {
            reg,
            pointers: Pointers::NONE,
            offset,
        })
    }

    /// `effects`, returning with the partial store of `runs`, settled.
    fn returning<const N: usize>(
        mut effects: Effects,
        runs: [(ArgMemory, Contents); N],
    ) -> Effects {
        effects.insert(Effect::Returns(runs.into_iter().collect()));
        settle(&mut effects);
        effects
    }

    #[test]
    fn rounds_joined_add_effects_and_keep_what_both_imply() {
        let word = |offset, values| run(R1, offset, Len::Fixed(8), Contents::Constant(values));
        let last = returning(
            r1_writes(&[(0, Len::Fixed(8))]),
            [word(0, [1].into()), word(8, [2].into())],
        );
        let found = returning(
            r1_writes(&[(8, Len::Fixed(8))]),
            [word(0, [1].into()), word(8, [3].into())],
        );
        let joined = [word(0, [1].into()), word(8, [2, 3].into())];
        assert_eq!(
            grown(&last, found, false),
            returning(r1_writes(&[(0, Len::Fixed(16))]), joined)
        );
    }

    #[test]
    fn a_copy_of_memory_the_function_writes_is_not_returned_with() {
        // r1[16] holds what r1[0] held, and r2[0] what r1 did, where it writes r1[0..24) and r2[0].
        let mut effects = r1_writes(&[(0, Len::Fixed(24))]);
        effects.insert(Effect::Writes(Memory::Arg(ArgMemory::word(
            R2,
            Pointers::NONE,
            0,
        ))));
        let copies = [
            run(R1, 16, Len::Fixed(8), copy_of(R1, 0)),
            run(R2, 0, Len::Fixed(8), copy_of(R1, 0)),
        ];
        let returned = returning(effects, copies);
        assert_eq!(store_on_return(&returned), Some(&PartialStore::new()));
        // Of r2's memory, which it does not write, the copy is kept.
        let copy = run(R1, 0, Len::Fixed(8), copy_of(R2, 0));
        let returned = returning(r1_writes(&[(0, Len::Fixed(8))]), [copy.clone()]);
        assert_eq!(
            store_on_return(&returned),
            Some(&PartialStore::unit(copy.0, copy.1.clone()))
        );
    }

    #[test]
    fn the_copying_syscalls_return_with_what_r2_held_at_r1() {
        let copied = PartialStore::from_iter([run(R1, 0, Len::Reg(R3), copy_of(R2, 0))]);
        for name in ["sol_memcpy_", "sol_memmove_"] {
            assert_eq!(
                store_on_return(syscall_effects(name)),
                Some(&copied),
                "{name}"
            );
        }
        let memset = store_on_return(syscall_effects("sol_memset_"));
        assert_eq!(memset, Some(&PartialStore::new()));
    }

    #[test]
    fn runs_going_on_from_one_another_are_one() {
        let word = |offset, contents| run(R1, offset, Len::Fixed(8), contents);
        let merged = merged_runs([
            word(0, constant([5])),
            word(8, constant([5])),
            word(16, copy_of(R2, 8)),
            word(24, copy_of(R2, 16)),
            // At another distance from r2: a run of its own.
            word(32, copy_of(R2, 0)),
        ]);
        let runs = [
            run(R1, 0, Len::Fixed(16), constant([5])),
            run(R1, 16, Len::Fixed(16), copy_of(R2, 8)),
            word(32, copy_of(R2, 0)),
        ];
        assert_eq!(merged, PartialStore::from_iter(runs));
    }

    /// The partial store of `runs`.
    fn store_of<const N: usize>(runs: [(ArgMemory, Contents); N]) -> PartialStore {
        runs.into_iter().collect()
    }

    /// `store` once a write of the bytes from `lo` to `end` through `base` is forgotten.
    fn after_write(
        store: &PartialStore,
        base: Option<(Reg, Pointers)>,
        bytes: (Option<i64>, Option<i64>),
    ) -> PartialStore {
        let mut store = store.clone();
        forget(&mut store, base, bytes);
        store
    }

    const R1_BASE: Option<(Reg, Pointers)> = Some((R1, Pointers::NONE));

    #[test]
    fn a_write_forgets_every_run_through_another_base() {
        let r2 = run(R2, 0, Len::Fixed(8), constant([1]));
        let behind_r1 = (
            ArgMemory {
                pointers: Pointers::at(0),
                ..ArgMemory::word(R1, Pointers::NONE, 0)
            },
            constant([2]),
        );
        let store = store_of([r2, behind_r1]);
        assert!(after_write(&store, R1_BASE, (Some(64), Some(72))).is_empty());
    }

    #[test]
    fn a_write_to_memory_not_told_apart_forgets_everything() {
        let store = store_of([run(R1, 0, Len::Fixed(8), constant([1]))]);
        assert!(after_write(&store, None, (Some(0), Some(1))).is_empty());
    }

    #[test]
    fn a_run_of_a_register_length_stays_only_under_a_write_wholly_below_it() {
        let store = store_of([run(R1, 16, Len::Reg(R3), copy_of(R2, 0))]);
        assert_eq!(after_write(&store, R1_BASE, (Some(8), Some(16))), store);
        // Its end is not known: a write anywhere above its start may be within it.
        assert!(after_write(&store, R1_BASE, (Some(4096), Some(4104))).is_empty());
        assert!(after_write(&store, R1_BASE, (Some(8), Some(17))).is_empty());
    }

    #[test]
    fn a_write_trims_constants_by_whole_words() {
        // One byte written at 9: the word at 8 goes; those at 0, 16 and 24 stay.
        let store = store_of([run(R1, 0, Len::Fixed(32), constant([0]))]);
        let trimmed = store_of([
            run(R1, 0, Len::Fixed(8), constant([0])),
            run(R1, 16, Len::Fixed(16), constant([0])),
        ]);
        assert_eq!(after_write(&store, R1_BASE, (Some(9), Some(10))), trimmed);
    }

    #[test]
    fn a_write_trims_copies_by_bytes() {
        let store = store_of([run(R1, 0, Len::Fixed(32), copy_of(R2, 0))]);
        let trimmed = store_of([
            run(R1, 0, Len::Fixed(8), copy_of(R2, 0)),
            run(R1, 12, Len::Fixed(20), copy_of(R2, 12)),
        ]);
        assert_eq!(after_write(&store, R1_BASE, (Some(8), Some(12))), trimmed);
    }

    #[test]
    fn a_write_with_no_bound_forgets_every_byte_that_way() {
        let store = store_of([run(R1, 0, Len::Fixed(32), copy_of(R2, 0))]);
        let below = store_of([run(R1, 8, Len::Fixed(24), copy_of(R2, 8))]);
        assert_eq!(after_write(&store, R1_BASE, (None, Some(8))), below);
        let above = store_of([run(R1, 0, Len::Fixed(16), copy_of(R2, 0))]);
        assert_eq!(after_write(&store, R1_BASE, (Some(16), None)), above);
    }

    #[test]
    fn a_partial_store_holds_whole_words_of_constants_and_any_bytes_of_copies() {
        let store = store_of([
            run(R1, 0, Len::Fixed(16), constant([5])),
            run(R1, 16, Len::Fixed(16), copy_of(R2, 8)),
            run(R1, 32, Len::Reg(R3), copy_of(R2, 0)),
        ]);
        let at = |offset| ArgStart {
            reg: R1,
            pointers: Pointers::NONE,
            offset,
        };
        assert_eq!(held(&store, at(8), 8), Some(constant([5])));
        assert_eq!(held(&store, at(4), 8), None);
        assert_eq!(held(&store, at(8), 4), None);
        assert_eq!(held(&store, at(20), 4), Some(copy_of(R2, 12)));
        // Across the end of a run, or in a run of a length not known.
        assert_eq!(held(&store, at(28), 8), None);
        assert_eq!(held(&store, at(32), 8), None);
    }

    #[test]
    fn a_copy_takes_what_the_store_holds_of_the_memory_copied() {
        let r1 = ArgStart {
            reg: R1,
            pointers: Pointers::NONE,
            offset: 0,
        };
        let r2 = ArgStart { reg: R2, ..r1 };
        // 5 written at r2 + 8: copied as 5, the rest as what r2's memory held.
        let store = store_of([run(R2, 8, Len::Fixed(8), constant([5]))]);
        let copy = merged_runs(copied(&store, r2, r1, Len::Fixed(24)));
        let expected = store_of([
            run(R1, 0, Len::Fixed(8), copy_of(R2, 0)),
            run(R1, 8, Len::Fixed(8), constant([5])),
            run(R1, 16, Len::Fixed(8), copy_of(R2, 16)),
        ]);
        assert_eq!(copy, expected);
        // Zeros from r2 + 4, copied 16 bytes from r2: the word from 4, and nothing of 12 to 16,
        // which the zeros cover but no whole word of them does.
        let store = store_of([run(R2, 4, Len::Fixed(16), constant([0]))]);
        let copy = merged_runs(copied(&store, r2, r1, Len::Fixed(16)));
        let expected = store_of([
            run(R1, 0, Len::Fixed(4), copy_of(R2, 0)),
            run(R1, 4, Len::Fixed(8), constant([0])),
        ]);
        assert_eq!(copy, expected);
        // A length taken from a register: only where the store holds nothing from there up.
        let below = store_of([run(R2, 0, Len::Fixed(8), constant([0]))]);
        let from_8 = r2.moved(8).expect("small");
        let over_r3 = [(r1.memory(Len::Reg(R3)), Contents::CopyOf(from_8))];
        assert_eq!(copied(&below, from_8, r1, Len::Reg(R3)), over_r3);
        let above = store_of([run(R2, 16, Len::Fixed(8), constant([0]))]);
        assert!(copied(&above, from_8, r1, Len::Reg(R3)).is_empty());
    }

    #[test]
    fn paths_meet_on_the_bytes_both_cover() {
        let store =
            |runs: &[(ArgMemory, Contents)]| -> PartialStore { runs.iter().cloned().collect() };
        let fixed = |offset, len, contents| run(R1, offset, Len::Fixed(len), contents);
        // A copy over 32 bytes, and one over 8 of them at the same distance.
        let a = store(&[fixed(0, 32, copy_of(R2, 0))]);
        let b = store(&[fixed(8, 8, copy_of(R2, 8)), fixed(16, 8, constant([1]))]);
        assert_eq!(met(&a, &b), store(&[fixed(8, 8, copy_of(R2, 8))]));
        // Zeros at the same alignment meet; 4 bytes off, they do not.
        let zeros = store(&[fixed(0, 16, constant([0]))]);
        let aligned = store(&[fixed(8, 16, constant([0]))]);
        assert_eq!(met(&zeros, &aligned), store(&[fixed(8, 8, constant([0]))]));
        let off = store(&[fixed(4, 16, constant([0]))]);
        assert!(met(&zeros, &off).is_empty());
        // Different constants: one of either's, up to `MAX_SET`.
        let ones = store(&[fixed(0, 8, constant([1]))]);
        let twos = store(&[fixed(0, 8, constant([2]))]);
        assert_eq!(met(&ones, &twos), store(&[fixed(0, 8, constant([1, 2]))]));
        let many = store(&[fixed(0, 8, Contents::Constant((2..18).collect()))]);
        assert!(met(&ones, &many).is_empty());
        // A length taken from a register meets only the same run.
        let over_r3 = store(&[run(R1, 0, Len::Reg(R3), copy_of(R2, 0))]);
        assert_eq!(met(&over_r3, &over_r3), over_r3);
        assert!(met(&over_r3, &store(&[fixed(0, 8, copy_of(R2, 0))])).is_empty());
    }

    #[test]
    fn past_the_first_rounds_writes_growing_lose_their_bound() {
        let last = r1_writes(&[(0, Len::Fixed(8))]);
        let found = r1_writes(&[(0, Len::Fixed(16))]);
        assert_eq!(
            grown(&last, found.clone(), false),
            r1_writes(&[(0, Len::Fixed(16))])
        );
        assert_eq!(grown(&last, found, true), r1_writes(&[(0, Len::Unbounded)]));
    }

    #[test]
    fn writing_memory_not_told_apart_takes_in_every_other_write() {
        let mut effects: Effects = [
            Effect::Writes(Memory::Arg(fact(R1, false, Len::Fixed(8)))),
            WRITES_UNKNOWN,
        ]
        .into();
        settle_writes(&mut effects);
        assert_eq!(effects, [WRITES_UNKNOWN].into());
    }

    #[test]
    fn every_syscall_returns_but_those_that_stop() {
        for stops in ["abort", "sol_panic_"] {
            assert!(syscall_effects(stops).is_empty(), "{stops}");
        }
        for returns in [
            "sol_log_",
            "sol_memcpy_",
            "sol_sha256",
            "sol_invoke_signed_c",
        ] {
            assert!(super::returns(syscall_effects(returns)), "{returns}");
        }
        assert!(super::returns(unknown()));
    }

    #[test]
    fn memcmp_writes_its_result_through_r4() {
        let result = Effect::Writes(Memory::Arg(fact(R4, false, Len::Fixed(4))));
        assert!(syscall_effects("sol_memcmp_").contains(&result));
        assert_eq!(syscall_effects("sol_unknown_"), unknown());
    }

    #[test]
    fn memcmp_with_a_constant_length_is_a_fixed_comparison() {
        let regs =
            regs![R1 => Entry(R1, Offset::at(0)), R2 => Entry(R2, Offset::at(0)), R3 => consts(32)];
        let (s, c) = region(&[(10, &[(14, memcmp(), regs)])]);
        assert!(compared(&summaries(&s, &c)[&10]).all(|a| a.len == Len::Fixed(32)));
    }

    #[test]
    fn a_body_comparison_compares_both_registers() {
        assert_eq!(
            comparators_with_body(&[], 10)[&10],
            compares([
                fact(R2, false, Len::Fixed(32)),
                fact(R3, false, Len::Fixed(32))
            ])
        );
    }

    #[test]
    fn wrapper_compares_the_arguments_it_passes() {
        // 20 passes its r3 and r1 to 10's compared registers r2 and r3.
        let regs = regs![R2 => Entry(R3, Offset::at(0)), R3 => Entry(R1, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(
            found[&20],
            compares([
                fact(R1, false, Len::Fixed(32)),
                fact(R3, false, Len::Fixed(32))
            ])
        );
    }

    #[test]
    fn one_argument_compared_with_something_of_the_function_s_own() {
        // 20 passes its r4 to 10's r3, and a buffer of its own to 10's r2: only r4 is compared.
        let regs = regs![R2 => Val::Stack(Offset::at(-64)), R3 => Entry(R4, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(found[&20], compares([fact(R4, false, Len::Fixed(32))]));
    }

    #[test]
    fn a_wrapper_of_a_wrapper_at_a_lower_index() {
        // 0 calls 20 calls 10: found on the second pass.
        let to_20 = regs![R2 => Entry(R1, Offset::at(0)), R3 => Entry(R2, Offset::at(0))];
        let to_10 = regs![R2 => Entry(R2, Offset::at(0)), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (0, &[(3, Call::Internal(20), to_20)]),
                (20, &[(24, Call::Internal(10), to_10)]),
            ],
            10,
        );
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), [0, 10, 20]);
        assert_eq!(
            found[&0],
            compares([
                fact(R1, false, Len::Fixed(32)),
                fact(R2, false, Len::Fixed(32))
            ])
        );
    }

    #[test]
    fn facts_from_a_later_pass_are_added_to_a_function_already_found() {
        // 0 calls memcmp with its r1 (found on the first pass), and 20 with its r2. 20 calls 10
        // further down, so it is found later in the same pass, and 0 gains r2 on the next one.
        let memcmp_r1 = regs![R1 => Entry(R1, Offset::at(0)), R3 => consts(32)];
        let to_20 = regs![R2 => Entry(R2, Offset::at(0))];
        let to_10 = regs![R2 => Entry(R2, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (
                    0,
                    &[(3, memcmp(), memcmp_r1), (5, Call::Internal(20), to_20)],
                ),
                (20, &[(24, Call::Internal(10), to_10)]),
            ],
            10,
        );
        // 10's r3 is not given to it by 20: memory not told apart.
        let mut expected = compares([
            fact(R1, false, Len::Fixed(32)),
            fact(R2, false, Len::Fixed(32)),
        ]);
        expected.insert(Effect::Compares(Memory::Unknown));
        assert_eq!(found[&0], expected);
    }

    /// What register `r` points to on entry.
    fn pointee(r: Reg) -> Val {
        Val::Loaded(Place::arg(r, Offset::at(0)), 8)
    }

    #[test]
    fn passing_what_an_argument_points_to_adds_a_pointer_load() {
        // 20 passes *r2 to 10's r2, and its own r3 to 10's r3.
        let regs = regs![R2 => pointee(R2), R3 => Entry(R3, Offset::at(0))];
        let found = comparators_with_body(&[(20, &[(24, Call::Internal(10), regs)])], 10);
        assert_eq!(
            found[&20],
            compares([
                fact(R2, true, Len::Fixed(32)),
                fact(R3, false, Len::Fixed(32))
            ])
        );
    }

    #[test]
    fn more_pointers_than_a_path_holds_are_not_told_apart() {
        // Each function passes what its arguments point to on to the one before: 20 compares
        // through one pointer, 30 through two, and 40 would through three.
        let to_10 = regs![R2 => pointee(R1), R3 => pointee(R2)];
        let pointees = regs![R1 => pointee(R1), R2 => pointee(R2)];
        let found = comparators_with_body(
            &[
                (20, &[(24, Call::Internal(10), to_10)]),
                (30, &[(34, Call::Internal(20), pointees.clone())]),
                (40, &[(44, Call::Internal(30), pointees)]),
            ],
            10,
        );
        let two = Pointers::at(0).then(0).unwrap();
        assert!(compared(&found[&30]).all(|m| m.pointers == two));
        assert_eq!(found[&40], [Effect::Compares(Memory::Unknown)].into());
    }

    #[test]
    fn only_the_function_s_own_arguments_are_compared() {
        // 20 passes a constant and a stack buffer; 30 passes a constant and its own r1.
        let none = regs![R2 => consts(5), R3 => Val::Stack(Offset::at(-64))];
        let one = regs![R2 => consts(5), R3 => Entry(R1, Offset::at(0))];
        let found = comparators_with_body(
            &[
                (20, &[(24, Call::Internal(10), none)]),
                (30, &[(34, Call::Internal(10), one)]),
            ],
            10,
        );
        assert!(!found.contains_key(&20));
        assert_eq!(found[&30], compares([fact(R1, false, Len::Fixed(32))]));
    }

    /// Raw snapshots whose jumps compare these operand pairs.
    fn raw_jumps(pairs: &[(Val, Val)]) -> RawSnapshots {
        let mut r = RawSnapshots::default();
        for (k, (a, b)) in pairs.iter().cloned().enumerate() {
            r.jumps.insert(k, [[a, b]].into());
        }
        r
    }

    fn arg(r: Reg, off: i64) -> Val {
        Val::Loaded(Place::arg(r, Offset::at(off)), 8)
    }

    #[test]
    fn offsets_with_a_gap_are_not_a_comparison() {
        let r = raw_jumps(&[
            (arg(R2, 0), arg(R3, 0)),
            (arg(R2, 8), arg(R3, 8)),
            (arg(R2, 24), arg(R3, 24)),
        ]);
        assert!(compared_args(&r, &BTreeMap::new()).is_empty());
    }

    #[test]
    fn different_offsets_are_not_a_comparison() {
        let r = raw_jumps(&[(arg(R2, 0), arg(R3, 8)), (arg(R2, 8), arg(R3, 16))]);
        assert!(compared_args(&r, &BTreeMap::new()).is_empty());
    }

    #[test]
    fn unrolled_comparison_of_two_arguments() {
        let r = raw_jumps(&[
            (arg(R2, 0), arg(R3, 0)),
            (arg(R2, 8), arg(R3, 8)),
            (arg(R2, 16), arg(R3, 16)),
            (arg(R2, 24), arg(R3, 24)),
        ]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [R2, R3]
                .map(|reg| ArgMemory {
                    reg,
                    pointers: Pointers::NONE,
                    offset: Offset::ZERO,
                    len: Len::Fixed(32)
                })
                .into()
        );
    }

    #[test]
    fn every_compared_pair_counts() {
        // r1 with r2 over 32 bytes, and r3 with r4 over 16: all four arguments are compared.
        let r = raw_jumps(&[
            (arg(R1, 0), arg(R2, 0)),
            (arg(R1, 8), arg(R2, 8)),
            (arg(R1, 16), arg(R2, 16)),
            (arg(R1, 24), arg(R2, 24)),
            (arg(R3, 0), arg(R4, 0)),
            (arg(R3, 8), arg(R4, 8)),
        ]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [
                fact(R1, false, Len::Fixed(32)),
                fact(R2, false, Len::Fixed(32)),
                fact(R3, false, Len::Fixed(16)),
                fact(R4, false, Len::Fixed(16)),
            ]
            .into()
        );
    }

    #[test]
    fn compared_registers_are_ordered_lower_first() {
        let r = raw_jumps(&[(arg(R3, 0), arg(R2, 0)), (arg(R3, 8), arg(R2, 8))]);
        assert_eq!(
            compared_args(&r, &BTreeMap::new()),
            [R2, R3]
                .map(|reg| ArgMemory {
                    reg,
                    pointers: Pointers::NONE,
                    offset: Offset::ZERO,
                    len: Len::Fixed(16)
                })
                .into()
        );
    }
}
