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
//! memory holds the invoked program's ID; and hashing, of which hash chains are made.

use crate::{
    constprop::{AtCall, ConstSet, Offset, Place, Pointers, RawCall, RawSnapshots, Val},
    join::{Join, Merge},
    regions::{self, DataRegion},
    registers::{R1, R2, R3, Reg},
    sbpf::{Call, Calls},
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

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

    /// The hash function syscall `name` computes.
    pub fn of_syscall(name: &str) -> Option<HashFunction> {
        match name {
            "sol_sha256" => Some(HashFunction::Sha256),
            "sol_keccak256" => Some(HashFunction::Keccak256),
            "sol_blake3" => Some(HashFunction::Blake3),
            _ => None,
        }
    }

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
    pub slices: ArgMemory,
    pub output: ArgMemory,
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

    /// This digest, a callee's, in terms of the calling function's own registers: both the
    /// descriptors and the output reached from them (`ArgMemory::located_through`).
    fn through_call(self, c: &RawCall) -> Option<Digest> {
        Some(Digest {
            slices: self.slices.located_through(c)?,
            output: self.output.located_through(c)?,
            ..self
        })
    }
}

/// Something a function does with the memory its registers point to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effect {
    /// Compares this memory with other memory.
    Compares(ArgMemory),
    /// Invokes the program whose ID is this memory's 32 bytes.
    Invokes(ArgMemory),
    /// Hashes slices into a digest.
    Hashes(Digest),
}

/// A function's effects.
pub type Effects = BTreeSet<Effect>;

impl Effect {
    /// This effect and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s (see `Merge::Widen`).
    fn widened(self, other: Effect) -> Option<Effect> {
        match (self, other) {
            (Effect::Compares(a), Effect::Compares(b)) => a.widened(b).map(Effect::Compares),
            (Effect::Invokes(a), Effect::Invokes(b)) => a.widened(b).map(Effect::Invokes),
            (Effect::Hashes(a), Effect::Hashes(b)) => a.widened(b).map(Effect::Hashes),
            _ => None,
        }
    }

    /// This effect, a callee's, in terms of the calling function's own registers (`regs` at the
    /// call); None where those do not reach it.
    fn through_call(self, c: &RawCall) -> Option<Effect> {
        match self {
            Effect::Compares(m) => m.through_call(c).map(Effect::Compares),
            Effect::Invokes(m) => m.through_call(c).map(Effect::Invokes),
            Effect::Hashes(d) => d.through_call(c).map(Effect::Hashes),
        }
    }
}

/// The memory compared among `effects`.
pub fn compared(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.iter().filter_map(|e| match e {
        Effect::Compares(m) => Some(*m),
        _ => None,
    })
}

/// The memory holding invoked programs' IDs among `effects`.
pub fn invoked(effects: &Effects) -> impl Iterator<Item = ArgMemory> + '_ {
    effects.iter().filter_map(|e| match e {
        Effect::Invokes(m) => Some(*m),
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

/// A syscall's effects: `sol_memcmp_` compares r1 and r2 over r3 bytes, the invoke syscalls
/// invoke the program whose ID their instruction holds, and the hash syscalls hash r2 slices
/// described at r1 into r3.
pub fn syscall_effects(name: &str) -> Effects {
    if let Some(function) = HashFunction::of_syscall(name) {
        let at = |reg, len| ArgMemory {
            reg,
            pointers: Pointers::NONE,
            offset: Offset::ZERO,
            len,
        };
        return [Effect::Hashes(Digest {
            function,
            slices: at(R1, Len::Reg(R2)),
            output: at(R3, Len::Fixed(HashFunction::DIGEST_LEN)),
        })]
        .into();
    }
    match name {
        "sol_invoke_signed_rust" => [Effect::Invokes(RUST_INSTRUCTION_ID)].into(),
        "sol_invoke_signed_c" | "sol_invoke_signed_v2" => {
            [Effect::Invokes(C_INSTRUCTION_ID)].into()
        }
        "sol_memcmp_" => [R1, R2]
            .map(|reg| {
                Effect::Compares(ArgMemory {
                    reg,
                    pointers: Pointers::NONE,
                    offset: Offset::ZERO,
                    len: Len::Reg(R3),
                })
            })
            .into(),
        _ => Effects::new(),
    }
}

/// A function, as its effects are worked out: what its own body shows (`body_effects`), and each
/// call it makes, once per state reaching it: the call instruction and what the callee is given.
pub struct Function<'a> {
    pub entry: usize,
    pub body: &'a Effects,
    pub calls: Vec<(usize, &'a RawCall)>,
}

/// The effects of the functions of one component of the call graph (see `writes::components`),
/// given those of the functions it calls (`done`): each one's own body's, and its calls' on any
/// path, translated through what each call is given (`Effect::through_call`). The functions of a
/// cycle are worked out again until none changes. A cycle can move a pointer on every pass, so
/// there each function keeps one effect per kind, memory and length, widening offsets
/// (`widen_into`), which ends the passes: the registers, `MAX_POINTERS` and the lengths seen are
/// finite. Functions with no effects are left out.
pub fn of_component(
    functions: &[Function],
    cyclic: bool,
    calls: &Calls,
    done: &BTreeMap<usize, Effects>,
) -> BTreeMap<usize, Effects> {
    let mut found: BTreeMap<usize, Effects> = BTreeMap::new();
    loop {
        let mut changed = false;
        for f in functions {
            let callee = |t: usize| found.get(&t).or_else(|| done.get(&t));
            let mut effects = own_and_passed(f, calls, &callee);
            if cyclic {
                let mut widened = found.get(&f.entry).cloned().unwrap_or_default();
                widen_into(&mut widened, effects);
                effects = widened;
            }
            if !effects.is_empty() && found.get(&f.entry) != Some(&effects) {
                found.insert(f.entry, effects);
                changed = true;
            }
        }
        if !cyclic || !changed {
            return found;
        }
    }
}

/// Every function's effects, worked out callee first as `constprop` does, from snapshots: for
/// tests that make up their functions.
#[cfg(test)]
pub fn summaries(
    snapshots: &BTreeMap<usize, crate::constprop::FnSnapshots>,
    calls: &Calls,
) -> BTreeMap<usize, Effects> {
    use crate::writes;
    use rustc_hash::FxHashMap;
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
    for (members, cyclic) in writes::components(&entries, &callees) {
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
        let component = of_component(&functions, cyclic, calls, &found);
        found.extend(component);
    }
    found
}

/// `effects` added to `summary`, each widening the one there it differs from only in offsets, if
/// any: the one already there first, so that an offset moving on every pass loses that bound.
fn widen_into(summary: &mut Effects, effects: Effects) {
    for e in effects {
        let widened = summary.iter().find_map(|&s| Some((s, s.widened(e)?)));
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
pub fn at_call(calls: &Calls, summaries: &BTreeMap<usize, Effects>, site: usize) -> Effects {
    callee_effects(calls, site, &|t| summaries.get(&t))
}

/// The effects of the call at `site`, in the callee's terms: a syscall's, or an internal
/// function's from `callee`.
fn callee_effects<'a>(
    calls: &Calls,
    site: usize,
    callee: &dyn Fn(usize) -> Option<&'a Effects>,
) -> Effects {
    match calls.get(&site) {
        Some(Call::Syscall { name, .. }) => syscall_effects(name),
        Some(Call::Internal(i)) => callee(*i).cloned().unwrap_or_default(),
        _ => Effects::new(),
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
    effects
}

impl ArgMemory {
    /// This memory and `other` as one, where they differ only in offsets: `self`'s widened by
    /// `other`'s.
    fn widened(self, other: ArgMemory) -> Option<ArgMemory> {
        let same = (self.reg, self.pointers, self.len) == (other.reg, other.pointers, other.len);
        same.then(|| ArgMemory {
            offset: self.offset.merged(&other.offset, Merge::Widen),
            ..self
        })
    }

    /// This memory, a callee's, in terms of the calling function's own registers, given what call
    /// `c` is given: register `reg` holds an address the caller reaches from one of its own
    /// (`behind`); or the caller's stack address, where the caller keeps such an address or a copy
    /// of such memory (`through_stack`). The length is fixed, a constant at the call, or another
    /// of the caller's registers. None where the caller's registers do not reach it, or the path
    /// would follow more pointers than `Pointers` holds.
    pub fn through_call(self, c: &RawCall) -> Option<ArgMemory> {
        let (reg, pointers, offset) = match &c[self.reg] {
            Val::Stack(k) => self.through_stack(c, k.exact()?)?,
            held => behind(held, self.pointers, self.offset)?,
        };
        Some(ArgMemory {
            reg,
            pointers,
            offset,
            len: self.len.through_call(c)?,
        })
    }

    /// This memory, a callee's, in terms of the calling function's own registers, where only the
    /// address matters, not what the memory holds when the call is made: memory the callee writes,
    /// or descriptors of memory it reads. Only `behind`: a copy on the caller's stack is not the
    /// memory copied.
    fn located_through(self, c: &RawCall) -> Option<ArgMemory> {
        let (reg, pointers, offset) = behind(&c[self.reg], self.pointers, self.offset)?;
        Some(ArgMemory {
            reg,
            pointers,
            offset,
            len: self.len.through_call(c)?,
        })
    }

    /// This memory, where the callee's register holds the caller's stack address `k`, as the
    /// caller's register, pointers and offset, read from the stack slots known at call `c`:
    /// - with pointers, the first one is the caller's slot there: an address the caller reaches
    ///   from one of its own registers (`behind`), the callee's other pointers followed from it;
    /// - without, a copy: 8-byte slots each holding 8 bytes the caller loaded from consecutive
    ///   offsets of memory it reaches from one register, over the whole fixed length. The memory is
    ///   then that one, as it was when loaded.
    fn through_stack(self, c: &RawCall, k: i64) -> Option<(Reg, Pointers, Offset)> {
        if let Some((first, rest)) = self.pointers.split_first() {
            let pointer = c.slot(Place::Frame(Offset::at(k.checked_add(first)?)))?;
            return behind(&pointer, rest, self.offset);
        }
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
    /// constant at call `c`, or another of the caller's registers.
    fn through_call(self, c: &RawCall) -> Option<Len> {
        Some(match self {
            Len::Fixed(n) => Len::Fixed(n),
            Len::Reg(r) => match &c[r] {
                Val::Entry(i, Offset::ZERO) => Len::Reg(*i),
                v => Len::Fixed(v.single()?),
            },
        })
    }

    /// This length, a callee's, at call `c`: fixed, or the one constant its register holds.
    pub fn at(self, c: &RawCall) -> Option<i64> {
        match self {
            Len::Fixed(n) => Some(n),
            Len::Reg(r) => c[r].single(),
        }
    }
}

/// Where argument memory `m`, a callee's, starts at call `c`, as a place the calling function
/// names: the register's place, then each pointer read from the stack slot it is in.
pub fn place_at(c: &RawCall, m: ArgMemory) -> Option<Place> {
    let mut place = c[m.reg].place()?;
    for &at in m.pointers.as_slice() {
        place = c.slot(place.offset(i64::from(at)))?.place()?;
    }
    Some(place.offset(m.offset.exact()?))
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
/// steps from offset 0, or in a loop (see `loop_compared_args`). `loops` are the function's natural
/// loops.
pub fn body_effects(raw: &RawSnapshots, loops: &BTreeMap<usize, BTreeSet<usize>>) -> Effects {
    compared_args(raw, loops)
        .into_iter()
        .map(Effect::Compares)
        .collect()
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
    use crate::constprop::Offset;
    use crate::constprop::{ConstSet, FnSnapshots};
    use crate::registers::*;
    use Val::Entry;

    /// r1 to r5 as on entry: a call forwarding all of them.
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
        facts.into_iter().map(Effect::Compares).collect()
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
            slices: fact(R2, false, Len::Reg(R3)),
            output: fact(R1, false, Len::Fixed(32)),
        };
        assert_eq!(summaries(&s, &c)[&10], [Effect::Hashes(digest)].into());
    }

    #[test]
    fn a_hash_of_slices_described_in_the_callers_frame_stays_at_the_call() {
        // The descriptors are the caller's own: nothing its callers give it is hashed.
        let regs = forwards().with(R1, Val::Stack(Offset::at(-48)));
        let (s, c) = region(&[(10, &[(14, sha256(), regs)])]);
        assert!(summaries(&s, &c).get(&10).is_none_or(|e| e.is_empty()));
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
        assert_eq!(
            found[&0],
            compares([
                fact(R1, false, Len::Fixed(32)),
                fact(R2, false, Len::Fixed(32))
            ])
        );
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
    fn more_pointers_than_a_path_holds_are_not_compared() {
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
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), [10, 20, 30]);
        let two = Pointers::at(0).then(0).unwrap();
        assert!(compared(&found[&30]).all(|m| m.pointers == two));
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
