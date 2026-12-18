//! The proof that a program's allocator is the model's (see `heap`), by induction over the steps
//! of an execution. The analysis assumes the invariant wherever it reads the cursor; the runtime
//! zero-fills the heap, so the invariant holds before the first step; the only steps that can
//! break it are writes reaching the cursor, and calls given an address from which their callee
//! could write it. An observer (`Obligations`) checks each such step on every state the analysis
//! reaches with the model assumed; `Proof` takes what the functions of each level of the call
//! graph showed as soon as the level is analysed, callees first, and asks each call given such an
//! address what its callee writes. Where every obligation holds, the invariant holds in every
//! execution, and the analysis made under it stands; at the first level where one does not, that
//! analysis stops (see `analysis::analyze_range`).
//!
//! Under the block model (`model::addressing`) and the provenance rule `model::allocator` states,
//! only an address counted from a constant in the heap's region reaches the cursor: one counted
//! from what a register held on entry, from the frame, from a block handed out, or from a pointer
//! read from memory points into memory the program was given or handed, which the cursor's word is
//! not part of, as no block handed out starts below the word after it.

use crate::{
    domain::{facts::Fact, memory::Memory, symbolic::Base, value::Value},
    effects::{Effects, MayEffect, unknown},
    flow::liveness::{self, RegSet},
    interpret::{
        observer::{Observer, StateView},
        range::Summaries,
        state::State,
    },
    model::allocator::{Allocator, CursorAccess},
    program::code::{Call, Calls, Code},
    sbpf::{memory_map::in_heap, registers::Reg, store_size},
    semantics::Semantics,
};
use std::collections::BTreeMap;
use std::fmt;

/// What the induction needs of each step that could break the invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Obligation {
    /// A store to the cursor stores an address past the cursor's own word (`Allocator::stored`).
    CursorInRange,
    /// A store to the cursor stores no more than the cursor held, read unsigned, so no more than
    /// the heap's end, as the cursor held no more by the hypothesis; or, where it held zero, no
    /// more than the heap's end: it hands out no memory handed out before.
    CursorMonotone,
    /// A write at an address counted from a constant in the heap's region is a store of the
    /// cursor's 8 bytes.
    HeapConstantWritten,
    /// A call given an address counted from a constant in the heap's region in a register it reads
    /// writes nothing through it, or never returns.
    HeapConstantPassed,
}

impl fmt::Display for Obligation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Obligation::CursorInRange => "cursor stored below the heap's blocks",
            Obligation::CursorMonotone => "cursor stored above what it held",
            Obligation::HeapConstantWritten => "heap address written other than the cursor",
            Obligation::HeapConstantPassed => "heap address passed to a call writing through it",
        })
    }
}

/// An obligation that does not hold, at the instruction at index `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Violation {
    pub obligation: Obligation,
    pub at: usize,
}

/// What `Obligations` found in one function: the first obligation that does not hold, if any; and
/// each call given an address counted from a constant in the heap's region, and in which register,
/// for `Proof` to ask the callee's effects of.
#[derive(Debug, Default)]
pub struct Checked {
    pub violation: Option<Violation>,
    pub passed: Vec<(usize, Reg)>,
}

/// The observer checking, in one function of `code`, whose calls are `calls`, each store and call
/// that could break `allocator`'s invariant (see the module's documentation).
pub struct Obligations<'a> {
    code: &'a Code,
    calls: &'a Calls,
    allocator: Allocator,
    checked: Checked,
}

impl<'a> Obligations<'a> {
    pub fn new(code: &'a Code, calls: &'a Calls, allocator: Allocator) -> Obligations<'a> {
        Obligations {
            code,
            calls,
            allocator,
            checked: Checked::default(),
        }
    }

    fn fail(&mut self, obligation: Obligation, at: usize) {
        let found = Violation { obligation, at };
        if self.checked.violation.is_none_or(|v| found < v) {
            self.checked.violation = Some(found);
        }
    }
}

impl Observer for Obligations<'_> {
    type Facts = Checked;

    /// A call: each register given an address counted from a heap constant. A store of 8 bytes to
    /// the cursor: within its range (`CursorInRange`), and no more than the cursor held, unless it
    /// held zero (`CursorMonotone`); any other write at an address counted from a heap constant
    /// breaks `HeapConstantWritten`.
    fn before(&mut self, idx: usize, view: &StateView<'_>) {
        let st = view.state();
        if self.calls.contains_key(&idx) {
            let given = Reg::inputs().filter(|&r| from_heap_constant(&st.regs[r]));
            self.checked.passed.extend(given.map(|r| (idx, r)));
            return;
        }
        let i = &self.code.instrs[idx];
        if !self.code.model_alu || store_size(i.opc).is_none() {
            return;
        }
        let to = st.operand(i.dst).plus(i64::from(i.off));
        if self.allocator.access(i, |n| st.constant_address(n)) == Some(CursorAccess::Store) {
            let stored = st.stored(i);
            let (lo, _) = self.allocator.stored();
            let within = Fact::Within {
                value: stored.clone(),
                holding: Vec::new(),
                lo,
                hi: u64::MAX,
            };
            if !st.entails(&within) {
                self.fail(Obligation::CursorInRange, idx);
            } else if !moves_down(st, &stored, self.allocator) {
                self.fail(Obligation::CursorMonotone, idx);
            }
        } else if from_heap_constant(&to) {
            self.fail(Obligation::HeapConstantWritten, idx);
        }
    }

    fn finish(self) -> Checked {
        self.checked
    }
}

/// Whether, in `st`, storing `stored` to the cursor of `allocator` hands out no memory handed out
/// before, and leaves the cursor no higher than the heap's end: `stored` is at most what the
/// cursor held, read unsigned; or the cursor held zero, before the first allocation, and `stored`
/// is at most the heap's end. Not where what it holds is not known: since the last call, nothing
/// read it.
fn moves_down(st: &State, stored: &Value, allocator: Allocator) -> bool {
    let Some(held) = &st.cursor else {
        return false;
    };
    let zero = held
        .consts
        .as_ref()
        .is_some_and(|c| c.len() == 1 && c.contains(&0));
    let (_, end) = allocator.stored();
    let at_most_end = Fact::Within {
        value: stored.clone(),
        holding: Vec::new(),
        lo: 0,
        hi: end,
    };
    let at_most_held = Fact::UnsignedLess {
        low: stored.clone(),
        high: held.clone(),
        strict: false,
        holding: [None, None],
    };
    (zero && st.entails(&at_most_end)) || st.entails(&at_most_held)
}

/// Whether `v` is an address counted from a constant in the heap's region: one of constants one
/// of which is there, or a constant there plus a number not known.
pub(super) fn from_heap_constant(v: &Value) -> bool {
    let constant = v
        .consts
        .as_ref()
        .is_some_and(|c| c.iter().any(|&k| in_heap(k as u64)));
    let counted = v
        .affine()
        .is_some_and(|a| a.base == Base::Zero && in_heap(a.k as u64));
    constant || counted
}

/// The proof's checks of what the analysis made with the model assumed found in `code`, whose
/// calls are `calls` and whose syscalls do what `semantics` says, a level of the call graph at a
/// time (`level`).
pub struct Proof<'a> {
    code: &'a Code,
    calls: &'a Calls,
    semantics: &'a Semantics,
    /// The registers each internal callee asked about reads on entry, kept from level to level
    /// (`liveness::read_on_entry`).
    reads: BTreeMap<usize, RegSet>,
}

impl<'a> Proof<'a> {
    pub fn new(code: &'a Code, calls: &'a Calls, semantics: &'a Semantics) -> Proof<'a> {
        Proof {
            code,
            calls,
            semantics,
            reads: BTreeMap::new(),
        }
    }

    /// The first obligation, by instruction, that does not hold in the functions of one level of
    /// the call graph, just analysed: as each function's observer found it (`checked`), and, for
    /// each call given an address counted from a heap constant, where the callee, whose effects
    /// are among `summaries`, may write through it and returns. An internal callee may where it
    /// reads the register (`liveness::read_on_entry`) and writes memory reached from it, or not
    /// told apart; a syscall, by the semantics, where it writes memory reached from it: the
    /// program a syscall invokes has a heap of its own; anything else may.
    pub fn level<'c>(
        &mut self,
        checked: impl IntoIterator<Item = &'c Checked>,
        summaries: &Summaries,
    ) -> Result<(), Violation> {
        static NONE: Effects = Effects::new();
        let mut found: Vec<Violation> = Vec::new();
        for c in checked {
            found.extend(c.violation);
            for &(at, r) in &c.passed {
                let through = |effects: &Effects, unknown_too: bool| {
                    effects
                        .may()
                        .filter_map(MayEffect::written)
                        .any(|m| match m {
                            Memory::Unknown => unknown_too,
                            Memory::Arg(m) => m.reg == r,
                            Memory::OffStack => false,
                        })
                };
                let (returns, writes) = match self.calls.get(&at) {
                    Some(Call::Syscall { name, .. }) => {
                        let effects = self.semantics.syscall_effects(name);
                        (effects.must().returns().is_some(), through(effects, false))
                    }
                    Some(Call::Internal(t)) => {
                        let effects = summaries.get(t).unwrap_or(&NONE);
                        let read =
                            liveness::read_on_entry(self.code, self.calls, *t, &mut self.reads);
                        let returns = effects.must().returns().is_some();
                        (returns, read.contains(r) && through(effects, true))
                    }
                    _ => (true, through(unknown(), true)),
                };
                if returns && writes {
                    found.push(Violation {
                        obligation: Obligation::HeapConstantPassed,
                        at,
                    });
                }
            }
        }
        found.into_iter().min().map_or(Ok(()), Err)
    }
}
