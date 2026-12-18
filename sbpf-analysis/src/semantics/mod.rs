//! What the runtime provides that a program's code does not show: its syscalls, by name and by the
//! hash a static call names them by, and what each does, as effects (`Semantics`), so the callee of
//! each call instruction (`classify_calls`); what it gives a program as its heap
//! (`model::allocator::RuntimeHeap`); and which of the model's hypotheses the analysis takes
//! (`model`): how addresses move (`model::addressing`) and the program's allocator
//! (`model::allocator`). A value the analysis is given, built by whoever knows the runtime: the
//! crate knows no runtime's syscalls or heap, only the shapes syscalls take
//! (`effects::syscalls`).

use crate::{
    effects::{Effects, summaries::settle, unknown},
    model::{
        addressing::Addressing,
        allocator::{Allocator, RuntimeHeap},
    },
    program::code::{Call, Calls, Code, RelocCall, RelocCalls},
    sbpf::{OP_CALL, OP_CALLX, syscalls::syscall_hash},
};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// The runtime as the analysis sees it: its syscalls, and what each of them does; what it gives a
/// program as its heap, and which of its syscalls hand out heap memory themselves; how it takes an
/// address moved by a number; and the program's allocator, where the analysis takes one
/// (`model::allocator::Allocator`). Built from nothing known (`new`), by what a runtime supplies.
#[derive(Debug, Clone)]
pub struct Semantics {
    /// Each syscall's name, by the hash a static call names it by (`sbpf::syscalls::syscall_hash`).
    names: FxHashMap<u32, String>,
    /// The effects of the syscalls whose effects are known, by name.
    effects: FxHashMap<String, Effects>,
    /// The syscalls handing out heap memory themselves, by name.
    heap_allocators: BTreeSet<String>,
    pub heap: RuntimeHeap,
    pub addressing: Addressing,
    pub allocator: Option<Allocator>,
}

impl Semantics {
    /// A runtime of which nothing is known: no syscalls; a heap of which nothing is known
    /// (`RuntimeHeap::UNKNOWN`); addresses taken exactly (`Addressing::Exact`); no allocator.
    pub fn new() -> Semantics {
        Semantics {
            names: FxHashMap::default(),
            effects: FxHashMap::default(),
            heap_allocators: BTreeSet::new(),
            heap: RuntimeHeap::UNKNOWN,
            addressing: Addressing::Exact,
            allocator: None,
        }
    }

    /// These semantics, taking addresses moved as `addressing` says.
    pub fn with_addressing(self, addressing: Addressing) -> Semantics {
        Semantics { addressing, ..self }
    }

    /// These semantics, with the program's allocator `allocator`, or none.
    pub fn with_allocator(self, allocator: Option<Allocator>) -> Semantics {
        Semantics { allocator, ..self }
    }

    /// These semantics, the runtime giving a program `heap` as its heap.
    pub fn with_heap(self, heap: RuntimeHeap) -> Semantics {
        Semantics { heap, ..self }
    }

    /// These semantics, with the syscall `name`, of which nothing is known but its name: it may
    /// write memory not told apart (`effects::unknown`), in place of what it did.
    ///
    /// Panics if `name`'s hash names another syscall already: the runtime cannot register both
    /// either, as a static call could not tell them apart.
    pub fn with_named(mut self, name: &str) -> Semantics {
        let hash = syscall_hash(name);
        if let Some(other) = self.names.get(&hash) {
            assert_eq!(other, name, "{name} has the hash {hash:#010x} of {other}");
        }
        self.names.insert(hash, name.to_string());
        self.effects.remove(name);
        self
    }

    /// These semantics, with the syscall `name`, doing `effects`, settled (`summaries::settle`),
    /// in place of what it did; `effects::syscalls` has the shapes a runtime's syscalls take.
    ///
    /// Panics where `with_named` does.
    pub fn with_syscall(self, name: &str, mut effects: Effects) -> Semantics {
        let mut semantics = self.with_named(name);
        settle(&mut effects);
        semantics.effects.insert(name.to_string(), effects);
        semantics
    }

    /// These semantics, the syscall `name` handing out heap memory itself, as an allocator of the
    /// runtime's own does, which the program's allocator does not hand out
    /// (`analysis::allocator::infer`).
    pub fn with_heap_allocator(mut self, name: &str) -> Semantics {
        self.heap_allocators.insert(name.to_string());
        self
    }

    /// Whether the runtime has the syscall `name`.
    pub fn knows(&self, name: &str) -> bool {
        self.named_by(syscall_hash(name)) == Some(name)
    }

    /// The syscall a static call names by `hash`, if the runtime has one.
    pub fn named_by(&self, hash: u32) -> Option<&str> {
        self.names.get(&hash).map(String::as_str)
    }

    /// Whether the syscall `name` hands out heap memory itself (`with_heap_allocator`).
    pub fn hands_out_heap(&self, name: &str) -> bool {
        self.heap_allocators.contains(name)
    }

    /// Whether a call other than to an internal function returns, by its effects: a syscall's, by
    /// these semantics, and for anything not known, that it does.
    pub fn returns(&self, call: &Call) -> bool {
        let effects = match call {
            Call::Syscall { name, .. } => self.syscall_effects(name),
            _ => unknown(),
        };
        effects.must().returns().is_some()
    }

    /// The effects of the syscall `name`: those known, and for any other, that it may write memory
    /// not told apart (`effects::unknown`).
    pub fn syscall_effects(&self, name: &str) -> &Effects {
        self.effects.get(name).unwrap_or_else(|| unknown())
    }
}

impl Default for Semantics {
    fn default() -> Semantics {
        Semantics::new()
    }
}

/// The calls in `code`: each one's callee, by the relocation at it (`reloc_calls`), or by its
/// immediate: a syscall's hash, as `semantics` names syscalls, or a relative target.
pub fn classify_calls(code: &Code, reloc_calls: &RelocCalls, semantics: &Semantics) -> Calls {
    let mut calls = Calls::default();
    for (idx, i) in code.instrs.iter().enumerate() {
        let call = match i.opc {
            OP_CALLX => Call::Indirect,
            OP_CALL => {
                if let Some(rc) = reloc_calls.get(&code.file_off(idx)) {
                    match rc {
                        RelocCall::Syscall(name) => Call::Syscall {
                            name: name.clone(),
                            via_reloc: true,
                        },
                        RelocCall::Internal(t) => {
                            code.idx_at_file(*t).map_or(Call::Unknown, Call::Internal)
                        }
                    }
                } else if let Some(sc) = (i.src == 0)
                    .then(|| semantics.named_by(i.imm as u32))
                    .flatten()
                {
                    Call::Syscall {
                        name: sc.to_string(),
                        via_reloc: false,
                    }
                } else if i.imm == -1 {
                    Call::Unknown
                } else if let Some(t) = code.idx_at_slot(i.slot as i64 + 1 + i64::from(i.imm)) {
                    Call::Internal(t)
                } else if i.src == 0 {
                    Call::Unresolved(i.imm as u32)
                } else {
                    Call::Unknown
                }
            }
            _ => continue,
        };
        calls.insert(idx, call);
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_syscall_added_is_named_by_its_hash_and_does_what_it_is_given() {
        let name = "future_syscall";
        assert!(!Semantics::new().knows(name));
        let semantics = Semantics::new().with_syscall(name, Effects::new());
        assert_eq!(semantics.named_by(syscall_hash(name)), Some(name));
        assert!(semantics.syscall_effects(name).is_empty());
    }

    #[test]
    fn a_syscall_named_only_may_write_memory_not_told_apart() {
        let semantics = Semantics::new().with_named("future_syscall");
        assert!(semantics.knows("future_syscall"));
        assert_eq!(semantics.syscall_effects("future_syscall"), unknown());
    }

    #[test]
    #[should_panic(expected = "has the hash")]
    fn a_syscall_whose_hash_names_another_is_refused() {
        // Collisions are hard to come by for real names; one stands in, renamed.
        let mut semantics = Semantics::new().with_named("log");
        let hash = syscall_hash("log");
        semantics.names.insert(hash, "log_renamed".to_string());
        let _ = semantics.with_syscall("log", Effects::new());
    }
}
