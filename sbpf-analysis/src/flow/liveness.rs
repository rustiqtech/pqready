//! Which registers each of a function's blocks may read before it writes them (`live_in`):
//! live-variable analysis, backward over the blocks to a fixpoint (Kildall, "A Unified Approach to
//! Global Program Optimization", POPL 1973; Aho, Lam, Sethi and Ullman, "Compilers", 2nd ed.,
//! §9.2.5); and, across calls, which registers a function reads on entry (`read_on_entry`), as a
//! proof asks of a call given a value it must not write through (`analysis::allocator::proof`).

use crate::{
    flow::blocks::{self, Blocks},
    program::code::{Call, Calls, Code, Stops},
    sbpf::{
        self, OP_CALL, OP_CALLX, OP_EXIT, OP_JA, OP_LDDW, OP_RETURN, load_size, registers::Reg,
        store_size,
    },
};
use std::collections::{BTreeMap, BTreeSet};

/// A set of registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegSet(u16);

impl RegSet {
    /// Every register.
    pub const ALL: RegSet = RegSet((1 << 11) - 1);

    /// The registers numbered in `regs`, those that exist.
    fn of(regs: impl IntoIterator<Item = u8>) -> RegSet {
        RegSet(
            regs.into_iter()
                .filter_map(Reg::new)
                .fold(0, |set, r| set | 1 << index(r)),
        )
    }

    pub fn contains(self, r: Reg) -> bool {
        self.0 & 1 << index(r) != 0
    }

    fn union(self, other: RegSet) -> RegSet {
        RegSet(self.0 | other.0)
    }

    fn without(self, other: RegSet) -> RegSet {
        RegSet(self.0 & !other.0)
    }

    /// Whether it holds any of `other`.
    fn contains_any(self, other: RegSet) -> bool {
        self.0 & other.0 != 0
    }
}

/// `r`'s number.
fn index(r: Reg) -> u8 {
    Reg::all().position(|s| s == r).expect("a register") as u8
}

impl FromIterator<Reg> for RegSet {
    fn from_iter<I: IntoIterator<Item = Reg>>(regs: I) -> RegSet {
        RegSet(regs.into_iter().fold(0, |set, r| set | 1 << index(r)))
    }
}

/// The registers compiled code passes arguments in (`Reg::arguments`).
fn arguments() -> RegSet {
    Reg::arguments().collect()
}

/// The registers an internal call may change (`Reg::changed_by_internal_call`).
fn changed_by_internal_call() -> RegSet {
    Reg::changed_by_internal_call().collect()
}

/// The registers instruction `idx` of `code`, whose calls are `calls`, reads, and those it writes
/// without reading. A call reads the arguments (`Reg::arguments`), or, to an internal function,
/// those `callee` says it reads; an internal or unknown one writes what an internal call may change
/// (`Reg::changed_by_internal_call`), which the interpreter forgets after it, a syscall r0. An
/// indirect call reads the register naming its target and the arguments, as its target, a function
/// compiled code takes the address of, is entered by the SBF calling convention, and writes what an
/// internal call does. An exit reads r0. An instruction not modelled reads
/// every register and writes none, so that nothing is forgotten before it.
fn read_written(
    code: &Code,
    calls: &Calls,
    callee: &dyn Fn(usize) -> RegSet,
    idx: usize,
) -> (RegSet, RegSet) {
    let i = &code.instrs[idx];
    let (dst, src) = (i.dst, i.src);
    let reg_form = i.opc & 0x08 != 0;
    let nothing = RegSet::default();
    match i.opc {
        OP_LDDW => (nothing, RegSet::of([dst])),
        OP_JA => (nothing, nothing),
        OP_EXIT | OP_RETURN => (RegSet::of([0]), nothing),
        OP_CALL => match calls.get(&idx) {
            Some(Call::Syscall { .. }) => (arguments(), RegSet::of([0])),
            Some(Call::Internal(t)) => (callee(*t), changed_by_internal_call()),
            _ => (arguments(), changed_by_internal_call()),
        },
        OP_CALLX => {
            let target = RegSet::of([src, i.imm as u8].into_iter().filter(|&n| n <= 10));
            (target.union(arguments()), changed_by_internal_call())
        }
        _ if !code.model_alu => (RegSet::ALL, nothing),
        opc if code.is_cond_jump(opc) => {
            let read = if reg_form { vec![dst, src] } else { vec![dst] };
            (RegSet::of(read), nothing)
        }
        opc if load_size(opc).is_some() => (RegSet::of([src]), RegSet::of([dst])),
        opc if store_size(opc).is_some() => match sbpf::stores_register(opc) {
            true => (RegSet::of([dst, src]), nothing),
            false => (RegSet::of([dst]), nothing),
        },
        // `mov`: the source only.
        opc if matches!(opc & 0x07, 0x04 | 0x07) && opc & 0xf0 == 0xb0 => {
            let read = if reg_form { vec![src] } else { vec![] };
            (RegSet::of(read), RegSet::of([dst]))
        }
        // Other arithmetic: the destination, and the source register where there is one; `neg` and
        // byte swaps have none.
        opc if matches!(opc & 0x07, 0x04 | 0x07) => {
            let unary = matches!(opc & 0xf0, 0x80 | 0xd0);
            let read = if reg_form && !unary {
                vec![dst, src]
            } else {
                vec![dst]
            };
            (RegSet::of(read), nothing)
        }
        _ => (RegSet::ALL, nothing),
    }
}

/// The registers live where each of `cfg`'s blocks is entered, by position: those some path from
/// there reads before writing, each internal call taken to read the arguments.
pub fn live_in(code: &Code, calls: &Calls, cfg: &Blocks) -> Vec<RegSet> {
    live_in_calling(code, calls, cfg, &|_| arguments())
}

/// The registers the function entered at `entry` of `code`, whose calls are `calls`, may read
/// before writing them, every call taken to return: as `live_in` has its entry block's, an
/// internal call reading what its callee does, worked out callee first and kept in `known`. A
/// callee whose own is being worked out, in a cycle of calls, is taken to read the arguments.
pub fn read_on_entry(
    code: &Code,
    calls: &Calls,
    entry: usize,
    known: &mut BTreeMap<usize, RegSet>,
) -> RegSet {
    fn walk(
        code: &Code,
        calls: &Calls,
        entry: usize,
        known: &mut BTreeMap<usize, RegSet>,
        open: &mut BTreeSet<usize>,
    ) -> RegSet {
        if let Some(&set) = known.get(&entry) {
            return set;
        }
        if !open.insert(entry) {
            return arguments();
        }
        let cfg = blocks::blocks(code, &Stops::default(), &|_| false, entry);
        let callees: BTreeSet<usize> = cfg
            .blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .filter_map(|i| match calls.get(i) {
                Some(Call::Internal(t)) => Some(*t),
                _ => None,
            })
            .collect();
        let reads: BTreeMap<usize, RegSet> = callees
            .into_iter()
            .map(|t| (t, walk(code, calls, t, known, open)))
            .collect();
        let callee = |t: usize| reads.get(&t).copied().unwrap_or_else(arguments);
        let set = live_in_calling(code, calls, &cfg, &callee)[0];
        open.remove(&entry);
        known.insert(entry, set);
        set
    }
    walk(code, calls, entry, known, &mut BTreeSet::new())
}

/// `live_in`, an internal call reading what `callee` says its callee does.
fn live_in_calling(
    code: &Code,
    calls: &Calls,
    cfg: &Blocks,
    callee: &dyn Fn(usize) -> RegSet,
) -> Vec<RegSet> {
    // Each block's own: what it reads before writing, and what it writes.
    let own: Vec<(RegSet, RegSet)> = cfg
        .blocks
        .iter()
        .map(|block| {
            block.instrs.iter().rev().fold(
                (RegSet::default(), RegSet::default()),
                |(read, written), &idx| {
                    let (r, w) = read_written(code, calls, callee, idx);
                    (read.without(w).union(r), written.union(w))
                },
            )
        })
        .collect();
    let mut live = vec![RegSet::default(); cfg.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..cfg.blocks.len()).rev() {
            let out = cfg.blocks[b]
                .succs
                .iter()
                .fold(RegSet::default(), |set, &n| set.union(live[n]));
            let (read, written) = own[b];
            let entering = read.union(out.without(written));
            if entering != live[b] {
                live[b] = entering;
                changed = true;
            }
        }
    }
    live
}

/// The registers whose value where each of `cfg`'s blocks is entered, by position, some path from
/// there tests before writing them: compares in a conditional jump, or returns in r0, which its
/// callers may tell its returns apart by (`effects::Returns`); or moves or computes into a register
/// that is then tested. The values a state's later branches decide on, which partition the
/// states (`interpret::state::States`), as trace partitioning keeps apart the paths a later test
/// tells apart (Mauborgne and Rival, "Trace Partitioning in Abstract Interpretation Based Static
/// Analyzers", ESOP 2005).
pub fn tested_in(code: &Code, calls: &Calls, cfg: &Blocks) -> Vec<RegSet> {
    let tested_before = |idx: usize, after: RegSet| -> RegSet {
        let i = &code.instrs[idx];
        let (dst, src) = (RegSet::of([i.dst]), RegSet::of([i.src]));
        let reg_form = i.opc & 0x08 != 0;
        match i.opc {
            OP_EXIT | OP_RETURN => RegSet::of([0]),
            OP_LDDW => after.without(dst),
            OP_JA => after,
            OP_CALL | OP_CALLX => match calls.get(&idx) {
                Some(Call::Syscall { .. }) => after.without(RegSet::of([0])),
                _ => after.without(changed_by_internal_call()),
            },
            _ if !code.model_alu => after,
            opc if code.is_cond_jump(opc) => match reg_form {
                true => after.union(dst).union(src),
                false => after.union(dst),
            },
            opc if load_size(opc).is_some() => after.without(dst),
            opc if store_size(opc).is_some() => after,
            // `mov`: what is tested of the destination is the source's.
            opc if matches!(opc & 0x07, 0x04 | 0x07) && opc & 0xf0 == 0xb0 => {
                let moved = after.without(dst);
                match (after.contains_any(dst), reg_form) {
                    (true, true) => moved.union(src),
                    _ => moved,
                }
            }
            // Other arithmetic: a destination tested after is tested before, and so is the source
            // register it is computed with.
            opc if matches!(opc & 0x07, 0x04 | 0x07) => {
                let unary = matches!(opc & 0xf0, 0x80 | 0xd0);
                match after.contains_any(dst) && reg_form && !unary {
                    true => after.union(src),
                    false => after,
                }
            }
            _ => after,
        }
    };
    let mut tested = vec![RegSet::default(); cfg.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..cfg.blocks.len()).rev() {
            let block = &cfg.blocks[b];
            let out = block
                .succs
                .iter()
                .fold(RegSet::default(), |set, &n| set.union(tested[n]));
            let entering = block
                .instrs
                .iter()
                .rev()
                .fold(out, |t, &idx| tested_before(idx, t));
            if entering != tested[b] {
                tested[b] = entering;
                changed = true;
            }
        }
    }
    tested
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        program::code::RelocCalls,
        sbpf::registers::*,
        semantics::classify_calls,
        testing::{call_to, exit, instr, mov},
    };

    #[test]
    fn a_register_moved_into_one_a_jump_tests_is_tested() {
        // 0: r1 = r2; 1: r1 += r4; 2: if r1 == 0 goto 4; 3: r3 = 1; 4: exit (r0).
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 2, 0, 0),
            instr(sbpf::OP_ADD64_REG, 1, 4, 0, 0),
            instr(0x15, 1, 0, 1, 0),
            mov(3, 1),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &crate::testing::runtime());
        let cfg = blocks::blocks(&code, &Stops::default(), &|_| false, 0);
        let tested = tested_in(&code, &calls, &cfg)[0];
        let regs: Vec<Reg> = Reg::all().filter(|&r| tested.contains(r)).collect();
        // r0, returned; r2, moved into r1, and r4, added to it; not r1, written first, nor r3.
        assert_eq!(regs, [R0, R2, R4]);
    }

    #[test]
    fn a_function_reads_on_entry_what_its_callees_read_before_it_writes_them() {
        // 0: r1 = r2; 1: r3 = 7; 2: call 4; 3: exit (r0); 4: r0 = r3; 5: r0 += r4; 6: exit.
        let prog = [
            instr(sbpf::OP_MOV64_REG, 1, 2, 0, 0),
            mov(3, 7),
            call_to(2, 4),
            exit(),
            instr(sbpf::OP_MOV64_REG, 0, 3, 0, 0),
            instr(sbpf::OP_ADD64_REG, 0, 4, 0, 0),
            exit(),
        ];
        let mut code = Code::decode(&prog.concat(), 0, 0);
        code.model_alu = true;
        let calls = classify_calls(&code, &RelocCalls::default(), &crate::testing::runtime());
        let mut known = BTreeMap::new();
        let read = read_on_entry(&code, &calls, 0, &mut known);
        let regs: Vec<Reg> = Reg::all().filter(|&r| read.contains(r)).collect();
        // r2, and r4, which the callee reads; not r3, written first, nor r1.
        assert_eq!(regs, [R2, R4]);
        assert_eq!(known[&4], RegSet::of([3, 4]));
    }
}
