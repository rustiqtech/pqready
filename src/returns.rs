//! Calls that never return: to `abort` or `sol_panic_`, or to a function from whose entry no exit
//! can be reached past such calls. Execution does not go on after them, so the instruction that
//! follows is not reached through them: a function that ends in a panic is followed by another
//! function, not by more of itself.

use crate::sbpf::{self, Call, Calls, Code, Stops};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::collections::BTreeSet;

/// Syscalls that never return.
const NEVER_RETURN: [&str; 2] = ["abort", "sol_panic_"];

/// The call instructions in this code region that never return, given its function `entries`.
/// A function returns once an exit can be reached from its entry past calls known to return:
/// found by adding such functions until none is left, so a recursion that never reaches an exit
/// does not return. Indirect and unresolved calls are taken to return.
pub fn stops(code: &Code, calls: &Calls, entries: &BTreeSet<usize>) -> Stops {
    let mut returning: FxHashSet<usize> = FxHashSet::default();
    loop {
        let stops: Stops = calls
            .iter()
            .filter(|(_, call)| match call {
                Call::Syscall { name, .. } => NEVER_RETURN.contains(&name.as_str()),
                Call::Internal(t) => !returning.contains(t),
                _ => false,
            })
            .map(|(&idx, _)| idx)
            .collect();
        let found: Vec<usize> = entries
            .par_iter()
            .copied()
            .filter(|e| !returning.contains(e) && reaches_exit(code, &stops, *e))
            .collect();
        if found.is_empty() {
            return stops;
        }
        returning.extend(found);
    }
}

/// Whether an exit can be reached from `entry`, past calls not in `stops`.
fn reaches_exit(code: &Code, stops: &Stops, entry: usize) -> bool {
    let mut seen = FxHashSet::default();
    let (mut work, mut out) = (vec![entry], Vec::new());
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        if matches!(code.instrs[i].opc, sbpf::OP_EXIT | sbpf::OP_RETURN) {
            return true;
        }
        sbpf::successors(code, stops, i, &mut out);
        work.extend(&out);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbpf::{RelocCalls, classify_calls};
    use crate::syscalls::{hash_table, syscall_hash};

    fn instr(opc: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let [a, b] = off.to_le_bytes();
        let [c, d, e, f] = imm.to_le_bytes();
        [opc, src << 4, a, b, c, d, e, f]
    }
    /// Internal call from `slot` to `target`.
    fn call(slot: usize, target: usize) -> [u8; 8] {
        instr(sbpf::OP_CALL, 1, 0, target as i32 - slot as i32 - 1)
    }
    fn panic() -> [u8; 8] {
        instr(sbpf::OP_CALL, 0, 0, syscall_hash("sol_panic_") as i32)
    }
    fn exit() -> [u8; 8] {
        instr(sbpf::OP_EXIT, 0, 0, 0)
    }
    fn jeq(off: i16) -> [u8; 8] {
        instr(0x15, 0, off, 0)
    }

    /// The call slots in `prog` that never return, with functions entered at `entries`.
    fn stopping(prog: &[[u8; 8]], entries: &[usize]) -> BTreeSet<usize> {
        let code = Code::decode(&prog.concat(), 0, 0);
        let calls = classify_calls(&code, &RelocCalls::default(), &hash_table());
        let entries = entries.iter().copied().collect();
        stops(&code, &calls, &entries).into_iter().collect()
    }

    #[test]
    fn a_call_to_a_function_that_only_panics_does_not_return() {
        // 0: call 3; 1: call 5; 2: exit. 3: panic (never returns). 5: exit.
        let prog = [call(0, 3), call(1, 5), exit(), panic(), exit(), exit()];
        // The panic at 3 and the call to 3 stop; the call to 5 returns.
        assert_eq!(stopping(&prog, &[0, 3, 5]), [0, 3].into());
    }

    #[test]
    fn a_function_returns_if_some_path_exits() {
        // 0: call 2; 1: exit. 2: if r0 == 0 goto 4; 3: panic; 4: exit.
        let prog = [call(0, 2), exit(), jeq(1), panic(), exit()];
        assert_eq!(stopping(&prog, &[0, 2]), [3].into());
    }

    #[test]
    fn a_recursion_that_never_exits_does_not_return() {
        // 0: call 2; 1: exit. 2: r0 = 0; 3: call 2 (itself); 4: exit, reached only past the call.
        let prog = [call(0, 2), exit(), instr(0xb7, 0, 0, 0), call(3, 2), exit()];
        assert_eq!(stopping(&prog, &[0, 2]), [0, 3].into());
        // With a way out before the call, it returns.
        let prog = [call(0, 2), exit(), jeq(1), call(3, 2), exit()];
        assert!(stopping(&prog, &[0, 2]).is_empty());
    }
}
