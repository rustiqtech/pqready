//! Loops in a function's control flow: natural loops, found from dominators.

use crate::flow::blocks::Blocks;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};

/// The natural loops of a function, from its basic blocks (`cfg`): each loop's header and body, as
/// instructions. Backward edges to one header form one loop. A cycle that can be entered at more
/// than one point (irreducible control flow) has no header and is not a loop here.
///
/// Worked out over blocks rather than instructions, as it comes to the same: a header is where a
/// block starts, as an instruction with one predecessor cannot dominate it, and a body holds whole
/// blocks, each instruction in it reaching the backward edge through the rest of its block.
pub fn natural_loops(cfg: &Blocks) -> BTreeMap<usize, BTreeSet<usize>> {
    let blocks = &cfg.blocks;
    // The blocks are in reverse postorder already.
    let order: Vec<usize> = (0..blocks.len()).collect();
    let mut preds: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (b, block) in blocks.iter().enumerate() {
        for &n in &block.succs {
            preds.entry(n).or_default().push(b);
        }
    }
    let idom = immediate_dominators(&order, &preds);
    let dominates = |h: usize, mut n: usize| loop {
        if n == h {
            return true;
        }
        match idom.get(&n) {
            Some(&up) if up != n => n = up,
            _ => return false,
        }
    };

    // By header block, the blocks of the body.
    let mut loops: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for n in order {
        for &h in blocks[n].succs.iter().filter(|&&h| dominates(h, n)) {
            // The body: the header, and everything that reaches the backward edge without
            // passing through the header.
            let body = loops.entry(h).or_insert_with(|| BTreeSet::from([h]));
            let mut work = vec![n];
            while let Some(m) = work.pop() {
                if body.insert(m) {
                    work.extend(preds.get(&m).into_iter().flatten().copied());
                }
            }
        }
    }
    let instrs = |b: &usize| blocks[*b].instrs.iter().copied();
    loops
        .into_iter()
        .map(|(h, body)| (blocks[h].instrs[0], body.iter().flat_map(instrs).collect()))
        .collect()
}

/// Nodes (instructions, or blocks by leading instruction) reachable from `entry`, each after all
/// its predecessors except along backward edges.
pub fn reverse_postorder(entry: usize, succs: &FxHashMap<usize, Vec<usize>>) -> Vec<usize> {
    let mut post = Vec::new();
    let mut seen = FxHashSet::from_iter([entry]);
    let mut stack = vec![(entry, 0usize)];
    while let Some(&(n, i)) = stack.last() {
        match succs.get(&n).and_then(|s| s.get(i)) {
            Some(&m) => {
                if let Some(top) = stack.last_mut() {
                    top.1 += 1;
                }
                if seen.insert(m) {
                    stack.push((m, 0));
                }
            }
            None => {
                post.push(n);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// Each node's immediate dominator, the entry being its own: Cooper, Harvey and Kennedy,
/// "A Simple, Fast Dominance Algorithm" (2001).
fn immediate_dominators(
    order: &[usize],
    preds: &FxHashMap<usize, Vec<usize>>,
) -> FxHashMap<usize, usize> {
    let rank: FxHashMap<usize, usize> = order.iter().enumerate().map(|(r, &n)| (n, r)).collect();
    let mut idom: FxHashMap<usize, usize> = [(order[0], order[0])].into_iter().collect();
    let intersect = |idom: &FxHashMap<usize, usize>, mut a: usize, mut b: usize| {
        while a != b {
            while rank[&a] > rank[&b] {
                a = idom[&a];
            }
            while rank[&b] > rank[&a] {
                b = idom[&b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &n in &order[1..] {
            let mut done = preds
                .get(&n)
                .into_iter()
                .flatten()
                .copied()
                .filter(|p| idom.contains_key(p));
            let Some(first) = done.next() else { continue };
            let new = done.fold(first, |d, p| intersect(&idom, p, d));
            if idom.get(&n) != Some(&new) {
                idom.insert(n, new);
                changed = true;
            }
        }
    }
    idom
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        flow::blocks,
        program::code::{Code, Stops},
        sbpf,
    };

    fn instr(opc: u8, dst: u8, off: i16, imm: i32) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = opc;
        b[1] = dst & 0x0f;
        b[2..4].copy_from_slice(&off.to_le_bytes());
        b[4..8].copy_from_slice(&imm.to_le_bytes());
        b
    }

    const JEQ: u8 = 0x15;
    const JNE: u8 = 0x55;

    fn loops_of(prog: &[[u8; 8]]) -> BTreeMap<usize, BTreeSet<usize>> {
        let code = Code::decode(&prog.concat(), 0, 0);
        natural_loops(&blocks::blocks(&code, &Stops::default(), &|_| false, 0))
    }

    fn body(idxs: &[usize]) -> BTreeSet<usize> {
        idxs.iter().copied().collect()
    }

    #[test]
    fn nested_loops() {
        let loops = loops_of(&[
            instr(sbpf::OP_MOV64_IMM, 1, 0, 0), // 0
            instr(sbpf::OP_MOV64_IMM, 2, 0, 0), // 1: outer loop
            instr(sbpf::OP_ADD64_IMM, 2, 0, 1), // 2: inner loop
            instr(JNE, 2, -2, 8),               // 3: if r2 != 8 goto 2
            instr(sbpf::OP_ADD64_IMM, 1, 0, 1), // 4
            instr(JNE, 1, -5, 4),               // 5: if r1 != 4 goto 1
            instr(sbpf::OP_EXIT, 0, 0, 0),      // 6
        ]);
        assert_eq!(
            loops,
            [(1, body(&[1, 2, 3, 4, 5])), (2, body(&[2, 3]))].into()
        );
    }

    #[test]
    fn backward_edges_to_one_header_are_one_loop() {
        let loops = loops_of(&[
            instr(sbpf::OP_MOV64_IMM, 1, 0, 0), // 0
            instr(sbpf::OP_ADD64_IMM, 1, 0, 1), // 1: loop
            instr(JEQ, 1, -2, 2),               // 2: if r1 == 2 goto 1 (`continue`)
            instr(JNE, 1, -3, 4),               // 3: if r1 != 4 goto 1
            instr(sbpf::OP_EXIT, 0, 0, 0),      // 4
        ]);
        assert_eq!(loops, [(1, body(&[1, 2, 3]))].into());
    }

    /// The layout clang gave tests/fixtures/chain.c: the inner loop sits after the outer loop's
    /// backward jump, and leaves through a backward jump into the middle of the outer loop.
    #[test]
    fn inner_loop_placed_after_the_outer_one() {
        let loops = loops_of(&[
            instr(sbpf::OP_MOV64_IMM, 1, 0, 0), // 0
            instr(sbpf::OP_ADD64_IMM, 1, 0, 1), // 1: outer loop
            instr(JNE, 1, 4, 3),                // 2: if r1 != 3 goto 7
            instr(sbpf::OP_MOV64_IMM, 2, 0, 0), // 3
            instr(JNE, 1, -4, 8),               // 4: if r1 != 8 goto 1
            instr(sbpf::OP_EXIT, 0, 0, 0),      // 5
            instr(sbpf::OP_EXIT, 0, 0, 0),      // 6: never reached
            instr(sbpf::OP_ADD64_IMM, 2, 0, 1), // 7: inner loop
            instr(JNE, 2, -2, 5),               // 8: if r2 != 5 goto 7
            instr(sbpf::OP_JA, 0, -7, 0),       // 9: goto 3, back into the outer loop: no loop
        ]);
        assert_eq!(
            loops,
            [(1, body(&[1, 2, 3, 4, 7, 8, 9])), (7, body(&[7, 8]))].into()
        );
    }

    #[test]
    fn a_cycle_with_two_entries_is_not_a_loop() {
        let loops = loops_of(&[
            instr(JEQ, 1, 1, 0),                // 0: if r1 == 0 goto 2
            instr(sbpf::OP_ADD64_IMM, 2, 0, 1), // 1: cycle entered here...
            instr(sbpf::OP_ADD64_IMM, 2, 0, 2), // 2: ...or here
            instr(JNE, 2, -3, 9),               // 3: if r2 != 9 goto 1
            instr(sbpf::OP_EXIT, 0, 0, 0),      // 4
        ]);
        assert!(loops.is_empty());
    }

    #[test]
    fn a_jump_to_itself_is_a_loop() {
        let loops = loops_of(&[
            instr(JNE, 1, -1, 0),          // 0: if r1 != 0 goto 0
            instr(sbpf::OP_EXIT, 0, 0, 0), // 1
        ]);
        assert_eq!(loops, [(0, body(&[0]))].into());
    }
}
