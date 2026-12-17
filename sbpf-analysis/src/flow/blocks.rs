//! The basic blocks of one function: runs of instructions entered only at the first and left only
//! after the last, in reverse postorder, so that a block comes after all its predecessors except
//! along backward edges.

use crate::{
    flow::loops,
    sbpf::{self, Code, Stops},
};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// One basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Its instructions, in execution order.
    pub instrs: Vec<usize>,
    /// Its successors, by position.
    pub succs: Vec<usize>,
    /// Whether a backward edge enters it: one from itself or a block after it. Every cycle has one,
    /// the edge that closes it.
    pub entered_backward: bool,
}

/// One function's basic blocks.
pub struct Blocks {
    /// The blocks by position, in reverse postorder: the entry's first.
    pub blocks: Vec<Block>,
    /// The instructions reached from the entry.
    pub reached: BTreeSet<usize>,
}

/// The basic blocks of the function entered at `entry`, execution not going on after the calls in
/// `stops`. An instruction starts a block if it is the entry, if it has more or fewer than one
/// predecessor, or if its one predecessor has more than one successor or is `branching`: a call
/// after which execution goes on in more than one state, as after a jump.
pub fn blocks(
    code: &Code,
    stops: &Stops,
    branching: &dyn Fn(usize) -> bool,
    entry: usize,
) -> Blocks {
    let mut succs: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut preds: FxHashMap<usize, u32> = FxHashMap::default();
    let mut work = vec![entry];
    let mut out = Vec::new();
    while let Some(i) = work.pop() {
        if succs.contains_key(&i) {
            continue;
        }
        sbpf::successors(code, stops, i, &mut out);
        for &n in &out {
            *preds.entry(n).or_default() += 1;
            work.push(n);
        }
        succs.insert(i, out.clone());
    }
    let starts = |n: usize| n == entry || preds.get(&n) != Some(&1);
    let mut leaders: BTreeSet<usize> = succs.keys().copied().filter(|&n| starts(n)).collect();
    for (_, s) in succs.iter().filter(|&(&i, s)| s.len() > 1 || branching(i)) {
        leaders.extend(s);
    }

    // Each block runs from its leader along single successors until the next leader.
    let mut runs: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for &l in &leaders {
        let mut run = vec![l];
        while let [n] = succs[run.last().unwrap()][..]
            && !leaders.contains(&n)
        {
            run.push(n);
        }
        runs.insert(l, run);
    }
    let next = |l: usize| -> Vec<usize> {
        let mut s = succs[runs[&l].last().unwrap()].clone();
        s.dedup();
        s
    };
    let by_leader: FxHashMap<usize, Vec<usize>> = leaders.iter().map(|&l| (l, next(l))).collect();
    let order = loops::reverse_postorder(entry, &by_leader);
    let position: FxHashMap<usize, usize> =
        order.iter().enumerate().map(|(p, &l)| (l, p)).collect();
    let mut blocks: Vec<Block> = order
        .iter()
        .map(|l| Block {
            instrs: runs.remove(l).unwrap(),
            succs: by_leader[l].iter().map(|n| position[n]).collect(),
            entered_backward: false,
        })
        .collect();
    // A backward edge goes to the block itself or one before it.
    let backward: Vec<usize> = blocks
        .iter()
        .enumerate()
        .flat_map(|(b, k)| k.succs.iter().copied().filter(move |&n| n <= b))
        .collect();
    for n in backward {
        blocks[n].entered_backward = true;
    }
    Blocks {
        blocks,
        reached: succs.into_keys().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbpf::{Code, Stops};

    /// Instructions from 8-byte encodings: opcode, registers, offset.
    fn code(instrs: &[(u8, i16)]) -> Code {
        let text: Vec<u8> = instrs
            .iter()
            .flat_map(|&(opc, off)| {
                let [a, b] = off.to_le_bytes();
                [opc, 0, a, b, 0, 0, 0, 0]
            })
            .collect();
        Code::decode(&text, 0, 0)
    }

    /// The blocks of `code`'s function at `entry`, every call returning.
    fn blocks_of(code: &Code, entry: usize) -> Blocks {
        blocks(code, &Stops::default(), &|_| false, entry)
    }

    /// Each block's instructions, by position.
    fn instrs(b: &Blocks) -> Vec<&[usize]> {
        b.blocks.iter().map(|k| &k.instrs[..]).collect()
    }

    /// Whether a backward edge enters each block, by position.
    fn entered_backward(b: &Blocks) -> Vec<bool> {
        b.blocks.iter().map(|k| k.entered_backward).collect()
    }

    const MOV: u8 = 0xb7;
    const JA: u8 = 0x05;
    const JEQ: u8 = 0x15;
    const EXIT: u8 = 0x95;

    #[test]
    fn a_branch_and_a_loop_split_blocks_in_reverse_postorder() {
        // 0 mov; 1 jeq +2 → 4; 2 mov; 3 ja -4 → 0; 4 exit.
        let b = blocks_of(
            &code(&[(MOV, 0), (JEQ, 2), (MOV, 0), (JA, -4), (EXIT, 0)]),
            0,
        );
        assert_eq!(b.reached, (0..5).collect());
        // The loop header 0..=1 first, then either branch; the back edge is the only edge to an
        // earlier block.
        assert_eq!(instrs(&b)[0], [0, 1]);
        let mut rest = instrs(&b)[1..].to_vec();
        rest.sort();
        assert_eq!(rest, [vec![2, 3], vec![4]]);
        let at = |first: usize| b.blocks.iter().position(|k| k.instrs[0] == first).unwrap();
        assert_eq!(
            b.blocks[0].succs.iter().copied().collect::<BTreeSet<_>>(),
            [at(2), at(4)].into()
        );
        assert_eq!(b.blocks[at(2)].succs, [0]);
        assert!(b.blocks[at(4)].succs.is_empty());
        // Only the loop header is entered by a backward edge.
        assert_eq!(entered_backward(&b), [true, false, false]);
    }

    #[test]
    fn a_block_jumping_to_itself_is_entered_backward() {
        // 0 mov; 1 jeq -1 → 1; 2 exit.
        let b = blocks_of(&code(&[(MOV, 0), (JEQ, -1), (EXIT, 0)]), 0);
        assert_eq!(instrs(&b), [vec![0], vec![1], vec![2]]);
        assert_eq!(entered_backward(&b), [false, true, false]);
    }

    #[test]
    fn a_jump_to_an_instruction_with_one_predecessor_continues_the_block() {
        // 0 ja +1 → 2; 1 exit (not reached); 2 exit.
        let b = blocks_of(&code(&[(JA, 1), (EXIT, 0), (EXIT, 0)]), 0);
        assert_eq!(instrs(&b), [vec![0, 2]]);
        assert_eq!(b.reached, [0, 2].into());
    }

    #[test]
    fn a_jump_to_the_next_instruction_starts_a_block_there() {
        // 0 jeq +0 → 1, twice; 1 exit: one successor block, listed once.
        let b = blocks_of(&code(&[(JEQ, 0), (EXIT, 0)]), 0);
        assert_eq!(instrs(&b), [vec![0], vec![1]]);
        let succs: Vec<&[usize]> = b.blocks.iter().map(|k| &k.succs[..]).collect();
        assert_eq!(succs, [&[1][..], &[]]);
    }
}
