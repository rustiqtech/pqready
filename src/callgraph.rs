//! The call graph between a code region's functions.

use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// Strongly connected components of a call graph, callees before their callers (Tarjan's order),
/// each with whether it calls itself (a cycle, even of one function).
pub fn components(
    nodes: &BTreeSet<usize>,
    callees: &FxHashMap<usize, Vec<usize>>,
) -> Vec<(Vec<usize>, bool)> {
    let mut index: FxHashMap<usize, (usize, usize)> = FxHashMap::default(); // (index, low link)
    let mut on_stack: FxHashMap<usize, bool> = FxHashMap::default();
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let no_callees = Vec::new();
    let callees_of = |v: usize| callees.get(&v).unwrap_or(&no_callees);
    for &root in nodes {
        if index.contains_key(&root) {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(root, 0)];
        let n = index.len();
        index.insert(root, (n, n));
        stack.push(root);
        on_stack.insert(root, true);
        while let Some((v, pos)) = work.last_mut() {
            let v = *v;
            if let Some(&w) = callees_of(v).get(*pos) {
                *pos += 1;
                if !index.contains_key(&w) {
                    let n = index.len();
                    index.insert(w, (n, n));
                    stack.push(w);
                    on_stack.insert(w, true);
                    work.push((w, 0));
                } else if on_stack.get(&w) == Some(&true) {
                    let wi = index[&w].0;
                    let e = index.get_mut(&v).unwrap();
                    e.1 = e.1.min(wi);
                }
                continue;
            }
            work.pop();
            let (vi, vl) = index[&v];
            if let Some(&(u, _)) = work.last() {
                let e = index.get_mut(&u).unwrap();
                e.1 = e.1.min(vl);
            }
            if vi == vl {
                let mut members = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack.insert(w, false);
                    members.push(w);
                    if w == v {
                        break;
                    }
                }
                let cyclic = members.len() > 1 || callees_of(v).contains(&v);
                members.sort_unstable();
                out.push((members, cyclic));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_come_callee_first() {
        // 0 -> 1 -> 2 -> 1 (a cycle), 0 -> 3, 3 -> 3 (calls itself), 4 alone.
        let callees: FxHashMap<usize, Vec<usize>> =
            [(0, vec![1, 3]), (1, vec![2]), (2, vec![1]), (3, vec![3])]
                .into_iter()
                .collect();
        let got = components(&(0..=4).collect(), &callees);
        assert_eq!(
            got,
            [
                (vec![1, 2], true),
                (vec![3], true),
                (vec![0], false),
                (vec![4], false),
            ]
        );
    }
}
