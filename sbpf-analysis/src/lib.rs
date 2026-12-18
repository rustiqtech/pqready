//! Abstract interpretation of Solana SBPF programs: what each function does with the registers,
//! its stack frame and the memory its registers point to, summarised for its callers as its
//! effects, and shown to rules as it goes.
//!
//! The layers, each built only on those before it (`LAYERS`, which a test holds the code to):
//!
//! - `lattice`: lattices of numbers, knowing nothing of SBPF;
//! - `sbpf`: the instruction set, the registers, the VM's memory map, syscall hashes;
//! - `program`: the program as the loader lays it out: its code decoded, data, imports, roots;
//! - `flow`: control flow: basic blocks, loops, liveness and the call graph;
//! - `model`: what the analysis may assume beyond what the VM checks: how addresses move, the
//!   program's allocator;
//! - `domain`: the abstract domains of a function's state: what is known of values and memory;
//! - `effects`: what a function does, as its callers see it;
//! - `semantics`: the runtime's syscalls and what they do, its heap, and the hypotheses taken,
//!   given to the analysis: the crate knows no runtime's values, only the shapes they take;
//! - `interpret`: the abstract interpreter, function by function, callees first, and the hook
//!   through which rules see each state;
//! - `observe`: ready-made observers, recording what rules read;
//! - `analysis`: a range analysed as a program is, its hypotheses discharged.
//!
//! Rules built on the crate analyse a range (`analysis::analyze_range`) with an observer of their
//! own, or the ready-made one (`observe::snapshots`), and read what it records, with the
//! functions' effects.

pub mod analysis;
pub mod domain;
pub mod effects;
pub mod flow;
pub mod interpret;
pub mod lattice;
pub mod model;
pub mod observe;
pub mod program;
pub mod sbpf;
pub mod semantics;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

/// The top-level modules, each using only those before it: a module needed by two others lives
/// below both, so that nothing is written twice for want of reaching up. Tests and `testing`, which
/// use the crate as its clients do, are outside it.
pub const LAYERS: [&str; 11] = [
    "lattice",
    "sbpf",
    "program",
    "flow",
    "model",
    "domain",
    "effects",
    "semantics",
    "interpret",
    "observe",
    "analysis",
];

#[cfg(test)]
mod tests {
    use super::LAYERS;
    use std::path::Path;

    /// The top-level modules the code of file `src` uses through `crate::`: in `use crate::` trees
    /// and paths written out, but in comments, tests (`mod tests` and what follows it), and
    /// `#[cfg(test)]` imports.
    fn used(src: &str) -> Vec<String> {
        let code = src.split("#[cfg(test)]\nmod tests").next().unwrap_or(src);
        let mut lines = Vec::new();
        let mut test_only = false;
        for line in code.lines() {
            let line = line.split("//").next().unwrap_or("");
            if line.trim() == "#[cfg(test)]" {
                test_only = true;
                continue;
            }
            if test_only {
                test_only = !line.contains(';');
                continue;
            }
            lines.push(line);
        }
        let code = lines.join("\n");
        let mut found = Vec::new();
        for (at, _) in code.match_indices("crate::") {
            let rest = &code[at + "crate::".len()..];
            match rest.strip_prefix('{') {
                // A use tree: its names at the first depth.
                Some(tree) => {
                    let (mut depth, mut name) = (0, String::new());
                    for c in tree.chars() {
                        match c {
                            '{' => depth += 1,
                            '}' if depth == 0 => break,
                            '}' => depth -= 1,
                            ',' if depth == 0 => found.push(std::mem::take(&mut name)),
                            _ if depth == 0 => name.push(c),
                            _ => {}
                        }
                    }
                    found.push(name);
                }
                None => found.push(rest.to_string()),
            }
        }
        found
            .iter()
            .filter_map(|n| {
                let n = n.trim_start();
                let end = n.find(|c: char| !c.is_alphanumeric() && c != '_')?;
                (end > 0).then(|| n[..end].to_string())
            })
            .collect()
    }

    /// Every `.rs` file under `dir`, but tests' own.
    fn sources(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("a module directory") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                sources(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs")
                && path.file_name().is_some_and(|n| n != "tests.rs")
            {
                out.push(path);
            }
        }
    }

    #[test]
    fn each_layer_uses_only_those_before_it() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut backward = Vec::new();
        for (i, layer) in LAYERS.iter().enumerate() {
            let mut files = Vec::new();
            sources(&src.join(layer), &mut files);
            for file in files {
                let text = std::fs::read_to_string(&file).expect("a source file");
                for used in used(&text) {
                    let at = LAYERS.iter().position(|l| *l == used);
                    if at.is_some_and(|j| j >= i) && used != *layer {
                        backward.push(format!("{} uses {used}", file.display()));
                    }
                }
            }
        }
        backward.sort();
        backward.dedup();
        assert!(backward.is_empty(), "{}", backward.join("\n"));
    }

    #[test]
    fn no_runtime_is_built_into_the_crate() {
        // A runtime's syscalls are given (`semantics::Semantics`), so no code but tests names one
        // of Solana's: those start `sol_`.
        let mut files = Vec::new();
        sources(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        let named: Vec<String> = files
            .iter()
            .filter(|file| {
                let text = std::fs::read_to_string(file).expect("a source file");
                let code = text.split("#[cfg(test)]\nmod tests").next().unwrap_or("");
                code.contains("\"sol_")
            })
            .map(|file| file.display().to_string())
            .collect();
        assert!(named.is_empty(), "{}", named.join("\n"));
    }
}
