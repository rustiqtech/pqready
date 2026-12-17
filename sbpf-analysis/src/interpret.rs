//! The abstract interpreter: what each function's code does to its registers, its stack frame and
//! the memory its registers point to, followed over its control flow to a fixpoint, and across
//! calls through each callee's effects (`effects`).
//!
//! A function's state (`state`) holds a value for each register and known frame slot
//! (`domain::value`), what the memory it is given holds, run by run (`domain::runs`), and a zone
//! bounding the numbers identities name (`domain::zone`). An instruction transforms it, and each
//! edge out of a conditional jump refines it (`transfer`). Paths into a block are kept apart while
//! few, and joined beyond, or widened where a backward edge enters (`joined`). `function` walks one
//! function to a fixpoint; `range` walks the functions of an executable range, callees first by
//! components of the call graph, each summarised as its effects for its callers. What rules read of
//! the result is recorded per instruction, in closed terms (`snapshot`).
//!
//! Soundness assumptions, stated rather than hidden:
//! - Functions that may be entered other than by a direct call (the entry point, exported symbols,
//!   functions whose address is taken) are roots: their parameters are unknown. If address-taken
//!   functions are missed, their selector sets may be incomplete; `indirect_calls` flags programs
//!   where that could matter.
//! - A selector is reported as known only if every path that reaches the syscall yields a
//!   constant; otherwise the site counts as unknown.

pub mod function;
pub mod joined;
pub mod range;
pub mod snapshot;
pub mod state;
#[cfg(test)]
mod tests;
pub mod transfer;
