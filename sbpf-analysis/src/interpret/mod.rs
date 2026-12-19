//! The abstract interpreter: what each function's code does to its registers, its stack frame and
//! the memory its registers point to, followed over its control flow to a fixpoint, and across
//! calls through each callee's effects (`effects`).
//!
//! A function's state (`state`) holds a value for each register and known frame slot
//! (`domain::value`), what the memory it is given holds, run by run (`domain::runs`), and a zone
//! bounding the numbers identities name (`domain::zone`). An instruction transforms it, and each
//! edge out of a conditional jump refines it (`transfer`). Paths into a block are kept apart where
//! the block's later tests tell them apart, up to a ceiling (`partition`), and joined otherwise, or
//! widened where a backward edge enters (`joined`). `function` walks one
//! function to a fixpoint; `range` walks the functions of an executable range, callees first by
//! components of the call graph, each summarised as its effects for its callers, and what syscalls
//! do given (`semantics`). Rules see each state before each instruction through an observer, in
//! closed terms (`observe`). What each function's parameters hold on entry, from its callers, is
//! worked out last (`entry`).
//!
//! Soundness assumptions, stated rather than hidden:
//! - Functions that may be entered other than by a direct call (the entry point, exported symbols,
//!   functions whose address is taken) are roots: their parameters are unknown. If address-taken
//!   functions are missed, the constants resolved for their parameters may be incomplete; indirect
//!   calls (`program::code::Call::Indirect`) flag programs where that could matter.
//! - A register's constants at a call are known only if every path that reaches the call yields a
//!   constant (`range::Analysis::constants_at_call`).

pub mod entry;
pub mod function;
pub mod joined;
pub mod observer;
pub mod partition;
pub mod range;
pub mod state;
pub mod summaries;
#[cfg(test)]
mod tests;
pub mod transfer;
