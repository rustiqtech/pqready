//! Control flow: a function's basic blocks (`blocks`) and loops (`loops`), and the call graph
//! between functions, with which of them return (`callgraph`).

pub mod blocks;
pub mod callgraph;
pub mod loops;
