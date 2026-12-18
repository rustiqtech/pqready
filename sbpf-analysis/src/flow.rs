//! Control flow: a function's basic blocks (`blocks`), loops (`loops`) and the registers live where
//! each block is entered (`liveness`), and the call graph between functions, with which of them
//! return (`callgraph`).

pub mod blocks;
pub mod callgraph;
pub mod liveness;
pub mod loops;
