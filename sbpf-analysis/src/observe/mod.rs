//! Ready-made observers of the analysis (`interpret::observer`): what this crate's clients read of a
//! program as it is analysed (`snapshots`), and what memory holds at an observed call (`memory`).

pub mod memory;
pub mod snapshots;
