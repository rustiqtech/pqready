//! What the analysis may assume of the machine and the language beyond what the VM checks, each a
//! hypothesis the analysis is told to take (`semantics::Semantics`): how an address moves
//! (`addressing`), and the program's allocator (`allocator`), which the analysis proves of each
//! program before it stands (`analysis::allocator`).

pub mod addressing;
pub mod allocator;
