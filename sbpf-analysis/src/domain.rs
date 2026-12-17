//! The abstract domains: what the interpreter knows of values and memory, each on its own terms.
//!
//! Offsets and pointer paths name memory (`offset`, `pointers`). Identities name values
//! (`symbolic`), and a zone bounds the numbers they name (`zone`). A location holds a value: an
//! identity, with the constants it may be (`value`, `const_set`), or else the numbers it may be,
//! read unsigned (`wrapped`). Runs say what memory reached from a register holds (`runs`). Closed
//! forms are what rules see of values and addresses (`closed`). Values from different paths are
//! joined, or widened where a cycle closes (`join`). What the domains entail together, and what a
//! comparison tells them, is asked and told in one place (`facts`).

pub mod closed;
pub mod const_set;
pub mod facts;
pub mod join;
pub mod offset;
pub mod pointers;
pub mod runs;
pub mod symbolic;
pub mod value;
pub mod wrapped;
pub mod zone;
