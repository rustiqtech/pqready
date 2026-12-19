//! The abstract domains of one function's state: what the interpreter knows of values and memory,
//! each on its own terms, over the numeric lattices (`lattice`).
//!
//! Pointer paths name memory behind pointers, one memory or one among many (`pointers`).
//! Identities name values (`symbolic`), and a zone bounds the numbers they name (`zone`). A
//! location holds a value: an identity, with the constants it may be, or else the numbers it may
//! be, read unsigned (`value`); where no one identity names it, the few it may be, a points-to set
//! where they are addresses (`alternatives`). The frame's known slots hold values (`frame`). Runs
//! say what memory reached from a register holds, and where it may have been written over with
//! what is not known (`runs`), and close, where the function returns, into memory named in its own
//! terms (`memory`) holding words as its callers read them (`store`). Closed forms are what rules
//! see of values and addresses (`closed`), and of what a call is given (`call`). What the domains
//! entail together, and what a comparison tells them, is asked and told in one place (`facts`).

pub mod alternatives;
pub mod call;
pub mod closed;
pub mod facts;
pub mod frame;
pub mod memory;
pub mod pointers;
pub mod runs;
pub mod store;
pub mod symbolic;
pub mod value;
pub mod zone;
