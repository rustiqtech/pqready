//! A function's own stack frame as the state holds it: the values of its known slots (`Frame`),
//! each slot the bytes a load or store of 1, 2, 4 or 8 bytes names (`Slot`).

use crate::domain::value::Value;
use imbl::OrdMap;
use std::sync::Arc;

/// Bytes of a function's own stack frame, from frame offset `offset`, as a load or store of `width`
/// bytes (1, 2, 4 or 8) names them: what a frame slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Slot {
    pub(crate) offset: i64,
    pub(crate) width: u8,
}

/// What the known slots of a function's own frame hold, none overlapping another. Each value is
/// shared, between the states holding it and the calls given it (`RawCall`): a state is a slot
/// write away from the one before it, and a map of values held in place would copy as many of
/// its neighbours with each write as a node holds.
pub(crate) type Frame = OrdMap<Slot, Arc<Value>>;
