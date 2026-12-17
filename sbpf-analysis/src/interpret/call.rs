//! What a call is given (`RawCall`): the registers, closed, and the calling function's frame,
//! closed slot by slot as it is read.

use crate::{
    domain::{
        closed::{Place, Val},
        zone::Zone,
    },
    interpret::state::{Frame, Slot},
    sbpf::registers::{Reg, Regs},
};

/// What a call is given on one set of paths, before resolving parameters, so that `Val::Entry(r)`
/// ("this function's own r on entry") stays visible: what effects are translated through.
///
/// The frame is kept as the calling state holds it, with the zone its values are closed in, both
/// shared with the state: a call is recorded at no cost in the slots its caller knows, as a frame
/// copied at every call would grow with the function's calls times its frame, and a slot is closed
/// when it is read (`slot`).
#[derive(Debug, Clone, Default)]
pub struct RawCall {
    /// The registers.
    pub regs: Regs<Val>,
    frame: Frame,
    zone: Zone,
}

impl RawCall {
    /// A call given `regs`, the caller's frame being `frame`, its values closed in `zone`.
    pub(crate) fn of(regs: Regs<Val>, frame: Frame, zone: Zone) -> RawCall {
        RawCall { regs, frame, zone }
    }

    /// What the 8-byte stack slot at `place` holds, if known.
    pub fn slot(&self, place: Place) -> Option<Val> {
        let slot = Slot {
            offset: place.frame_at()?,
            width: 8,
        };
        self.frame.get(&slot).map(|v| v.closed(&self.zone))
    }

    /// The known 8-byte slots of the calling function's frame, wherever the callee reads them:
    /// each one's frame offset and value, by offset.
    pub fn slots(&self) -> impl Iterator<Item = (i64, Val)> + '_ {
        self.frame
            .iter()
            .filter(|(k, _)| k.width == 8)
            .map(|(k, v)| (k.offset, v.closed(&self.zone)))
    }

    /// A call given `regs` and the 8-byte slots `slots` (frame offset, value), for tests that make
    /// up what calls are given. Each value is one whose closed form it is (`Value::closing_to`).
    #[cfg(any(test, feature = "testing"))]
    pub fn with_slots(regs: Regs<Val>, slots: impl IntoIterator<Item = (i64, Val)>) -> RawCall {
        use crate::domain::value::Value;
        use std::sync::Arc;
        let frame = slots
            .into_iter()
            .map(|(offset, v)| (Slot { offset, width: 8 }, Arc::new(Value::closing_to(&v))))
            .collect();
        RawCall::of(regs, frame, Zone::default())
    }
}

/// Equal where the registers and the closed slots are, as two states may hold different values
/// closing to one: the same call on two sets of paths is kept once (`push_new`).
impl PartialEq for RawCall {
    fn eq(&self, other: &RawCall) -> bool {
        let shared = self.frame.ptr_eq(&other.frame) && self.zone.same(&other.zone);
        self.regs == other.regs && (shared || self.slots().eq(other.slots()))
    }
}

impl Eq for RawCall {}

/// The value register `r` is given.
impl std::ops::Index<Reg> for RawCall {
    type Output = Val;

    fn index(&self, r: Reg) -> &Val {
        &self.regs[r]
    }
}
