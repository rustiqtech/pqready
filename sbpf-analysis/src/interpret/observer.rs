//! What rules see of the analysis as it goes: a hook (`Observer`), called before each instruction
//! of a function once for each state reaching it, with a read-only view of that state in closed
//! terms (`StateView`). Ready-made observers are `observe`'s.
//!
//! A view shows only closed forms (`domain::closed`), so an observer depends on none of the
//! interpreter's internals. What it records is in terms of the function's own parameters, which
//! `interpret::entry` resolves through every caller once the analysis is done. An observer sees a
//! function once for each time it is analysed: once, or once a round for the functions of a cycle
//! of the call graph; what it records the last time is kept (`interpret::range::Analysis`).

use crate::{
    domain::{
        call::RawCall,
        closed::{Slots, Val},
        value::Value,
    },
    interpret::state::State,
    sbpf::registers::{R10, Reg, Regs},
};

/// A rule's hook into the analysis of one function.
pub trait Observer: Send {
    /// What it records of one function.
    type Facts: Send;

    /// Instruction `idx` is about to execute in `state`.
    fn before(&mut self, idx: usize, state: &StateView<'_>);

    /// What it recorded.
    fn finish(self) -> Self::Facts;
}

/// Two observers of one function, each shown every state, each recording its own.
impl<A: Observer, B: Observer> Observer for (A, B) {
    type Facts = (A::Facts, B::Facts);

    fn before(&mut self, idx: usize, state: &StateView<'_>) {
        self.0.before(idx, state);
        self.1.before(idx, state);
    }

    fn finish(self) -> Self::Facts {
        (self.0.finish(), self.1.finish())
    }
}

/// One state of a function before an instruction, in closed terms (`Value::closed`).
pub struct StateView<'a> {
    state: &'a State,
}

impl<'a> StateView<'a> {
    pub(crate) fn of(state: &'a State) -> StateView<'a> {
        StateView { state }
    }

    /// The state itself, for observers within the crate that ask it for facts (`analysis::allocator::proof`).
    pub(crate) fn state(&self) -> &'a State {
        self.state
    }

    /// The value register `r` holds.
    pub fn reg(&self, r: Reg) -> Val {
        self.state.regs[r].closed(&self.state.zone)
    }

    /// The value register `r` holds, plus `k`: where it points, `k` bytes on.
    pub fn reg_plus(&self, r: Reg, k: i64) -> Val {
        self.state.regs[r].plus(k).closed(&self.state.zone)
    }

    /// Each value register `r` may be, where it is not known which but is one of few
    /// (`Value::alts`): each address or value loaded it may be, and the numbers it may be else.
    pub fn alternatives(&self, r: Reg) -> Option<Vec<Val>> {
        let alts = self.state.regs[r].alts.as_ref()?;
        let zone = &self.state.zone;
        let idents = alts.idents().iter().map(|&i| Value::of(i).closed(zone));
        let numbers = alts.numbers.map(Val::Within);
        Some(idents.chain(numbers).collect())
    }

    /// The known 8-byte slots of the function's own frame.
    pub fn slots(&self) -> Slots {
        self.state
            .frame
            .iter()
            .filter(|(k, _)| k.width == 8)
            .map(|(k, v)| (k.offset, v.closed(&self.state.zone)))
            .collect()
    }

    /// What a call here is given. r10 is not passed: the callee gets a frame of its own. The whole
    /// frame is kept, shared with this state: what the callee reads through the addresses it is
    /// given is not known until its effects are.
    pub fn call(&self) -> RawCall {
        let mut regs = Regs::default();
        for r in Reg::all() {
            regs[r] = self.reg(r);
        }
        let (frame, zone) = (self.state.frame.clone(), self.state.zone.clone());
        RawCall::of(regs.with(R10, Val::Unknown), frame, zone)
    }
}
