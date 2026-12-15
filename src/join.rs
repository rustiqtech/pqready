//! Values from different paths merged into one: joined, or, where a cycle closes, widened so that
//! merging again and again ends.

/// How two paths' values become one.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Merge {
    /// The least upper bound: what either path may give. Independent of the order paths arrive in.
    Join,
    /// As `Join`, but a bound still moving outward is dropped. Where a cycle closes, a value can
    /// move a step on every pass (an address moved in a loop), and only this ends the passes.
    Widen,
}

/// Values that can be merged from different paths.
pub trait Join: Sized {
    /// Merge `other` into `self`, the value so far, as `how` says; whether `self` changed.
    fn merge_into(&mut self, other: &Self, how: Merge) -> bool;

    /// `self` and `other` merged as `how` says.
    fn merged(mut self, other: &Self, how: Merge) -> Self {
        self.merge_into(other, how);
        self
    }

    /// Whether `self` holds all `other` does: joining it in changes nothing.
    fn covers(&self, other: &Self) -> bool
    where
        Self: Clone,
    {
        !self.clone().merge_into(other, Merge::Join)
    }
}
