//! Selectors: for sol_curve_* and sol_alt_bn128_*, register r1 holds a selector (curve ID or
//! operation), which tells what a call computes (`syscalls::Syscall::r1_meaning`). A call site's
//! selectors are the constants r1 holds on every path into the call, following values through
//! non-inlined wrapper functions to their direct callers (`Analysis::constants_at_call`). Where
//! any path yields a non-constant value, the site's selector is unknown.

use crate::rules::syscalls::by_name;
use sbpf_analysis::{domain::const_set::ConstSet, interpret::range::Analysis, sbpf::registers::R1};

/// Whether a call to the syscall `name` is given a selector.
pub fn takes_selector(name: &str) -> bool {
    by_name(name).is_some_and(|s| !s.r1_meaning.is_empty())
}

/// The selectors the call at `site` is given; None where unknown.
pub fn selectors_at<F>(analysis: &Analysis<F>, site: usize) -> Option<ConstSet> {
    analysis.constants_at_call(site, R1)
}
