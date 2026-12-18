//! Lattices of numbers, knowing nothing of SBPF: unsigned bounds on a number, wrapping as machine
//! arithmetic does (`wrapped`); a small set of constants (`const_set`); an offset past a base, with
//! optional bounds (`offset`); and how values from different paths are joined, or widened where a
//! cycle closes (`join`).

pub mod const_set;
pub mod join;
pub mod offset;
pub mod wrapped;
