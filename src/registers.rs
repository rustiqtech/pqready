//! Register files: one value per register, r0 to r10, indexed by register rather than by position.

use std::{
    fmt,
    ops::{Index, IndexMut},
};

/// Registers r0 to r10.
pub const COUNT: usize = 11;

/// An sBPF register: `R0` to `R10`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Reg(u8);

pub const R0: Reg = Reg(0);
pub const R1: Reg = Reg(1);
pub const R2: Reg = Reg(2);
pub const R3: Reg = Reg(3);
pub const R4: Reg = Reg(4);
pub const R5: Reg = Reg(5);
pub const R6: Reg = Reg(6);
pub const R7: Reg = Reg(7);
pub const R8: Reg = Reg(8);
pub const R9: Reg = Reg(9);
/// The frame pointer.
pub const R10: Reg = Reg(10);

const ALL: [Reg; COUNT] = [R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10];

impl Reg {
    /// The register numbered `n` in an instruction, if there is one.
    pub const fn new(n: u8) -> Option<Reg> {
        if (n as usize) < COUNT {
            Some(ALL[n as usize])
        } else {
            None
        }
    }

    /// Every register, r0 to r10.
    pub fn all() -> impl Iterator<Item = Reg> {
        ALL.into_iter()
    }

    /// Every register but the frame pointer: what a function may be given values in.
    pub fn inputs() -> impl Iterator<Item = Reg> {
        ALL[..=9].iter().copied()
    }

    /// The registers compiled code passes arguments in, r1 to r5, by the SBF calling convention.
    /// For rules about what a call is passed by such code; the VM itself passes every register.
    pub fn arguments() -> impl Iterator<Item = Reg> {
        ALL[1..=5].iter().copied()
    }

    /// The registers an internal call may change: r0 to r5. On `exit` the VM restores r6 to r9
    /// and the frame pointer, and leaves the rest as the callee left them. A syscall changes only
    /// r0, its result.
    pub fn changed_by_internal_call() -> impl Iterator<Item = Reg> {
        ALL[..=5].iter().copied()
    }
}

impl fmt::Debug for Reg {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "r{}", self.0)
    }
}

/// A value of type `T` per register. Fixed size and held inline: cloning allocates only what
/// the values themselves hold.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Regs<T>([T; COUNT]);

impl<T: Default> Default for Regs<T> {
    fn default() -> Self {
        Regs(std::array::from_fn(|_| T::default()))
    }
}

impl<T> Index<Reg> for Regs<T> {
    type Output = T;
    fn index(&self, r: Reg) -> &T {
        &self.0[usize::from(r.0)]
    }
}

impl<T> IndexMut<Reg> for Regs<T> {
    fn index_mut(&mut self, r: Reg) -> &mut T {
        &mut self.0[usize::from(r.0)]
    }
}

impl<T> Regs<T> {
    /// Every register with its value, r0 first.
    pub fn all(&self) -> impl Iterator<Item = (Reg, &T)> {
        self.0.iter().enumerate().map(|(n, v)| (Reg(n as u8), v))
    }

    /// `v` in every register.
    pub fn filled(v: T) -> Self
    where
        T: Clone,
    {
        Regs(std::array::from_fn(|_| v.clone()))
    }

    /// The value per register under `f`.
    pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Regs<U> {
        Regs(std::array::from_fn(|n| f(&self.0[n])))
    }
}

impl<T: Default + PartialEq> Regs<T> {
    /// The registers not holding the default value, r0 first.
    pub fn set(&self) -> impl Iterator<Item = (Reg, &T)> {
        let default = T::default();
        self.all().filter(move |(_, v)| **v != default)
    }

    /// These registers, with `r` holding `v`.
    pub fn with(mut self, r: Reg, v: T) -> Self {
        self[r] = v;
        self
    }
}

impl<T: Default + PartialEq + fmt::Debug> fmt::Debug for Regs<T> {
    /// Only the registers not holding the default value: `{r1: Stack(-8), r3: Consts({32})}`.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_map().entries(self.set()).finish()
    }
}

/// Registers holding the default value but for those named: `regs![R1 => v1, R3 => v3]`.
#[allow(unused_macros)] // So far used only by tests.
macro_rules! regs {
    ($($r:ident => $v:expr),* $(,)?) => {
        $crate::registers::Regs::default()$(.with($crate::registers::$r, $v))*
    };
}
#[allow(unused_imports)]
pub(crate) use regs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_registers_set_are_shown_and_listed() {
        let r: Regs<Option<i64>> = regs![R1 => Some(8), R3 => Some(32)];
        assert_eq!(format!("{r:?}"), "{r1: Some(8), r3: Some(32)}");
        assert_eq!(
            r.set().collect::<Vec<_>>(),
            [(R1, &Some(8)), (R3, &Some(32))]
        );
        assert_eq!(r[R2], None);
    }

    #[test]
    fn registers_are_numbered_as_in_instructions() {
        assert_eq!(Reg::new(10), Some(R10));
        assert_eq!(Reg::new(11), None);
        assert_eq!(Reg::inputs().last(), Some(R9));
    }
}
