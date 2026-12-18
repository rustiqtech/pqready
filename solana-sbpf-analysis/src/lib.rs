//! Analysis of Solana programs: the sBPF analysis (`sbpf_analysis`) run as a program is, and what
//! any analysis of a Solana binary reads of it in Solana's terms.
//!
//! A tool analyses a program (`analyse`), under the runtime's semantics (`Semantics`), Agave's for
//! Solana (`runtime::agave`), and reads
//! each executable range (`Range`): what the analysis observed (`observed`) of the program as
//! loaded (`program`). In Solana's terms: the programs a program invokes (`cpi`), the addresses of
//! built-in programs and sysvars (`keys`), how addresses are derived (`address`), and who a
//! program says it is (`identity`). Tests of rules over it build programs and observations with
//! `testing`.

pub mod address;
mod analyse;
pub mod cpi;
pub mod identity;
pub mod keys;
pub mod observed;
pub mod program;
pub mod runtime;
#[cfg(feature = "testing")]
pub mod testing;

pub use analyse::{ProgramAnalysis, Range, analyse};
pub use sbpf_analysis::{analysis::Heap, model::addressing::Addressing, semantics::Semantics};
