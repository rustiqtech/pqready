//! The program image: the ELF as the loader lays it out (`elf`), its executable ranges decoded
//! (`code`), and the data it loads (`regions`).

pub mod code;
pub mod elf;
pub mod regions;
