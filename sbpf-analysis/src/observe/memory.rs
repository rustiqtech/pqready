//! What memory a callee's effect names holds at an observed call (`AtCall`): where it starts in the
//! caller's terms (`start_at`), and the 32-byte keys it holds there (`keys_at`).

use crate::{
    domain::{
        closed::{Place, Val},
        memory::ArgMemory,
        pointers::Pointers,
    },
    lattice::{const_set::ConstSet, offset::Offset},
    observe::snapshots::AtCall,
    program::regions::{self, DataRegion},
};
use std::collections::BTreeSet;

/// Where argument memory starts at a call, in the calling function's terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Start {
    /// At this offset in the calling function's frame.
    Frame(i64),
    /// At one of these addresses, in the program's data or elsewhere.
    Data(ConstSet),
}

/// Where argument memory `m` starts given what call `c` is given, where the analysis knows its
/// offset: the register's stack address or addresses. With one pointer, the register is a stack
/// address whose slot that far on holds such an address.
pub fn start_at(c: &AtCall, m: ArgMemory) -> Option<Start> {
    let offset = m.offset.exact()?;
    let pointer = m.pointers.split_first();
    let base = match (pointer, c.raw[m.reg].stack_at()) {
        (None, Some(k)) => Start::Frame(k),
        (None, None) => Start::Data(c.regs[m.reg].clone()?),
        (Some((at, Pointers::NONE)), Some(k)) => {
            match c.slot(Place::Frame(Offset::at(k.checked_add(at.exact()?)?)))? {
                Val::Consts(s) => Start::Data(s),
                v => Start::Frame(v.stack_at()?),
            }
        }
        _ => return None,
    };
    Some(match base {
        Start::Frame(k) => Start::Frame(k.checked_add(offset)?),
        Start::Data(s) => Start::Data(s.iter().filter_map(|a| a.checked_add(offset)).collect()),
    })
}

/// The 32-byte keys argument memory `m` can hold given what call `c` is given, where the analysis
/// knows where it starts (`start_at`) and its bytes: four known 8-byte stack slots, or 32 bytes of
/// the program's data.
pub fn keys_at(c: &AtCall, m: ArgMemory, regions: &[DataRegion]) -> BTreeSet<[u8; 32]> {
    match start_at(c, m) {
        Some(Start::Frame(k)) => c.key_on_stack(k).into_iter().collect(),
        Some(Start::Data(addresses)) => addresses
            .into_iter()
            .filter_map(|a| regions::entry_at(regions, u64::try_from(a).ok()?))
            .collect(),
        None => BTreeSet::new(),
    }
}
