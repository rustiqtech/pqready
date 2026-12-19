//! The programs a program invokes: for each cross-program invocation, where the invoked program's
//! ID comes from.
//!
//! An invoke syscall reads the ID from memory its instruction argument points to (see
//! `sbpf_analysis::semantics`). A function that passes such memory on from its own arguments has
//! the invocation among its effects, so the ID is read where the memory stops being an argument:
//! at the call in the function that holds it. Where it is still an argument of a function no call
//! reaches, the ID comes from outside the code: from the program's input, where that function is
//! the entrypoint and the memory is reached through r1, or from an indirect or external caller.

use sbpf_analysis::{
    domain::{
        closed::{Place, Val},
        memory::{ArgMemory, Memory},
    },
    effects,
    lattice::offset::Offset,
    observe::{
        memory::{Start, keys_at, start_at},
        snapshots::{AtCall, RangeSnapshots},
    },
    program::{code::Call, regions::DataRegion},
    sbpf::registers::R1,
};
use std::collections::BTreeSet;

/// Where an invoked program's ID comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// The IDs the memory can hold at the call.
    Keys(BTreeSet<[u8; 32]>),
    /// Memory whose bytes the analysis does not know at the call. `via`: what the register holds,
    /// then each pointer loaded on the way; `slots`: where the memory is on the stack, its four
    /// 8-byte slots (`Val::Unknown` where a slot is not known).
    Unknown {
        via: Vec<Val>,
        slots: Option<[Val; 4]>,
    },
    /// The program's input: memory reached through the entrypoint's r1, which the runtime points
    /// to the serialized accounts and instruction data.
    Input(ArgMemory),
    /// Memory any other function no call reaches is given, by an indirect or external caller.
    Argument(ArgMemory),
}

/// One place an invoked program's ID is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invoke {
    /// Virtual address of the call, or, for `Target::Input` and `Target::Argument`, of the
    /// function's entry.
    pub address: u64,
    pub target: Target,
}

/// Every place in this code region (`range`) an invoked program's ID is read: each call whose
/// callee invokes a program through memory the calling function holds, and each function in
/// `roots`, or that no call reaches, with an invocation through its arguments among its effects.
/// `entrypoint`: the program's entrypoint, where it is in this code region.
pub fn invokes(
    range: &RangeSnapshots,
    roots: &BTreeSet<usize>,
    entrypoint: Option<usize>,
    regions: &[DataRegion],
) -> Vec<Invoke> {
    let RangeSnapshots {
        code,
        calls,
        snapshots,
        effects: summaries,
        ..
    } = range;
    let address = |idx: usize| code.vaddr_base + 8 * code.instrs[idx].slot as u64;
    let called: BTreeSet<usize> = snapshots
        .values()
        .flat_map(|fs| fs.calls.keys())
        .filter_map(|site| match calls.get(site) {
            Some(Call::Internal(t)) => Some(*t),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    for (&entry, fs) in snapshots {
        for (&site, states) in &fs.calls {
            let invoked: Vec<ArgMemory> = effects::invoked(range.effects_at(site)).collect();
            // Each set of paths on which the memory is not passed up to the calling function's
            // callers: it is the caller's own, or the caller cannot tell it apart, which a callee
            // reports as not told apart from there on.
            let mut targets = Vec::new();
            for c in states {
                let passed_up =
                    |m: &ArgMemory| matches!(m.through_call(&c.raw), Some(Memory::Arg(_)));
                for &m in invoked.iter().filter(|m| !passed_up(m)) {
                    let keys = keys_at(c, m, regions);
                    let target = if keys.is_empty() {
                        unknown(c, m)
                    } else {
                        Target::Keys(keys)
                    };
                    if !targets.contains(&target) {
                        targets.push(target);
                    }
                }
            }
            out.extend(targets.into_iter().map(|target| Invoke {
                address: address(site),
                target,
            }));
        }
        if roots.contains(&entry) || !called.contains(&entry) {
            let own = summaries.get(&entry).into_iter().flat_map(effects::invoked);
            let target = |m: ArgMemory| match m.reg {
                R1 if entrypoint == Some(entry) => Target::Input(m),
                _ => Target::Argument(m),
            };
            out.extend(own.map(|m| Invoke {
                address: address(entry),
                target: target(m),
            }));
        }
    }
    out
}

/// `Target::Unknown` for memory `m`, given what call `c` is given.
fn unknown(c: &AtCall, m: ArgMemory) -> Target {
    let mut via = vec![c.raw[m.reg].clone()];
    if let (Some((first, _)), Some(k)) = (m.pointers.split_first(), via[0].stack_at()) {
        let pointer = first
            .exact()
            .and_then(|first| c.slot(Place::Frame(Offset::at(k + first))));
        via.push(pointer.unwrap_or_default());
    }
    let slots = match start_at(c, m) {
        Some(Start::Frame(k)) => Some(
            [0, 8, 16, 24].map(|d| c.slot(Place::Frame(Offset::at(k + d))).unwrap_or_default()),
        ),
        _ => None,
    };
    Target::Unknown { via, slots }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sbpf_analysis::sbpf::registers::*;
    use sbpf_analysis::{
        domain::{
            call::RawCall,
            closed::{Place, Val},
            memory::{ArgMemory, Len},
            pointers::Pointers,
        },
        interpret::range::analyze_range,
        lattice::{const_set::ConstSet, offset::Offset},
        observe::snapshots::{FnSnapshots, Snapshots},
        program::{
            code::{Call, Calls, Code, RelocCalls},
            regions::DataRegion,
        },
        sbpf::{self, syscalls::syscall_hash},
        semantics::classify_calls,
        testing::summaries,
    };
    use std::collections::BTreeMap;

    const TOKEN: &str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";

    fn token() -> [u8; 32] {
        bs58::decode(TOKEN).into_vec().unwrap().try_into().unwrap()
    }

    /// The token program's ID at 0x2000 in the program's data.
    fn data() -> Vec<u8> {
        token().to_vec()
    }

    /// 32 one-slot instructions from 0x1000: instruction `i` is at 0x1000 + 8·i.
    fn code() -> Code {
        Code::decode(&[0x95, 0, 0, 0, 0, 0, 0, 0].repeat(32), 0, 0x1000)
    }

    fn syscall(name: &str) -> Call {
        Call::Syscall {
            name: name.into(),
            via_reloc: true,
        }
    }

    /// A call: its site, callee, registers, and the stack slots known there.
    type Site = (usize, Call, Regs<Val>, Vec<(i64, Val)>);

    /// Functions by entry, each with its calls; the registers resolve to the constants they hold.
    fn region(fns: &[(usize, Vec<Site>)]) -> (BTreeMap<usize, FnSnapshots>, Calls) {
        let mut snapshots = BTreeMap::new();
        let mut calls = Calls::default();
        for (entry, sites) in fns {
            let mut fs = FnSnapshots::default();
            for (site, callee, raw, slots) in sites.iter().cloned() {
                let resolved = raw.map(|v| match v {
                    Val::Consts(s) => Some(s.clone()),
                    _ => None,
                });
                let call = AtCall {
                    raw: RawCall::with_slots(raw, slots),
                    regs: resolved,
                };
                fs.calls.insert(site, [call].into());
                calls.insert(site, callee);
            }
            snapshots.insert(*entry, fs);
        }
        (snapshots, calls)
    }

    /// The invocations found in `fns`, entered at `roots`, the program's entry at `entrypoint`.
    fn found(
        fns: &[(usize, Vec<Site>)],
        roots: &[usize],
        entrypoint: Option<usize>,
    ) -> Vec<Invoke> {
        let (s, c) = region(fns);
        let data = data();
        let regions = [DataRegion {
            bytes: &data,
            address: 0x2000,
        }];
        let effects = summaries(&s, &c, &crate::runtime::agave());
        let roots = roots.iter().copied().collect();
        let (code, semantics) = (code(), crate::runtime::agave());
        let range = RangeSnapshots {
            code: &code,
            calls: &c,
            semantics: &semantics,
            snapshots: s,
            effects,
        };
        invokes(&range, &roots, entrypoint, &regions)
    }

    /// The invocations found in `code`, entered at 0, the program's entry.
    fn analysed(code: &Code) -> Vec<Invoke> {
        let (roots, semantics) = ([0].into(), crate::runtime::agave());
        let calls = classify_calls(code, &RelocCalls::default(), &semantics);
        let analysis = analyze_range(code, &calls, &roots, &semantics, &|| {
            Snapshots::new(code, &calls)
        });
        let range = RangeSnapshots::of(code, &calls, &semantics, &analysis);
        invokes(&range, &roots, Some(0), &[])
    }

    fn consts(v: i64) -> Val {
        Val::Consts(ConstSet::from([v]))
    }

    /// A C instruction at frame offset -40, its first slot pointing to `id`.
    fn c_instruction(id: Val) -> (Regs<Val>, Vec<(i64, Val)>) {
        (regs![R1 => Val::Stack(Offset::at(-40))], vec![(-40, id)])
    }

    fn keys(address: u64) -> Invoke {
        Invoke {
            address,
            target: Target::Keys([token()].into()),
        }
    }

    #[test]
    fn a_c_instruction_pointing_into_data_invokes_the_id_there() {
        let (regs, slots) = c_instruction(consts(0x2000));
        let site = (5, syscall("sol_invoke_signed_c"), regs, slots);
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [keys(0x1028)]);
    }

    #[test]
    fn a_rust_instruction_holds_the_id_48_bytes_on() {
        // The instruction at -96, so the ID in the four slots from -48.
        let token = token();
        let chunks = token.as_chunks::<8>().0.iter();
        let slots = (-48..)
            .step_by(8)
            .zip(chunks)
            .map(|(k, c)| (k, consts(i64::from_le_bytes(*c))));
        let regs = regs![R1 => Val::Stack(Offset::at(-96))];
        let site = (5, syscall("sol_invoke_signed_rust"), regs, slots.collect());
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [keys(0x1028)]);
    }

    /// The invocation of a program whose ID is the entrypoint's input at `offset`.
    fn input_at(offset: i64) -> Invoke {
        let id = ArgMemory {
            reg: R1,
            pointers: Pointers::NONE,
            offset: Offset::at(offset),
            len: Len::Fixed(32),
        };
        Invoke {
            address: 0x1000,
            target: Target::Input(id),
        }
    }

    #[test]
    fn a_pointer_into_the_input_on_the_stack_is_the_input() {
        // The C instruction at -40 points to r1 + 8: the entrypoint's input, 8 bytes on.
        let (regs, slots) = c_instruction(Val::Entry(R1, Pointers::NONE, Offset::at(8)));
        let site = (5, syscall("sol_invoke_signed_c"), regs, slots);
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [input_at(8)]);
    }

    #[test]
    fn an_id_copied_from_the_input_to_the_stack_is_the_input() {
        // The Rust instruction at -96: its ID, in the slots from -48, copied 8 bytes at a time
        // from r1 + 16 onwards.
        let copy = |shift: i64, size: u8| {
            let loaded = |j: i64| Val::Loaded(Place::arg(R1, Offset::at(16 + 8 * j + shift)), size);
            (0..4)
                .map(move |j| (-48 + 8 * j, loaded(j)))
                .collect::<Vec<_>>()
        };
        let regs = regs![R1 => Val::Stack(Offset::at(-96))];
        let site = |slots| vec![(5, syscall("sol_invoke_signed_rust"), regs.clone(), slots)];
        assert_eq!(
            found(&[(0, site(copy(0, 8)))], &[0], Some(0)),
            [input_at(16)]
        );
        // Single bytes loaded, or the last slot from elsewhere, are no copy of 32 bytes.
        let bytes = found(&[(0, site(copy(0, 1)))], &[0], Some(0));
        assert!(matches!(
            bytes[..],
            [Invoke {
                target: Target::Unknown { .. },
                ..
            }]
        ));
        let mut gap = copy(0, 8);
        gap[3].1 = Val::Loaded(Place::arg(R1, Offset::at(0)), 8);
        let gap = found(&[(0, site(gap))], &[0], Some(0));
        assert!(matches!(
            gap[..],
            [Invoke {
                target: Target::Unknown { .. },
                ..
            }]
        ));
    }

    #[test]
    fn a_wrapper_s_invocation_is_read_at_its_caller() {
        // 10 passes its r1 on to the syscall; 0 calls 10 with its own instruction.
        let forwarded = regs![R1 => Val::Entry(R1, Pointers::NONE, Offset::ZERO)];
        let wrapper = (
            10,
            vec![(14, syscall("sol_invoke_signed_c"), forwarded, vec![])],
        );
        let (regs, slots) = c_instruction(consts(0x2000));
        let caller = (0, vec![(5, Call::Internal(10), regs, slots)]);
        assert_eq!(found(&[wrapper, caller], &[0], Some(0)), [keys(0x1028)]);
    }

    #[test]
    fn an_instruction_given_from_outside_the_code_is_an_argument_or_the_input() {
        let forwarded = regs![R1 => Val::Entry(R1, Pointers::NONE, Offset::ZERO)];
        let wrapper = (
            10,
            vec![(14, syscall("sol_invoke_signed_c"), forwarded, vec![])],
        );
        let id = ArgMemory {
            reg: R1,
            pointers: Pointers::at(0),
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        };
        let argument = Invoke {
            address: 0x1050,
            target: Target::Argument(id),
        };
        assert_eq!(
            found(std::slice::from_ref(&wrapper), &[10], None),
            [argument]
        );
        // The same function as the program's entrypoint: its r1 is the program's input.
        let input = Invoke {
            address: 0x1050,
            target: Target::Input(id),
        };
        assert_eq!(found(&[wrapper], &[10], Some(10)), [input]);
    }

    #[test]
    fn an_id_behind_a_pointer_read_from_an_argument_is_that_argument_s() {
        // The C instruction's ID pointer, read from 8 bytes into r2's memory: the ID is behind it.
        let pointer = Val::Loaded(Place::arg(R2, Offset::at(8)), 8);
        let (regs, slots) = c_instruction(pointer);
        let site = (5, syscall("sol_invoke_signed_c"), regs, slots);
        let id = ArgMemory {
            reg: R2,
            pointers: Pointers::at(8),
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        };
        let behind = Invoke {
            address: 0x1000,
            target: Target::Argument(id),
        };
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [behind]);
    }

    #[test]
    fn an_id_copied_from_behind_a_pointer_is_that_argument_s() {
        // The Rust instruction's ID, copied from the 32 bytes behind the pointer at the start of
        // r2's memory: an account's key, reached as `accounts.program.key` is.
        let behind = |j: i64| {
            let place = Place::Arg {
                reg: R2,
                pointers: Pointers::at(0),
                offset: Offset::at(8 * j),
            };
            Val::Loaded(place, 8)
        };
        let slots = (0..4).map(|j| (-48 + 8 * j, behind(j))).collect();
        let regs = regs![R1 => Val::Stack(Offset::at(-96))];
        let site = (5, syscall("sol_invoke_signed_rust"), regs, slots);
        let key = ArgMemory {
            reg: R2,
            pointers: Pointers::at(0),
            offset: Offset::ZERO,
            len: Len::Fixed(32),
        };
        let argument = Invoke {
            address: 0x1000,
            target: Target::Argument(key),
        };
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [argument]);
    }

    #[test]
    fn an_id_pointer_not_known_is_shown_with_where_it_came_from() {
        // The ID pointer read from a stack slot whose value is not known there.
        let pointer = Val::Loaded(Place::Frame(Offset::at(-200)), 8);
        let (regs, slots) = c_instruction(pointer.clone());
        let site = (5, syscall("sol_invoke_signed_c"), regs, slots);
        let unknown = Invoke {
            address: 0x1028,
            target: Target::Unknown {
                via: vec![Val::Stack(Offset::at(-40)), pointer],
                slots: None,
            },
        };
        assert_eq!(found(&[(0, vec![site])], &[0], Some(0)), [unknown]);
    }

    #[test]
    fn an_id_not_known_is_shown_only_where_it_first_is() {
        // 20 invokes through a pointer not known there; 0 calls 20, which passes up an invocation
        // of memory not told apart, already shown at 20's call.
        let pointer = Val::Loaded(Place::Frame(Offset::at(-200)), 8);
        let (regs, slots) = c_instruction(pointer);
        let inner = (24, syscall("sol_invoke_signed_c"), regs, slots);
        let outer = (5, Call::Internal(20), Regs::default(), vec![]);
        let found = found(&[(0, vec![outer]), (20, vec![inner])], &[0], Some(0));
        assert_eq!(
            found.iter().map(|i| i.address).collect::<Vec<_>>(),
            [0x1000 + 8 * 24]
        );
    }

    /// An instruction's encoding: opcode, registers, offset and immediate.
    fn instr(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let [a, b] = off.to_le_bytes();
        let [c, d, e, f] = imm.to_le_bytes();
        [opc, (src << 4) | dst, a, b, c, d, e, f]
    }

    #[test]
    fn an_id_built_beyond_the_first_bytes_passed_is_read() {
        // f at 0 builds a Rust instruction at r10 - 80, the token program's ID in its last 32
        // bytes, and passes it in r2 to g at 15, which invokes with it in r1.
        let token = token();
        let mut prog = Vec::new();
        for (j, word) in token.as_chunks::<8>().0.iter().enumerate() {
            let w = u64::from_le_bytes(*word);
            prog.push(instr(sbpf::OP_LDDW, 1, 0, 0, w as u32 as i32));
            prog.push(instr(0, 0, 0, 0, (w >> 32) as u32 as i32));
            prog.push(instr(0x7b, 10, 1, -32 + 8 * j as i16, 0));
        }
        prog.push(instr(sbpf::OP_MOV64_REG, 2, 10, 0, 0));
        prog.push(instr(sbpf::OP_ADD64_IMM, 2, 0, 0, -80));
        prog.push(instr(sbpf::OP_CALL, 0, 1, 0, 1)); // slot 14: call g at 16
        prog.push(instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        prog.push(instr(sbpf::OP_MOV64_REG, 1, 2, 0, 0)); // g
        let invoke = syscall_hash("sol_invoke_signed_rust") as i32;
        prog.push(instr(sbpf::OP_CALL, 0, 0, 0, invoke));
        prog.push(instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        let mut code = Code::decode(&prog.concat(), 0, 0x1000);
        code.model_alu = true;
        let found = analysed(&code);
        assert_eq!(found, [keys(0x1000 + 8 * 14)]);
    }

    #[test]
    fn an_id_checked_by_a_callee_returning_ok_is_invoked() {
        // f at 0 has `check` at 32 compare the key r1 points to with the token program's ID,
        // word by word, returning 0 where it is that ID; where it returns 0, f copies the key into
        // a Rust instruction at r10 - 80 and invokes it.
        let token = token();
        let (words, _) = token.as_chunks::<8>();
        let mut prog = vec![
            instr(sbpf::OP_MOV64_REG, 6, 1, 0, 0),
            instr(sbpf::OP_CALL, 0, 1, 0, 30), // slot 1: call check at 32
            instr(0x55, 0, 0, 13, 0),          // slot 2: if r0 != 0 goto 16
        ];
        for j in 0..4 {
            prog.push(instr(0x79, 2, 6, 8 * j, 0));
            prog.push(instr(0x7b, 10, 2, -32 + 8 * j, 0));
        }
        prog.push(instr(sbpf::OP_MOV64_REG, 1, 10, 0, 0));
        prog.push(instr(sbpf::OP_ADD64_IMM, 1, 0, 0, -80));
        let invoke = syscall_hash("sol_invoke_signed_rust") as i32;
        prog.push(instr(sbpf::OP_CALL, 0, 0, 0, invoke)); // slot 13
        prog.push(instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        prog.resize(16, instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        prog.resize(32, instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        for (j, word) in words.iter().enumerate() {
            // check: if *(r1 + 8j) != word goto the end, returning 1.
            let w = u64::from_le_bytes(*word);
            prog.push(instr(0x79, 2, 1, 8 * j as i16, 0));
            prog.push(instr(sbpf::OP_LDDW, 3, 0, 0, w as u32 as i32));
            prog.push(instr(0, 0, 0, 0, (w >> 32) as u32 as i32));
            prog.push(instr(0x5d, 2, 3, (4 * (3 - j) + 2) as i16, 0));
        }
        prog.push(instr(sbpf::OP_MOV64_IMM, 0, 0, 0, 0));
        prog.push(instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        prog.push(instr(sbpf::OP_MOV64_IMM, 0, 0, 0, 1));
        prog.push(instr(sbpf::OP_EXIT, 0, 0, 0, 0));
        let mut code = Code::decode(&prog.concat(), 0, 0x1000);
        code.model_alu = true;
        let found = analysed(&code);
        assert_eq!(found, [keys(0x1000 + 8 * 13)]);
    }
}
