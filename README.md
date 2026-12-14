# pqready

Finds Solana on-chain programs that depend on elliptic-curve and other quantum-vulnerable public-key cryptography (curve syscalls, RSA-style modular exponentiation and signature precompiles).

## Usage

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 1. Pull program metadata and ELFs from an RPC node (resumable: existing ELFs are skipped)
./target/release/pqready fetch --rpc https://api.mainnet.solana.com --out data/raw
#    metadata only, fast first pass:
./target/release/pqready fetch --rpc https://api.mainnet.solana.com --out data/raw --skip-elfs

# 2. Scan
./target/release/pqready scan --raw data/raw --out data/scan

# Validate on a single binary
./target/release/pqready scan-one data/raw/elf/<program-id>.so

# 3. Inspect
./target/release/pqready inspect data/raw/elf/<program-id>.so 0x15e0 --before 4 --after 30

# 4. Profile
./target/release/pqready profile --raw data/raw --scan data/scan --out data/profile \
  --rpc https://api.mainnet.solana.com [--labels labels.csv --sort-by authority_flagged_programs]
```

Node requirement: `--account-index program-id`, otherwise `getProgramAccounts` on the loaders scans the whole accounts DB and may time out.

## Outputs

- `raw/programs.csv`: program ID, loader version, ProgramData address, deploy slot, `upgradeable`, upgrade authority, status (deployed/closed/retracted/finalized), ELF length and SHA-256, fetch slot.
- `raw/elf/<program-id>.so`: the ELFs.
- `scan/scan_summary.csv`: one row per program: parse status and notes, the strongest confidence of its quantum-vulnerable and post-quantum evidence (`vulnerable`, `post_quantum`), whether it compares the Instructions sysvar, vulnerable precompile IDs present but unused (with the rule that says so), Keccak constants, unresolved static-call hashes, indirect calls, unknown imports.
- `scan/vulnerable.csv`: one row per piece of evidence for quantum-vulnerable crypto: kind (`syscall`, `precompile_ref`, `inline_pieces`), name, confidence (`confirmed`, `review`, `weak`), how it was found (relocation, static call, or the precompile rule), count, selectors (curve IDs or BN254 operations), sites the analysis couldn't decide (`unknown_selector_sites`, `unknown_argument_sites`, `unreachable_sites`), and the inline pieces matched.
- `scan/pq.csv`: one row per piece of evidence for a post-quantum implementation: kind (`table` in data, `constant` as an immediate), scheme (ML-DSA, ML-KEM, FN-DSA, or the constant's name), confidence (`confirmed` for tables, `weak` for constants); for tables, the stored form, address, windows matched and reachable code references; for constants, the value and how often it occurs. `hash_chain` / `winternitz`: hash calls whose own output is fed back as their only input of that length, inside loops: the chain walking of Winternitz one-time signatures (WOTS, WOTS+, target-sum). Identified by structure only; the purpose of the chains, any checksum and the parameters are not verified. Confirmed when chains are walked in nested loops or at several places; Review for a single loop.
- `profile/profile.csv`: one row per program with confirmed or review-level evidence, vulnerable or post-quantum: name and source links from security.txt or the on-chain IDL, `vulnerable` and `post_quantum` confidence, crypto roles and coarse uses, PQ implementations found, upgrade authority and its kind (`key` / `pda`), how many programs that authority controls and how many are profiled, plus any `--labels`, `--reviews` and `--activity` columns.
- `profile/authorities.csv`: one row per upgrade authority over all programs: kind, programs controlled, profiled programs controlled, and labels matched by authority.

## Inputs

`labels.csv` is an optional input to `pqready profile`. It has a label column plus either a `program_id` or an `authority` column. Any other columns are copied into `profile.csv` with a `label_` prefix:

```csv
authority,label
<upgrade authority address>,Example Labs
```

```csv
program_id,label,category
<program address>,Example DEX,dex
```

Rows are matched by `program_id` first, then by `upgrade_authority`. One row keyed by an authority therefore labels every program that authority controls, which is useful given how authorities cluster in `authorities.csv`. It must be filled using known team names, security.txt contacts that `pqready profile` has already shown, or public program registries.

## How detection works

- **Parsing**: ELFs are parsed with goblin. When the dynamic tables lie outside the loaded segments, they are read from the section headers instead; `parse_note` in `scan_summary.csv` says so. Code is taken from executable sections when section headers exist, otherwise from executable segments.
- **Call sites**: code is decoded into instructions and a control-flow graph per function (`sbpf.rs`). Syscall calls are identified by relocation (legacy: `R_BPF_64_32` against an undefined symbol) or by static-syscall hash (`call` with src = 0, imm = murmur3_32(name)). Unknown hash-like immediates are reported, not dropped.
- **Constants** (`constprop.rs`): constant propagation within functions and across direct calls, so values passed through non-inlined wrappers are traced to their callers. `lddw` values are taken after relocation; additions and subtractions of constants are modelled for every SBPF version except V2, whose encodings differ. A value that is not constant on every path is unknown, never guessed.
- **Selectors**: for `sol_curve_*` (curve ID) and `sol_alt_bn128_*` (operation), the set of constants r1 can hold at the call. A site where any path gives a non-constant value counts as `unknown_selector_sites`.
- **Reachability**: roots are the entry point, exported functions and functions whose address is taken (relocations, `lddw` constants). Syscall sites not reachable from a root through direct calls count as `unreachable_sites` (possible dead code). `indirect_calls` (`callx`) marks programs where missed address-taken functions could make selector sets incomplete.
- **Precompile IDs** (`precompile.rs`): for the Ed25519, secp256k1 and secp256r1 precompiles, the ZK ElGamal proof program and the Instructions sysvar, the scanner finds each ID's 32 bytes in loadable data and its four 8-byte pieces as inline constants, then classifies what reachable code does with them. In order:
  - `key_list`: the ID sits in a run of at least 20 built-in program and sysvar IDs, and no code refers to its own entry or builds it inline;
  - `id_compared`: a 32-byte compare of the ID, through `sol_memcmp_` or a function that forwards its arguments to it, or all four inline pieces compared within one function;
  - `id_passed`: the ID and the length 32 passed to another function;
  - `referenced`: any other use of the ID's address;
  - `bytes_unreferenced`: the bytes are present and nothing uses them.

  A signature precompile counts as `quantum_vulnerable` only when it is compared and the program also compares the Instructions sysvar, which is the pattern of instruction introspection. ZK ElGamal counts when compared. `id_passed` and `referenced` are `review`; the rest are `marker`.
- **Post-quantum implementations** (`pqtables.rs`): the NTT tables of ML-DSA, ML-KEM and FN-DSA (Falcon), searched for in loadable data in every stored form (order, domain, entry width), give `pq_implementation` rows. Keccak round constants are a `marker`. Moduli found only as instruction immediates are `weak` leads, reported and never counted.

## Notes

```mermaid
sequenceDiagram
    participant O as Operator
    participant P as pqready
    participant R as RPC node
    participant D as Disk
    O->>P: fetch --rpc --out
    P->>R: getSlot (finalized)
    P->>R: getProgramAccounts
    P->>R: getMultipleAccounts
    P->>D: ELFs, programs.csv
    O->>P: scan --raw --out
    D->>P: programs.csv, ELFs
    P->>P: scan_elf per ELF
    P->>D: dependencies.csv, scan_summary.csv
    P-->>O: N scanned, M flagged
```

## Flow

`fetch` snapshots every program ELF over RPC; `scan` statically classifies each ELF into CSV rows.

- Fetch: finalized slot; 5 `getProgramAccounts` across 4 loaders; upgradeable ELFs by `getMultipleAccounts`, ≤100 per batch; existing ELFs skipped `[read src/fetch.rs:245-264,310-327,353-382]`.
- Scan input: programs with a local ELF, analysed in parallel (rayon) `[read src/main.rs:296-319]`.
- `scan_elf`: relocations and imports → SBPF decode → call classification → constant propagation → precompile-ID verdicts → PQ table search `[read src/elf.rs:166-209,296-317,341-368,406-433]`.
- Output: `dependencies.csv` (program × dependency, benign syscalls omitted) and `scan_summary.csv` (per program; parse errors recorded, run continues) `[read src/main.rs:321-334,426-432,451-453]`.
- Flagged = at least one quantum-vulnerable syscall or precompile reference `[read src/main.rs:325-327]`.

## Verify before trusting counts

- Cross-reference the syscall name list in `src/syscalls.rs` against Agave's registry for the scanned release. Missing names surface as `unknown_imports` or unresolved hashes, not as silent misses.
- Double-check account layouts in `src/fetch.rs` (upgradeable ProgramData header = 45 bytes; loader-v4 header = 48 bytes, status codes).
- Re-check the selector constants against the releases in use: curve IDs (`solana-define-syscall`) and BN254 operations (`solana-bn254`).
- Verify the static-syscall encoding for the SBPF versions in use (`e_flags` is recorded).
- Check the printed total: it must equal the distinct programs with a `quantum_vulnerable` row in `dependencies.csv`, and the programs in `scan_summary.csv` with vulnerable counts above zero.
- Spot-check precompile rows by hand with `scan-one` and `inspect`, especially those found only through inline pieces.
- Count distinct ELF hashes (`elf_sha256` in `programs.csv`) next to programs, so mass-deployed copies of one binary are visible.
- Check known positives: a ZK Compression program (alt_bn128), a bridge core (secp256k1), a passkey wallet (secp256r1), Token-2022 (ZK ElGamal).

## Known limits

Unit tests: murmur3 reference vectors, known syscall hashes, ProgramData header parsing, precompile matching, and the analysis (straight-line constants, branch merges, values from memory, calls clobbering r1-r5, selectors through wrappers, exported wrappers, unreachable sites, `lddw` slot counting, unknown hashes, `callx`). End-to-end on clang-compiled BPF objects: selectors through a non-inlined wrapper ({0, 1}), a branch-chosen BN254 operation ({2, 3}), an exported wrapper (unknown), and a kept-but-uncalled function (unreachable).

## Terms

| Term | Definition | Source |
|---|---|---|
| Operator | Person or script invoking the CLI. | `[inferred]` |
| RPC node | Solana node exposing JSON-RPC over HTTP. | `[inferred]` |
| Disk | Local directories holding fetched data and scan outputs. | `[inferred]` |
| `fetch` | Subcommand downloading program metadata and ELFs from an RPC node. | `src/main.rs:41-53` |
| `--rpc` | RPC URL; default `http://127.0.0.1:8899`. | `src/main.rs:43-44` |
| `--out` | Output directory of `fetch` or `scan`. | `src/main.rs:45-46,58-59` |
| ELF | Executable and Linkable Format; binary container of a deployed Solana program. | `[inferred]` |
| Finalized slot | Latest slot the cluster finalized; stored as `fetched_slot` in every row. | `src/fetch.rs:245-248,287` |
| `getSlot` | JSON-RPC method returning the current slot at a given commitment. | `[inferred]` |
| `getProgramAccounts` | JSON-RPC method returning all accounts owned by a program; here, by each loader. | `src/fetch.rs:132-162` |
| `getMultipleAccounts` | JSON-RPC method returning data for a list of addresses. | `src/fetch.rs:164-182` |
| Loader | On-chain program owning executable accounts; four tracked: v1, v2, upgradeable, v4. | `src/fetch.rs:28-31` |
| Upgradeable ELF | ELF of an upgradeable-loader program, stored in a separate account after a 45-byte header. | `src/fetch.rs:34,330-335` |
| `programs.csv` | `fetch` output; one row per program: loader, authority, status, ELF length and hash. | `src/fetch.rs:37-52,423-428` |
| `scan` | Subcommand analysing downloaded ELFs and writing dependency tables. | `src/main.rs:54-60` |
| `--raw` | `scan` input directory, as written by `fetch`. | `src/main.rs:56-57` |
| rayon | Rust data-parallelism library; parallel iterators over a thread pool. | `[inferred]` |
| `scan_elf` | Function turning one ELF's bytes into a report of crypto dependencies. | `src/elf.rs:75-117` |
| Relocation | ELF record marking a location to patch; here it names the syscall or function a call targets. | `src/elf.rs:176-196` |
| Import | Undefined dynamic symbol: a syscall the program links against. | `src/elf.rs:258-272` |
| Syscall | Runtime-provided function called from program bytecode. | `[inferred]` |
| SBPF | Solana's eBPF-derived bytecode; 8-byte instruction slots. | `src/sbpf.rs:4` |
| SBPF decode | Conversion of executable bytes into instruction records. | `src/sbpf.rs:61-96` |
| Call classification | Labelling each call as syscall, internal, indirect, unresolved or unknown. | `src/sbpf.rs:131-189` |
| Constant propagation | Static analysis tracking which constants each register can hold per instruction. | `src/constprop.rs:41-94` |
| Precompile | Native program verifying signatures in a transaction; tracked: Ed25519, secp256k1, secp256r1. | `src/precompile.rs:26-41` |
| Precompile-ID verdict | Rule assigned to a precompile ID found in the ELF: `key_list`, `id_compared`, `id_passed`, `referenced`, `bytes_unreferenced`. | `src/precompile.rs:160-180` |
| PQ table | Constant NTT table of ML-DSA, ML-KEM or Falcon, matched in the program's loaded data. | `src/pqtables.rs:123-151` |
| `dependencies.csv` | `scan` output; one row per program and non-benign dependency: kind, name, class, evidence, counts. | `src/main.rs:105-119,451-453` |
| `scan_summary.csv` | `scan` output; one row per program: parse status, ELF flags, vulnerable counts, unknown imports. | `src/main.rs:121-137` |
| Benign syscall | Syscall classed as irrelevant to post-quantum risk, e.g. logging, hashing, memory. | `src/syscalls.rs:20-21,68-101` |
| Quantum-vulnerable | Class for elliptic-curve syscalls (secp256k1, curve, alt_bn128) and qualifying precompile references. | `src/syscalls.rs:54-65`; `src/main.rs:477-480` |
| Flagged | Program with at least one quantum-vulnerable syscall or precompile reference. | `src/main.rs:325-327` |
| Parse error | ELF read or parse failure, stored in the summary row's `error` field. | `src/main.rs:426-432,493` |

- **Base-layer signatures are out of scope.** Every Solana account and upgrade authority is an Ed25519 key, checked by the runtime before any program runs. The census measures the crypto that programs use themselves, so it is a lower bound on exposure.
- **Unparsed programs yield no precompile rows.** Byte matches alone prove nothing, so a program the scanner cannot parse gets syscall-free, precompile-free output and an error in `scan_summary.csv`.
- **Only loadable data counts.** An ID's bytes in an executable segment, an unloaded section or symbol data are not reported. The earlier byte search counted them.
- **Introspection is decided per program, not per code path.** A sysvar compare anywhere in the program satisfies the rule for every signature precompile it compares.
- **The analysis is conservative.** Values through memory, indirect calls (`callx`) and SBPF V2 arithmetic are unknown, never guessed. Undecided sites are counted (`unknown_selector_sites`, `unknown_argument_sites`) so that their share is visible.
- **PQ detection finds stored tables.** An implementation that computes its tables at run time, or stores them in a form not searched, appears only as `weak` leads, if at all.
