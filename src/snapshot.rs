//! Programs from snapshot archives: every account a loader owns at the snapshot's slot, read
//! offline, for a cluster whose RPC nodes do not serve getProgramAccounts, or to fetch without
//! one. The rows are made as `fetch` makes them (`fetch::rows`).
//!
//! An Agave snapshot archive (`snapshot-<slot>-<hash>.tar.zst`, or an incremental one built on
//! it) is a tar of the bank at `snapshots/<slot>/<slot>` and the account storages it was built
//! from at `accounts/<slot>.<id>`. A storage is a sequence of stored accounts (an AppendVec),
//! each 8-aligned: a 136-byte header, then the account's data. The header is a StoredMeta
//! (write version, data length, pubkey) and an AccountMeta (lamports, rent epoch, owner,
//! executable, padded to 56 bytes), then 32 bytes of an obsolete hash.
//!
//! An account may be stored in more than one slot; its newest version is the account. A version
//! with zero lamports is a tombstone: the account no longer exists. Agave leaves superseded
//! versions out of its archives, but tombstones in; the newest version is still taken here, so
//! that archives that keep older versions read the same. Only loader accounts and tombstones are
//! kept, so a loader account whose address was later reused by an account of another owner,
//! while its old version stayed in an archive, would still be read as the loader's.

use crate::fetch::{self, ElfStore, Headers, Listed, Previous, ProgramDataSource};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub struct SnapshotOpts {
    /// A full snapshot archive, then optionally an incremental one built on it.
    pub archives: Vec<PathBuf>,
    pub out: PathBuf,
    pub skip_elfs: bool,
    pub previous: Option<PathBuf>,
}

/// The size of a stored account's header, before its data (Agave's STORE_META_OVERHEAD).
const STORED_HEADER_LEN: usize = 136;
/// The largest data an account may hold (Agave's MAX_PERMITTED_DATA_LENGTH).
const MAX_DATA_LEN: u64 = 10 * 1024 * 1024;

/// The loader `owner` names, if it is one: compared by bytes, decoded once, as every stored
/// account is checked.
fn loader_of(owner: &[u8; 32]) -> Option<&'static str> {
    static LOADERS: OnceLock<[([u8; 32], &'static str); 4]> = OnceLock::new();
    let loaders = LOADERS.get_or_init(|| {
        [
            fetch::LOADER_V1,
            fetch::LOADER_V2,
            fetch::LOADER_V3,
            fetch::LOADER_V4,
        ]
        .map(|loader| {
            let bytes = bs58::decode(loader).into_vec().expect("a loader's address");
            (bytes.try_into().expect("32 bytes"), loader)
        })
    });
    loaders
        .iter()
        .find(|(bytes, _)| bytes == owner)
        .map(|&(_, loader)| loader)
}

/// When an account was stored: its slot, then the order it was read in, so that of two versions
/// in one slot the later stored is the newer.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Version {
    slot: u64,
    read: u64,
}

/// One stored account, its data not yet read.
struct Stored {
    pubkey: [u8; 32],
    data_len: usize,
    lamports: u64,
    owner: [u8; 32],
    executable: bool,
}

impl Stored {
    fn parse(h: &[u8; STORED_HEADER_LEN]) -> Result<Stored> {
        let u64_at = |at: usize| u64::from_le_bytes(h[at..at + 8].try_into().unwrap());
        let data_len = u64_at(8);
        if data_len > MAX_DATA_LEN {
            bail!("a stored account holds {data_len} bytes of data, more than any account may");
        }
        let executable = match h[96] {
            0 => false,
            1 => true,
            b => bail!("a stored account's executable flag is {b}"),
        };
        Ok(Stored {
            pubkey: h[16..48].try_into().unwrap(),
            data_len: data_len as usize,
            lamports: u64_at(48),
            owner: h[64..96].try_into().unwrap(),
            executable,
        })
    }
}

/// The newest version of a loader's account, as read so far.
struct Kept {
    version: Version,
    owner: &'static str,
    executable: bool,
    /// An upgradeable loader account's first bytes: all of a Program account, a ProgramData
    /// account's header.
    head: Vec<u8>,
    /// Its whole data is in the spill directory: a ProgramData account's, a v1/v2 executable's,
    /// a v4 program's.
    spilled: bool,
}

/// What reading the archives found.
#[derive(Default)]
struct Found {
    /// The snapshot's slot: the newest bank's.
    slot: Option<u64>,
    kept: HashMap<[u8; 32], Kept>,
    /// The newest tombstone of each account, by pubkey.
    dead: HashMap<[u8; 32], Version>,
    read: u64,
    storages: u64,
}

impl Found {
    /// The accounts among `kept` that exist: those stored since their newest tombstone.
    fn live(&self) -> impl Iterator<Item = (&[u8; 32], &Kept)> {
        self.kept
            .iter()
            .filter(|(key, k)| self.dead.get(*key).is_none_or(|d| k.version > *d))
    }
}

/// Read the stored accounts of one storage, `len` bytes from `r`, stored at `slot`.
fn read_storage(
    r: &mut impl Read,
    len: u64,
    slot: u64,
    spill: &Path,
    found: &mut Found,
) -> Result<()> {
    let mut left = len;
    let mut header = [0u8; STORED_HEADER_LEN];
    while left > 0 {
        if left < STORED_HEADER_LEN as u64 {
            bail!("{left} bytes left over after the last stored account");
        }
        r.read_exact(&mut header)?;
        let stored = Stored::parse(&header)?;
        let size = STORED_HEADER_LEN + stored.data_len;
        if size as u64 > left {
            bail!("a stored account runs past the end of its storage");
        }
        found.read += 1;
        let version = Version {
            slot,
            read: found.read,
        };
        let owner = (stored.lamports > 0)
            .then(|| loader_of(&stored.owner))
            .flatten();
        let newer = |found: &Found| {
            found
                .kept
                .get(&stored.pubkey)
                .is_none_or(|k| k.version < version)
        };
        let mut data_left = stored.data_len as u64;
        match owner {
            None if stored.lamports == 0 => {
                let dead = found.dead.entry(stored.pubkey).or_insert(version);
                *dead = (*dead).max(version);
            }
            Some(owner) if newer(found) => {
                // An upgradeable loader account's kind is in its first bytes: its head is read
                // first, and kept, being small.
                let head_len = match owner {
                    fetch::LOADER_V3 => stored.data_len.min(fetch::PROGRAM_DATA_HEADER_LEN),
                    _ => 0,
                };
                let mut head = vec![0u8; head_len];
                r.read_exact(&mut head)?;
                data_left -= head_len as u64;
                let spilled = match owner {
                    fetch::LOADER_V1 | fetch::LOADER_V2 => stored.executable,
                    fetch::LOADER_V4 => true,
                    _ => head.starts_with(&[3, 0, 0, 0]), // a ProgramData account
                };
                if spilled {
                    let mut data = head.clone();
                    data.resize(stored.data_len, 0);
                    r.read_exact(&mut data[head_len..])?;
                    data_left = 0;
                    let path = spill.join(bs58::encode(stored.pubkey).into_string());
                    fs::write(&path, &data).with_context(|| path.display().to_string())?;
                }
                let kept = Kept {
                    version,
                    owner,
                    executable: stored.executable,
                    head,
                    spilled,
                };
                found.kept.insert(stored.pubkey, kept);
            }
            _ => {}
        }
        io::copy(&mut r.by_ref().take(data_left), &mut io::sink())?;
        let padding = (size.next_multiple_of(8) - size) as u64;
        let padding = padding.min(left - size as u64);
        io::copy(&mut r.by_ref().take(padding), &mut io::sink())?;
        left -= size as u64 + padding;
    }
    Ok(())
}

/// Read archive `path` into `found`, spilling data to `spill`.
fn read_archive(path: &Path, spill: &Path, found: &mut Found) -> Result<()> {
    let file = fs::File::open(path).with_context(|| path.display().to_string())?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let reader: Box<dyn Read> = if name.ends_with(".tar.zst") {
        Box::new(zstd::Decoder::new(file)?)
    } else if name.ends_with(".tar") {
        Box::new(io::BufReader::new(file))
    } else {
        bail!("{}: expected a .tar.zst snapshot archive", path.display());
    };
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let entry_path = entry.path()?.into_owned();
        let parts: Vec<&str> = entry_path.iter().filter_map(|p| p.to_str()).collect();
        match parts.as_slice() {
            ["version"] => {
                let mut version = String::new();
                entry.read_to_string(&mut version)?;
                eprintln!("{}: snapshot version {}", path.display(), version.trim());
            }
            ["snapshots", slot, bank] if slot == bank => {
                let slot: u64 = slot
                    .parse()
                    .with_context(|| entry_path.display().to_string())?;
                found.slot = Some(found.slot.map_or(slot, |s| s.max(slot)));
            }
            ["accounts", file] => {
                let slot = file
                    .split_once('.')
                    .and_then(|(slot, _)| slot.parse::<u64>().ok())
                    .ok_or_else(|| anyhow!("{}: not a storage name", entry_path.display()))?;
                let len = entry.header().size()?;
                read_storage(&mut entry, len, slot, spill, found)
                    .with_context(|| format!("{}: {}", path.display(), entry_path.display()))?;
                found.storages += 1;
                if found.storages.is_multiple_of(10_000) {
                    eprintln!(
                        "{} storages, {} stored accounts, {} loader accounts",
                        found.storages,
                        found.read,
                        found.kept.len()
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The ProgramData accounts a snapshot holds, from the spill directory.
struct Spilled<'a> {
    dir: &'a Path,
    live: HashMap<String, bool>,
}

impl ProgramDataSource for Spilled<'_> {
    fn program_data(&mut self, addrs: &[String]) -> Result<Vec<Option<Vec<u8>>>> {
        addrs
            .iter()
            .map(|addr| match self.live.get(addr) {
                Some(true) => Ok(Some(fs::read(self.dir.join(addr))?)),
                _ => Ok(None),
            })
            .collect()
    }
}

pub fn run(opts: &SnapshotOpts) -> Result<()> {
    if opts.archives.is_empty() || opts.archives.len() > 2 {
        bail!("give a full snapshot archive, and optionally an incremental one built on it");
    }
    fs::create_dir_all(opts.out.join("elf"))?;
    let previous = opts.previous.as_deref().map(Previous::load).transpose()?;
    let spill = opts.out.join(".snapshot-accounts");
    if spill.exists() {
        fs::remove_dir_all(&spill)?;
    }
    fs::create_dir_all(&spill)?;
    let result = read_and_write(opts, previous.as_ref(), &spill);
    fs::remove_dir_all(&spill)?;
    result
}

/// Read `opts`' archives, spilling data to `spill`, and write the programs' rows and ELFs.
fn read_and_write(opts: &SnapshotOpts, previous: Option<&Previous>, spill: &Path) -> Result<()> {
    let mut found = Found::default();
    for archive in &opts.archives {
        read_archive(archive, spill, &mut found)
            .with_context(|| format!("reading {}", archive.display()))?;
    }
    let slot = found
        .slot
        .ok_or_else(|| anyhow!("no bank (snapshots/<slot>/<slot>) in the archives"))?;
    eprintln!(
        "snapshot at slot {slot}: {} storages, {} stored accounts, {} loader accounts, {} tombstones",
        found.storages,
        found.read,
        found.kept.len(),
        found.dead.len()
    );

    // The live loader accounts, in fetch's loader order, then by address.
    let order = |owner: &str| match owner {
        fetch::LOADER_V3 => 0,
        fetch::LOADER_V1 => 1,
        fetch::LOADER_V2 => 2,
        _ => 3,
    };
    let mut live: Vec<(String, &Kept)> = found
        .live()
        .map(|(key, k)| (bs58::encode(key).into_string(), k))
        .collect();
    live.sort_by(|(a, ka), (b, kb)| (order(ka.owner), a).cmp(&(order(kb.owner), b)));
    let headers: Headers = live
        .iter()
        .filter(|(_, k)| k.owner == fetch::LOADER_V3)
        .filter_map(|(addr, k)| {
            fetch::parse_program_data_header(&k.head).map(|h| (addr.clone(), h))
        })
        .collect();
    let program_data = live
        .iter()
        .filter(|(addr, _)| headers.contains_key(addr))
        .map(|(addr, k)| (addr.clone(), k.spilled))
        .collect();
    let listed = live.iter().map(|(addr, k)| {
        let data = match k.spilled {
            true => fs::read(spill.join(addr))?,
            false => k.head.clone(),
        };
        Ok(Listed {
            address: addr.clone(),
            owner: k.owner,
            data,
            executable: k.executable,
        })
    });
    let store = ElfStore {
        out: &opts.out,
        skip_elfs: opts.skip_elfs,
        previous,
    };
    let mut source = Spilled {
        dir: spill,
        live: program_data,
    };
    let rows = fetch::rows(listed, &headers, slot, &store, &mut source, 100)?;
    fetch::write_rows(&opts.out, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored account as Agave writes it: header, data, padding to 8.
    pub fn stored(pubkey: [u8; 32], lamports: u64, owner: &str, data: &[u8], exe: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(0u64.to_le_bytes()); // write version, obsolete
        out.extend((data.len() as u64).to_le_bytes());
        out.extend(pubkey);
        out.extend(lamports.to_le_bytes());
        out.extend(0u64.to_le_bytes()); // rent epoch
        out.extend(bs58::decode(owner).into_vec().unwrap());
        out.push(exe as u8);
        out.extend([0u8; 7]);
        out.extend([0u8; 32]); // obsolete hash
        assert_eq!(out.len(), STORED_HEADER_LEN);
        out.extend(data);
        out.resize(out.len().next_multiple_of(8), 0);
        out
    }

    #[test]
    fn newest_versions_and_tombstones() {
        let spill = std::env::temp_dir().join(format!("pqready-spill-{}", std::process::id()));
        fs::create_dir_all(&spill).unwrap();
        let mut found = Found::default();
        let system = "11111111111111111111111111111111";
        // Slot 5: a v2 program A and a v2 program B. Slot 9: A again, newer; B's tombstone; an
        // account of the system program.
        let older = [
            stored([1; 32], 1, fetch::LOADER_V2, b"old", true),
            stored([2; 32], 1, fetch::LOADER_V2, b"b", true),
        ]
        .concat();
        let newer = [
            stored([1; 32], 1, fetch::LOADER_V2, b"new ELF", true),
            stored([2; 32], 0, system, b"", false),
            stored([3; 32], 7, system, b"", false),
        ]
        .concat();
        // The newer storage is read first, as archives are in no slot order.
        read_storage(&mut &newer[..], newer.len() as u64, 9, &spill, &mut found).unwrap();
        read_storage(&mut &older[..], older.len() as u64, 5, &spill, &mut found).unwrap();
        let live: Vec<[u8; 32]> = found.live().map(|(k, _)| *k).collect();
        assert_eq!(live, [[1; 32]]);
        let a = fs::read(spill.join(bs58::encode([1u8; 32]).into_string())).unwrap();
        assert_eq!(a, b"new ELF");
        // A storage cut short is refused.
        let cut = &newer[..newer.len() - 3];
        assert!(read_storage(&mut &cut[..], cut.len() as u64, 9, &spill, &mut found).is_err());
        fs::remove_dir_all(&spill).unwrap();
    }
}
