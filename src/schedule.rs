//! How the census runs its programs: on a fixed number of workers, in the order given, each one
//! started only once the memory it is expected to need fits beside what those running are
//! expected to need (`MemoryGate`).
//!
//! The workers are plain threads, not rayon's. A program's analysis runs its own parallel work on
//! rayon's pool, and a rayon thread waiting for that work runs any rayon job queued meanwhile: were
//! the programs rayon jobs, it would start further programs past the gate, and hold each one it
//! had started until the one it took on top finished.

use anyhow::{Context, Result, bail};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// What a program's scan is expected to need, per byte of its ELF: above every sample measured,
/// whose peaks were a 7.5 MiB base and 26 to 84 bytes per byte of ELF (`scan-one`, one thread).
pub const EXPECTED_BYTES_PER_ELF_BYTE: u64 = 100;

/// The memory the system has for new work, as Linux counts it (`MemAvailable`).
pub fn available_memory() -> Result<u64> {
    let meminfo = fs::read_to_string("/proc/meminfo").context("reading /proc/meminfo")?;
    let Some(line) = meminfo.lines().find(|l| l.starts_with("MemAvailable:")) else {
        bail!("no MemAvailable in /proc/meminfo");
    };
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .context("MemAvailable without a value")?
        .parse()
        .context("MemAvailable not a number")?;
    Ok(kib * 1024)
}

/// Memory shared out among the programs running, by what each is expected to need.
pub struct MemoryGate {
    budget: u64,
    in_use: Mutex<u64>,
    freed: Condvar,
}

/// Memory held by one program while it runs; given back when dropped.
pub struct Held<'a> {
    gate: &'a MemoryGate,
    bytes: u64,
}

impl MemoryGate {
    pub fn new(budget: u64) -> MemoryGate {
        MemoryGate {
            budget,
            in_use: Mutex::new(0),
            freed: Condvar::new(),
        }
    }

    /// Wait until `bytes` fit beside what is held, and hold them. More than the whole budget is
    /// held as the whole budget: it waits until nothing else is held, and runs alone.
    pub fn hold(&self, bytes: u64) -> Held<'_> {
        let bytes = bytes.min(self.budget);
        let mut in_use = self.in_use.lock().unwrap();
        while *in_use + bytes > self.budget {
            in_use = self.freed.wait(in_use).unwrap();
        }
        *in_use += bytes;
        Held { gate: self, bytes }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        *self.gate.in_use.lock().unwrap() -= self.bytes;
        self.gate.freed.notify_all();
    }
}

/// `job` of each of `items`, run on `workers` threads, started in the order of `items`, each once
/// `gate` holds what `expected` says it needs; `done` is called as each finishes. A program waiting
/// for memory holds up those after it, so that a large one is not passed over for ever by smaller
/// ones: given largest first, those after it need no more.
pub fn run<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    gate: &MemoryGate,
    expected: impl Fn(&T) -> u64 + Sync,
    job: impl Fn(&T) -> R + Sync,
    done: impl Fn() + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let admitted = Mutex::new(());
    let finished: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
        let worker = || {
            let mut mine = Vec::new();
            loop {
                // Taking the next item and waiting for its memory happen together, so that items
                // start in order.
                let (i, held) = {
                    let _turn = admitted.lock().unwrap();
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    (i, gate.hold(expected(item)))
                };
                mine.push((i, job(&items[i])));
                drop(held);
                done();
            }
            mine
        };
        let handles: Vec<_> = (0..workers.max(1)).map(|_| scope.spawn(worker)).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    for (i, r) in finished.into_iter().flatten() {
        out[i] = Some(r);
    }
    out.into_iter()
        .map(|r| r.expect("every item is run"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    #[test]
    fn programs_run_together_only_as_far_as_their_memory_fits() {
        let gate = MemoryGate::new(10);
        let (now, most) = (AtomicU64::new(0), AtomicU64::new(0));
        let sizes = [8, 6, 4, 4, 2, 2, 1, 1, 1];
        let out = run(
            &sizes,
            4,
            &gate,
            |&s| s,
            |&s| {
                most.fetch_max(now.fetch_add(s, Ordering::SeqCst) + s, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
                now.fetch_sub(s, Ordering::SeqCst);
                s * 2
            },
            || {},
        );
        assert_eq!(out, sizes.map(|s| s * 2));
        assert!(most.load(Ordering::SeqCst) <= 10);
    }

    #[test]
    fn a_program_needing_more_than_the_budget_runs_alone() {
        let gate = MemoryGate::new(10);
        let (now, alone) = (AtomicU64::new(0), AtomicU64::new(0));
        let sizes = [50, 3, 3];
        run(
            &sizes,
            3,
            &gate,
            |&s| s,
            |&s| {
                let others = now.fetch_add(1, Ordering::SeqCst);
                if s == 50 {
                    alone.store(u64::from(others == 0), Ordering::SeqCst);
                }
                std::thread::sleep(Duration::from_millis(5));
                now.fetch_sub(1, Ordering::SeqCst);
            },
            || {},
        );
        assert_eq!(alone.load(Ordering::SeqCst), 1);
    }
}
