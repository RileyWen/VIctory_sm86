//! Which processors our own threads run on: hybrid P/E-core selection and
//! physical-core SMT isolation on homogeneous multi-core CPUs (`VICTORY_CORE_LAYOUT`).
//! `cpu_sets` and `keep_on_fast_cores` are based on fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CpuSetEntry {
    id: u32,
    core_index: u8,
    efficiency_class: u8,
}

/// Role-based soft CPU Set assignment (`SetThreadSelectedCpuSets`).
/// Isolates the critical-path `victory-submit` thread on Physical Core 0
/// (preventing HT sibling L1/L2/AVX2 contention), spreads `victory-wide`
/// workers across distinct physical cores, keeps `thin`/`relay`/`land` off
/// Core 0, and confines background shader compilation to E-cores or the last
/// two physical cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoreRole {
    /// `victory-submit`: dedicated to Physical Core 0 primary logical CPU.
    Submit,
    /// `victory-wide-{idx}`: each worker pinned to a distinct non-Core-0 physical core primary.
    Wide(usize),
    /// `victory-relay`, `victory-land`, `victory-late-wait`, `victory-heap`, `victory-aside`:
    /// all fast physical cores except Core 0.
    RelayLand,
    /// `victory-list` (`thin`): all cores except Core 0 (full throughput, zero Core 0 HT pollution).
    ThinList,
    /// `victory-pipelines`: E-cores on hybrid CPUs, or last 2 physical cores on homogeneous >=4C CPUs.
    BackgroundCompile,
    /// `dstorage` IO/decompression workers: E-cores or Cores 2..N (avoids Core 0 and Core 1).
    BackgroundIo,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct CoreLayout {
    fast_cores: Vec<Vec<u32>>,
    slow_cores: Vec<Vec<u32>>,
}

impl CoreLayout {
    fn from_entries(entries: &[CpuSetEntry]) -> Self {
        use std::collections::BTreeMap;
        if entries.is_empty() {
            return Self::default();
        }
        let best = entries.iter().map(|e| e.efficiency_class).max().unwrap_or(0);
        let mut fast_map: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
        let mut slow_map: BTreeMap<(u8, u8), Vec<u32>> = BTreeMap::new();
        for &e in entries {
            if e.efficiency_class == best {
                fast_map.entry(e.core_index).or_default().push(e.id);
            } else {
                slow_map.entry((e.efficiency_class, e.core_index)).or_default().push(e.id);
            }
        }
        let mut fast_cores: Vec<Vec<u32>> = fast_map.into_values().collect();
        for ids in &mut fast_cores {
            ids.sort_unstable();
        }
        let mut slow_cores: Vec<Vec<u32>> = slow_map.into_values().collect();
        for ids in &mut slow_cores {
            ids.sort_unstable();
        }
        Self { fast_cores, slow_cores }
    }

    fn total_logical(&self) -> usize {
        self.fast_cores.iter().map(Vec::len).sum::<usize>()
            + self.slow_cores.iter().map(Vec::len).sum::<usize>()
    }

    /// Returns the soft CPU Set IDs for `role`, or an empty `Vec` if the
    /// machine has fewer than 4 fast physical cores (no isolation applied).
    fn sets_for(&self, role: CoreRole) -> Vec<u32> {
        let n = self.fast_cores.len();
        if n < 4 {
            // Hybrid CPUs with <4 P-cores still fall back to legacy fast-core
            // selection via `fast_of`.
            return Vec::new();
        }
        match role {
            CoreRole::Submit => vec![self.fast_cores[0][0]],
            CoreRole::Wide(idx) => {
                let pool = &self.fast_cores[1..];
                vec![pool[idx % pool.len()][0]]
            }
            CoreRole::RelayLand => self.fast_cores[1..].iter().flatten().copied().collect(),
            CoreRole::ThinList => self.fast_cores[1..]
                .iter()
                .chain(self.slow_cores.iter())
                .flatten()
                .copied()
                .collect(),
            CoreRole::BackgroundCompile => {
                if !self.slow_cores.is_empty() {
                    self.slow_cores.iter().flatten().copied().collect()
                } else {
                    self.fast_cores[n - 2..].iter().flatten().copied().collect()
                }
            }
            CoreRole::BackgroundIo => {
                if !self.slow_cores.is_empty() {
                    self.slow_cores.iter().flatten().copied().collect()
                } else {
                    let start = 2.min(n - 2);
                    self.fast_cores[start..].iter().flatten().copied().collect()
                }
            }
        }
    }
}

/// The system's processor sets of group 0: id, physical core index, and efficiency class.
fn cpu_sets_detailed() -> Vec<CpuSetEntry> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push(CpuSetEntry {
                id: set.Id,
                core_index: set.CoreIndex,
                efficiency_class: set.EfficiencyClass,
            });
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too (legacy hybrid fallback).
#[cfg(test)]
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// Whether physical-core topology isolation is enabled (`VICTORY_CORE_LAYOUT=0` disables).
fn core_layout_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CORE_LAYOUT").is_none_or(|v| v != "0") && stage() > 0
    })
}

fn layout() -> &'static CoreLayout {
    static LAYOUT: std::sync::OnceLock<CoreLayout> = std::sync::OnceLock::new();
    LAYOUT.get_or_init(|| {
        let entries = cpu_sets_detailed();
        let l = CoreLayout::from_entries(&entries);
        tracing::info!(
            fast_cores = l.fast_cores.len(),
            slow_cores = l.slow_cores.len(),
            logical_cpus = l.total_logical(),
            active = l.fast_cores.len() >= 4 && core_layout_on(),
            "CPU physical-core topology layout (VICTORY_CORE_LAYOUT=0 disables)"
        );
        l
    })
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Assigns the calling thread a soft physical-core CPU Set layout for `role`.
pub(crate) fn assign_role(what: &str, role: CoreRole) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if matches!(role, CoreRole::RelayLand | CoreRole::Wide(_))
        && let Some(priority) = helper_priority()
    {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if !core_layout_on() {
        return;
    }
    let l = layout();
    let ids = l.sets_for(role);
    if ids.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own CPU Set IDs.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, ?role, error = %std::io::Error::last_os_error(), "could not apply CPU core layout");
    } else {
        tracing::debug!(what, ?role, sets = ?ids, "applied CPU core layout (VICTORY_CORE_LAYOUT)");
    }
}

/// Public hook for `victory-hle` background IO/decompression threads (`dstorage`)
/// to stay off Physical Core 0 (`victory-submit`).
pub fn isolate_background_io(what: &str) {
    assign_role(what, CoreRole::BackgroundIo);
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// fast non-Core-0 cores (or P-cores on hybrid CPUs).
pub(crate) fn keep_on_fast_cores(what: &str) {
    if core_layout_on() {
        assign_role(what, CoreRole::RelayLand);
    } else {
        ask_legacy_hybrid(what, 1);
    }
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    if core_layout_on() {
        assign_role(what, CoreRole::RelayLand);
    } else {
        ask_legacy_hybrid(what, 2);
    }
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    if core_layout_on() {
        assign_role(what, CoreRole::ThinList);
    } else {
        ask_legacy_hybrid(what, 3);
    }
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask_legacy_hybrid(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    let l = layout();
    if l.slow_cores.is_empty() {
        return;
    }
    let fast: Vec<u32> = l.fast_cores.iter().flatten().copied().collect();
    let of = l.total_logical();
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets_detailed().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn homogeneous_6c_12t_isolates_submit_and_spreads_wide_without_ht_collision() {
        // Simulates i7-8700: 6 physical cores (CoreIndex 0..6), 2 HT threads each.
        let mut entries = Vec::new();
        for c in 0u8..6 {
            let base = 256 + u32::from(c) * 2;
            entries.push(CpuSetEntry { id: base, core_index: c, efficiency_class: 0 });
            entries.push(CpuSetEntry { id: base + 1, core_index: c, efficiency_class: 0 });
        }
        let l = CoreLayout::from_entries(&entries);
        assert_eq!(l.fast_cores.len(), 6);
        assert!(l.slow_cores.is_empty());

        let submit = l.sets_for(CoreRole::Submit);
        assert_eq!(submit, vec![256]);
        let core0_ids = [256u32, 257u32];

        // 4 wide workers spread across distinct physical cores 1..=4 (primary HT only).
        let wides: Vec<Vec<u32>> = (0..4).map(|i| l.sets_for(CoreRole::Wide(i))).collect();
        assert_eq!(wides, vec![vec![258], vec![260], vec![262], vec![264]]);

        // RelayLand, ThinList, BackgroundCompile, BackgroundIo must NEVER include either HT of Core 0.
        for role in [
            CoreRole::RelayLand,
            CoreRole::ThinList,
            CoreRole::BackgroundCompile,
            CoreRole::BackgroundIo,
        ] {
            let sets = l.sets_for(role);
            assert!(!sets.is_empty(), "{role:?} should have assigned sets");
            assert!(
                sets.iter().all(|id| !core0_ids.contains(id)),
                "{role:?} must not overlap Core 0 HTs: {sets:?}"
            );
        }
        // BackgroundCompile confined to last 2 physical cores (Cores 4 & 5: IDs 264..=267).
        assert_eq!(l.sets_for(CoreRole::BackgroundCompile), vec![264, 265, 266, 267]);
        // BackgroundIo confined to Cores 2..=5 (IDs 260..=267).
        assert_eq!(l.sets_for(CoreRole::BackgroundIo), vec![260, 261, 262, 263, 264, 265, 266, 267]);
    }

    #[test]
    fn hybrid_p_and_e_cores_confine_compile_to_e_cores() {
        // 6 P-cores (2 HT each, eff=1) + 4 E-cores (1 thread each, eff=0).
        let mut entries = Vec::new();
        for c in 0u8..6 {
            let base = 256 + u32::from(c) * 2;
            entries.push(CpuSetEntry { id: base, core_index: c, efficiency_class: 1 });
            entries.push(CpuSetEntry { id: base + 1, core_index: c, efficiency_class: 1 });
        }
        for e in 0u8..4 {
            entries.push(CpuSetEntry { id: 268 + u32::from(e), core_index: 6 + e, efficiency_class: 0 });
        }
        let l = CoreLayout::from_entries(&entries);
        assert_eq!(l.fast_cores.len(), 6);
        assert_eq!(l.slow_cores.len(), 4);
        assert_eq!(l.sets_for(CoreRole::Submit), vec![256]);
        assert_eq!(l.sets_for(CoreRole::BackgroundCompile), vec![268, 269, 270, 271]);
        assert_eq!(l.sets_for(CoreRole::BackgroundIo), vec![268, 269, 270, 271]);
        assert!(!l.sets_for(CoreRole::RelayLand).contains(&256));
        assert!(!l.sets_for(CoreRole::RelayLand).contains(&257));
    }

    #[test]
    fn tiny_2_core_cpu_returns_empty_unrestricted() {
        let entries = [
            CpuSetEntry { id: 256, core_index: 0, efficiency_class: 0 },
            CpuSetEntry { id: 257, core_index: 1, efficiency_class: 0 },
        ];
        let l = CoreLayout::from_entries(&entries);
        assert!(l.sets_for(CoreRole::Submit).is_empty());
        assert!(l.sets_for(CoreRole::BackgroundCompile).is_empty());
    }
}
