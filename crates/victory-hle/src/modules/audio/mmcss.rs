//! Windows real-time audio scheduling helpers:
//!
//! 1. [`ensure_pro_audio`]: registers **dedicated pure-audio threads** (such as
//!    `victory XMA decoder`) with Windows MMCSS `"Pro Audio"`. Never call this on
//!    general-purpose title worker threads — heavy non-audio work inside MMCSS
//!    exhausts Windows' 80% `SystemResponsiveness` quota and triggers 10 ms
//!    periodic throttling of all `"Pro Audio"` threads including `audiodg.exe`.
//! 2. [`PriorityGuard`]: lightweight RAII boost to `THREAD_PRIORITY_HIGHEST`
//!    for the duration of a single `XApuEnqueueCommand` / `XDspSubmitCommand`
//!    call, restoring the thread's original priority on exit with zero MMCSS
//!    quota pollution.
//! 3. [`ensure_timer_1ms`]: requests 1 ms OS timer resolution via
//!    `winmm.dll::timeBeginPeriod(1)` so `park_timeout(2ms)` wakes reliably
//!    instead of drifting to Windows' default 15.6 ms tick.
//!
//! Toggles:
//! - `VICTORY_AUDIO_MMCSS=0` disables MMCSS registration.
//! - `VICTORY_AUDIO_TIMER_1MS=0` disables `timeBeginPeriod(1)`.

use std::cell::Cell;
use std::sync::OnceLock;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AUDIO_MMCSS").is_none_or(|v| v != "0"))
}

fn timer_1ms_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AUDIO_TIMER_1MS").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;

    type AvSetMmThreadCharacteristicsW =
        unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
    type AvSetMmThreadPriority = unsafe extern "system" fn(*mut c_void, i32) -> i32;
    type TimeBeginPeriod = unsafe extern "system" fn(u32) -> u32;

    struct Avrt {
        set_char: AvSetMmThreadCharacteristicsW,
        set_prio: Option<AvSetMmThreadPriority>,
    }

    fn avrt() -> Option<&'static Avrt> {
        static API: OnceLock<Option<Avrt>> = OnceLock::new();
        API.get_or_init(|| {
            let name: Vec<u16> = "avrt.dll\0".encode_utf16().collect();
            // SAFETY: null-terminated UTF-16 DLL name; `avrt.dll` stays loaded for process lifetime.
            let module = unsafe { LoadLibraryW(name.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: valid module handle and null-terminated ASCII export names.
            let set_char = unsafe { GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()) }?;
            let set_prio = unsafe { GetProcAddress(module, c"AvSetMmThreadPriority".as_ptr().cast()) };
            Some(Avrt {
                // SAFETY: matches Win32 `AvSetMmThreadCharacteristicsW` signature.
                set_char: unsafe { std::mem::transmute::<_, AvSetMmThreadCharacteristicsW>(set_char) },
                // SAFETY: matches Win32 `AvSetMmThreadPriority` signature.
                set_prio: set_prio.map(|f| unsafe { std::mem::transmute::<_, AvSetMmThreadPriority>(f) }),
            })
        })
        .as_ref()
    }

    pub(super) fn register_current_thread() -> bool {
        let Some(api) = avrt() else {
            return false;
        };
        let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
        let mut task_index = 0u32;
        // SAFETY: valid UTF-16 task name and writable task_index; handle stays active for the audio thread's lifetime.
        let handle = unsafe { (api.set_char)(task.as_ptr(), &mut task_index) };
        if handle.is_null() {
            return false;
        }
        if let Some(set_prio) = api.set_prio {
            const AVRT_PRIORITY_HIGH: i32 = 1;
            // SAFETY: valid MMCSS handle returned by `AvSetMmThreadCharacteristicsW`.
            unsafe { set_prio(handle, AVRT_PRIORITY_HIGH) };
        }
        true
    }

    pub(super) fn request_timer_1ms() -> bool {
        let name: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
        // SAFETY: null-terminated UTF-16 DLL name; stays loaded for process lifetime.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return false;
        }
        // SAFETY: valid module handle and null-terminated ASCII export name.
        let Some(proc) = (unsafe { GetProcAddress(module, c"timeBeginPeriod".as_ptr().cast()) }) else {
            return false;
        };
        // SAFETY: matches Win32 `MMRESULT timeBeginPeriod(UINT uPeriod)`.
        let begin_period: TimeBeginPeriod = unsafe { std::mem::transmute(proc) };
        // TIMERR_NOERROR == 0.
        unsafe { begin_period(1) == 0 }
    }

    pub(super) fn boost_highest() -> Option<i32> {
        // SAFETY: querying and adjusting the calling thread's own priority.
        unsafe {
            let thread = GetCurrentThread();
            let prev = GetThreadPriority(thread);
            if prev == THREAD_PRIORITY_ERROR_RETURN || prev >= THREAD_PRIORITY_HIGHEST {
                return None;
            }
            if SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST) != 0 {
                Some(prev)
            } else {
                None
            }
        }
    }

    pub(super) fn restore_priority(prev: i32) {
        // SAFETY: restoring the calling thread's own previous priority.
        unsafe {
            SetThreadPriority(GetCurrentThread(), prev);
        }
    }
}

/// Ensures a **dedicated pure-audio thread** is registered once with Windows
/// MMCSS `"Pro Audio"`. Returns `true` when MMCSS is active on this thread.
#[inline]
pub(crate) fn ensure_pro_audio() -> bool {
    thread_local! {
        static STATE: Cell<u8> = const { Cell::new(0) }; // 0 = unset, 1 = failed/off, 2 = active
    }
    let state = STATE.with(Cell::get);
    if state != 0 {
        return state == 2;
    }
    if !enabled() {
        STATE.with(|s| s.set(1));
        return false;
    }
    #[cfg(windows)]
    let ok = {
        let ok = win::register_current_thread();
        tracing::debug!(ok, "dedicated audio thread registered with MMCSS Pro Audio");
        ok
    };
    #[cfg(not(windows))]
    let ok = false;
    STATE.with(|s| s.set(if ok { 2 } else { 1 }));
    ok
}

/// Requests 1 ms Windows system timer resolution once per process so short
/// audio decoder sleeps (`park_timeout(2 ms)`) do not drift to 15.6 ms.
#[inline]
pub(crate) fn ensure_timer_1ms() {
    static DONE: OnceLock<bool> = OnceLock::new();
    let _ = DONE.get_or_init(|| {
        if !timer_1ms_enabled() {
            return false;
        }
        #[cfg(windows)]
        {
            let ok = win::request_timer_1ms();
            tracing::debug!(ok, "requested 1 ms OS timer period for audio decoding");
            ok
        }
        #[cfg(not(windows))]
        {
            false
        }
    });
}

/// Scoped priority boost to `THREAD_PRIORITY_HIGHEST` for short title-thread
/// audio decode/convolution calls without enrolling general-purpose worker
/// threads into MMCSS.
pub(crate) struct PriorityGuard {
    #[cfg(windows)]
    prev: Option<i32>,
}

impl PriorityGuard {
    #[inline]
    pub(crate) fn boost() -> Self {
        #[cfg(windows)]
        {
            Self {
                prev: win::boost_highest(),
            }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }
}

impl Drop for PriorityGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(prev) = self.prev {
            win::restore_priority(prev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_pro_audio_is_idempotent() {
        let first = ensure_pro_audio();
        let second = ensure_pro_audio();
        assert_eq!(first, second);
    }

    #[test]
    fn ensure_timer_1ms_is_idempotent() {
        ensure_timer_1ms();
        ensure_timer_1ms();
    }

    #[cfg(windows)]
    #[test]
    fn priority_guard_restores_previous_priority() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
        // SAFETY: querying current thread priority.
        let before = unsafe { GetThreadPriority(GetCurrentThread()) };
        {
            let _guard = PriorityGuard::boost();
        }
        // SAFETY: querying current thread priority.
        let after = unsafe { GetThreadPriority(GetCurrentThread()) };
        assert_eq!(before, after);
    }
}
