//! Windows Multimedia Class Scheduler Service (MMCSS) registration for
//! real-time audio threads (`"Pro Audio"`).
//!
//! Under 100% CPU load on 6-core systems, normal- or even above-normal-priority
//! audio threads compete with Victory's GPU helpers and THIN workers, causing
//! WASAPI buffer underruns (audible crackling/tearing). Registering audio
//! decoding and title mixer threads with MMCSS `"Pro Audio"` places them in
//! Windows' real-time multimedia scheduling class alongside `audiodg.exe`.
//!
//! Toggle: `VICTORY_AUDIO_MMCSS=0` disables MMCSS registration.

use std::cell::Cell;
use std::sync::OnceLock;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AUDIO_MMCSS").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type AvSetMmThreadCharacteristicsW =
        unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
    type AvSetMmThreadPriority = unsafe extern "system" fn(*mut c_void, i32) -> i32;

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
}

/// Ensures the calling thread is registered once with Windows MMCSS `"Pro Audio"`
/// (fast 1-branch TLS check on all subsequent calls).
#[inline]
pub(crate) fn ensure_pro_audio() {
    thread_local! {
        static DONE: Cell<bool> = const { Cell::new(false) };
    }
    if DONE.with(Cell::get) {
        return;
    }
    DONE.with(|d| d.set(true));
    if !enabled() {
        return;
    }
    #[cfg(windows)]
    {
        let ok = win::register_current_thread();
        tracing::debug!(ok, "audio thread registered with MMCSS Pro Audio");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_pro_audio_is_idempotent() {
        ensure_pro_audio();
        ensure_pro_audio();
    }
}
