//! GPU residency mapping synchronization (`VICTORY_WAIT_RESIDENT` /
//! `VICTORY_ASYNC_RESIDENT`).
//!
//! D3D12 `CreateHeap` / `CreateCommittedResource` with `CREATE_NOT_RESIDENT` +
//! `MakeResident` queues WDDM VidMm page-table updates asynchronously. Submitting
//! a tiny copy on an aside Copy Queue flushes the VidMm paging FIFO before that
//! queue's fence signals.
//!
//! Previously every single allocation called `mapped()` synchronously under a
//! global `Mutex`, blocking the allocating thread in `WaitForSingleObject`
//! (53,200 stalls / 21.8 s / up to 209.8 ms single stall in a 6-minute run).
//!
//! With `VICTORY_ASYNC_RESIDENT` (default ON):
//! - Buffers and committed textures call [`mapped`] which only bumps an atomic
//!   `PENDING_GEN` (zero CPU wait, zero mutex contention).
//! - Every host command queue calls [`ensure_mapped_on`] right before
//!   `ExecuteCommandLists`: when `PENDING_GEN != FLUSHED_GEN`, one 16-byte
//!   copy is submitted on the aside Copy Queue and the target queue issues a
//!   hardware GPU-side `ID3D12CommandQueue::Wait` on the aside fence — **zero
//!   CPU blocking**, while guaranteeing VidMm paging finished before GPU use.
//! - New 64 MiB texture-pool heaps (`pool.rs`, ~200 calls/session, whose placed
//!   textures can be written into live descriptor heaps while older flights are
//!   already executing) call [`mapped_sync`], which coalesces concurrent callers
//!   and releases the mutex before waiting on the fence.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncMode {
    /// Legacy synchronous `WaitForSingleObject` on every `mapped()` call.
    Off,
    /// Async GPU-queue wait for buffers; coalesced sync for textures & pool heaps.
    BuffersOnly,
    /// Async GPU-queue wait for buffers & committed textures; coalesced sync for pool heaps.
    All,
}

fn async_mode() -> AsyncMode {
    static MODE: OnceLock<AsyncMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ASYNC_RESIDENT").ok().as_deref().map(str::trim) {
        Some("0") => AsyncMode::Off,
        Some("buffers") | Some("BUFFERS") => AsyncMode::BuffersOnly,
        _ => AsyncMode::All,
    })
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before).
pub(super) fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// A queue of its own that new memory is waited for with.
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}

// SAFETY: D3D12 objects are free-threaded; mutations to `Aside::value` and
// submissions on `Aside::queue` are serialized by `ASIDE`.
unsafe impl Send for Aside {}

static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);

/// Monotonic generation bumped by every async [`mapped`] / [`mapped_buffer`] call.
static PENDING_GEN: AtomicU64 = AtomicU64::new(0);
/// Latest `PENDING_GEN` covered by a dummy copy submitted to `Aside::queue`.
static FLUSHED_GEN: AtomicU64 = AtomicU64::new(0);
/// Fence value signaled for `FLUSHED_GEN`.
static SIGNALED_VAL: AtomicU64 = AtomicU64::new(0);
/// Highest fence value known completed on the GPU (lock-free fast-path bound).
static COMPLETED_VAL: AtomicU64 = AtomicU64::new(0);

/// Asynchronous `ID3D12Device3::EnqueueMakeResident` state.
///
/// Serializes only the monotonic `(next_val += 1, EnqueueMakeResident)` pair
/// (microsecond non-blocking WDDM call) so fence signal values never invert
/// across threads; GPU queues wait on `fence` via `ID3D12CommandQueue::Wait`
/// inside [`ensure_mapped_on`] with zero CPU blocking.
struct ResidencyQueue {
    device3: ID3D12Device3,
    fence: ID3D12Fence,
    next_val: Mutex<u64>,
}

// SAFETY: `ID3D12Device3` and `ID3D12Fence` are free-threaded COM objects;
// `next_val` serializes `EnqueueMakeResident` fence ordering.
unsafe impl Send for ResidencyQueue {}
// SAFETY: as above.
unsafe impl Sync for ResidencyQueue {}

static RESIDENCY_QUEUE: OnceLock<Option<ResidencyQueue>> = OnceLock::new();
/// Latest fence value queued via `EnqueueMakeResident`.
static RESIDENCY_SIGNALED: AtomicU64 = AtomicU64::new(0);
/// Highest `RESIDENCY_QUEUE` fence value known completed on the GPU.
static RESIDENCY_COMPLETED: AtomicU64 = AtomicU64::new(0);

fn residency_queue(device: &ID3D12Device) -> Option<&'static ResidencyQueue> {
    RESIDENCY_QUEUE
        .get_or_init(|| {
            let device3: ID3D12Device3 = device.cast().ok()?;
            // SAFETY: plain fence creation on a live device.
            let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
            Some(ResidencyQueue {
                device3,
                fence,
                next_val: Mutex::new(0),
            })
        })
        .as_ref()
}

/// Telemetry: `[sync_calls, sync_us, sync_max_us]`.
static MAPPED_SYNC: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Telemetry: `[async_notes, async_gpu_waits]`.
static MAPPED_ASYNC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Telemetry: `[resident_sync_calls, resident_sync_us, resident_sync_max_us]`.
static RESIDENT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Telemetry: `[resident_async_calls, resident_async_gpu_waits]`.
static RESIDENT_ASYNC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn init_aside(device: &ID3D12Device) -> windows::core::Result<Aside> {
    // SAFETY: plain D3D12 object creation; kept alive inside `Aside::_keep`.
    unsafe {
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
            let mut made: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                state,
                None,
                &mut made,
            )?;
            made.ok_or_else(windows::core::Error::empty)
        };
        let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
        list.CopyBufferRegion(&to, 0, &from, 0, 16);
        list.Close()?;
        Ok(Aside {
            queue,
            list: list.cast()?,
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            value: 0,
            _keep: (allocator, [from, to]),
        })
    }
}

/// Records a new resident buffer allocation (`host/present.rs`) so any queue
/// executing commands after this point waits for VidMm paging on the GPU.
pub(crate) fn mapped_buffer(device: &ID3D12Device) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    if async_mode() == AsyncMode::Off {
        return mapped_sync(device);
    }
    PENDING_GEN.fetch_add(1, Ordering::Release);
    MAPPED_ASYNC[0].fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Records a new resident committed texture (`resource.rs`). Uses async GPU
/// queue fencing in default `All` mode, or coalesced sync in `BuffersOnly`/`Off`.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    if async_mode() == AsyncMode::All {
        PENDING_GEN.fetch_add(1, Ordering::Release);
        MAPPED_ASYNC[0].fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    mapped_sync(device)
}

/// Synchronously waits until all `MakeResident` calls queued so far are mapped
/// into the GPU's address space. Used for new 64 MiB texture-pool heaps
/// (`pool.rs`) whose placed textures may enter live descriptor heaps while older
/// flights are already executing. Releases `ASIDE` before waiting so concurrent
/// callers coalesce onto the same fence instead of serializing GPU round-trips.
pub(crate) fn mapped_sync(device: &ID3D12Device) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    wait_residency_sync(device)?;
    let started = std::time::Instant::now();
    let (fence, target_val) = {
        let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
        if aside.is_none() {
            *aside = Some(init_aside(device)?);
        }
        let a = aside.as_mut().expect("initialized above");
        let pending = PENDING_GEN.load(Ordering::Acquire);
        // SAFETY: `a.list` is a closed copy command list naming live resources in `a._keep`.
        unsafe {
            a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
            a.value += 1;
            a.queue.Signal(&a.fence, a.value)?;
        }
        SIGNALED_VAL.store(a.value, Ordering::Release);
        FLUSHED_GEN.store(pending, Ordering::Release);
        (a.fence.clone(), a.value)
    };
    // Wait outside `ASIDE` so other threads are never blocked behind our sleep.
    // SAFETY: valid D3D12 fence and temporary event handle.
    unsafe {
        let completed = fence.GetCompletedValue();
        if completed < target_val {
            let event = CreateEventW(None, false, false, None)?;
            let res = fence.SetEventOnCompletion(target_val, event);
            if res.is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
            res?;
        }
    }
    COMPLETED_VAL.fetch_max(target_val, Ordering::Release);

    let us = started.elapsed().as_micros() as u64;
    MAPPED_SYNC[0].fetch_add(1, Ordering::Relaxed);
    MAPPED_SYNC[1].fetch_add(us, Ordering::Relaxed);
    MAPPED_SYNC[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED_SYNC[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} sync ({:.1} ms, longest {:.1} ms), {} async notes in {} GPU waits",
            MAPPED_SYNC[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED_SYNC[2].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED_ASYNC[0].load(Ordering::Relaxed),
            MAPPED_ASYNC[1].load(Ordering::Relaxed),
        );
    }
    Ok(())
}

/// Ensures every pending async `MakeResident` recorded via [`resident`],
/// [`mapped`], or [`mapped_buffer`] is resident and mapped before `queue`
/// executes its next command list, using hardware GPU-side
/// `ID3D12CommandQueue::Wait` (zero CPU blocking).
#[inline]
pub(crate) fn ensure_mapped_on(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if !wait_resident() || async_mode() == AsyncMode::Off {
        return;
    }
    let res_target = RESIDENCY_SIGNALED.load(Ordering::Acquire);
    let need_res = res_target > RESIDENCY_COMPLETED.load(Ordering::Acquire);
    let pending = PENDING_GEN.load(Ordering::Acquire);
    let need_aside = pending != FLUSHED_GEN.load(Ordering::Acquire)
        || SIGNALED_VAL.load(Ordering::Acquire) > COMPLETED_VAL.load(Ordering::Acquire);
    if !need_res && !need_aside {
        return;
    }
    if need_res {
        ensure_residency_on(device, queue, res_target);
    }
    if need_aside {
        ensure_mapped_slow(device, queue);
    }
}

#[cold]
fn ensure_residency_on(device: &ID3D12Device, queue: &ID3D12CommandQueue, target: u64) {
    let Some(rq) = residency_queue(device) else {
        return;
    };
    // SAFETY: valid D3D12 fence.
    let done = unsafe { rq.fence.GetCompletedValue() };
    if done >= target {
        RESIDENCY_COMPLETED.fetch_max(done, Ordering::Release);
        return;
    }
    // SAFETY: `queue` and `rq.fence` belong to the same D3D12 device.
    if let Err(e) = unsafe { queue.Wait(&rq.fence, target) } {
        tracing::warn!(error = %e, "async EnqueueMakeResident queue.Wait failed");
        return;
    }
    let waits = RESIDENT_ASYNC[1].fetch_add(1, Ordering::Relaxed) + 1;
    if waits == 1 || waits.is_multiple_of(1000) {
        tracing::info!(
            "async EnqueueMakeResident (VICTORY_ASYNC_RESIDENT=1): {} resources batched into {waits} GPU-side queue waits (0 ms CPU stall)",
            RESIDENT_ASYNC[0].load(Ordering::Relaxed),
        );
    }
}

/// Synchronously waits for any previously enqueued `EnqueueMakeResident` calls
/// to finish on the GPU without double-incrementing residency refcounts.
pub(crate) fn wait_residency_sync(device: &ID3D12Device) -> windows::core::Result<()> {
    let target = RESIDENCY_SIGNALED.load(Ordering::Acquire);
    if target <= RESIDENCY_COMPLETED.load(Ordering::Acquire) {
        return Ok(());
    }
    let Some(rq) = residency_queue(device) else {
        return Ok(());
    };
    // SAFETY: valid D3D12 fence and temporary event handle.
    unsafe {
        let completed = rq.fence.GetCompletedValue();
        if completed < target {
            let event = CreateEventW(None, false, false, None)?;
            let res = rq.fence.SetEventOnCompletion(target, event);
            if res.is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
            res?;
        }
    }
    RESIDENCY_COMPLETED.fetch_max(target, Ordering::Release);
    Ok(())
}

#[cold]
fn ensure_mapped_slow(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    if aside.is_none() {
        match init_aside(device) {
            Ok(a) => *aside = Some(a),
            Err(e) => {
                tracing::warn!(error = %e, "async residency fence init failed");
                return;
            }
        }
    }
    let Some(a) = aside.as_mut() else {
        return;
    };
    let pending = PENDING_GEN.load(Ordering::Acquire);
    if pending != FLUSHED_GEN.load(Ordering::Acquire) {
        // SAFETY: `a.list` is a closed copy command list naming live resources.
        let signalled = unsafe {
            a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
            a.value += 1;
            a.queue.Signal(&a.fence, a.value)
        };
        if let Err(e) = signalled {
            tracing::warn!(error = %e, "async residency fence signal failed");
            return;
        }
        SIGNALED_VAL.store(a.value, Ordering::Release);
        FLUSHED_GEN.store(pending, Ordering::Release);
    }
    // SAFETY: valid D3D12 fence and target command queue.
    let done = unsafe { a.fence.GetCompletedValue() };
    if done >= a.value {
        COMPLETED_VAL.fetch_max(done, Ordering::Release);
        return;
    }
    // GPU-side cross-queue wait: zero CPU stalling.
    // SAFETY: `queue` and `a.fence` belong to the same D3D12 device.
    if let Err(e) = unsafe { queue.Wait(&a.fence, a.value) } {
        tracing::warn!(error = %e, "async residency queue.Wait failed");
        return;
    }
    let waits = MAPPED_ASYNC[1].fetch_add(1, Ordering::Relaxed) + 1;
    if waits == 1 || waits.is_multiple_of(1000) {
        tracing::info!(
            "async residency fence (VICTORY_ASYNC_RESIDENT=1): {} allocations batched into {waits} GPU-side queue waits (0 ms CPU stall)",
            MAPPED_ASYNC[0].load(Ordering::Relaxed),
        );
    }
}

/// Makes new memory (created with [`not_resident`]) resident.
///
/// With `VICTORY_ASYNC_RESIDENT` (default ON), uses non-blocking
/// `ID3D12Device3::EnqueueMakeResident` signaled onto a dedicated residency
/// fence that [`ensure_mapped_on`] waits for on the GPU queue (0 ms CPU stall).
/// Falls back to [`resident_sync`] when disabled or on devices without
/// `ID3D12Device3`.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    if async_mode() != AsyncMode::Off
        && let Some(rq) = residency_queue(device)
    {
        let pageable: ID3D12Pageable = object.cast()?;
        let mut guard = rq.next_val.lock().unwrap_or_else(|e| e.into_inner());
        let val = *guard + 1;
        // SAFETY: live device3, pageable resource, and fence; monotonic `val`
        // serialized by `rq.next_val` so fence signaling never inverts.
        unsafe {
            rq.device3.EnqueueMakeResident(
                D3D12_RESIDENCY_FLAG_NONE,
                &[Some(pageable)],
                &rq.fence,
                val,
            )?;
        }
        *guard = val;
        RESIDENCY_SIGNALED.store(val, Ordering::Release);
        drop(guard);
        RESIDENT_ASYNC[0].fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    resident_sync(device, object)
}

/// Synchronously makes new memory (created with [`not_resident`]) resident
/// before returning. Used for 64 MiB texture-pool heaps (`pool.rs`) and as
/// fallback when `VICTORY_ASYNC_RESIDENT=0`.
pub(crate) fn resident_sync(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for synchronously (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_mode_defaults_to_all() {
        assert_eq!(async_mode(), AsyncMode::All);
    }
}
