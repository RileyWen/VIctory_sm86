//! Dynamic sampler descriptor table pool for shader immediate samplers.
//!
//! Translated console shaders bind immediate samplers at `s<n>, space0`
//! (`victory_shader::emit::SAMPLER_SPACE`). Instead of declaring them as
//! `D3D12_STATIC_SAMPLER_DESC` (whose driver-internal table slots NVIDIA bakes
//! into `ID3D12PipelineLibrary` blobs, causing silent cross-process sampler
//! corruption unless static samplers are excluded from the library), Phase J
//! binds them via `D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE` ranges of type
//! `D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER` with `NumStaticSamplers == 0`.
//!
//! Each shader-visible sampler heap (`HostHeap` when `sampler == true`, plus
//! `Host::fallback_sampler_heap()`) is sized to `HOST_SAMPLER_HEAP_SIZE` (2048)
//! and embeds a [`SamplerTablePool`] that deduplicates contiguous runs of
//! immediate samplers (including sub-slice reuse) into write-once descriptor
//! slots.

use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use victory_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D12::*;

/// D3D12 hardware maximum for shader-visible sampler descriptor heaps
/// (`D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE`).
pub(crate) const HOST_SAMPLER_HEAP_SIZE: u32 = 2048;

/// Host-normalized immediate sampler description words:
/// `[filter, address_u, address_v, address_w, mip_lod_bias_bits,
///   max_anisotropy, comparison, border, min_lod_bits, max_lod_bits]`.
pub(crate) type SamplerKey = [u32; 10];

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Encodes a translated shader's [`StaticSampler`] into a host-normalized
/// [`SamplerKey`].
pub(crate) fn sampler_key(s: &StaticSampler, aniso_point_mip_supported: bool) -> SamplerKey {
    let [u, v, w] = s.address;
    [
        s.filter_for_host(aniso_point_mip_supported),
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// Converts a host-normalized [`SamplerKey`] into an equivalent
/// [`D3D12_SAMPLER_DESC`] losslessly.
pub(crate) fn to_sampler_desc(k: &SamplerKey) -> D3D12_SAMPLER_DESC {
    let border_color = match k[7] {
        1 => [0.0, 0.0, 0.0, 1.0], // D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK
        2 => [1.0, 1.0, 1.0, 1.0], // D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE
        _ => [0.0, 0.0, 0.0, 0.0], // D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK
    };
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(k[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(k[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(k[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(k[3] as i32),
        MipLODBias: f32::from_bits(k[4]),
        MaxAnisotropy: k[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(k[6] as i32),
        BorderColor: border_color,
        MinLOD: f32::from_bits(k[8]),
        MaxLOD: f32::from_bits(k[9]),
    }
}

/// Pure slot allocator backing [`SamplerTablePool`], separated from D3D12
/// calls so deduplication, sub-slice reuse, and collision handling can be
/// unit-tested directly.
#[derive(Debug)]
struct SamplerTableAlloc {
    /// Private tail mode (`title_count < total`): allocates upward inside
    /// `[reserved_start..total)`, completely disjoint from the title's slots.
    /// Shared top-down mode (`title_count == total`): allocates downward from
    /// `total` toward `0`, tracking collisions with title writes.
    top_down: bool,
    /// Next free slot: grows upward toward `end` when `!top_down`, shrinks
    /// downward toward `min_free` when `top_down`.
    cursor: u32,
    /// Upper bound (exclusive) of the heap (`HOST_SAMPLER_HEAP_SIZE`).
    end: u32,
    /// Lowest slot available in `top_down` mode (`0` initially; raised past
    /// any title-written slot that stays below `cursor`).
    min_free: u32,
    /// Contiguous written runs `(base_slot, keys)` for sub-slice matching.
    blocks: Vec<(u32, Vec<SamplerKey>)>,
    /// Fast exact-run lookup (`keys -> base_slot`).
    cache: HashMap<Box<[SamplerKey]>, u32>,
    /// Total sampler descriptors written into the pool.
    written_total: u32,
}

impl SamplerTableAlloc {
    fn new(title_count: u32, total: u32) -> Self {
        let top_down = title_count >= total;
        let cursor = if top_down { total } else { title_count };
        Self {
            top_down,
            cursor,
            end: total,
            min_free: 0,
            blocks: Vec::new(),
            cache: HashMap::new(),
            written_total: 0,
        }
    }

    /// Looks up a previously cached exact run.
    fn get_cached(&self, keys: &[SamplerKey]) -> Option<u32> {
        self.cache.get(keys).copied()
    }

    /// Resolves `keys` to a contiguous base slot in the heap, returning
    /// `(base_slot, newly_allocated)`. When `newly_allocated` is `true`, the
    /// caller must populate slots `base_slot .. base_slot + keys.len()` via
    /// `ID3D12Device::CreateSampler`.
    fn alloc_or_find(&mut self, keys: &[SamplerKey]) -> Option<(u32, bool)> {
        if keys.is_empty() {
            return None;
        }
        if let Some(&slot) = self.cache.get(keys) {
            return Some((slot, false));
        }
        // Sub-slice reuse: if an existing contiguous block already contains
        // `keys`, reuse its exact descriptor range without allocating new slots.
        for (base, block) in &self.blocks {
            if let Some(pos) = block.windows(keys.len()).position(|w| w == keys) {
                let slot = *base + pos as u32;
                self.cache.insert(keys.into(), slot);
                return Some((slot, false));
            }
        }
        let n = u32::try_from(keys.len()).ok()?;
        let base = if self.top_down {
            let new_cursor = self.cursor.checked_sub(n)?;
            if new_cursor < self.min_free {
                return None;
            }
            self.cursor = new_cursor;
            self.blocks.push((new_cursor, keys.to_vec()));
            new_cursor
        } else {
            let next = self.cursor.checked_add(n)?;
            if next > self.end {
                return None;
            }
            let base = self.cursor;
            self.cursor = next;
            if let Some((b_start, b_keys)) = self.blocks.last_mut()
                && *b_start + b_keys.len() as u32 == base
            {
                b_keys.extend_from_slice(keys);
            } else {
                self.blocks.push((base, keys.to_vec()));
            }
            base
        };
        self.written_total += n;
        self.cache.insert(keys.into(), base);
        Some((base, true))
    }

    /// Records that the title wrote to `slot` in shared top-down mode.
    /// Returns `true` if the write collided with an already-allocated pool slot
    /// (invalidating the pool's top-down cache).
    fn note_title_write(&mut self, slot: u32) -> bool {
        if !self.top_down {
            return false;
        }
        if slot >= self.cursor {
            // Title touched a slot in the top-down pool: drop cached handles
            // above `slot` and keep moving the floor below it? Safer: retire
            // all entries >= cursor so no stale handle can be bound.
            self.blocks.clear();
            self.cache.clear();
            self.min_free = self.end;
            return true;
        }
        if slot + 1 > self.min_free {
            self.min_free = slot + 1;
        }
        false
    }

    fn floor(&self) -> u32 {
        if self.top_down { self.cursor } else { self.end }
    }
}

/// Deduplicating dynamic sampler descriptor table pool embedded in a
/// shader-visible `D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER` heap.
pub(crate) struct SamplerTablePool {
    pool_id: u64,
    generation: AtomicU64,
    cpu_start: usize,
    gpu_start: u64,
    step: u32,
    private: bool,
    /// Lowest slot claimed in shared top-down mode (`end` when private).
    floor: AtomicU32,
    exhausted: AtomicBool,
    inner: RwLock<SamplerTableAlloc>,
}

impl SamplerTablePool {
    /// Creates a pool over a shader-visible sampler heap of `total` slots
    /// whose first `title_count` slots belong to the title (or fallback slot 0).
    pub(crate) fn new(
        cpu_start: usize,
        gpu_start: u64,
        step: u32,
        title_count: u32,
        total: u32,
    ) -> Self {
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let private = title_count < total;
        Self {
            pool_id,
            generation: AtomicU64::new(0),
            cpu_start,
            gpu_start,
            step,
            private,
            floor: AtomicU32::new(total),
            exhausted: AtomicBool::new(false),
            inner: RwLock::new(SamplerTableAlloc::new(title_count, total)),
        }
    }

    /// Stable non-zero tag identifying this pool and its current invalidation
    /// generation (for lock-free `OnceLock<(u64, u64)>` stage caching).
    #[inline]
    pub(crate) fn tag(&self) -> u64 {
        (self.pool_id << 16) | (self.generation.load(Ordering::Acquire) & 0xffff)
    }

    /// Whether the pool has exhausted its free slots or collided with title
    /// writes in shared top-down mode.
    #[inline]
    pub(crate) fn is_exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Acquire)
    }

    /// Called by `HostHeap::mirror` when the title writes sampler slot `index`.
    /// Lock-free no-op in private-tail mode and whenever `index` is safely
    /// below the top-down allocation floor.
    #[inline]
    pub(crate) fn note_title_write(&self, index: u32) {
        if self.private {
            return;
        }
        if index < self.floor.load(Ordering::Acquire) {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if inner.note_title_write(index) {
            self.generation.fetch_add(1, Ordering::AcqRel);
            self.exhausted.store(true, Ordering::Release);
            self.floor.store(inner.end, Ordering::Release);
            tracing::warn!(
                index,
                "title wrote into shared top-down sampler table slot; switching unaffected pipelines to fallback sampler pool"
            );
        }
    }

    /// Returns the `D3D12_GPU_DESCRIPTOR_HANDLE.ptr` for the contiguous
    /// immediate-sampler table `keys`, creating descriptors via
    /// `ID3D12Device::CreateSampler` on first encounter.
    pub(crate) fn get_or_insert(&self, device: &ID3D12Device, keys: &[SamplerKey]) -> Option<u64> {
        if self.is_exhausted() {
            return None;
        }
        // Fast shared read path for previously seen runs.
        {
            let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = inner.get_cached(keys) {
                return Some(self.gpu_ptr(slot));
            }
        }
        // Slow path (once per unique contiguous sampler run per heap).
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if self.is_exhausted() {
            return None;
        }
        let Some((base, newly_allocated)) = inner.alloc_or_find(keys) else {
            self.exhausted.store(true, Ordering::Release);
            tracing::warn!(
                needed = keys.len(),
                written = inner.written_total,
                private = self.private,
                "dynamic sampler table pool exhausted"
            );
            return None;
        };
        if newly_allocated {
            for (i, key) in keys.iter().enumerate() {
                let desc = to_sampler_desc(key);
                let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: self.cpu_start + (base as usize + i) * self.step as usize,
                };
                // SAFETY: `dst` lies inside this pool's live shader-visible sampler heap.
                unsafe { device.CreateSampler(&desc, dst) };
            }
            if !self.private {
                self.floor.store(inner.floor(), Ordering::Release);
            }
        }
        Some(self.gpu_ptr(base))
    }

    #[inline]
    fn gpu_ptr(&self, slot: u32) -> u64 {
        self.gpu_start + u64::from(slot) * u64::from(self.step)
    }
}

/// Standalone 2048-slot shader-visible sampler heap dedicated to dynamic
/// immediate-sampler descriptor tables (separate from `Host::fallback_sampler_heap`).
///
/// Bound when a pipeline uses dynamic immediate-sampler tables and the command
/// list either has no title sampler heap bound or the title's sampler heap pool
/// is exhausted/collided.
pub(crate) struct DedicatedSamplerHeap {
    heap: ID3D12DescriptorHeap,
    pool: SamplerTablePool,
}

// SAFETY: D3D12 descriptor heaps are free-threaded; `SamplerTablePool` is Sync.
unsafe impl Send for DedicatedSamplerHeap {}
// SAFETY: as above.
unsafe impl Sync for DedicatedSamplerHeap {}

impl DedicatedSamplerHeap {
    /// Creates a 2048-slot shader-visible sampler heap initialized with a safe
    /// point-clamp default in slot `0` and private pool space in `1..2048`.
    pub(crate) fn new(device: &ID3D12Device) -> Option<Self> {
        // SAFETY: plain shader-visible sampler heap creation and initialization.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: HOST_SAMPLER_HEAP_SIZE,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            let cpu_start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_start = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            let default_desc = D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            };
            for i in 0..HOST_SAMPLER_HEAP_SIZE {
                let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu_start + i as usize * step as usize,
                };
                device.CreateSampler(&default_desc, dst);
            }
            let pool = SamplerTablePool::new(cpu_start, gpu_start, step, 1, HOST_SAMPLER_HEAP_SIZE);
            Some(Self { heap, pool })
        }
    }

    #[inline]
    pub(crate) fn heap(&self) -> &ID3D12DescriptorHeap {
        &self.heap
    }

    #[inline]
    pub(crate) fn pool(&self) -> &SamplerTablePool {
        &self.pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key(id: u32) -> SamplerKey {
        [id, 1, 1, 1, 0, 1, 4, id % 3, 0, f32::MAX.to_bits()]
    }

    #[test]
    fn phase_j_sampler_desc_conversion_and_subslice_dedup() {
        let s = StaticSampler {
            filter: 0x54, // aniso point mip
            address: [1, 2, 3],
            mip_lod_bias: -0.5,
            max_anisotropy: 16,
            comparison: 4,
            border: 2, // opaque white
            min_lod: 0.0,
            max_lod: 13.0,
        };
        // Older host without aniso-point-mip upgrades 0x54 -> 0x55.
        let k_compat = sampler_key(&s, false);
        assert_eq!(k_compat[0], 0x55);
        let k_native = sampler_key(&s, true);
        assert_eq!(k_native[0], 0x54);

        let desc = to_sampler_desc(&k_native);
        assert_eq!(desc.Filter.0, 0x54);
        assert_eq!(desc.AddressU.0, 1);
        assert_eq!(desc.AddressV.0, 2);
        assert_eq!(desc.AddressW.0, 3);
        assert_eq!(desc.MipLODBias, -0.5);
        assert_eq!(desc.MaxAnisotropy, 16);
        assert_eq!(desc.ComparisonFunc.0, 4);
        assert_eq!(desc.BorderColor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(desc.MinLOD, 0.0);
        assert_eq!(desc.MaxLOD, 13.0);

        let mut k_black = k_native;
        k_black[7] = 1;
        assert_eq!(to_sampler_desc(&k_black).BorderColor, [0.0, 0.0, 0.0, 1.0]);
        k_black[7] = 0;
        assert_eq!(to_sampler_desc(&k_black).BorderColor, [0.0, 0.0, 0.0, 0.0]);

        // Private tail mode: title_count = 1024, total = 2048.
        let mut alloc = SamplerTableAlloc::new(1024, HOST_SAMPLER_HEAP_SIZE);
        let a = sample_key(1);
        let b = sample_key(2);
        let c = sample_key(3);

        // Allocate [A, B] -> slots 1024, 1025.
        assert_eq!(alloc.alloc_or_find(&[a, b]), Some((1024, true)));
        assert_eq!(alloc.written_total, 2);
        // Sub-slice reuse: [A] -> 1024, [B] -> 1025 with zero new allocations.
        assert_eq!(alloc.alloc_or_find(&[a]), Some((1024, false)));
        assert_eq!(alloc.alloc_or_find(&[b]), Some((1025, false)));
        assert_eq!(alloc.written_total, 2);
        // New run [C] appends to contiguous block -> slot 1026; then [B, C]
        // matches across the boundary at slot 1025!
        assert_eq!(alloc.alloc_or_find(&[c]), Some((1026, true)));
        assert_eq!(alloc.alloc_or_find(&[b, c]), Some((1025, false)));
        assert_eq!(alloc.written_total, 3);
    }

    #[test]
    fn phase_j_shared_top_down_collision_and_exhaustion() {
        // Shared top-down mode: title requested all 2048 slots.
        let mut alloc = SamplerTableAlloc::new(HOST_SAMPLER_HEAP_SIZE, HOST_SAMPLER_HEAP_SIZE);
        let a = sample_key(10);
        let b = sample_key(11);
        assert_eq!(alloc.alloc_or_find(&[a, b]), Some((2046, true)));
        assert_eq!(alloc.floor(), 2046);
        // Title writing low slot 100 is safe and raises min_free without colliding.
        assert!(!alloc.note_title_write(100));
        assert_eq!(alloc.get_cached(&[a, b]), Some(2046));
        // Title writing slot 2046 collides and invalidates the pool cleanly.
        assert!(alloc.note_title_write(2046));
        assert_eq!(alloc.get_cached(&[a, b]), None);
        assert_eq!(alloc.alloc_or_find(&[a]), None);
    }
}
