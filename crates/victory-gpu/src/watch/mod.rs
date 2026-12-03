//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;


mod guard;
mod journal;
mod mapping;
mod regions;
#[cfg(test)]
mod tests;

pub use guard::{
    kernel_writing, title_memory_allocated, title_memory_splitting, title_memory_written, writing,
};
#[cfg(feature = "diagnostics")]
pub(crate) use guard::{ALIASES, asks};
pub(crate) use guard::{
    Beside, MANY_VIEWS, WRITTEN, XRAY_PROTECT, block_published, guarded, guards_any, landed_beside,
    landed_lately, landing, light, look_at_holes, nothing_put, opened_for_writing, page_writes,
    published as range_published, put_beside, views_mapped, written_since_taken,
};
use guard::*;

#[cfg(feature = "diagnostics")]
pub(crate) use journal::{early_asks, lock_waits, slow_asks};
pub(crate) use journal::{
    JournalView, Tracked, XRAY_KERNEL, ask_ahead, ask_ahead_done, ask_once, ask_once_end, ask_range,
    asked, is_kept, once, track, with_journal, writes, wrote,
};
use journal::*;

pub use mapping::{
    SoftViews, soft_view_guards, title_memory_freed, title_memory_made_real,
    title_memory_reading, title_memory_reading_now, title_memory_remapped, title_memory_remapping,
    title_memory_unmapping, use_lazy_views, use_soft_views,
};
pub(crate) use mapping::{
    again_after_change, change_over, changes, install, lost, mapping_gen, materialize, soft,
    soft_runs,
};
use mapping::*;

pub(crate) use regions::note_upload_watched;

/// Registers a newly reserved title allocation from `XMemVirtualAlloc` (`base == null`)
/// so `watch::ask_once` knows reservation boundaries and unwatchable placeholders upfront.
pub fn title_memory_reserved(at: usize, len: usize, watched: bool, committed: bool) {
    regions::note_title_reservation(at, len, watched, committed);
}

/// Registers committed pages inside an existing title reservation from `XMemVirtualAlloc`.
pub fn title_memory_committed(at: usize, len: usize) {
    regions::note_title_commit(at, len);
}

#[cfg(test)]
pub(crate) use tests::test_books;
