//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this module ([`Tables::builtin`]).

mod blocks;
mod lanes;
mod tables;
#[cfg(test)]
mod tests;

use std::fmt;

pub use tables::Tables;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub(super) const MODELS: usize = 128;
pub(super) const BUCKETS: usize = 9;
pub(super) const HISTORY: usize = 256;
pub(super) const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
pub(super) const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
pub(super) const ROUND_BYTES: usize = 8;

/// Blocks decoded per L1-resident chunk (`256 * 32 = 8 KiB` max stack buffer).
const CHUNK_BLOCKS: usize = 256;
/// Maximum record stride (`16 lanes * 2 symbols/block = 32 bytes`, BC6H/BC7).
const MAX_STRIDE: usize = 32;

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let total_blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    let mut lane_dec = lanes::LaneDecoder::new(widths, per);
    let mut src_pos = 0usize;
    let mut chunk_records = [0u8; CHUNK_BLOCKS * MAX_STRIDE];
    let mut done_blocks = 0usize;
    #[cfg(target_arch = "x86_64")]
    let use_hw = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("popcnt");
    #[cfg(not(target_arch = "x86_64"))]
    let use_hw = false;

    while done_blocks < total_blocks {
        let n = (total_blocks - done_blocks).min(CHUNK_BLOCKS);
        let rec_slice = &mut chunk_records[..n * stride];
        lane_dec.decode_chunk(tables, src, &mut src_pos, n, rec_slice, use_hw)?;
        let out_slice = &mut dst[done_blocks * block..(done_blocks + n) * block];
        match bc {
            1 => blocks::decode_bc1_chunk(tables, rec_slice, out_slice, done_blocks, use_hw),
            3 => blocks::decode_bc3_chunk(tables, rec_slice, out_slice, done_blocks, use_hw),
            4 => blocks::decode_bc4_chunk(tables, rec_slice, out_slice, done_blocks, use_hw),
            5 => blocks::decode_bc5_chunk(tables, rec_slice, out_slice, done_blocks, use_hw),
            6 => blocks::decode_bc6_chunk(tables, rec_slice, out_slice, done_blocks)?,
            _ => blocks::decode_bc7_chunk(tables, rec_slice, out_slice, done_blocks, use_hw)?,
        }
        done_blocks += n;
    }
    Ok(())
}
