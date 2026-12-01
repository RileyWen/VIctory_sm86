#![cfg_attr(all(test, windows, agility_sdk), allow(linker_messages))]

//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

#[cfg(all(test, windows, agility_sdk))]
#[repr(transparent)]
pub struct D3d12SdkPath(*const u8);

#[cfg(all(test, windows, agility_sdk))]
// SAFETY: points to a `'static` null-terminated byte string literal.
unsafe impl Sync for D3d12SdkPath {}

/// DirectX 12 Agility SDK version for SM 6.6 unit tests on Windows 10
/// (matches `nvidia-sdk/D3D12/D3D12Core.dll` 1.620.2).
#[cfg(all(test, windows, agility_sdk))]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static D3D12SDKVersion: u32 = 620;

/// Relative path from `target/<profile>/deps/victory_shader-*.exe` to the
/// staged Agility SDK runtime DLLs.
#[cfg(all(test, windows, agility_sdk))]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static D3D12SDKPath: D3d12SdkPath = D3d12SdkPath(c".\\D3D12\\".as_ptr().cast::<u8>());

#[cfg(all(test, windows, agility_sdk))]
#[used]
#[unsafe(link_section = ".drectve")]
static D3D12_AGILITY_EXPORTS: [u8; 56] =
    *b" /EXPORT:D3D12SDKVersion,DATA /EXPORT:D3D12SDKPath,DATA ";

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
