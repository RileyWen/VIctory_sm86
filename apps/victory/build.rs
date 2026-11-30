//! Enables the DirectX 12 Agility SDK (`nvidia-sdk/D3D12`) when present on
//! Windows builds so Windows 10 hosts can use Shader Model 6.6.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(agility_sdk)");
    println!("cargo::rerun-if-changed=build.rs");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let sdk_src = manifest.join("..").join("..").join("nvidia-sdk").join("D3D12");
    let core = sdk_src.join("D3D12Core.dll");
    println!("cargo::rerun-if-changed={}", core.display());
    if !core.is_file() {
        return;
    }

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap_or_default());
    if let Some(profile_dir) = out_dir.ancestors().nth(3) {
        let sdk_dst = profile_dir.join("D3D12");
        if std::fs::create_dir_all(&sdk_dst).is_ok() {
            copy_if_newer(&core, &sdk_dst.join("D3D12Core.dll"));
            for extra in ["d3d12SDKLayers.dll", "D3D12StateObjectCompiler.dll"] {
                let src = sdk_src.join(extra);
                if src.is_file() {
                    copy_if_newer(&src, &sdk_dst.join(extra));
                }
            }
        }
    }

    println!("cargo::rustc-cfg=agility_sdk");
    println!("cargo::rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
    println!("cargo::rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
}

fn copy_if_newer(src: &Path, dst: &Path) {
    let same = match (std::fs::metadata(src), std::fs::metadata(dst)) {
        (Ok(s), Ok(d)) => s.len() == d.len() && s.modified().ok() == d.modified().ok(),
        _ => false,
    };
    if !same {
        let _ = std::fs::copy(src, dst);
    }
}
