// This software contains source code provided by NVIDIA Corporation.
//
// Compiles NRD's library, MathLib's use of it and the planner shim (Zero/plugin/shim/nrd_shim.cpp) with wasi-sdk's clang
// and links them, with the libc++ of wasi-sdk, into the plugin. Environment:
//
//   WASI_SDK_PATH     wasi-sdk 33 (the compiler and the sysroot)
//   ZERO_MATHLIB_DIR  the MathLib checkout Zero/mathlib.pin names
//   ZERO_SIMDE_DIR    the directory that holds "simde" (Zero/simde.pin)
//
// The same sources build natively for the host tests (Zero/CMakeLists.txt); this is the one way the WebAssembly library
// is built.

use std::path::{Path, PathBuf};
use std::process::Command;

fn need(name: &str) -> PathBuf {
    println!("cargo:rerun-if-env-changed={name}");
    match std::env::var_os(name) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => panic!("{name} is not set (see Zero/plugin/build.rs)"),
    }
}

fn git(args: &[&str], dir: &Path) -> String {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn main() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    // On Windows canonicalize answers a verbatim path (prefix \\?\), which clang does not resolve "../" through
    let nrd = manifest.join("..").join("..").canonicalize().expect("the fork checkout");
    let nrd = PathBuf::from(nrd.to_string_lossy().trim_start_matches(r"\\?\").to_string());
    let wasi = need("WASI_SDK_PATH");
    let mathlib = need("ZERO_MATHLIB_DIR");
    let simde = need("ZERO_SIMDE_DIR");
    let target = std::env::var("TARGET").unwrap_or_default();
    let is_wasm = target.starts_with("wasm32");

    // NRD reads its configuration as Shaders/NRDConfig.hlsli, a generated file that git ignores
    std::fs::copy(nrd.join("Zero").join("ZeroNRDConfig.hlsli"), nrd.join("Shaders").join("NRDConfig.hlsli")).expect("copy the NRD configuration");

    // The revision of the fork this was built from, and what built it
    let revision = git(&["rev-parse", "--short=10", "HEAD"], &nrd);
    let modified = !git(&["status", "--porcelain", "--untracked-files=no"], &nrd).is_empty();
    let revision = if modified { format!("{revision}+modified") } else { revision };
    println!("cargo:rustc-env=ZERO_BUILD_REVISION={revision}");
    println!(
        "cargo:rustc-env=ZERO_BUILD_TIME={}",
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .cpp_link_stdlib(None)
        .std("c++17")
        .opt_level(2)
        .warnings(false)
        .flag("-Wextra")
        .flag("-Werror")
        .flag("-Wno-missing-field-initializers")
        .include(nrd.join("Include"))
        .include(nrd.join("Zero"))
        .include(nrd.join("Zero").join("plugin").join("shim"))
        .include(&mathlib)
        .define("NRD_STATIC_LIBRARY", "1")
        .define("NRD_EMBEDS_SPIRV_SHADERS", "0")
        .define("NRD_EMBEDS_DXIL_SHADERS", "0")
        .define("NRD_EMBEDS_DXBC_SHADERS", "0")
        .define("SPIRV_SREG_OFFSET", "0")
        .define("SPIRV_BREG_OFFSET", "2")
        .define("SPIRV_UREG_OFFSET", "3")
        .define("SPIRV_TREG_OFFSET", "20")
        .define("ZERO_NRD_FORK_REVISION", format!("\"{revision}\"").as_str());
    for f in ["InstanceImpl", "Reblur", "Reference", "Relax", "Sigma", "Timer", "Wrapper"] {
        build.file(nrd.join("Source").join(format!("{f}.cpp")));
        println!("cargo:rerun-if-changed={}", nrd.join("Source").join(format!("{f}.cpp")).display());
    }
    build.file(nrd.join("Zero").join("plugin").join("shim").join("nrd_shim.cpp"));
    for p in ["Zero/plugin/shim/nrd_shim.cpp", "Zero/plugin/shim/nrd_shim.h", "Zero/ZeroNRDConfig.hlsli", "Source/InstanceImpl.h"] {
        println!("cargo:rerun-if-changed={}", nrd.join(p).display());
    }

    if is_wasm {
        // wasi-sdk's clang and sysroot; SIMD128 through MathLib's SIMDe branch; no exceptions
        let bin = wasi.join("bin");
        build
            .compiler(bin.join(if cfg!(windows) { "clang++.exe" } else { "clang++" }))
            .archiver(bin.join(if cfg!(windows) { "llvm-ar.exe" } else { "llvm-ar" }))
            .include(&simde)
            .flag(&format!("--target={target}"))
            .flag(&format!("--sysroot={}", wasi.join("share").join("wasi-sysroot").display()))
            .flag("-msimd128")
            .flag("-fno-exceptions");
        let libs = wasi.join("share").join("wasi-sysroot").join("lib").join(&target).join("noeh");
        println!("cargo:rustc-link-search=native={}", libs.display());
        println!("cargo:rustc-link-lib=static=c++");
        println!("cargo:rustc-link-lib=static=c++abi");
    }
    build.compile("nrd_planner");
}
