use std::{env, path::PathBuf, process::Command};

fn main() {
    // Keep the adapter independent of Tauri, including in portable builds.
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let source = root.join("adapters/tonic-sherpa");
    let output = root.join("target/adapters");
    let target = env::var("TARGET").unwrap();
    let mut cargo = Command::new(env::var_os("CARGO").unwrap());
    cargo
        .current_dir(&source)
        .args(["build", "--locked", "--release", "--target-dir"])
        .arg(&output);
    let mut artifact = output;
    if target != env::var("HOST").unwrap() {
        cargo.arg("--target").arg(&target);
        artifact.push(&target);
    }
    for path in ["src", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", source.join(path).display());
    }
    assert!(
        cargo
            .status()
            .expect("Launch Cargo for tonic-sherpa")
            .success(),
        "Failed to build tonic-sherpa"
    );
    let exe = if target.contains("windows") {
        "tonic-sherpa.exe"
    } else {
        "tonic-sherpa"
    };
    println!(
        "cargo:rustc-env=TONIC_SHERPA_BIN={}",
        artifact.join("release").join(exe).display()
    );
    tauri_build::build()
}
