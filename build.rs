//! Stamps the build with a git description and a timestamp (see `BUILD_INFO`
//! in `src/lib.rs`). Uses only std; no chrono/vergen.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn git_describe(dir: &str) -> String {
    Command::new("git")
        .args(["describe", "--always", "--dirty", "--tags"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.contains(char::is_whitespace))
        .unwrap_or_else(|| "unknown".to_string())
}

fn build_epoch() -> u64 {
    std::env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        })
}

fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into());

    println!("cargo:rustc-env=BUILD_GIT={}", git_describe(&dir));
    println!("cargo:rustc-env=BUILD_EPOCH={}", build_epoch());

    // Rerun triggers. Without any rerun-if directive cargo reruns this script
    // on every source change; with them it reruns only when something that can
    // change the stamp changes, so no-op builds stay no-ops. `src` and `web`
    // are watched because they change the dirty flag (serve.py and deploy.sh
    // both serve the cargo-built wasm, so JS edits should refresh the stamp
    // too). `.git/HEAD`, `.git/index` and the current branch ref cover
    // commits, checkouts and staging.
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");
    for p in ["src", "web", "build.rs", "Cargo.toml"] {
        println!("cargo:rerun-if-changed={p}");
    }
    // A missing path counts as always changed, so only watch git files that
    // exist (a tarball build has no .git).
    let git = Path::new(&dir).join(".git");
    for f in ["HEAD", "index"] {
        if git.join(f).exists() {
            println!("cargo:rerun-if-changed=.git/{f}");
        }
    }
    if let Ok(head) = fs::read_to_string(git.join("HEAD")) {
        if let Some(r) = head.trim().strip_prefix("ref: ") {
            if git.join(r).exists() {
                println!("cargo:rerun-if-changed=.git/{r}");
            }
        }
    }
}
