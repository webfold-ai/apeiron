//! Portable resolution of the model and fixture files the tests read.
//!
//! The GGUF checkpoints, the tokenizer and the prompt-id files live under one data root (the parent
//! of `models/`). `$APEIRON_MODELS` names that root; when it is unset, `$HOME` is used. A file that
//! does not resolve yields `None`, so a machine without the fixture skips the test instead of
//! failing, and the skip prints one `fixture-absent:` line per distinct path per process, so the
//! gate's test row can tell a real pass from a run whose fixture-dependent tests never ran.

use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

/// Emit the absent-fixture notice once per distinct path per process.
///
/// The line is `fixture-absent: <relative path> (set APEIRON_MODELS)`; the gate's test row counts
/// those lines and names the paths, so a row whose fixture-dependent tests all skipped is never a
/// silent pass. A resolver that checks a path itself prints through this too.
#[doc(hidden)]
pub fn report_absent(relative: &str) {
    static SEEN: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
    let seen = &*SEEN;
    let fresh = {
        let mut seen = match seen.lock() {
            Ok(seen) => seen,
            Err(poisoned) => poisoned.into_inner(),
        };
        if seen.iter().any(|p| p == relative) {
            false
        } else {
            seen.push(relative.to_owned());
            true
        }
    };
    if fresh {
        eprintln!("fixture-absent: {relative} (set APEIRON_MODELS)");
    }
}

/// Resolve a fixture path relative to the data root, or `None` when the file is absent.
///
/// `relative` (for example `models/gguf/qwen05b-Q4_K_M.gguf`) is joined onto `$APEIRON_MODELS`
/// when that variable is set, otherwise onto `$HOME`. The path is returned as an owned
/// `String` because the GGUF, engine and BPE loaders take `&str`. `None` on absence keeps each
/// caller's skip-on-absent behavior; the absence is announced once per path per process.
#[doc(hidden)]
#[must_use]
pub fn model_path(relative: &str) -> Option<String> {
    let Some(root) = std::env::var_os("APEIRON_MODELS").or_else(|| std::env::var_os("HOME")) else {
        report_absent(relative);
        return None;
    };
    let candidate = PathBuf::from(root).join(relative);
    if candidate.exists() {
        Some(candidate.to_string_lossy().into_owned())
    } else {
        report_absent(relative);
        None
    }
}
