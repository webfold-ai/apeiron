//! Portable resolution of the model and fixture files the tests read.
//!
//! The GGUF checkpoints, the tokenizer and the prompt-id files live under one data root (the parent
//! of `models/`). `$APEIRON_MODELS` names that root; when it is unset, `$HOME` is used. A file that
//! does not resolve yields `None`, so a machine without the fixture skips the test instead of
//! failing, and the skip prints one `fixture-absent:` line per distinct path per process, so the
//! gate's test row can tell a real pass from a run whose fixture-dependent tests never ran. A host
//! with no GPU device gets the same treatment: a device-gated test calls [`report_device_absent`]
//! where it would otherwise panic, printing one `device-absent:` line per process that the row
//! counts the same way.

use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

/// Emit an absence line once per process, deduplicating on the exact line.
///
/// Returns whether the line was fresh, and therefore printed. Both reporters share this
/// machinery: the fixture notice deduplicates per distinct path because each line carries its
/// path, the device notice per process because it is one fixed string.
fn report_once(line: &str) -> bool {
    static SEEN: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
    let seen = &*SEEN;
    let fresh = {
        let mut seen = match seen.lock() {
            Ok(seen) => seen,
            Err(poisoned) => poisoned.into_inner(),
        };
        if seen.iter().any(|p| p == line) {
            false
        } else {
            seen.push(line.to_owned());
            true
        }
    };
    if fresh {
        eprintln!("{line}");
    }
    fresh
}

/// Emit the absent-fixture notice once per distinct path per process.
///
/// The line is `fixture-absent: <relative path> (set APEIRON_MODELS)`; the gate's test row counts
/// those lines and names the paths, so a row whose fixture-dependent tests all skipped is never a
/// silent pass. A resolver that checks a path itself prints through this too.
#[doc(hidden)]
pub fn report_absent(relative: &str) {
    report_once(&format!("fixture-absent: {relative} (set APEIRON_MODELS)"));
}

/// The exact absent-device line the gate's test row counts beside the `fixture-absent:` lines.
///
/// The wording is part of the row's contract — the row greps `^device-absent:` and names the
/// matches — so it lives in one function the unit test asserts on.
#[doc(hidden)]
#[must_use]
pub fn device_absent_line() -> &'static str {
    "device-absent: vulkan (this host has no Vulkan device)"
}

/// Emit the absent-device notice once per process.
///
/// A device-gated test calls this where it would otherwise panic on `Vk::load`'s "no device"
/// answer; the line is [`device_absent_line`], counted beside the `fixture-absent:` lines, so a
/// row whose device-dependent tests all skipped is never a silent pass.
#[doc(hidden)]
pub fn report_device_absent() {
    report_once(device_absent_line());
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

#[cfg(test)]
mod tests {
    use super::{device_absent_line, report_once};

    /// The gate's test row greps this exact prefix and names what follows; the wording may not
    /// drift, so it is pinned here against [`device_absent_line`].
    #[test]
    fn device_absent_line_is_the_row_counted_line() {
        assert_eq!(
            device_absent_line(),
            "device-absent: vulkan (this host has no Vulkan device)"
        );
    }

    /// Once per process: a fresh line prints (reports true), a repeated line does not again.
    #[test]
    fn report_once_prints_a_line_exactly_once_per_process() {
        let line = "device-absent: vulkan (report_once test-only distinct line)";
        assert!(report_once(line), "a fresh line must print and report true");
        assert!(!report_once(line), "the same line must not print twice");
    }
}
