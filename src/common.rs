//! Common utilities for nanochat-rs.
//!
//! Rust port of nanochat/common.py.

use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use env_logger::Builder;
use fs2::FileExt;
use log::{warn, LevelFilter};

// ---------------------------------------------------------------------------
// ANSI color codes (mirrors ColoredFormatter in Python)
// ---------------------------------------------------------------------------

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
// MAGENTA ("\x1b[35m") is defined in the Python ColoredFormatter for CRITICAL
// but Rust's `log` crate has no Critical level, so we omit it here.

/// Return the ANSI color escape for a given `log::Level`.
fn level_color(level: log::Level) -> &'static str {
    match level {
        log::Level::Trace => CYAN,
        log::Level::Debug => CYAN,
        log::Level::Info => GREEN,
        log::Level::Warn => YELLOW,
        log::Level::Error => RED,
    }
}

// ---------------------------------------------------------------------------
// setup_default_logging  (ColoredFormatter equivalent)
// ---------------------------------------------------------------------------

/// Initialise `env_logger` with colored output that mirrors the Python
/// `ColoredFormatter`.
///
/// The format is:  `YYYY-MM-DDTHH:MM:SS - module - LEVEL - message`
///
/// For INFO messages, numbers followed by GB/MB/%/docs and "Shard N" patterns
/// are highlighted with bold (matching the Python regex highlighting).
pub fn setup_default_logging() {
    let mut builder = Builder::new();

    builder.filter_level(LevelFilter::Info);

    // Allow RUST_LOG to override the default level
    if let Ok(val) = env::var("RUST_LOG") {
        builder.parse_filters(&val);
    }

    builder.format(|buf, record| {
        let color = level_color(record.level());
        let level_str = format!(
            "{color}{BOLD}{level}{RESET}",
            color = color,
            level = record.level(),
        );

        let module = record.module_path().unwrap_or("unknown");
        let ts = buf.timestamp();

        let mut message = format!("{}", record.args());

        // For INFO messages, highlight numbers+units and "Shard N" patterns
        // (mirrors the Python regex substitutions).
        if record.level() == log::Level::Info {
            let re_units = regex::Regex::new(r"(\d+\.?\d*\s*(?:GB|MB|%|docs))").unwrap();
            message = re_units
                .replace_all(&message, |caps: &regex::Captures| {
                    format!("{BOLD}{}{RESET}", &caps[1])
                })
                .into_owned();

            let re_shard = regex::Regex::new(r"(Shard \d+)").unwrap();
            message = re_shard
                .replace_all(&message, |caps: &regex::Captures| {
                    format!("{GREEN}{BOLD}{}{RESET}", &caps[1])
                })
                .into_owned();
        }

        writeln!(
            buf,
            "{ts} - {module} - {level_str} - {message}",
        )
    });

    // builder.try_init() is safe to call more than once (second call is a
    // harmless no-op).
    let _ = builder.try_init();
}

// ---------------------------------------------------------------------------
// get_base_dir
// ---------------------------------------------------------------------------

/// Return the nanochat base directory.
///
/// Checks the `NANOCHAT_BASE_DIR` environment variable first; falls back to
/// `~/.cache/nanochat`.  The directory is created (with parents) if it does
/// not already exist.
pub fn get_base_dir() -> Result<PathBuf> {
    let dir = if let Ok(val) = env::var("NANOCHAT_BASE_DIR") {
        PathBuf::from(val)
    } else {
        let home = dirs_or_home()?;
        home.join(".cache").join("nanochat")
    };
    fs::create_dir_all(&dir)
        .with_context(|| format!("Failed to create base dir: {}", dir.display()))?;
    Ok(dir)
}

/// Best-effort home directory lookup without pulling in the `dirs` crate.
fn dirs_or_home() -> Result<PathBuf> {
    env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .map(PathBuf::from)
        .context("Could not determine home directory (neither HOME nor USERPROFILE set)")
}

// ---------------------------------------------------------------------------
// download_file_with_lock
// ---------------------------------------------------------------------------

/// Download a file from `url` to `<base_dir>/<filename>`, using a `.lock`
/// file to prevent concurrent downloads among multiple ranks/processes.
///
/// If the file already exists the download is skipped.  An optional
/// `postprocess_fn` is called on the downloaded file path while still
/// holding the lock.
pub fn download_file_with_lock<F>(
    url: &str,
    filename: &str,
    postprocess_fn: Option<F>,
) -> Result<PathBuf>
where
    F: FnOnce(&PathBuf) -> Result<()>,
{
    let base_dir = get_base_dir()?;
    let file_path = base_dir.join(filename);
    let lock_path = base_dir.join(format!("{}.lock", filename));

    // Fast path: file already present.
    if file_path.exists() {
        return Ok(file_path);
    }

    // Acquire an exclusive file lock (blocks until available).
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("Failed to open lock file: {}", lock_path.display()))?;
    lock_file.lock_exclusive()?;

    // Re-check after acquiring lock (another process may have downloaded).
    if file_path.exists() {
        lock_file.unlock()?;
        return Ok(file_path);
    }

    println!("Downloading {}...", url);

    let response = reqwest::blocking::get(url)
        .with_context(|| format!("Failed to download: {}", url))?;
    let content = response
        .bytes()
        .with_context(|| format!("Failed to read response bytes from: {}", url))?;

    fs::write(&file_path, &content)
        .with_context(|| format!("Failed to write file: {}", file_path.display()))?;

    println!("Downloaded to {}", file_path.display());

    if let Some(f) = postprocess_fn {
        f(&file_path)?;
    }

    lock_file.unlock()?;
    Ok(file_path)
}

// ---------------------------------------------------------------------------
// print0
// ---------------------------------------------------------------------------

/// Print `s` only when `RANK` env var is absent or `"0"`.
pub fn print0(s: &str) {
    let rank: usize = env::var("RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if rank == 0 {
        println!("{}", s);
    }
}

// ---------------------------------------------------------------------------
// print_banner
// ---------------------------------------------------------------------------

/// Print the nanochat ASCII-art banner (DOS Rebel font).
pub fn print_banner() {
    let banner = r#"
                                                       █████                █████
                                                      ░░███                ░░███
     ████████    ██████   ████████    ██████   ██████  ░███████    ██████  ███████
    ░░███░░███  ░░░░░███ ░░███░░███  ███░░███ ███░░███ ░███░░███  ░░░░░███░░░███░
     ░███ ░███   ███████  ░███ ░███ ░███ ░███░███ ░░░  ░███ ░███   ███████  ░███
     ░███ ░███  ███░░███  ░███ ░███ ░███ ░███░███  ███ ░███ ░███  ███░░███  ░███ ███
     ████ █████░░████████ ████ █████░░██████ ░░██████  ████ █████░░███████  ░░█████
    ░░░░ ░░░░░  ░░░░░░░░ ░░░░ ░░░░░  ░░░░░░   ░░░░░░  ░░░░ ░░░░░  ░░░░░░░░   ░░░░░
"#;
    print0(banner);
}

// ---------------------------------------------------------------------------
// DDP / distributed helpers
// ---------------------------------------------------------------------------

/// Returns `true` if the `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` environment
/// variables are all set (i.e. launched by torchrun or equivalent).
pub fn is_ddp_requested() -> bool {
    env::var("RANK").is_ok()
        && env::var("LOCAL_RANK").is_ok()
        && env::var("WORLD_SIZE").is_ok()
}

/// Return `(ddp, rank, local_rank, world_size)`.
///
/// When DDP env vars are present the values come from the environment;
/// otherwise returns `(false, 0, 0, 1)`.
pub fn get_dist_info() -> (bool, usize, usize, usize) {
    if is_ddp_requested() {
        let rank: usize = env::var("RANK")
            .expect("RANK must be set")
            .parse()
            .expect("RANK must be a valid usize");
        let local_rank: usize = env::var("LOCAL_RANK")
            .expect("LOCAL_RANK must be set")
            .parse()
            .expect("LOCAL_RANK must be a valid usize");
        let world_size: usize = env::var("WORLD_SIZE")
            .expect("WORLD_SIZE must be set")
            .parse()
            .expect("WORLD_SIZE must be a valid usize");
        (true, rank, local_rank, world_size)
    } else {
        (false, 0, 0, 1)
    }
}

// ---------------------------------------------------------------------------
// autodetect_device_type
// ---------------------------------------------------------------------------

/// Detect the best available device type via candle.
///
/// Preference order: `"cuda"` > `"metal"` (MPS) > `"cpu"`.
///
/// Note: candle uses `Device::Metal` for Apple MPS; we return `"metal"` for
/// that case (callers may map this to `"mps"` if desired).
pub fn autodetect_device_type() -> String {
    // Try CUDA first
    if candle_core::utils::cuda_is_available() {
        print0("Autodetected device type: cuda");
        return "cuda".to_string();
    }

    // Try Metal (Apple MPS equivalent in candle)
    if candle_core::utils::metal_is_available() {
        print0("Autodetected device type: metal");
        return "metal".to_string();
    }

    // Fallback to CPU
    print0("Autodetected device type: cpu");
    "cpu".to_string()
}

// ---------------------------------------------------------------------------
// DummyWandb
// ---------------------------------------------------------------------------

/// A no-op wandb stand-in, useful when running without wandb integration.
///
/// Mirrors the Python `DummyWandb` class with `log` / `finish` methods.
pub struct DummyWandb;

impl DummyWandb {
    pub fn new() -> Self {
        Self
    }

    /// No-op log.
    pub fn log(&self, _data: &std::collections::HashMap<String, f64>) {
        // intentionally empty
    }

    /// No-op finish.
    pub fn finish(&self) {
        // intentionally empty
    }
}

impl Default for DummyWandb {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// get_peak_flops
// ---------------------------------------------------------------------------

/// Return the hardcoded BF16 peak FLOPS for `device_name`.
///
/// The lookup table and match semantics faithfully mirror the Python
/// implementation (all patterns in a row must appear in the lowercased
/// device name).  If no match is found, `f64::INFINITY` is returned so
/// that MFU shows as 0% rather than an incorrect guess.
///
/// Inspired by torchtitan:
/// <https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/utils.py>
pub fn get_peak_flops(device_name: &str) -> f64 {
    let name = device_name.to_lowercase();

    // Table order matters: more specific patterns first.
    // Each entry is (&[patterns], flops).
    let table: &[(&[&str], f64)] = &[
        // NVIDIA Blackwell
        (&["gb200"], 2.5e15),
        (&["grace blackwell"], 2.5e15),
        (&["b200"], 2.25e15),
        (&["b100"], 1.8e15),
        // NVIDIA Hopper
        (&["h200", "nvl"], 836e12),
        (&["h200", "pcie"], 836e12),
        (&["h200"], 989e12),
        (&["h100", "nvl"], 835e12),
        (&["h100", "pcie"], 756e12),
        (&["h100"], 989e12),
        (&["h800", "nvl"], 989e12),
        (&["h800"], 756e12),
        // NVIDIA Ampere data center
        (&["a100"], 312e12),
        (&["a800"], 312e12),
        (&["a40"], 149.7e12),
        (&["a30"], 165e12),
        // NVIDIA Ada data center
        (&["l40s"], 362e12),
        (&["l40-s"], 362e12),
        (&["l40 s"], 362e12),
        (&["l4"], 121e12),
        // AMD CDNA accelerators
        (&["mi355"], 2.5e15),
        (&["mi325"], 1.3074e15),
        (&["mi300x"], 1.3074e15),
        (&["mi300a"], 980.6e12),
        (&["mi250x"], 383e12),
        (&["mi250"], 362.1e12),
        // Consumer RTX
        (&["5090"], 209.5e12),
        (&["4090"], 165.2e12),
        (&["3090"], 71e12),
    ];

    for &(patterns, flops) in table {
        if patterns.iter().all(|p| name.contains(p)) {
            return flops;
        }
    }

    // Ponte Vecchio (PVC) -- In the Python code this queries XPU properties.
    // We cannot query Intel XPU properties from Rust/candle, so we just
    // recognise the name and return a representative estimate (512 compute
    // units * 1300 MHz * 512 ops/cycle).  If more precise data is needed,
    // this can be refined.
    if name.contains("data center gpu max 1550") {
        // Return a reasonable default for PVC (512 CUs is the common config).
        // 512 * 512 * 1_300_000_000 = ~341 TFLOPS
        return 512.0 * 512.0 * 1_300_000_000.0;
    }

    // Unknown GPU
    warn!(
        "Peak flops undefined for: {}, MFU will show as 0%",
        device_name
    );
    f64::INFINITY
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_peak_flops_known_gpu() {
        let flops = get_peak_flops("NVIDIA H100 SXM");
        assert!((flops - 989e12).abs() < 1e6);
    }

    #[test]
    fn test_get_peak_flops_h100_pcie() {
        let flops = get_peak_flops("NVIDIA H100 PCIe");
        assert!((flops - 756e12).abs() < 1e6);
    }

    #[test]
    fn test_get_peak_flops_a100() {
        let flops = get_peak_flops("NVIDIA A100-SXM4-80GB");
        assert!((flops - 312e12).abs() < 1e6);
    }

    #[test]
    fn test_get_peak_flops_rtx_4090() {
        let flops = get_peak_flops("NVIDIA GeForce RTX 4090");
        assert!((flops - 165.2e12).abs() < 1e6);
    }

    #[test]
    fn test_get_peak_flops_unknown() {
        let flops = get_peak_flops("Some Unknown GPU");
        assert!(flops.is_infinite());
    }

    #[test]
    fn test_get_dist_info_no_env() {
        // When RANK/LOCAL_RANK/WORLD_SIZE are not set we should get defaults.
        // (This test assumes those vars are not set in the test environment.)
        if env::var("RANK").is_err() {
            let (ddp, rank, local_rank, world_size) = get_dist_info();
            assert!(!ddp);
            assert_eq!(rank, 0);
            assert_eq!(local_rank, 0);
            assert_eq!(world_size, 1);
        }
    }

    #[test]
    fn test_is_ddp_requested_false() {
        if env::var("RANK").is_err() {
            assert!(!is_ddp_requested());
        }
    }

    #[test]
    fn test_dummy_wandb() {
        let wandb = DummyWandb::new();
        let mut data = std::collections::HashMap::new();
        data.insert("loss".to_string(), 0.5);
        wandb.log(&data);
        wandb.finish();
    }
}
