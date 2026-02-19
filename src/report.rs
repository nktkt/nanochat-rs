//! Utilities for generating training report cards.
//!
//! Port of nanochat/report.py.
//! Gathers git, GPU, and system information, then produces markdown reports.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as IoWrite;
use std::path::PathBuf;
use std::process::Command;

use anyhow::Result;
use chrono::{Local, NaiveDateTime};
use sysinfo::System;

// ---------------------------------------------------------------------------
// Shell helpers
// ---------------------------------------------------------------------------

/// Run a shell command and return its trimmed stdout, or `None` on failure.
pub fn run_command(cmd: &str) -> Option<String> {
    let output = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .output()
        .ok()?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if !stdout.is_empty() {
        return Some(stdout);
    }
    if output.status.success() {
        return Some(String::new());
    }
    None
}

// ---------------------------------------------------------------------------
// Info structs
// ---------------------------------------------------------------------------

/// Git repository information.
#[derive(Debug, Clone, Default)]
pub struct GitInfo {
    pub commit: String,
    pub branch: String,
    pub dirty: bool,
    pub message: String,
}

/// GPU / accelerator information.
#[derive(Debug, Clone, Default)]
pub struct GpuInfo {
    pub available: bool,
    pub count: usize,
    pub names: Vec<String>,
    pub memory_gb: Vec<f64>,
    pub cuda_version: String,
}

/// System information.
#[derive(Debug, Clone, Default)]
pub struct SystemInfo {
    pub hostname: String,
    pub platform: String,
    pub rust_version: String,
    pub candle_version: String,
    pub cpu_count: usize,
    pub cpu_count_logical: usize,
    pub memory_gb: f64,
    pub user: String,
    pub nanochat_base_dir: String,
    pub working_dir: String,
}

/// Cost estimation.
#[derive(Debug, Clone)]
pub struct CostInfo {
    pub hourly_rate: f64,
    pub gpu_type: String,
    pub estimated_total: Option<f64>,
}

// ---------------------------------------------------------------------------
// Info gatherers
// ---------------------------------------------------------------------------

/// Gather current git commit, branch, and dirty status.
pub fn get_git_info() -> GitInfo {
    let commit = run_command("git rev-parse --short HEAD").unwrap_or_else(|| "unknown".into());
    let branch =
        run_command("git rev-parse --abbrev-ref HEAD").unwrap_or_else(|| "unknown".into());

    let status = run_command("git status --porcelain");
    let dirty = status
        .as_ref()
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    let raw_msg = run_command("git log -1 --pretty=%B").unwrap_or_default();
    let message: String = raw_msg
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(80)
        .collect();

    GitInfo {
        commit,
        branch,
        dirty,
        message,
    }
}

/// Gather GPU information.
///
/// In the Rust/candle port we do not have direct CUDA bindings like PyTorch.
/// We attempt to call `nvidia-smi` as a best-effort approach. On systems
/// without NVIDIA GPUs this will report `available: false`.
pub fn get_gpu_info() -> GpuInfo {
    // Try nvidia-smi for NVIDIA GPUs
    let smi_output = run_command(
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null",
    );

    match smi_output {
        Some(output) if !output.is_empty() => {
            let mut names = Vec::new();
            let mut memory_gb = Vec::new();
            for line in output.lines() {
                let parts: Vec<&str> = line.splitn(2, ',').collect();
                if parts.len() == 2 {
                    names.push(parts[0].trim().to_string());
                    let mem_mb: f64 = parts[1].trim().parse().unwrap_or(0.0);
                    memory_gb.push(mem_mb / 1024.0);
                }
            }
            let count = names.len();
            let cuda_version = run_command(
                "nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null",
            )
            .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
            .unwrap_or_else(|| "unknown".into());

            GpuInfo {
                available: count > 0,
                count,
                names,
                memory_gb,
                cuda_version,
            }
        }
        _ => GpuInfo {
            available: false,
            ..Default::default()
        },
    }
}

/// Gather system information.
pub fn get_system_info() -> SystemInfo {
    let mut sys = System::new_all();
    sys.refresh_all();

    let hostname = hostname::get()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let platform = std::env::consts::OS.to_string();
    let rust_version = run_command("rustc --version")
        .unwrap_or_else(|| "unknown".into());
    let candle_version = env!("CARGO_PKG_VERSION").to_string();

    let cpu_count = sys.cpus().len(); // logical CPUs
    // Physical cores: sysinfo gives us physical_core_count
    let cpu_physical = sys
        .physical_core_count()
        .unwrap_or(cpu_count);
    let memory_gb = sys.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);

    let user = std::env::var("USER").unwrap_or_else(|_| "unknown".into());
    let nanochat_base_dir =
        std::env::var("NANOCHAT_BASE_DIR").unwrap_or_else(|_| "out".into());
    let working_dir = std::env::current_dir()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| ".".into());

    SystemInfo {
        hostname,
        platform,
        rust_version,
        candle_version,
        cpu_count: cpu_physical,
        cpu_count_logical: cpu_count,
        memory_gb,
        user,
        nanochat_base_dir,
        working_dir,
    }
}

/// Estimate training cost based on GPU type and runtime.
///
/// Returns `None` if no GPUs are available.
pub fn estimate_cost(gpu_info: &GpuInfo, runtime_hours: Option<f64>) -> Option<CostInfo> {
    if !gpu_info.available {
        return None;
    }

    // Rough hourly pricing (Lambda Cloud)
    let gpu_hourly_rates: &[(&str, f64)] = &[
        ("H100", 3.00),
        ("A100", 1.79),
        ("V100", 0.55),
    ];
    let default_rate = 2.0;

    let gpu_name = gpu_info
        .names
        .first()
        .map(|s| s.as_str())
        .unwrap_or("unknown");

    let per_gpu_rate = gpu_hourly_rates
        .iter()
        .find(|(gpu_type, _)| gpu_name.contains(gpu_type))
        .map(|(_, rate)| *rate)
        .unwrap_or(default_rate);

    let hourly_rate = per_gpu_rate * gpu_info.count as f64;

    Some(CostInfo {
        hourly_rate,
        gpu_type: gpu_name.to_string(),
        estimated_total: runtime_hours.map(|h| hourly_rate * h),
    })
}

// ---------------------------------------------------------------------------
// Header generation
// ---------------------------------------------------------------------------

/// Generate the markdown header for a training report.
pub fn generate_header() -> String {
    let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let git_info = get_git_info();
    let gpu_info = get_gpu_info();
    let sys_info = get_system_info();
    let cost_info = estimate_cost(&gpu_info, None);

    let dirty_label = if git_info.dirty { "(dirty)" } else { "(clean)" };

    let mut header = format!(
        r#"# nanochat training report

Generated: {timestamp}

## Environment

### Git Information
- Branch: {branch}
- Commit: {commit} {dirty_label}
- Message: {message}

### Hardware
- Platform: {platform}
- CPUs: {cpu_count} cores ({cpu_count_logical} logical)
- Memory: {memory_gb:.1} GB
"#,
        branch = git_info.branch,
        commit = git_info.commit,
        message = git_info.message,
        platform = sys_info.platform,
        cpu_count = sys_info.cpu_count,
        cpu_count_logical = sys_info.cpu_count_logical,
        memory_gb = sys_info.memory_gb,
    );

    if gpu_info.available {
        let unique_names: HashSet<&str> = gpu_info.names.iter().map(|s| s.as_str()).collect();
        let gpu_names = unique_names.into_iter().collect::<Vec<_>>().join(", ");
        let total_vram: f64 = gpu_info.memory_gb.iter().sum();
        header.push_str(&format!(
            "- GPUs: {}x {}\n- GPU Memory: {:.1} GB total\n- CUDA Version: {}\n",
            gpu_info.count, gpu_names, total_vram, gpu_info.cuda_version,
        ));
    } else {
        header.push_str("- GPUs: None available\n");
    }

    if let Some(ref ci) = cost_info {
        if ci.hourly_rate > 0.0 {
            header.push_str(&format!("- Hourly Rate: ${:.2}/hour\n", ci.hourly_rate));
        }
    }

    header.push_str(&format!(
        "\n### Software\n- Rust: {}\n- Candle: {}\n\n",
        sys_info.rust_version, sys_info.candle_version,
    ));

    // Bloat metrics: count lines/chars in git-tracked source files
    let extensions = ["py", "md", "rs", "html", "toml", "sh"];
    let git_patterns: String = extensions
        .iter()
        .map(|ext| format!("'*.{ext}'"))
        .collect::<Vec<_>>()
        .join(" ");

    let files_output = run_command(&format!("git ls-files -- {git_patterns}"));
    let file_list: Vec<&str> = files_output
        .as_deref()
        .unwrap_or("")
        .lines()
        .filter(|l| !l.is_empty())
        .collect();
    let num_files = file_list.len();

    let (mut num_lines, mut num_chars) = (0usize, 0usize);
    if num_files > 0 {
        if let Some(wc_output) =
            run_command(&format!("git ls-files -- {git_patterns} | xargs wc -lc 2>/dev/null"))
        {
            if let Some(total_line) = wc_output.lines().last() {
                let parts: Vec<&str> = total_line.split_whitespace().collect();
                if parts.len() >= 2 {
                    num_lines = parts[0].parse().unwrap_or(0);
                    num_chars = parts[1].parse().unwrap_or(0);
                }
            }
        }
    }
    let num_tokens = num_chars / 4; // approximate 4 chars per token

    // Count dependencies via Cargo.lock
    let cargo_lock_lines = fs::read_to_string("Cargo.lock")
        .map(|s| s.lines().count())
        .unwrap_or(0);

    header.push_str(&format!(
        r#"
### Bloat
- Characters: {num_chars}
- Lines: {num_lines}
- Files: {num_files}
- Tokens (approx): {num_tokens}
- Dependencies (Cargo.lock lines): {cargo_lock_lines}

"#
    ));

    header
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

fn slugify(text: &str) -> String {
    text.to_lowercase().replace(' ', "-")
}

/// Extract a timestamp from a line that starts with `prefix:`.
fn extract_timestamp(content: &str, prefix: &str) -> Option<NaiveDateTime> {
    for line in content.lines() {
        if line.starts_with(prefix) {
            let _time_str = line.splitn(2, ':').nth(1)?.trim();
            // The time_str after splitn(2, ':') might have the rest of the timestamp
            // We need to rejoin because the datetime itself contains ':'
            let time_str = &line[prefix.len()..].trim_start_matches(':').trim();
            return NaiveDateTime::parse_from_str(time_str, "%Y-%m-%d %H:%M:%S").ok();
        }
    }
    None
}

/// Simple key-value extractor: finds lines containing any of `keys` and
/// extracts the part after the first ':'.
fn extract(section: &str, keys: &[&str]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in section.lines() {
        for &key in keys {
            if line.contains(key) {
                if let Some(val) = line.splitn(2, ':').nth(1) {
                    out.insert(key.to_string(), val.trim().to_string());
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Report constants
// ---------------------------------------------------------------------------

const EXPECTED_FILES: &[&str] = &[
    "tokenizer-training.md",
    "tokenizer-evaluation.md",
    "base-model-training.md",
    "base-model-loss.md",
    "base-model-evaluation.md",
    "chat-sft.md",
    "chat-evaluation-sft.md",
    "chat-rl.md",
    "chat-evaluation-rl.md",
];

const CHAT_METRICS: &[&str] = &[
    "ARC-Easy",
    "ARC-Challenge",
    "MMLU",
    "GSM8K",
    "HumanEval",
    "ChatCORE",
];

// ---------------------------------------------------------------------------
// Report trait
// ---------------------------------------------------------------------------

/// Trait implemented by both the real `Report` and the no-op `DummyReport`.
pub trait ReportTrait {
    /// Log a section of data to the report.
    fn log(&self, section: &str, data: &[ReportItem]) -> Option<PathBuf>;

    /// Generate the final combined report.
    fn generate(&self) -> Result<PathBuf>;

    /// Reset the report (remove section files, regenerate header).
    fn reset(&self) -> Result<()>;
}

/// A single item in a report section: either raw text or a key-value map.
#[derive(Debug, Clone)]
pub enum ReportItem {
    Text(String),
    Dict(Vec<(String, ReportValue)>),
}

/// Values that can appear in a report dict item.
#[derive(Debug, Clone)]
pub enum ReportValue {
    Float(f64),
    Int(i64),
    Str(String),
}

impl std::fmt::Display for ReportValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReportValue::Float(v) => write!(f, "{v:.4}"),
            ReportValue::Int(v) if *v >= 10_000 => {
                // Format with thousands separators
                let s = v.to_string();
                let mut result = String::new();
                for (i, c) in s.chars().rev().enumerate() {
                    if i > 0 && i % 3 == 0 && c != '-' {
                        result.push(',');
                    }
                    result.push(c);
                }
                write!(f, "{}", result.chars().rev().collect::<String>())
            }
            ReportValue::Int(v) => write!(f, "{v}"),
            ReportValue::Str(s) => write!(f, "{s}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Real Report
// ---------------------------------------------------------------------------

/// Maintains a collection of section logs and generates a final markdown report.
pub struct Report {
    pub report_dir: PathBuf,
}

impl Report {
    pub fn new(report_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&report_dir)?;
        Ok(Self { report_dir })
    }
}

impl ReportTrait for Report {
    fn log(&self, section: &str, data: &[ReportItem]) -> Option<PathBuf> {
        let slug = slugify(section);
        let file_name = format!("{slug}.md");
        let file_path = self.report_dir.join(&file_name);

        let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S");
        let mut f = match fs::File::create(&file_path) {
            Ok(f) => f,
            Err(_) => return None,
        };

        let _ = writeln!(f, "## {section}");
        let _ = writeln!(f, "timestamp: {timestamp}\n");

        for item in data {
            match item {
                ReportItem::Text(text) => {
                    let _ = write!(f, "{text}");
                }
                ReportItem::Dict(pairs) => {
                    for (k, v) in pairs {
                        let _ = writeln!(f, "- {k}: {v}");
                    }
                }
            }
        }
        let _ = writeln!(f);

        Some(file_path)
    }

    fn generate(&self) -> Result<PathBuf> {
        let report_file = self.report_dir.join("report.md");
        println!("Generating report to {}", report_file.display());

        let mut final_metrics: HashMap<String, HashMap<String, String>> = HashMap::new();
        let mut start_time: Option<NaiveDateTime> = None;
        let mut end_time: Option<NaiveDateTime> = None;

        let mut out = fs::File::create(&report_file)?;

        // Write header
        let header_file = self.report_dir.join("header.md");
        let bloat_data;
        if header_file.exists() {
            let header_content = fs::read_to_string(&header_file)?;
            write!(out, "{header_content}")?;
            start_time = extract_timestamp(&header_content, "Run started:");
            // Extract bloat data
            let re = regex::Regex::new(r"### Bloat\n([\s\S]*?)\n\n").ok();
            bloat_data = re
                .and_then(|r| r.captures(&header_content))
                .map(|c| c[1].to_string())
                .unwrap_or_default();
        } else {
            bloat_data = "[bloat data missing]".to_string();
            println!(
                "Warning: {} does not exist. Did you forget to run reset?",
                header_file.display()
            );
        }

        // Process individual sections
        for &file_name in EXPECTED_FILES {
            let section_file = self.report_dir.join(file_name);
            if !section_file.exists() {
                println!("Warning: {} does not exist, skipping", section_file.display());
                continue;
            }

            let section = fs::read_to_string(&section_file)?;

            // Track end_time (skip RL sections since RL is experimental)
            if !file_name.contains("rl") {
                if let Some(ts) = extract_timestamp(&section, "timestamp:") {
                    end_time = Some(ts);
                }
            }

            // Extract important metrics
            match file_name {
                "base-model-evaluation.md" => {
                    final_metrics.insert("base".into(), extract(&section, &["CORE"]));
                }
                "chat-evaluation-sft.md" => {
                    final_metrics.insert("sft".into(), extract(&section, CHAT_METRICS));
                }
                "chat-evaluation-rl.md" => {
                    final_metrics.insert("rl".into(), extract(&section, &["GSM8K"]));
                }
                _ => {}
            }

            write!(out, "{section}\n")?;
        }

        // Summary table
        write!(out, "## Summary\n\n")?;
        write!(out, "{bloat_data}\n\n")?;

        // Collect all unique metric names
        let mut all_metrics: HashSet<String> = HashSet::new();
        for stage_metrics in final_metrics.values() {
            for key in stage_metrics.keys() {
                all_metrics.insert(key.clone());
            }
        }
        // Sort: CORE first, ChatCORE last, rest alphabetical in between
        let mut all_metrics: Vec<String> = all_metrics.into_iter().collect();
        all_metrics.sort_by(|a, b| {
            let key_a = (a != "CORE", a == "ChatCORE", a.clone());
            let key_b = (b != "CORE", b == "ChatCORE", b.clone());
            key_a.cmp(&key_b)
        });

        let stages = ["base", "sft", "rl"];
        let metric_width = 15;
        let value_width = 8;

        // Table header
        let mut header_line = format!("| {:<metric_width$} |", "Metric");
        for stage in &stages {
            header_line.push_str(&format!(" {:<value_width$} |", stage.to_uppercase()));
        }
        writeln!(out, "{header_line}")?;

        // Separator
        let mut sep = format!("|{:-<width$}|", "", width = metric_width + 2);
        for _ in &stages {
            sep.push_str(&format!("{:-<width$}|", "", width = value_width + 2));
        }
        writeln!(out, "{sep}")?;

        // Table rows
        for metric in &all_metrics {
            let mut row = format!("| {:<metric_width$} |", metric);
            for stage in &stages {
                let value = final_metrics
                    .get(*stage)
                    .and_then(|m| m.get(metric))
                    .map(|s| s.as_str())
                    .unwrap_or("-");
                row.push_str(&format!(" {:<value_width$} |", value));
            }
            writeln!(out, "{row}")?;
        }
        writeln!(out)?;

        // Wall clock time
        match (start_time, end_time) {
            (Some(st), Some(et)) => {
                let duration = et.signed_duration_since(st);
                let total_seconds = duration.num_seconds();
                let hours = total_seconds / 3600;
                let minutes = (total_seconds % 3600) / 60;
                writeln!(out, "Total wall clock time: {hours}h{minutes}m")?;
            }
            _ => {
                writeln!(out, "Total wall clock time: unknown")?;
            }
        }

        // Copy report.md to current directory for convenience
        println!("Copying report.md to current directory for convenience");
        let _ = fs::copy(&report_file, "report.md");

        Ok(report_file)
    }

    fn reset(&self) -> Result<()> {
        // Remove section files
        for &file_name in EXPECTED_FILES {
            let file_path = self.report_dir.join(file_name);
            let _ = fs::remove_file(&file_path);
        }

        // Remove report.md if it exists
        let report_file = self.report_dir.join("report.md");
        let _ = fs::remove_file(&report_file);

        // Generate and write header with start timestamp
        let header_file = self.report_dir.join("header.md");
        let header = generate_header();
        let start_time = Local::now().format("%Y-%m-%d %H:%M:%S");
        let mut f = fs::File::create(&header_file)?;
        write!(f, "{header}")?;
        writeln!(f, "Run started: {start_time}\n\n---\n")?;
        println!("Reset report and wrote header to {}", header_file.display());

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Dummy Report (no-ops, used on non-rank-0 processes)
// ---------------------------------------------------------------------------

/// A no-op report for non-rank-0 processes in distributed training.
pub struct DummyReport;

impl ReportTrait for DummyReport {
    fn log(&self, _section: &str, _data: &[ReportItem]) -> Option<PathBuf> {
        None
    }

    fn generate(&self) -> Result<PathBuf> {
        Ok(PathBuf::new())
    }

    fn reset(&self) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Convenience constructor
// ---------------------------------------------------------------------------

/// Get the appropriate report instance: a real `Report` on rank 0, or
/// `DummyReport` on all other ranks.
pub fn get_report() -> Box<dyn ReportTrait> {
    let rank: usize = std::env::var("RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    if rank == 0 {
        let base_dir = crate::checkpoint::get_base_dir();
        let report_dir = base_dir.join("report");
        match Report::new(report_dir) {
            Ok(r) => Box::new(r),
            Err(_) => Box::new(DummyReport),
        }
    } else {
        Box::new(DummyReport)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slugify() {
        assert_eq!(slugify("Hello World"), "hello-world");
        assert_eq!(slugify("Base Model Training"), "base-model-training");
    }

    #[test]
    fn test_extract_timestamp() {
        let content = "some header\ntimestamp: 2025-01-15 14:30:00\nmore text";
        let ts = extract_timestamp(content, "timestamp:");
        assert!(ts.is_some());
    }

    #[test]
    fn test_extract_keys() {
        let section = "- CORE: 0.45\n- MMLU: 0.32\n- other stuff\n";
        let result = extract(section, &["CORE", "MMLU"]);
        assert_eq!(result.get("CORE").map(|s| s.as_str()), Some("0.45"));
        assert_eq!(result.get("MMLU").map(|s| s.as_str()), Some("0.32"));
    }

    #[test]
    fn test_report_value_display() {
        assert_eq!(format!("{}", ReportValue::Float(3.14159)), "3.1416");
        assert_eq!(format!("{}", ReportValue::Int(42)), "42");
        assert_eq!(format!("{}", ReportValue::Int(1_000_000)), "1,000,000");
        assert_eq!(
            format!("{}", ReportValue::Str("hello".into())),
            "hello"
        );
    }

    #[test]
    fn test_run_command() {
        let result = run_command("echo hello");
        assert_eq!(result, Some("hello".to_string()));
    }

    #[test]
    fn test_run_command_failure() {
        let result = run_command("false");
        assert!(result.is_none());
    }
}
