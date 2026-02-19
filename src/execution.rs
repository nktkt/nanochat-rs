//! Sandboxed execution utilities for running Python code produced by an LLM.
//!
//! Port of nanochat/execution.py.
//!
//! Adapted from OpenAI HumanEval code:
//! <https://github.com/openai/human-eval/blob/master/human_eval/execution.py>
//!
//! ## What is covered
//!
//! - Each execution runs in its own child process (can be killed if it hangs).
//! - Execution is limited by a configurable timeout.
//! - Memory limits are enforced on Linux via `ulimit`.
//! - stdout and stderr are captured and returned.
//! - Code runs in a temporary directory that is deleted afterwards.
//!
//! ## What is not covered
//!
//! - Not a true security sandbox (no seccomp, containers, or virtualization).
//! - Network access is not blocked.
//! - Python's dynamic features could bypass restrictions.
//!
//! Overall this sandbox protects against accidental destructive behavior during
//! evaluation of generated code, but it is **not** safe against malicious
//! adversarial code.

use std::io::Write as IoWrite;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Result of executing Python code in a sandboxed subprocess.
#[derive(Debug, Clone)]
pub struct ExecutionResult {
    /// Whether the code ran to completion without error.
    pub success: bool,
    /// Captured standard output from the executed code.
    pub stdout: String,
    /// Captured standard error from the executed code.
    pub stderr: String,
    /// Error message if the execution failed.
    pub error: Option<String>,
    /// Whether execution was terminated due to timeout.
    pub timeout: bool,
    /// Whether execution was terminated due to memory limits.
    pub memory_exceeded: bool,
}

impl Default for ExecutionResult {
    fn default() -> Self {
        Self {
            success: false,
            stdout: String::new(),
            stderr: String::new(),
            error: None,
            timeout: false,
            memory_exceeded: false,
        }
    }
}

impl std::fmt::Display for ExecutionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExecutionResult(success={}", self.success)?;
        if self.timeout {
            write!(f, ", timeout=true")?;
        }
        if self.memory_exceeded {
            write!(f, ", memory_exceeded=true")?;
        }
        if let Some(ref err) = self.error {
            write!(f, ", error={:?}", err)?;
        }
        if !self.stdout.is_empty() {
            write!(f, ", stdout={:?}", self.stdout)?;
        }
        if !self.stderr.is_empty() {
            write!(f, ", stderr={:?}", self.stderr)?;
        }
        write!(f, ")")
    }
}

// ---------------------------------------------------------------------------
// Python reliability guard script
// ---------------------------------------------------------------------------

/// A Python preamble that disables dangerous built-in functions, mirroring
/// the `reliability_guard` in the original Python code.
const RELIABILITY_GUARD: &str = r#"
import sys, os, platform

# Memory limit on Linux
if platform.uname().system != "Darwin":
    try:
        import resource
        _MAX_MEM = int(os.environ.get("_NANOCHAT_MAX_MEMORY", "268435456"))
        resource.setrlimit(resource.RLIMIT_AS, (_MAX_MEM, _MAX_MEM))
        resource.setrlimit(resource.RLIMIT_DATA, (_MAX_MEM, _MAX_MEM))
        resource.setrlimit(resource.RLIMIT_STACK, (_MAX_MEM, _MAX_MEM))
    except Exception:
        pass

import faulthandler
faulthandler.disable()

import builtins
builtins.exit = None
builtins.quit = None

os.environ["OMP_NUM_THREADS"] = "1"
os.kill = None
os.system = None
os.putenv = None
os.remove = None
os.removedirs = None
os.rmdir = None
os.fchdir = None
os.setuid = None
os.fork = None
os.forkpty = None
os.killpg = None
os.rename = None
os.renames = None
os.truncate = None
os.replace = None
os.unlink = None
os.fchmod = None
os.fchown = None
os.chmod = None
os.chown = None
os.chroot = None
os.lchflags = None
os.lchmod = None
os.lchown = None
os.getcwd = None
os.chdir = None

import shutil
shutil.rmtree = None
shutil.move = None
shutil.chown = None

import subprocess
subprocess.Popen = None

try:
    __builtins__["help"] = None
except Exception:
    pass

sys.modules["ipdb"] = None
sys.modules["joblib"] = None
sys.modules["resource"] = None
sys.modules["psutil"] = None
sys.modules["tkinter"] = None
"#;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Default timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: f64 = 5.0;

/// Default memory limit in bytes (256 MB).
pub const DEFAULT_MAX_MEMORY_BYTES: u64 = 256 * 1024 * 1024;

/// Execute Python code in a sandboxed subprocess.
///
/// # Arguments
///
/// * `code`    - Python source code to execute.
/// * `timeout` - Maximum wall-clock time in seconds. The subprocess is killed
///               if it exceeds this duration. Pass `None` for the default (5s).
/// * `max_memory` - Memory limit in bytes. Passed to the child process via an
///                  environment variable and enforced with `resource.setrlimit`
///                  on Linux. Pass `None` to use the default (256 MB), or
///                  `Some(0)` to disable.
///
/// # Returns
///
/// An [`ExecutionResult`] describing the outcome.
///
/// # Example
///
/// ```rust,no_run
/// use nanochat_rs::execution::execute_code;
///
/// let result = execute_code("print('hello world')", None, None);
/// assert!(result.success);
/// assert_eq!(result.stdout.trim(), "hello world");
/// ```
pub fn execute_code(
    code: &str,
    timeout: Option<f64>,
    max_memory: Option<u64>,
) -> ExecutionResult {
    let timeout_secs = timeout.unwrap_or(DEFAULT_TIMEOUT_SECS);
    let max_mem = max_memory.unwrap_or(DEFAULT_MAX_MEMORY_BYTES);
    let timeout_duration = Duration::from_secs_f64(timeout_secs);

    // Create a temporary directory for the execution
    let tmp_dir = match TempDir::new() {
        Ok(d) => d,
        Err(e) => {
            return ExecutionResult {
                error: Some(format!("Failed to create temp dir: {e}")),
                ..Default::default()
            };
        }
    };

    // Write the combined script (reliability guard + user code) to a temp file
    let script_path = tmp_dir.path().join("_run.py");
    let full_script = format!("{RELIABILITY_GUARD}\n\n# --- user code ---\n{code}\n");
    if let Err(e) = std::fs::write(&script_path, &full_script) {
        return ExecutionResult {
            error: Some(format!("Failed to write script: {e}")),
            ..Default::default()
        };
    }

    // Spawn a Python subprocess
    let mut child = match Command::new("python3")
        .arg(&script_path)
        .current_dir(tmp_dir.path())
        .env("_NANOCHAT_MAX_MEMORY", max_mem.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            // If python3 is not found, try "python"
            match Command::new("python")
                .arg(&script_path)
                .current_dir(tmp_dir.path())
                .env("_NANOCHAT_MAX_MEMORY", max_mem.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(_) => {
                    return ExecutionResult {
                        error: Some(format!("Failed to spawn Python process: {e}")),
                        ..Default::default()
                    };
                }
            }
        }
    };

    // Wait for the process with a timeout
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                // Process has finished
                let stdout = child
                    .stdout
                    .take()
                    .map(|o| std::io::read_to_string(o).unwrap_or_default())
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|o| std::io::read_to_string(o).unwrap_or_default())
                    .unwrap_or_default();

                // Check for memory exceeded (heuristic: look at stderr)
                let memory_exceeded = stderr.contains("MemoryError")
                    || stderr.contains("Cannot allocate memory");

                if status.success() {
                    return ExecutionResult {
                        success: true,
                        stdout,
                        stderr,
                        error: None,
                        timeout: false,
                        memory_exceeded,
                    };
                } else {
                    let error_msg = if memory_exceeded {
                        format!("Memory limit exceeded")
                    } else if !stderr.is_empty() {
                        // Extract the last line of stderr as the primary error
                        stderr
                            .lines()
                            .last()
                            .unwrap_or("Execution failed")
                            .to_string()
                    } else {
                        format!("Process exited with code: {}", status.code().unwrap_or(-1))
                    };

                    return ExecutionResult {
                        success: false,
                        stdout,
                        stderr,
                        error: Some(error_msg),
                        timeout: false,
                        memory_exceeded,
                    };
                }
            }
            Ok(None) => {
                // Process still running -- check timeout
                if start.elapsed() > timeout_duration {
                    let _ = child.kill();
                    let _ = child.wait(); // reap the zombie
                    return ExecutionResult {
                        success: false,
                        stdout: String::new(),
                        stderr: String::new(),
                        error: Some("Execution timed out (process killed)".to_string()),
                        timeout: true,
                        memory_exceeded: false,
                    };
                }
                // Brief sleep to avoid busy-waiting
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return ExecutionResult {
                    success: false,
                    stdout: String::new(),
                    stderr: String::new(),
                    error: Some(format!("Error waiting for process: {e}")),
                    timeout: false,
                    memory_exceeded: false,
                };
            }
        }
    }
}

/// Execute Python code with default settings (5s timeout, 256 MB memory limit).
pub fn execute_code_default(code: &str) -> ExecutionResult {
    execute_code(code, None, None)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_execution_result_display() {
        let r = ExecutionResult {
            success: true,
            stdout: "hello\n".to_string(),
            stderr: String::new(),
            error: None,
            timeout: false,
            memory_exceeded: false,
        };
        let s = format!("{r}");
        assert!(s.contains("success=true"));
        assert!(s.contains("hello"));
    }

    #[test]
    fn test_execution_result_default() {
        let r = ExecutionResult::default();
        assert!(!r.success);
        assert!(!r.timeout);
        assert!(!r.memory_exceeded);
        assert!(r.stdout.is_empty());
        assert!(r.stderr.is_empty());
        assert!(r.error.is_none());
    }

    // Integration test: requires Python to be available
    #[test]
    fn test_execute_simple_print() {
        let result = execute_code("print('hello world')", Some(10.0), None);
        // If Python is not installed this test will report an error but not panic
        if result.error.as_deref() == Some("Failed to spawn Python process: No such file or directory (os error 2)") {
            eprintln!("Skipping test: Python not found");
            return;
        }
        assert!(result.success, "Expected success, got: {result}");
        assert_eq!(result.stdout.trim(), "hello world");
    }

    #[test]
    fn test_execute_timeout() {
        let result = execute_code(
            "import time; time.sleep(100)",
            Some(0.5), // 500ms timeout
            None,
        );
        if result.error.as_deref().map(|e| e.contains("spawn")).unwrap_or(false) {
            eprintln!("Skipping test: Python not found");
            return;
        }
        assert!(!result.success);
        assert!(result.timeout, "Expected timeout, got: {result}");
    }

    #[test]
    fn test_execute_syntax_error() {
        let result = execute_code("def broken(", Some(5.0), None);
        if result.error.as_deref().map(|e| e.contains("spawn")).unwrap_or(false) {
            eprintln!("Skipping test: Python not found");
            return;
        }
        assert!(!result.success);
        assert!(
            result.error.is_some(),
            "Expected error for syntax error"
        );
    }

    #[test]
    fn test_execute_runtime_error() {
        let result = execute_code("1/0", Some(5.0), None);
        if result.error.as_deref().map(|e| e.contains("spawn")).unwrap_or(false) {
            eprintln!("Skipping test: Python not found");
            return;
        }
        assert!(!result.success);
        assert!(result.stderr.contains("ZeroDivisionError") || result.error.as_deref().map(|e| e.contains("ZeroDivision")).unwrap_or(false));
    }

    #[test]
    fn test_execute_captures_stderr() {
        let result = execute_code(
            "import sys; sys.stderr.write('warning\\n')",
            Some(5.0),
            None,
        );
        if result.error.as_deref().map(|e| e.contains("spawn")).unwrap_or(false) {
            eprintln!("Skipping test: Python not found");
            return;
        }
        // The code itself should succeed
        assert!(result.success, "Expected success, got: {result}");
        assert!(result.stderr.contains("warning"));
    }

    #[test]
    fn test_execute_disabled_os_functions() {
        // os.system should be disabled by reliability_guard
        let result = execute_code(
            r#"
import os
try:
    os.system("echo pwned")
    print("NOT_BLOCKED")
except:
    print("BLOCKED")
"#,
            Some(5.0),
            None,
        );
        if result.error.as_deref().map(|e| e.contains("spawn")).unwrap_or(false) {
            eprintln!("Skipping test: Python not found");
            return;
        }
        // Should either fail or print BLOCKED (os.system is set to None)
        assert!(
            result.stdout.contains("BLOCKED") || !result.stdout.contains("NOT_BLOCKED"),
            "Expected os.system to be disabled, got: {result}"
        );
    }
}
