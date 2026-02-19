//! Utilities for saving and loading model/optim/state checkpoints.
//!
//! Port of nanochat/checkpoint_manager.py.
//! Uses safetensors for model serialization and serde_json for metadata.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use log::info;
use regex::Regex;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Forward-declared types from sibling modules (will be filled in when those
// modules are written).  For now we define lightweight stand-ins so that this
// file compiles on its own.
// ---------------------------------------------------------------------------

use crate::gpt::{GPTConfig, GPT};
use crate::tokenizer::NanoChatTokenizer;

/// Convenience logger that only prints on rank 0.
fn log0(message: &str) {
    let rank: usize = std::env::var("RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if rank == 0 {
        info!("{}", message);
    }
}

// ---------------------------------------------------------------------------
// Patching helpers
// ---------------------------------------------------------------------------

/// Add default values for new config keys missing in old checkpoints.
pub fn patch_missing_config_keys(model_config: &mut HashMap<String, Value>) {
    // Old models were trained with full context (no sliding window)
    if !model_config.contains_key("window_pattern") {
        model_config.insert(
            "window_pattern".to_string(),
            Value::String("L".to_string()),
        );
        log0("Patching missing window_pattern in model config to 'L'");
    }
}

/// Add default values for new parameters that may be missing in old checkpoints.
///
/// `tensors` is a mutable map of parameter-name -> Tensor.
pub fn patch_missing_keys(
    tensors: &mut HashMap<String, Tensor>,
    model_config: &GPTConfig,
    device: &Device,
) -> Result<()> {
    let n_layer = model_config.n_layer;

    // resid_lambdas defaults to 1.0 (identity scaling)
    if !tensors.contains_key("resid_lambdas") {
        tensors.insert(
            "resid_lambdas".to_string(),
            Tensor::ones(n_layer, DType::F32, device)?,
        );
        log0("Patching missing resid_lambdas in model data to 1.0");
    }

    // x0_lambdas defaults to 0.0 (disabled)
    if !tensors.contains_key("x0_lambdas") {
        tensors.insert(
            "x0_lambdas".to_string(),
            Tensor::zeros(n_layer, DType::F32, device)?,
        );
        log0("Patching missing x0_lambdas in model data to 0.0");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Checkpoint metadata
// ---------------------------------------------------------------------------

/// The JSON metadata stored alongside each checkpoint.
pub type MetaData = HashMap<String, Value>;

// ---------------------------------------------------------------------------
// Save / Load raw checkpoint data
// ---------------------------------------------------------------------------

/// Save a checkpoint to disk.
///
/// * `checkpoint_dir` - directory where checkpoint files live
/// * `step`           - training step number (used in filenames)
/// * `model_data`     - named tensors representing the model state
/// * `optimizer_data` - optional named tensors for the optimizer state
/// * `meta_data`      - arbitrary JSON metadata
/// * `rank`           - distributed rank (only rank 0 saves model + meta)
pub fn save_checkpoint(
    checkpoint_dir: &Path,
    step: usize,
    model_data: &HashMap<String, Tensor>,
    optimizer_data: Option<&HashMap<String, Tensor>>,
    meta_data: &MetaData,
    rank: usize,
) -> Result<()> {
    if rank == 0 {
        fs::create_dir_all(checkpoint_dir)?;

        // Save model parameters as safetensors
        let model_path = checkpoint_dir.join(format!("model_{step:06}.safetensors"));
        candle_core::safetensors::save(model_data, &model_path)
            .with_context(|| format!("saving model to {}", model_path.display()))?;
        info!("Saved model parameters to: {}", model_path.display());

        // Save metadata as JSON
        let meta_path = checkpoint_dir.join(format!("meta_{step:06}.json"));
        let json_str = serde_json::to_string_pretty(meta_data)?;
        fs::write(&meta_path, json_str)?;
        info!("Saved metadata to: {}", meta_path.display());
    }

    // Optimizer state is sharded across ranks -- each rank saves its own.
    if let Some(opt_data) = optimizer_data {
        fs::create_dir_all(checkpoint_dir)?;
        let opt_path = checkpoint_dir.join(format!("optim_{step:06}_rank{rank}.safetensors"));
        candle_core::safetensors::save(opt_data, &opt_path)
            .with_context(|| format!("saving optimizer to {}", opt_path.display()))?;
        info!("Saved optimizer state to: {}", opt_path.display());
    }

    Ok(())
}

/// Load a checkpoint from disk.
///
/// Returns `(model_data, optimizer_data, meta_data)`.
pub fn load_checkpoint(
    checkpoint_dir: &Path,
    step: usize,
    device: &Device,
    load_optimizer: bool,
    rank: usize,
) -> Result<(
    HashMap<String, Tensor>,
    Option<HashMap<String, Tensor>>,
    MetaData,
)> {
    // Load model tensors
    let model_path = checkpoint_dir.join(format!("model_{step:06}.safetensors"));
    let model_data = load_safetensors_map(&model_path, device)?;

    // Optionally load optimizer tensors
    let optimizer_data = if load_optimizer {
        let opt_path = checkpoint_dir.join(format!("optim_{step:06}_rank{rank}.safetensors"));
        Some(load_safetensors_map(&opt_path, device)?)
    } else {
        None
    };

    // Load metadata
    let meta_path = checkpoint_dir.join(format!("meta_{step:06}.json"));
    let meta_str = fs::read_to_string(&meta_path)
        .with_context(|| format!("reading metadata from {}", meta_path.display()))?;
    let meta_data: MetaData = serde_json::from_str(&meta_str)?;

    Ok((model_data, optimizer_data, meta_data))
}

/// Helper: load a safetensors file into a HashMap<String, Tensor>.
fn load_safetensors_map(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    let tensors = candle_core::safetensors::load(path, device)
        .with_context(|| format!("loading safetensors from {}", path.display()))?;
    Ok(tensors)
}

// ---------------------------------------------------------------------------
// Build / reconstruct a model from a checkpoint
// ---------------------------------------------------------------------------

/// Build a model from a given checkpoint directory and step.
///
/// Returns the base model, tokenizer, and metadata saved during training.
/// The model is **uncompiled** and **not wrapped in any distributed wrapper**.
pub fn build_model(
    checkpoint_dir: &Path,
    step: usize,
    device: &Device,
    phase: Phase,
) -> Result<(GPT, NanoChatTokenizer, MetaData)> {
    let (mut model_data, _optimizer_data, meta_data) =
        load_checkpoint(checkpoint_dir, step, device, false, 0)?;

    // On CPU/MPS, convert bfloat16 tensors to float32 for inference
    match device {
        Device::Cpu => {
            model_data = convert_bf16_to_f32(model_data)?;
        }
        _ => {}
    }

    // Strip the `_orig_mod.` prefix that torch.compile prepends to keys
    model_data = strip_orig_mod_prefix(model_data);

    // Parse model config from metadata
    let mut model_config_kwargs: HashMap<String, Value> = meta_data
        .get("model_config")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    patch_missing_config_keys(&mut model_config_kwargs);
    log0(&format!(
        "Building model with config: {:?}",
        model_config_kwargs
    ));

    let model_config = GPTConfig::from_json_map(&model_config_kwargs)?;
    patch_missing_keys(&mut model_data, &model_config, device)?;

    // Build the model from the config and load state
    let vb = VarBuilder::from_tensors(model_data, DType::F32, device);
    let mut model = GPT::new(&model_config, vb)?;

    // Set training mode
    match phase {
        Phase::Eval => model.set_eval(),
        Phase::Train => model.set_train(),
    }

    // Load tokenizer
    let tokenizer = NanoChatTokenizer::new()?;

    // Sanity check: tokenizer vocab must match model config
    let tok_vocab = tokenizer.vocab_size();
    let model_vocab = model_config.vocab_size;
    if tok_vocab != model_vocab {
        bail!(
            "Tokenizer vocab size {} does not match model config vocab size {}",
            tok_vocab,
            model_vocab
        );
    }

    Ok((model, tokenizer, meta_data))
}

/// Convert any BF16 tensors in the map to F32.
fn convert_bf16_to_f32(tensors: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::with_capacity(tensors.len());
    for (key, tensor) in tensors {
        let converted = if tensor.dtype() == DType::BF16 {
            tensor.to_dtype(DType::F32)?
        } else {
            tensor
        };
        out.insert(key, converted);
    }
    Ok(out)
}

/// Strip the `_orig_mod.` prefix that torch.compile prepends.
fn strip_orig_mod_prefix(tensors: HashMap<String, Tensor>) -> HashMap<String, Tensor> {
    tensors
        .into_iter()
        .map(|(k, v)| {
            let k = k
                .strip_prefix("_orig_mod.")
                .unwrap_or(&k)
                .to_string();
            (k, v)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Directory scanning helpers
// ---------------------------------------------------------------------------

/// Find the largest model tag in a checkpoints directory.
///
/// 1. Prefer tags of the form `d<number>` and return the one with the highest number.
/// 2. Otherwise fall back to the most recently modified directory.
pub fn find_largest_model(checkpoints_dir: &Path) -> Result<String> {
    let entries: Vec<_> = fs::read_dir(checkpoints_dir)
        .with_context(|| format!("reading directory {}", checkpoints_dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .collect();

    if entries.is_empty() {
        bail!(
            "No checkpoints found in {}",
            checkpoints_dir.display()
        );
    }

    let re = Regex::new(r"^d(\d+)$").unwrap();
    let mut candidates: Vec<(usize, String)> = Vec::new();
    for entry in &entries {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(caps) = re.captures(&name) {
            let depth: usize = caps[1].parse().unwrap_or(0);
            candidates.push((depth, name));
        }
    }

    if !candidates.is_empty() {
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        return Ok(candidates[0].1.clone());
    }

    // Fallback: most recently modified
    let mut tags: Vec<(std::time::SystemTime, String)> = entries
        .iter()
        .filter_map(|e| {
            let mtime = e.metadata().ok()?.modified().ok()?;
            Some((mtime, e.file_name().to_string_lossy().to_string()))
        })
        .collect();
    tags.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(tags[0].1.clone())
}

/// Find the last (highest) training step in a checkpoint directory by scanning
/// for `model_*.safetensors` files.
pub fn find_last_step(checkpoint_dir: &Path) -> Result<usize> {
    let pattern_st = checkpoint_dir.join("model_*.safetensors");
    let pattern_pt = checkpoint_dir.join("model_*.pt");

    let mut steps: Vec<usize> = Vec::new();

    // Try safetensors first
    for entry in glob::glob(pattern_st.to_str().unwrap_or("")).into_iter().flatten() {
        if let Ok(path) = entry {
            if let Some(step) = parse_step_from_filename(&path) {
                steps.push(step);
            }
        }
    }

    // Also try .pt files (for compatibility with PyTorch checkpoints)
    for entry in glob::glob(pattern_pt.to_str().unwrap_or("")).into_iter().flatten() {
        if let Ok(path) = entry {
            if let Some(step) = parse_step_from_filename(&path) {
                steps.push(step);
            }
        }
    }

    if steps.is_empty() {
        bail!(
            "No checkpoints found in {}",
            checkpoint_dir.display()
        );
    }

    Ok(*steps.iter().max().unwrap())
}

/// Extract the step number from a filename like `model_001234.safetensors`.
fn parse_step_from_filename(path: &Path) -> Option<usize> {
    let stem = path.file_stem()?.to_str()?;
    // Expected format: "model_NNNNNN"
    let parts: Vec<&str> = stem.rsplitn(2, '_').collect();
    if parts.len() == 2 {
        parts[0].parse().ok()
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Convenience loaders that understand nanochat's directory layout
// ---------------------------------------------------------------------------

/// Training phase: either `Train` or `Eval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Train,
    Eval,
}

/// Source of checkpoints (maps to a subdirectory name).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointSource {
    Base,
    Sft,
    Rl,
}

impl CheckpointSource {
    /// Return the subdirectory name inside the base dir.
    pub fn dir_name(&self) -> &'static str {
        match self {
            CheckpointSource::Base => "base_checkpoints",
            CheckpointSource::Sft => "chatsft_checkpoints",
            CheckpointSource::Rl => "chatrl_checkpoints",
        }
    }
}

/// Get the nanochat base directory (defaults to `~/.cache/nanochat`).
pub fn get_base_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NANOCHAT_BASE_DIR") {
        PathBuf::from(dir)
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".cache").join("nanochat")
    }
}

/// Load a model from a named checkpoint source (base / sft / rl).
///
/// Optionally specify `model_tag` and `step`; if `None`, they will be
/// auto-detected (largest model, last step).
pub fn load_model(
    source: CheckpointSource,
    device: &Device,
    phase: Phase,
    model_tag: Option<&str>,
    step: Option<usize>,
) -> Result<(GPT, NanoChatTokenizer, MetaData)> {
    let base_dir = get_base_dir();
    let checkpoints_dir = base_dir.join(source.dir_name());
    load_model_from_dir(&checkpoints_dir, device, phase, model_tag, step)
}

/// Load a model from an explicit checkpoints directory.
pub fn load_model_from_dir(
    checkpoints_dir: &Path,
    device: &Device,
    phase: Phase,
    model_tag: Option<&str>,
    step: Option<usize>,
) -> Result<(GPT, NanoChatTokenizer, MetaData)> {
    let tag = match model_tag {
        Some(t) => t.to_string(),
        None => {
            let guessed = find_largest_model(checkpoints_dir)?;
            log0(&format!(
                "No model tag provided, guessing model tag: {}",
                guessed
            ));
            guessed
        }
    };

    let checkpoint_dir = checkpoints_dir.join(&tag);

    let step = match step {
        Some(s) => s,
        None => find_last_step(&checkpoint_dir)?,
    };

    log0(&format!(
        "Loading model from {} with step {}",
        checkpoint_dir.display(),
        step
    ));

    build_model(&checkpoint_dir, step, device, phase)
}

/// Load just the optimizer shard for a given rank, without re-loading the model.
pub fn load_optimizer_state(
    source: CheckpointSource,
    device: &Device,
    rank: usize,
    model_tag: Option<&str>,
    step: Option<usize>,
) -> Result<Option<HashMap<String, Tensor>>> {
    let base_dir = get_base_dir();
    let checkpoints_dir = base_dir.join(source.dir_name());

    let tag = match model_tag {
        Some(t) => t.to_string(),
        None => find_largest_model(&checkpoints_dir)?,
    };
    let checkpoint_dir = checkpoints_dir.join(&tag);
    let step = match step {
        Some(s) => s,
        None => find_last_step(&checkpoint_dir)?,
    };

    let opt_path = checkpoint_dir.join(format!("optim_{step:06}_rank{rank}.safetensors"));
    if !opt_path.exists() {
        log0(&format!(
            "Optimizer checkpoint not found: {}",
            opt_path.display()
        ));
        return Ok(None);
    }

    log0(&format!(
        "Loading optimizer state from {}",
        opt_path.display()
    ));
    let data = load_safetensors_map(&opt_path, device)?;
    Ok(Some(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_step_from_filename() {
        let path = Path::new("/tmp/checkpoints/model_001234.safetensors");
        assert_eq!(parse_step_from_filename(path), Some(1234));

        let path2 = Path::new("model_000000.pt");
        assert_eq!(parse_step_from_filename(path2), Some(0));
    }

    #[test]
    fn test_patch_missing_config_keys() {
        let mut cfg = HashMap::new();
        patch_missing_config_keys(&mut cfg);
        assert_eq!(
            cfg.get("window_pattern"),
            Some(&Value::String("L".to_string()))
        );
    }

    #[test]
    fn test_get_base_dir_default() {
        // When NANOCHAT_BASE_DIR is not set, falls back to ~/.cache/nanochat
        std::env::remove_var("NANOCHAT_BASE_DIR");
        let dir = get_base_dir();
        assert!(dir.to_string_lossy().contains("nanochat"));
    }

    #[test]
    fn test_checkpoint_source_dir_name() {
        assert_eq!(CheckpointSource::Base.dir_name(), "base_checkpoints");
        assert_eq!(CheckpointSource::Sft.dir_name(), "chatsft_checkpoints");
        assert_eq!(CheckpointSource::Rl.dir_name(), "chatrl_checkpoints");
    }
}
