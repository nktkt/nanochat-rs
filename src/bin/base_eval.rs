//! Unified evaluation script for base models.
//!
//! Supports three evaluation modes (comma-separated):
//!   --eval core    : CORE metric (accuracy on ICL tasks)
//!   --eval bpb     : Bits per byte on train/val splits
//!   --eval sample  : Generate samples from the model
//!
//! Rust port of scripts/base_eval.py.
//!
//! Usage:
//!   cargo run --bin base_eval -- --model-tag d24
//!   cargo run --bin base_eval -- --hf-path openai-community/gpt2

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{
    autodetect_device_type, get_base_dir, print0,
};

/// Base model evaluation.
#[derive(Parser, Debug)]
#[command(about = "Base model evaluation")]
struct Args {
    /// Comma-separated evaluations to run: core,bpb,sample
    #[arg(long, default_value = "core,bpb,sample")]
    eval: String,

    /// HuggingFace model path (e.g. openai-community/gpt2-xl)
    #[arg(long)]
    hf_path: Option<String>,

    /// nanochat model tag to identify the checkpoint directory
    #[arg(long)]
    model_tag: Option<String>,

    /// Model step to load (default = last)
    #[arg(long)]
    step: Option<usize>,

    /// Max examples per CORE task (-1 = all)
    #[arg(long, default_value_t = -1)]
    max_per_task: i64,

    /// Per-device batch size for BPB evaluation
    #[arg(long, default_value_t = 32)]
    device_batch_size: usize,

    /// Number of tokens to evaluate per split for BPB
    #[arg(long, default_value_t = 20971520)] // 40*524288
    split_tokens: usize,

    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Parse evaluation modes
    let eval_modes: std::collections::HashSet<&str> =
        args.eval.split(',').map(|s| s.trim()).collect();
    let valid_modes: std::collections::HashSet<&str> =
        ["core", "bpb", "sample"].iter().copied().collect();
    let invalid: Vec<&&str> = eval_modes.difference(&valid_modes).collect();
    if !invalid.is_empty() {
        anyhow::bail!("Invalid eval modes: {:?}. Valid: {:?}", invalid, valid_modes);
    }

    // Compute init
    let device_type = if args.device_type.is_empty() {
        autodetect_device_type()
    } else {
        args.device_type.clone()
    };
    let (_ddp, ddp_rank, _ddp_local_rank, _ddp_world_size) =
        nanochat_rs::common::get_dist_info();

    let is_hf_model = args.hf_path.is_some();

    let model_name = if is_hf_model {
        args.hf_path.as_deref().unwrap_or("unknown").to_string()
    } else {
        let tag = args.model_tag.as_deref().unwrap_or("unknown");
        format!("base_model (tag={})", tag)
    };

    print0(&format!("Evaluating model: {}", model_name));
    print0(&format!("Eval modes: {:?}", eval_modes));
    print0(&format!("Device type: {}", device_type));

    // -------------------------------------------------------------------------
    // TODO: Load model and tokenizer (HuggingFace or nanochat checkpoint)
    // TODO: Sampling evaluation
    // TODO: BPB evaluation
    // TODO: CORE evaluation (download eval_bundle, run ICL tasks)
    // TODO: Write CSV output with results
    // TODO: Log to report
    // -------------------------------------------------------------------------

    if eval_modes.contains("sample") {
        print0("\n--- Sampling ---");
        print0("TODO: Generate samples from model");
    }

    if eval_modes.contains("bpb") {
        print0("\n--- BPB Evaluation ---");
        print0("TODO: Evaluate bits per byte on train/val");
    }

    if eval_modes.contains("core") {
        print0("\n--- CORE Evaluation ---");
        print0("TODO: Evaluate CORE metric across ICL tasks");

        if ddp_rank == 0 {
            let base_dir = get_base_dir()?;
            let model_slug = if is_hf_model {
                args.hf_path
                    .as_deref()
                    .unwrap_or("unknown")
                    .replace('/', "-")
            } else {
                format!(
                    "base_model_{}",
                    args.step.map_or("last".to_string(), |s| format!("{:06}", s))
                )
            };
            let output_csv_path = base_dir.join("base_eval").join(format!("{}.csv", model_slug));
            print0(&format!("Results will be written to: {}", output_csv_path.display()));
        }
    }

    print0("base_eval: evaluation not yet fully implemented");

    Ok(())
}
