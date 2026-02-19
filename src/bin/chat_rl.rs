//! Reinforcement learning on GSM8K via "GRPO" (simplified REINFORCE).
//!
//! Rust port of scripts/chat_rl.py.
//!
//! Usage:
//!   cargo run --bin chat_rl
//!   cargo run --bin chat_rl -- --run=default

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{
    autodetect_device_type, get_base_dir, print0, DummyWandb,
};

/// Reinforcement learning on GSM8K.
#[derive(Parser, Debug)]
#[command(about = "Reinforcement learning on GSM8K")]
struct Args {
    // Logging
    /// wandb run name ('dummy' disables wandb logging)
    #[arg(long, default_value = "dummy")]
    run: String,

    // Runtime
    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,

    /// Data type: float32|bfloat16
    #[arg(long, default_value = "bfloat16")]
    dtype: String,

    // Model loading
    /// Model tag to load from
    #[arg(long)]
    model_tag: Option<String>,

    /// Model step to load from
    #[arg(long)]
    model_step: Option<usize>,

    // Training horizon
    /// Number of epochs over GSM8K
    #[arg(long, default_value_t = 1)]
    num_epochs: usize,

    // Batch sizes / sampling
    /// Max batch size per forward pass
    #[arg(long, default_value_t = 8)]
    device_batch_size: usize,

    /// Total examples per optimization step across all ranks
    #[arg(long, default_value_t = 16)]
    examples_per_step: usize,

    /// Number of samples per example/question
    #[arg(long, default_value_t = 16)]
    num_samples: usize,

    // Generation
    /// Max tokens to generate per sample
    #[arg(long, default_value_t = 256)]
    max_new_tokens: usize,

    /// Sampling temperature
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,

    /// Top-k sampling (0 = disabled)
    #[arg(long, default_value_t = 50)]
    top_k: usize,

    // Optimization
    /// Learning rate for embedding parameters (Adam)
    #[arg(long, default_value_t = 0.2)]
    embedding_lr: f64,

    /// Learning rate for unembedding parameters (Adam)
    #[arg(long, default_value_t = 0.004)]
    unembedding_lr: f64,

    /// Learning rate for matrix parameters (Muon)
    #[arg(long, default_value_t = 0.02)]
    matrix_lr: f64,

    /// Weight decay for embedding/unembedding parameters
    #[arg(long, default_value_t = 0.0)]
    weight_decay: f64,

    /// Initial LR as fraction of base LR
    #[arg(long, default_value_t = 0.05)]
    init_lr_frac: f64,

    // Evaluation / checkpointing
    /// Evaluate pass@k every N steps
    #[arg(long, default_value_t = 60)]
    eval_every: usize,

    /// Number of examples for pass@k evaluation
    #[arg(long, default_value_t = 400)]
    eval_examples: usize,

    /// Save checkpoint every N steps
    #[arg(long, default_value_t = 60)]
    save_every: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Compute init
    let device_type = if args.device_type.is_empty() {
        autodetect_device_type()
    } else {
        args.device_type.clone()
    };
    let (_ddp, ddp_rank, _ddp_local_rank, _ddp_world_size) =
        nanochat_rs::common::get_dist_info();
    let master_process = ddp_rank == 0;

    // Wandb logging init
    let _wandb = if args.run == "dummy" || !master_process {
        DummyWandb::new()
    } else {
        DummyWandb::new()
    };

    print0(&format!("Device type: {}", device_type));
    print0(&format!("RL training with {} epochs, {} samples/example", args.num_epochs, args.num_samples));
    print0(&format!("Temperature: {}, Top-k: {}, Max tokens: {}", args.temperature, args.top_k, args.max_new_tokens));

    // -------------------------------------------------------------------------
    // TODO: Load model and tokenizer from SFT checkpoint
    // TODO: Create Engine for sampling rollouts
    // TODO: Initialize GSM8K train and test tasks
    // TODO: Calculate number of steps
    // TODO: Initialize optimizer
    // TODO: Rollout loop:
    //   - For each example: sample completions, compute rewards
    //   - Compute advantages (reward - mean)
    //   - Policy gradient loss
    //   - Optimizer step
    // TODO: Evaluation loop (pass@k on GSM8K test)
    // TODO: Save checkpoints
    // -------------------------------------------------------------------------

    let base_dir = get_base_dir()?;
    print0(&format!("Base directory: {}", base_dir.display()));

    print0("chat_rl: RL training not yet implemented");

    Ok(())
}
