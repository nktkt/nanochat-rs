//! Train model (base pretraining).
//!
//! Rust port of scripts/base_train.py.
//!
//! Usage:
//!   cargo run --bin base_train
//!   cargo run --bin base_train -- --depth=4 --max-seq-len=512 --device-batch-size=1

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{
    autodetect_device_type, get_base_dir, print0, print_banner, DummyWandb,
};

/// Pretrain base model.
#[derive(Parser, Debug)]
#[command(about = "Pretrain base model")]
struct Args {
    // Logging
    /// wandb run name ('dummy' disables wandb logging)
    #[arg(long, default_value = "dummy")]
    run: String,

    // Runtime
    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,

    // FP8 training
    /// Enable FP8 training (requires H100+ GPU)
    #[arg(long, default_value_t = false)]
    fp8: bool,

    /// FP8 scaling recipe: tensorwise or rowwise
    #[arg(long, default_value = "tensorwise")]
    fp8_recipe: String,

    // Model architecture
    /// Depth of the Transformer model
    #[arg(long, default_value_t = 20)]
    depth: usize,

    /// model_dim = depth * aspect_ratio
    #[arg(long, default_value_t = 64)]
    aspect_ratio: usize,

    /// Target head dimension for attention
    #[arg(long, default_value_t = 128)]
    head_dim: usize,

    /// Max context length
    #[arg(long, default_value_t = 2048)]
    max_seq_len: usize,

    /// Sliding window pattern tiled across layers: L=full, S=half context
    #[arg(long, default_value = "SSSL")]
    window_pattern: String,

    // Training horizon
    /// Explicit number of optimization steps (-1 = disable)
    #[arg(long, default_value_t = -1)]
    num_iterations: i64,

    /// Calculate num_iterations to reach target_flops (-1 = disable)
    #[arg(long, default_value_t = -1.0)]
    target_flops: f64,

    /// Calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)
    #[arg(long, default_value_t = 10.5)]
    target_param_data_ratio: f64,

    // Optimization
    /// Per-device batch size
    #[arg(long, default_value_t = 32)]
    device_batch_size: usize,

    /// Total batch size in tokens (-1 = auto-compute optimal)
    #[arg(long, default_value_t = -1)]
    total_batch_size: i64,

    /// Learning rate for embedding parameters (Adam)
    #[arg(long, default_value_t = 0.3)]
    embedding_lr: f64,

    /// Learning rate for unembedding parameters (Adam)
    #[arg(long, default_value_t = 0.004)]
    unembedding_lr: f64,

    /// Cautious weight decay for the Muon optimizer
    #[arg(long, default_value_t = 0.2)]
    weight_decay: f64,

    /// Learning rate for matrix parameters (Muon)
    #[arg(long, default_value_t = 0.02)]
    matrix_lr: f64,

    /// Learning rate for scalars (resid_lambdas, x0_lambdas)
    #[arg(long, default_value_t = 0.5)]
    scalar_lr: f64,

    /// Adam beta1 for embedding/unembedding
    #[arg(long, default_value_t = 0.8)]
    adam_beta1: f64,

    /// Adam beta2 for embedding/unembedding
    #[arg(long, default_value_t = 0.95)]
    adam_beta2: f64,

    /// Ratio of iterations for LR warmup
    #[arg(long, default_value_t = 0.0)]
    warmup_ratio: f64,

    /// Ratio of iterations for LR warmdown
    #[arg(long, default_value_t = 0.5)]
    warmdown_ratio: f64,

    /// Final LR as fraction of initial LR
    #[arg(long, default_value_t = 0.0)]
    final_lr_frac: f64,

    /// Resume training from this step (-1 = disable)
    #[arg(long, default_value_t = -1)]
    resume_from_step: i64,

    // Evaluation
    /// Evaluate val bpb every N steps (-1 = disable)
    #[arg(long, default_value_t = 250)]
    eval_every: i64,

    /// Number of tokens to evaluate val loss on
    #[arg(long, default_value_t = 20971520)] // 40*524288
    eval_tokens: usize,

    /// Evaluate CORE metric every N steps (-1 = disable)
    #[arg(long, default_value_t = 2000)]
    core_metric_every: i64,

    /// Examples per task for CORE metric
    #[arg(long, default_value_t = 500)]
    core_metric_max_per_task: usize,

    /// Sample from model every N steps (-1 = disable)
    #[arg(long, default_value_t = 2000)]
    sample_every: i64,

    /// Save checkpoints every N steps (-1 = only at end)
    #[arg(long, default_value_t = -1)]
    save_every: i64,

    // Output
    /// Override model tag for checkpoint directory name
    #[arg(long)]
    model_tag: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    print_banner();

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
        // TODO: integrate with wandb
        DummyWandb::new()
    };

    print0(&format!("Device type: {}", device_type));
    print0(&format!("Model config: depth={}, aspect_ratio={}, head_dim={}", args.depth, args.aspect_ratio, args.head_dim));

    // -------------------------------------------------------------------------
    // TODO: Initialize tokenizer
    // TODO: Initialize model (GPT with GPTConfig)
    // TODO: Initialize optimizer (MuonAdamW)
    // TODO: Initialize dataloaders
    // TODO: Calculate training horizon (num_iterations, batch size, LR scaling)
    // TODO: Training loop:
    //   - Evaluate val bpb
    //   - Evaluate CORE metric
    //   - Sample from model
    //   - Save checkpoints
    //   - Single training step (forward, backward, optimizer step)
    //   - Logging (loss, LR, MFU, tok/sec)
    // -------------------------------------------------------------------------

    let default_tag = format!("d{}", args.depth);
    let output_dirname = args.model_tag.as_deref().unwrap_or(&default_tag);
    let base_dir = get_base_dir()?;
    let checkpoint_dir = base_dir.join("base_checkpoints").join(output_dirname);
    print0(&format!("Checkpoint directory: {}", checkpoint_dir.display()));

    print0("base_train: training loop not yet implemented");

    Ok(())
}
