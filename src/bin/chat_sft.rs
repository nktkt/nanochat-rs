//! Supervised fine-tuning (SFT) the model.
//!
//! Rust port of scripts/chat_sft.py.
//!
//! Usage:
//!   cargo run --bin chat_sft
//!   cargo run --bin chat_sft -- --device-batch-size=16

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{
    autodetect_device_type, get_base_dir, print0, DummyWandb,
};

/// Supervised fine-tuning (SFT) the model.
#[derive(Parser, Debug)]
#[command(about = "Supervised fine-tuning (SFT) the model")]
struct Args {
    // Logging
    /// wandb run name ('dummy' disables wandb logging)
    #[arg(long, default_value = "dummy")]
    run: String,

    // Runtime
    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,

    // Model loading
    /// Model tag to load from
    #[arg(long)]
    model_tag: Option<String>,

    /// Model step to load from
    #[arg(long)]
    model_step: Option<usize>,

    /// Warm-start optimizer from pretrained checkpoint (0=no, 1=yes)
    #[arg(long, default_value_t = 1)]
    load_optimizer: u32,

    // Training horizon
    /// Number of optimization steps (-1 = full epoch)
    #[arg(long, default_value_t = -1)]
    num_iterations: i64,

    // Batch sizes
    /// Max context length (default: inherit from pretrain)
    #[arg(long)]
    max_seq_len: Option<usize>,

    /// Per-device batch size (default: inherit from pretrain)
    #[arg(long)]
    device_batch_size: Option<usize>,

    /// Total batch size in tokens (default: inherit from pretrain)
    #[arg(long)]
    total_batch_size: Option<usize>,

    // Optimization
    /// Learning rate for embedding parameters (Adam) (default: inherit)
    #[arg(long)]
    embedding_lr: Option<f64>,

    /// Learning rate for unembedding parameters (Adam) (default: inherit)
    #[arg(long)]
    unembedding_lr: Option<f64>,

    /// Learning rate for matrix parameters (Muon) (default: inherit)
    #[arg(long)]
    matrix_lr: Option<f64>,

    /// Initial LR as fraction of base LR
    #[arg(long, default_value_t = 0.8)]
    init_lr_frac: f64,

    /// Ratio of iterations for LR warmup
    #[arg(long, default_value_t = 0.0)]
    warmup_ratio: f64,

    /// Ratio of iterations for LR warmdown
    #[arg(long, default_value_t = 0.5)]
    warmdown_ratio: f64,

    /// Final LR as fraction of initial LR
    #[arg(long, default_value_t = 0.0)]
    final_lr_frac: f64,

    // Evaluation
    /// Evaluate val bpb every N steps (-1 = disable)
    #[arg(long, default_value_t = 200)]
    eval_every: i64,

    /// Number of tokens to evaluate val loss on
    #[arg(long, default_value_t = 20971520)] // 40*524288
    eval_tokens: usize,

    /// Evaluate ChatCORE metric every N steps (-1 = disable)
    #[arg(long, default_value_t = 200)]
    chatcore_every: i64,

    /// Max problems per categorical task for ChatCORE
    #[arg(long, default_value_t = -1)]
    chatcore_max_cat: i64,

    /// Max problems per generative task for ChatCORE
    #[arg(long, default_value_t = 24)]
    chatcore_max_sample: i64,

    // Data mixture
    /// Number of epochs of MMLU in training mixture
    #[arg(long, default_value_t = 3)]
    mmlu_epochs: usize,

    /// Number of epochs of GSM8K in training mixture
    #[arg(long, default_value_t = 4)]
    gsm8k_epochs: usize,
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
    print0(&format!("SFT training with MMLU x{}, GSM8K x{}", args.mmlu_epochs, args.gsm8k_epochs));

    // -------------------------------------------------------------------------
    // TODO: Load model and tokenizer from base checkpoint
    // TODO: Inherit training hyperparameters from pretrained checkpoint
    // TODO: Initialize optimizer with warm-start
    // TODO: Build SFT data mixture:
    //   - SmolTalk (460K rows of general conversations)
    //   - CustomJSON (identity conversations)
    //   - MMLU (auxiliary_train, mmlu_epochs epochs)
    //   - GSM8K (main, gsm8k_epochs epochs)
    //   - SimpleSpelling (200K rows)
    //   - SpellingBee (80K rows)
    // TODO: Build SFT data loader with BOS-aligned bestfit packing
    // TODO: Training loop:
    //   - Evaluate val bpb
    //   - Evaluate ChatCORE metric (ARC, MMLU, GSM8K, HumanEval, SpellingBee)
    //   - Save checkpoint at end
    //   - Single training step
    //   - Logging
    // -------------------------------------------------------------------------

    let base_dir = get_base_dir()?;
    print0(&format!("Base directory: {}", base_dir.display()));

    print0("chat_sft: SFT training not yet implemented");

    Ok(())
}
