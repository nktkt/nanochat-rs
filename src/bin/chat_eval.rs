//! Evaluate the Chat model on various benchmarks.
//!
//! Rust port of scripts/chat_eval.py.
//!
//! Usage:
//!   cargo run --bin chat_eval -- -i sft -a ARC-Easy
//!   cargo run --bin chat_eval -- -i sft  (evaluates all tasks)

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{autodetect_device_type, print0};

/// Chat model evaluation.
#[derive(Parser, Debug)]
#[command(about = "Chat model evaluation")]
struct Args {
    /// Source of the model: sft|rl
    #[arg(short = 'i', long)]
    source: String,

    /// Task name. Default = all tasks. Use | to split multiple tasks.
    #[arg(short = 'a', long)]
    task_name: Option<String>,

    /// Data type: float32|bfloat16
    #[arg(short = 'd', long, default_value = "bfloat16")]
    dtype: String,

    /// Temperature for generation
    #[arg(short = 't', long, default_value_t = 0.0)]
    temperature: f64,

    /// Max tokens to generate
    #[arg(short = 'm', long, default_value_t = 512)]
    max_new_tokens: usize,

    /// Number of samples for pass@k evaluation
    #[arg(short = 'n', long, default_value_t = 1)]
    num_samples: usize,

    /// Top-k sampling parameter
    #[arg(short = 'k', long, default_value_t = 50)]
    top_k: usize,

    /// Batch size for categorical evaluation
    #[arg(short = 'b', long, default_value_t = 8)]
    batch_size: usize,

    /// Model tag to load
    #[arg(short = 'g', long)]
    model_tag: Option<String>,

    /// Step to load
    #[arg(short = 's', long)]
    step: Option<usize>,

    /// Max problems to evaluate
    #[arg(short = 'x', long)]
    max_problems: Option<usize>,

    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,
}

/// Baseline random-chance accuracies for each task.
fn baseline_accuracies() -> std::collections::HashMap<&'static str, f64> {
    let mut m = std::collections::HashMap::new();
    m.insert("ARC-Easy", 0.25);      // multiple choice 1 of 4
    m.insert("ARC-Challenge", 0.25); // multiple choice 1 of 4
    m.insert("MMLU", 0.25);          // multiple choice 1 of 4
    m.insert("GSM8K", 0.0);          // open-ended
    m.insert("HumanEval", 0.0);      // open-ended
    m.insert("SpellingBee", 0.0);    // open-ended
    m
}

const ALL_TASKS: &[&str] = &[
    "ARC-Easy",
    "ARC-Challenge",
    "MMLU",
    "GSM8K",
    "HumanEval",
    "SpellingBee",
];

fn main() -> Result<()> {
    let args = Args::parse();

    let device_type = if args.device_type.is_empty() {
        autodetect_device_type()
    } else {
        args.device_type.clone()
    };

    let (_ddp, _ddp_rank, _ddp_local_rank, _ddp_world_size) =
        nanochat_rs::common::get_dist_info();

    print0(&format!("Device type: {}", device_type));
    print0(&format!("Model source: {}", args.source));

    // -------------------------------------------------------------------------
    // TODO: Load model and tokenizer
    // TODO: Create Engine for generation
    // -------------------------------------------------------------------------

    // Get the tasks to evaluate on
    let task_names: Vec<&str> = if let Some(ref task_arg) = args.task_name {
        task_arg.split('|').collect()
    } else {
        ALL_TASKS.to_vec()
    };

    print0(&format!("Tasks to evaluate: {:?}", task_names));

    // -------------------------------------------------------------------------
    // TODO: For each task:
    //   - Create the task object (ARC, MMLU, GSM8K, HumanEval, SpellingBee)
    //   - If categorical: run_categorical_eval (batch logits comparison)
    //   - If generative: run_generative_eval (sample + evaluate)
    //   - Aggregate results across ranks
    //   - Print accuracy
    // TODO: Compute ChatCORE metric (mean centered accuracy)
    // TODO: Log to report
    // -------------------------------------------------------------------------

    let baselines = baseline_accuracies();

    let mut results: std::collections::HashMap<String, f64> = std::collections::HashMap::new();

    for task_name in &task_names {
        print0(&format!("Evaluating: {}", task_name));

        // Placeholder: actual evaluation not yet implemented
        let accuracy = 0.0_f64;
        results.insert(task_name.to_string(), accuracy);
        print0(&format!("  {} accuracy: {:.2}%", task_name, 100.0 * accuracy));
    }

    // Calculate ChatCORE metric if all tasks were evaluated
    let all_tasks_evaluated = ALL_TASKS.iter().all(|t| results.contains_key(*t));
    if all_tasks_evaluated {
        let mut centered_sum = 0.0_f64;
        for (task_name, acc) in &results {
            let baseline = baselines.get(task_name.as_str()).copied().unwrap_or(0.0);
            let centered = (acc - baseline) / (1.0 - baseline);
            centered_sum += centered;
        }
        let chatcore = centered_sum / results.len() as f64;
        print0(&format!("ChatCORE metric: {:.4}", chatcore));
    }

    print0("chat_eval: evaluation not yet fully implemented");

    Ok(())
}
