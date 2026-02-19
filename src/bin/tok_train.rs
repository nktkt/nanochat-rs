//! Train a tokenizer using BPE.
//!
//! Rust port of scripts/tok_train.py.
//!
//! Usage:
//!   cargo run --bin tok_train
//!   cargo run --bin tok_train -- --vocab-size 32768

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{get_base_dir, print0};

/// Train a BPE tokenizer.
#[derive(Parser, Debug)]
#[command(about = "Train a BPE tokenizer")]
struct Args {
    /// Maximum characters to train on
    #[arg(long, default_value_t = 2_000_000_000)]
    max_chars: usize,

    /// Maximum characters per document
    #[arg(long, default_value_t = 10_000)]
    doc_cap: usize,

    /// Vocabulary size
    #[arg(long, default_value_t = 32768)]
    vocab_size: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("max_chars: {}", args.max_chars);
    println!("doc_cap: {}", args.doc_cap);
    println!("vocab_size: {}", args.vocab_size);

    // -------------------------------------------------------------------------
    // TODO: Create text iterator over the training data
    //   - Flatten parquet batches into a single iterator
    //   - Crop every document to doc_cap characters
    //   - Break when max_chars characters have been seen
    //
    // TODO: Train the tokenizer
    //   - Use RustBPETokenizer::train_from_iterator (via tokenizers crate)
    //   - Time the training
    //
    // TODO: Save the tokenizer to disk
    //   - Save to <base_dir>/tokenizer/
    //
    // TODO: Quick inline sanity check
    //   - Encode and decode a test string, verify roundtrip
    //
    // TODO: Cache token_bytes mapping
    //   - For each token_id, compute len(decode(token_id).encode("utf-8"))
    //   - Save as tensor for efficient BPB evaluation
    // -------------------------------------------------------------------------

    let base_dir = get_base_dir()?;
    let tokenizer_dir = base_dir.join("tokenizer");
    print0(&format!("Tokenizer will be saved to: {}", tokenizer_dir.display()));

    print0("tok_train: tokenizer training not yet implemented");

    Ok(())
}
