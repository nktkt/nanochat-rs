//! Evaluate compression ratio of the tokenizer.
//!
//! Compares our tokenizer against GPT-2 and GPT-4 tokenizers on various
//! text types (news, Korean, code, math, science, training data).
//!
//! Rust port of scripts/tok_eval.py.
//!
//! Usage:
//!   cargo run --bin tok_eval

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::print0;

/// Evaluate tokenizer compression ratio.
#[derive(Parser, Debug)]
#[command(about = "Evaluate tokenizer compression ratio")]
struct Args {
    // No arguments needed for tok_eval
}

fn main() -> Result<()> {
    let _args = Args::parse();

    // Test texts for evaluation
    let news_text = r#"(Washington, D.C., July 9, 2025)- Yesterday, Mexico's National Service of Agro-Alimentary Health, Safety, and Quality (SENASICA) reported a new case of New World Screwworm (NWS) in Ixhuatlan de Madero, Veracruz in Mexico."#;

    let korean_text = "\u{c815}\u{c9c1}\u{d55c} \u{c0ac}\u{c2e4} \u{c704}\u{c5d0}, \u{acf5}\u{c815}\u{d55c} \u{c2dc}\u{c120}\u{c744} \u{b354}\u{d558}\u{b2e4}";

    let code_text = r#"class BasicTokenizer(Tokenizer):
    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256"#;

    let test_texts: Vec<(&str, &str)> = vec![
        ("news", news_text),
        ("korean", korean_text),
        ("code", code_text),
    ];

    // -------------------------------------------------------------------------
    // TODO: Load our tokenizer, GPT-2 tokenizer, and GPT-4 tokenizer
    // TODO: For each text:
    //   - Encode with each tokenizer
    //   - Verify roundtrip decode
    //   - Compute compression ratio = bytes / tokens
    // TODO: Print comparison table with color highlighting
    // TODO: Log to report
    // -------------------------------------------------------------------------

    println!("Tokenizer Evaluation");
    println!("{}", "=".repeat(95));
    println!("{:<10} {:<8} {:<15} {:<15} {:<12} {:<10}", "Text Type", "Bytes", "GPT-2", "Ours", "Relative", "Better");
    println!("{}", "-".repeat(95));

    for (name, text) in &test_texts {
        let bytes = text.len();
        println!("{:<10} {:<8} {:<15} {:<15} {:<12} {:<10}", name, bytes, "TODO", "TODO", "TODO", "TODO");
    }

    print0("tok_eval: tokenizer evaluation not yet implemented");

    Ok(())
}
