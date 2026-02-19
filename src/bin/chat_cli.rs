//! Interactive CLI chat mode.
//!
//! Rust port of scripts/chat_cli.py.
//!
//! Usage:
//!   cargo run --bin chat_cli
//!   cargo run --bin chat_cli -- --source sft --temperature 0.6
//!   cargo run --bin chat_cli -- -p "What is the capital of France?"

use std::io::{self, BufRead, Write};

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{autodetect_device_type, print0};

/// Chat with the model.
#[derive(Parser, Debug)]
#[command(about = "Chat with the model")]
struct Args {
    /// Source of the model: sft|rl
    #[arg(short = 'i', long, default_value = "sft")]
    source: String,

    /// Model tag to load
    #[arg(short = 'g', long)]
    model_tag: Option<String>,

    /// Step to load
    #[arg(short = 's', long)]
    step: Option<usize>,

    /// Prompt the model, get a single response back (non-interactive mode)
    #[arg(short = 'p', long, default_value = "")]
    prompt: String,

    /// Temperature for generation
    #[arg(short = 't', long, default_value_t = 0.6)]
    temperature: f64,

    /// Top-k sampling parameter
    #[arg(short = 'k', long, default_value_t = 50)]
    top_k: usize,

    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,

    /// Data type: float32|bfloat16
    #[arg(short = 'd', long, default_value = "bfloat16")]
    dtype: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Init the model and tokenizer
    let device_type = if args.device_type.is_empty() {
        autodetect_device_type()
    } else {
        args.device_type.clone()
    };

    let (_ddp, _ddp_rank, _ddp_local_rank, _ddp_world_size) =
        nanochat_rs::common::get_dist_info();

    print0(&format!("Device type: {}", device_type));
    print0(&format!("Loading model from {} checkpoint...", args.source));

    // -------------------------------------------------------------------------
    // TODO: Load model and tokenizer via checkpoint_manager::load_model
    // TODO: Create Engine for generation
    // let model, tokenizer, meta = load_model(args.source, device, phase="eval", ...);
    // let engine = Engine::new(model, tokenizer);
    //
    // Special tokens for the chat state machine:
    // let bos = tokenizer.get_bos_token_id();
    // let user_start = tokenizer.encode_special("<|user_start|>");
    // let user_end = tokenizer.encode_special("<|user_end|>");
    // let assistant_start = tokenizer.encode_special("<|assistant_start|>");
    // let assistant_end = tokenizer.encode_special("<|assistant_end|>");
    // -------------------------------------------------------------------------

    println!();
    println!("NanoChat Interactive Mode");
    println!("{}", "-".repeat(50));
    println!("Type 'quit' or 'exit' to end the conversation");
    println!("Type 'clear' to start a new conversation");
    println!("{}", "-".repeat(50));

    // Conversation token buffer
    // TODO: Initialize with [bos] once tokenizer is available
    // let mut conversation_tokens: Vec<u32> = vec![bos];

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        let user_input = if !args.prompt.is_empty() {
            // Get the prompt from the launch command
            args.prompt.clone()
        } else {
            // Get the prompt interactively from the console
            print!("\nUser: ");
            stdout.flush()?;

            let mut input = String::new();
            match stdin.lock().read_line(&mut input) {
                Ok(0) => {
                    // EOF
                    println!("\nGoodbye!");
                    break;
                }
                Ok(_) => input.trim().to_string(),
                Err(_) => {
                    println!("\nGoodbye!");
                    break;
                }
            }
        };

        // Handle special commands
        let lower = user_input.to_lowercase();
        if lower == "quit" || lower == "exit" {
            println!("Goodbye!");
            break;
        }

        if lower == "clear" {
            // TODO: Reset conversation_tokens = vec![bos];
            println!("Conversation cleared.");
            continue;
        }

        if user_input.is_empty() {
            continue;
        }

        // -----------------------------------------------------------------
        // TODO: Full generation loop once model/engine are available:
        //
        // // Add User message to the conversation
        // conversation_tokens.push(user_start);
        // conversation_tokens.extend(tokenizer.encode(&user_input));
        // conversation_tokens.push(user_end);
        //
        // // Kick off the assistant
        // conversation_tokens.push(assistant_start);
        //
        // let mut response_tokens = Vec::new();
        // print!("\nAssistant: ");
        // stdout.flush()?;
        //
        // for (token_column, _token_masks) in engine.generate(
        //     &conversation_tokens,
        //     num_samples: 1,
        //     max_tokens: 256,
        //     temperature: args.temperature,
        //     top_k: args.top_k,
        // ) {
        //     let token = token_column[0]; // batch dim = 1
        //     response_tokens.push(token);
        //     let token_text = tokenizer.decode(&[token]);
        //     print!("{}", token_text);
        //     stdout.flush()?;
        // }
        // println!();
        //
        // // Ensure assistant_end is the last token
        // if response_tokens.last() != Some(&assistant_end) {
        //     response_tokens.push(assistant_end);
        // }
        // conversation_tokens.extend(response_tokens);
        // -----------------------------------------------------------------

        // Placeholder response until model is fully integrated
        println!("\nAssistant: [Model not yet loaded - this is a placeholder response]");

        // In prompt mode, only do a single response
        if !args.prompt.is_empty() {
            break;
        }
    }

    Ok(())
}
