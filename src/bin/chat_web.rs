//! Unified web chat server - serves both UI and API from a single server.
//!
//! Uses data parallelism to distribute requests across multiple GPUs.
//!
//! Rust port of scripts/chat_web.py.
//!
//! Usage:
//!   cargo run --bin chat_web
//!   cargo run --bin chat_web -- --num-gpus 4 --port 8000

use anyhow::Result;
use clap::Parser;

use nanochat_rs::common::{autodetect_device_type, print0};

// Abuse prevention limits
const MAX_MESSAGES_PER_REQUEST: usize = 500;
const MAX_MESSAGE_LENGTH: usize = 8000;
const MAX_TOTAL_CONVERSATION_LENGTH: usize = 32000;
const MIN_TEMPERATURE: f64 = 0.0;
const MAX_TEMPERATURE: f64 = 2.0;
const MIN_TOP_K: usize = 0;
const MAX_TOP_K: usize = 200;
const MIN_MAX_TOKENS: usize = 1;
const MAX_MAX_TOKENS: usize = 4096;

/// NanoChat Web Server.
#[derive(Parser, Debug)]
#[command(about = "NanoChat Web Server")]
struct Args {
    /// Number of GPUs to use (default: 1)
    #[arg(short = 'n', long, default_value_t = 1)]
    num_gpus: usize,

    /// Source of the model: sft|rl
    #[arg(short = 'i', long, default_value = "sft")]
    source: String,

    /// Default temperature for generation
    #[arg(short = 't', long, default_value_t = 0.8)]
    temperature: f64,

    /// Default top-k sampling parameter
    #[arg(short = 'k', long, default_value_t = 50)]
    top_k: usize,

    /// Default max tokens for generation
    #[arg(short = 'm', long, default_value_t = 512)]
    max_tokens: usize,

    /// Model tag to load
    #[arg(short = 'g', long)]
    model_tag: Option<String>,

    /// Step to load
    #[arg(short = 's', long)]
    step: Option<usize>,

    /// Port to run the server on
    #[arg(short = 'p', long, default_value_t = 8000)]
    port: u16,

    /// Data type: float32|bfloat16
    #[arg(short = 'd', long, default_value = "bfloat16")]
    dtype: String,

    /// Device type: cuda|cpu|mps|metal (empty = autodetect)
    #[arg(long, default_value = "")]
    device_type: String,

    /// Host to bind the server to
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
}

// -------------------------------------------------------------------------
// Request/Response types for the API
// -------------------------------------------------------------------------

#[derive(serde::Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(serde::Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    temperature: Option<f64>,
    max_tokens: Option<usize>,
    top_k: Option<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let device_type = if args.device_type.is_empty() {
        autodetect_device_type()
    } else {
        args.device_type.clone()
    };

    println!("Starting NanoChat Web Server");
    println!(
        "Temperature: {}, Top-k: {}, Max tokens: {}",
        args.temperature, args.top_k, args.max_tokens
    );
    println!("Device type: {}", device_type);
    println!("Num GPUs: {}", args.num_gpus);

    // -------------------------------------------------------------------------
    // TODO: Initialize WorkerPool with model replicas on each GPU
    // TODO: Set up actix-web or axum server with endpoints:
    //   GET  /                  - Chat UI (serve HTML)
    //   POST /chat/completions  - Chat API (streaming SSE)
    //   GET  /health            - Health check
    //   GET  /stats             - Worker pool statistics
    //   GET  /logo.svg          - Logo for favicon
    //
    // The server should:
    //   - Validate incoming requests (message count, length, temperature, etc.)
    //   - Acquire a worker from the pool
    //   - Stream tokens via SSE (Server-Sent Events)
    //   - Release the worker after streaming completes
    //   - Handle UTF-8 multi-byte characters (accumulate tokens before emitting)
    //   - Log conversation traffic
    // -------------------------------------------------------------------------

    print0(&format!(
        "Server would be ready at http://{}:{}",
        args.host, args.port
    ));
    print0("chat_web: web server not yet implemented");

    // Placeholder: in the future, run the actix-web server:
    // actix_web::rt::System::new().block_on(async { ... })

    Ok(())
}
