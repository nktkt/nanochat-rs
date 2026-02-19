# nanochat-rs

A faithful Rust port of [karpathy/nanochat](https://github.com/karpathy/nanochat) — a complete LLM training and inference framework for small language models.

Built on [candle](https://github.com/huggingface/candle) (HuggingFace's pure-Rust ML framework) with Metal support on macOS and CUDA on Linux.

## Overview

nanochat-rs reimplements the entire nanochat Python/PyTorch codebase in Rust, covering:

- **GPT Model** — Transformer with RoPE, Group-Query Attention, sliding window attention, value embeddings (ResFormer), relu² activation, logit softcapping, per-layer residual/shortcut lambdas
- **MuonAdamW Optimizer** — Combined Muon (Polar Express orthogonalization, NorMuon variance reduction, cautious weight decay) + AdamW
- **Inference Engine** — KV cache management, temperature/top-k sampling, calculator tool use (Python expression evaluation via `<<expr=result>>` tags)
- **BPE Tokenizer** — HuggingFace `tokenizers` + `tiktoken-rs`, conversation rendering with SFT masks
- **Attention** — SDPA with causal masking, sliding window, GQA, KV cache support
- **Dataset/Dataloader** — Parquet-based dataset loading, BOS-aligned best-fit document packing
- **Evaluation** — CORE benchmark (ICL), bits-per-byte, ChatCORE (multi-task)
- **Tasks** — GSM8K, ARC, MMLU, HumanEval, SpellingBee, SmolTalk, CustomJSON
- **Sandboxed Execution** — Python code execution in subprocess with timeout/memory limits
- **Checkpointing** — Safetensors format save/load with metadata
- **Reporting** — Training report generation with system/GPU info

## Project Structure

```
src/
├── lib.rs                 # Module declarations
├── gpt.rs                 # GPT model (RoPE, GQA, value embeddings, softcapping)
├── optim.rs               # MuonAdamW optimizer (Polar Express, NorMuon)
├── engine.rs              # Inference engine (KV cache, sampling, tool use)
├── tokenizer.rs           # BPE tokenizer (HuggingFace + tiktoken)
├── flash_attention.rs     # SDPA attention backend
├── dataset.rs             # Parquet dataset loading
├── dataloader.rs          # BOS-aligned best-fit packing
├── checkpoint.rs          # Safetensors checkpoint management
├── report.rs              # Training report generation
├── core_eval.rs           # CORE benchmark evaluation
├── loss_eval.rs           # Bits-per-byte evaluation
├── execution.rs           # Sandboxed Python code execution
├── common.rs              # Utilities (logging, device detection, download)
├── fp8.rs                 # FP8 stubs (candle lacks FP8 dtype)
├── tasks/
│   ├── mod.rs
│   ├── common.rs          # Task/TaskMixture base traits
│   ├── gsm8k.rs           # Grade School Math 8K
│   ├── arc.rs             # AI2 Reasoning Challenge
│   ├── mmlu.rs            # Massive Multitask Language Understanding
│   ├── humaneval.rs       # HumanEval coding benchmark
│   ├── spellingbee.rs     # Letter counting + spelling
│   ├── smoltalk.rs        # SmolTalk conversational dataset
│   └── customjson.rs      # Custom JSONL task loader
└── bin/
    ├── base_train.rs      # Pretraining
    ├── base_eval.rs       # Base model evaluation (CORE, BPB, sampling)
    ├── chat_sft.rs        # Supervised fine-tuning
    ├── chat_rl.rs         # Reinforcement learning (GRPO on GSM8K)
    ├── chat_cli.rs        # Interactive CLI chat
    ├── chat_web.rs        # Web server (actix-web)
    ├── chat_eval.rs       # Chat model evaluation (ChatCORE)
    ├── tok_train.rs       # Tokenizer training
    └── tok_eval.rs        # Tokenizer compression evaluation
```

**33 source files, ~12,200 lines of Rust, 104 unit tests.**

## Building

```bash
cargo build --release
```

## Binaries

| Binary | Description |
|--------|-------------|
| `base_train` | Pretrain a GPT model on FineWeb-Edu |
| `base_eval` | Evaluate base models (CORE metric, BPB, sampling) |
| `chat_sft` | Supervised fine-tuning with task mixtures |
| `chat_rl` | Reinforcement learning with GRPO on GSM8K |
| `chat_cli` | Interactive command-line chat |
| `chat_web` | Web server with streaming API |
| `chat_eval` | Evaluate chat models (ChatCORE) |
| `tok_train` | Train a BPE tokenizer |
| `tok_eval` | Evaluate tokenizer compression ratio |

Each binary supports `--help` for full argument documentation.

## Key Dependencies

- [candle](https://github.com/huggingface/candle) — Tensor operations and neural network layers (Metal/CUDA)
- [tokenizers](https://github.com/huggingface/tokenizers) — HuggingFace BPE tokenizer
- [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs) — OpenAI tiktoken for GPT-2/GPT-4 comparison
- [arrow](https://github.com/apache/arrow-rs) / [parquet](https://github.com/apache/arrow-rs) — Dataset I/O
- [actix-web](https://actix.rs/) — Web server for `chat_web`
- [clap](https://github.com/clap-rs/clap) — CLI argument parsing

## Known Limitations

- **Distributed training** — Not implemented (candle lacks built-in DDP/NCCL primitives). Single-GPU MuonAdamW is fully functional.
- **Flash Attention 3** — Uses SDPA fallback since FA3 CUDA kernels are not available in Rust.
- **FP8 training** — Stub implementation; candle does not support FP8 dtypes.

## Acknowledgments

This is a Rust port of [nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy. All credit for the model architecture, training recipes, and evaluation framework goes to the original project.

## License

Same license as the original [nanochat](https://github.com/karpathy/nanochat) project.
