//! Engine for efficient inference of nanochat models.
//!
//! Port of nanochat/engine.py.
//!
//! Everything works around token sequences:
//! - The user sends token sequences to the engine
//! - The engine returns the next token
//!
//! The engine knows nothing about tokenization details; it works purely with
//! token id sequences. Includes KV cache management, sampling, tool use
//! (calculator), and batch generation with streaming support.

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use std::collections::VecDeque;

// =============================================================================
// Calculator tool helpers
// =============================================================================

/// Evaluate a mathematical expression string with a timeout.
///
/// Port of Python's `eval_with_timeout`. Since Rust does not have `eval()`,
/// we parse and evaluate a restricted set of arithmetic expressions manually.
/// Returns `None` if the expression is invalid, times out, or is disallowed.
///
/// `max_time_ms` is the timeout in milliseconds (default: 3000).
pub fn eval_with_timeout(formula: &str, max_time_ms: u64) -> Option<f64> {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    let formula = formula.to_string();
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        let result = eval_math_expr(&formula);
        let _ = tx.send(result);
    });

    match rx.recv_timeout(Duration::from_millis(max_time_ms)) {
        Ok(result) => result,
        Err(_) => None, // Timed out or channel disconnected
    }
}

/// Parse and evaluate a simple arithmetic expression.
///
/// Supports: +, -, *, /, parentheses, integer and float literals.
/// Does NOT support: power operator (**), function calls, etc.
///
/// This is a recursive descent parser for the grammar:
///   expr   -> term (('+' | '-') term)*
///   term   -> factor (('*' | '/') factor)*
///   factor -> '-' factor | atom
///   atom   -> NUMBER | '(' expr ')'
fn eval_math_expr(expr: &str) -> Option<f64> {
    let tokens = tokenize_math(expr)?;
    let mut pos = 0;
    let result = parse_expr(&tokens, &mut pos)?;
    if pos == tokens.len() {
        Some(result)
    } else {
        None // Unexpected trailing tokens
    }
}

#[derive(Debug, Clone)]
enum MathToken {
    Number(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize_math(expr: &str) -> Option<Vec<MathToken>> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        match chars[i] {
            ' ' | '\t' | '\n' | '\r' => {
                i += 1;
            }
            '+' => {
                tokens.push(MathToken::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(MathToken::Minus);
                i += 1;
            }
            '*' => {
                // Disallow ** (power operator)
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    return None;
                }
                tokens.push(MathToken::Star);
                i += 1;
            }
            '/' => {
                tokens.push(MathToken::Slash);
                i += 1;
            }
            '(' => {
                tokens.push(MathToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(MathToken::RParen);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let num_str: String = chars[start..i].iter().collect();
                let num: f64 = num_str.parse().ok()?;
                tokens.push(MathToken::Number(num));
            }
            _ => return None, // Invalid character
        }
    }

    Some(tokens)
}

fn parse_expr(tokens: &[MathToken], pos: &mut usize) -> Option<f64> {
    let mut left = parse_term(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            MathToken::Plus => {
                *pos += 1;
                let right = parse_term(tokens, pos)?;
                left += right;
            }
            MathToken::Minus => {
                *pos += 1;
                let right = parse_term(tokens, pos)?;
                left -= right;
            }
            _ => break,
        }
    }
    Some(left)
}

fn parse_term(tokens: &[MathToken], pos: &mut usize) -> Option<f64> {
    let mut left = parse_factor(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            MathToken::Star => {
                *pos += 1;
                let right = parse_factor(tokens, pos)?;
                left *= right;
            }
            MathToken::Slash => {
                *pos += 1;
                let right = parse_factor(tokens, pos)?;
                if right == 0.0 {
                    return None; // Division by zero
                }
                left /= right;
            }
            _ => break,
        }
    }
    Some(left)
}

fn parse_factor(tokens: &[MathToken], pos: &mut usize) -> Option<f64> {
    if *pos >= tokens.len() {
        return None;
    }
    match tokens[*pos] {
        MathToken::Minus => {
            *pos += 1;
            let val = parse_factor(tokens, pos)?;
            Some(-val)
        }
        _ => parse_atom(tokens, pos),
    }
}

fn parse_atom(tokens: &[MathToken], pos: &mut usize) -> Option<f64> {
    if *pos >= tokens.len() {
        return None;
    }
    match &tokens[*pos] {
        MathToken::Number(n) => {
            let val = *n;
            *pos += 1;
            Some(val)
        }
        MathToken::LParen => {
            *pos += 1;
            let val = parse_expr(tokens, pos)?;
            if *pos < tokens.len() {
                if let MathToken::RParen = tokens[*pos] {
                    *pos += 1;
                    return Some(val);
                }
            }
            None // Missing closing paren
        }
        _ => None,
    }
}

/// Evaluate a Python-like expression safely.
///
/// Port of Python's `use_calculator`. Supports:
/// - Pure math expressions (digits, operators, parens)
/// - String `.count()` operations
///
/// Returns `None` for disallowed or invalid expressions.
pub fn use_calculator(expr: &str) -> Option<String> {
    // Remove commas from numbers
    let expr = expr.replace(',', "");

    // Check if it's a pure math expression
    if expr.chars().all(|c| "0123456789*+-/.() ".contains(c)) {
        // Disallow power operator
        if expr.contains("**") {
            return None;
        }
        let result = eval_with_timeout(&expr, 3000)?;
        return Some(format_number(result));
    }

    // Check if it's a string operation we support
    let allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ ";
    if !expr.chars().all(|c| allowed_chars.contains(c)) {
        return None;
    }

    // Disallow dangerous patterns
    let dangerous_patterns = [
        "__", "import", "exec", "eval", "compile", "open", "file",
        "input", "raw_input", "globals", "locals", "vars", "dir",
        "getattr", "setattr", "delattr", "hasattr",
    ];
    let expr_lower = expr.to_lowercase();
    if dangerous_patterns.iter().any(|p| expr_lower.contains(p)) {
        return None;
    }

    // Only allow .count() method for now
    if !expr.contains(".count(") {
        return None;
    }

    // Evaluate string.count(substring) manually
    eval_string_count(&expr)
}

/// Evaluate a `"string".count("substring")` expression.
fn eval_string_count(expr: &str) -> Option<String> {
    // Parse: "haystack".count("needle") or 'haystack'.count('needle')
    let expr = expr.trim();

    // Find the .count( separator
    let count_idx = expr.find(".count(")?;
    let haystack_part = &expr[..count_idx];
    let needle_part = &expr[count_idx + 7..]; // skip ".count("

    // Strip the closing )
    let needle_part = needle_part.strip_suffix(')')?;

    // Extract string contents (strip quotes)
    let haystack = strip_quotes(haystack_part)?;
    let needle = strip_quotes(needle_part)?;

    let count = haystack.matches(&needle).count();
    Some(count.to_string())
}

/// Strip single or double quotes from a string literal.
fn strip_quotes(s: &str) -> Option<String> {
    let s = s.trim();
    if (s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')) {
        Some(s[1..s.len() - 1].to_string())
    } else {
        None
    }
}

/// Format a number: if it's a whole integer, display without decimal point.
fn format_number(val: f64) -> String {
    if val == val.floor() && val.abs() < i64::MAX as f64 {
        format!("{}", val as i64)
    } else {
        format!("{}", val)
    }
}

// =============================================================================
// KV Cache
// =============================================================================

/// KV Cache designed for the flash_attn_with_kvcache API.
///
/// Key layout details:
/// - Tensors are `(num_layers, B, T, H, D)` for the full cache
/// - Per-layer views are `(B, T, H, D)` matching the attention API
/// - Position tracked per batch element via `cache_seqlens` tensor
pub struct KVCache {
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// Pre-allocated key cache: `(num_layers, B, T, H, D)`
    pub k_cache: Tensor,
    /// Pre-allocated value cache: `(num_layers, B, T, H, D)`
    pub v_cache: Tensor,
    /// Current sequence length per batch element: `(B,)` as i32
    pub cache_seqlens: Tensor,
}

impl KVCache {
    /// Create a new KV cache with pre-allocated zero tensors.
    ///
    /// # Arguments
    /// * `batch_size` - Batch size B
    /// * `num_heads` - Number of KV heads (H_kv)
    /// * `seq_len` - Maximum sequence length T
    /// * `head_dim` - Head dimension D
    /// * `num_layers` - Number of transformer layers
    /// * `device` - Device to allocate tensors on
    /// * `dtype` - Data type for cache tensors
    pub fn new(
        batch_size: usize,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
        num_layers: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let k_cache = Tensor::zeros(
            (num_layers, batch_size, seq_len, num_heads, head_dim),
            dtype,
            device,
        )?;
        let v_cache = Tensor::zeros(
            (num_layers, batch_size, seq_len, num_heads, head_dim),
            dtype,
            device,
        )?;
        let cache_seqlens = Tensor::zeros(batch_size, DType::U32, device)?;

        Ok(Self {
            batch_size,
            max_seq_len: seq_len,
            n_layers: num_layers,
            n_heads: num_heads,
            head_dim,
            k_cache,
            v_cache,
            cache_seqlens,
        })
    }

    /// Reset cache to empty state (zero out sequence lengths).
    pub fn reset(&mut self) -> Result<()> {
        self.cache_seqlens = Tensor::zeros(self.batch_size, DType::U32, self.cache_seqlens.device())?;
        Ok(())
    }

    /// Get current position (assumes all batch elements at the same position).
    pub fn get_pos(&self) -> Result<usize> {
        let pos = self.cache_seqlens.i(0)?.to_scalar::<u32>()?;
        Ok(pos as usize)
    }

    /// Return `(k_cache_layer, v_cache_layer)` views for a specific layer.
    ///
    /// Each returned tensor has shape `(B, T, H, D)`.
    pub fn get_layer_cache(&self, layer_idx: usize) -> Result<(Tensor, Tensor)> {
        let k = self.k_cache.i(layer_idx)?;
        let v = self.v_cache.i(layer_idx)?;
        Ok((k, v))
    }

    /// Advance the cache position by `num_tokens` for all batch elements.
    pub fn advance(&mut self, num_tokens: usize) -> Result<()> {
        let add_val = Tensor::new(&[num_tokens as u32], self.cache_seqlens.device())?
            .broadcast_as(self.cache_seqlens.shape())?;
        self.cache_seqlens = (&self.cache_seqlens + &add_val)?;
        Ok(())
    }

    /// Copy cached KV from another cache into this one.
    ///
    /// Used when doing batch=1 prefill and then generating multiple samples in parallel.
    /// Panics if this cache is not empty.
    pub fn prefill(&mut self, other: &KVCache) -> Result<()> {
        let self_pos = self.get_pos()?;
        assert_eq!(self_pos, 0, "Cannot prefill a non-empty KV cache");
        assert_eq!(self.n_layers, other.n_layers);
        assert_eq!(self.n_heads, other.n_heads);
        assert_eq!(self.head_dim, other.head_dim);
        assert!(self.max_seq_len >= other.max_seq_len);

        let other_pos = other.get_pos()?;
        if other_pos == 0 {
            return Ok(());
        }

        // Copy [0..other_pos] from the other cache into this one.
        // We need to handle the batch dimension: other has B=1, self may have B>1.
        // Slice the source to just the filled portion.
        let k_src = other.k_cache.narrow(2, 0, other_pos)?; // (n_layers, 1, other_pos, H, D)
        let v_src = other.v_cache.narrow(2, 0, other_pos)?;

        // If batch sizes differ, broadcast across batch dimension
        if self.batch_size != other.batch_size {
            let k_src = k_src.broadcast_as((
                self.n_layers,
                self.batch_size,
                other_pos,
                self.n_heads,
                self.head_dim,
            ))?;
            let v_src = v_src.broadcast_as((
                self.n_layers,
                self.batch_size,
                other_pos,
                self.n_heads,
                self.head_dim,
            ))?;

            // Build new cache tensors with the prefilled data followed by zeros
            if other_pos < self.max_seq_len {
                let k_rest = Tensor::zeros(
                    (self.n_layers, self.batch_size, self.max_seq_len - other_pos, self.n_heads, self.head_dim),
                    self.k_cache.dtype(),
                    self.k_cache.device(),
                )?;
                let v_rest = Tensor::zeros(
                    (self.n_layers, self.batch_size, self.max_seq_len - other_pos, self.n_heads, self.head_dim),
                    self.v_cache.dtype(),
                    self.v_cache.device(),
                )?;
                self.k_cache = Tensor::cat(&[&k_src, &k_rest], 2)?;
                self.v_cache = Tensor::cat(&[&v_src, &v_rest], 2)?;
            } else {
                self.k_cache = k_src.contiguous()?;
                self.v_cache = v_src.contiguous()?;
            }
        } else {
            // Same batch size: direct narrow copy approach
            if other_pos < self.max_seq_len {
                let k_rest = Tensor::zeros(
                    (self.n_layers, self.batch_size, self.max_seq_len - other_pos, self.n_heads, self.head_dim),
                    self.k_cache.dtype(),
                    self.k_cache.device(),
                )?;
                let v_rest = Tensor::zeros(
                    (self.n_layers, self.batch_size, self.max_seq_len - other_pos, self.n_heads, self.head_dim),
                    self.v_cache.dtype(),
                    self.v_cache.device(),
                )?;
                self.k_cache = Tensor::cat(&[&k_src, &k_rest], 2)?;
                self.v_cache = Tensor::cat(&[&v_src, &v_rest], 2)?;
            } else {
                self.k_cache = k_src.contiguous()?;
                self.v_cache = v_src.contiguous()?;
            }
        }

        // Fill all batch elements with other_pos
        self.cache_seqlens = Tensor::new(
            vec![other_pos as u32; self.batch_size],
            self.cache_seqlens.device(),
        )?;

        Ok(())
    }
}

// =============================================================================
// Sampling
// =============================================================================

/// Sample a single next token from logits of shape `(B, vocab_size)`.
///
/// Returns a tensor of shape `(B, 1)` containing sampled token ids.
///
/// # Arguments
/// * `logits` - Logits tensor of shape `(B, vocab_size)`
/// * `temperature` - Sampling temperature. 0.0 means argmax (greedy).
/// * `top_k` - If `Some(k)`, only sample from the top-k logits.
pub fn sample_next_token(
    logits: &Tensor,
    temperature: f64,
    top_k: Option<usize>,
) -> Result<Tensor> {
    assert!(temperature >= 0.0, "temperature must be non-negative");

    if temperature == 0.0 {
        // Greedy: argmax
        return logits.argmax_keepdim(candle_core::D::Minus1);
    }

    let vocab_size = logits.dim(candle_core::D::Minus1)?;

    if let Some(k) = top_k {
        if k > 0 {
            let k = k.min(vocab_size);

            // Get top-k values and indices
            // candle does not have a built-in topk, so we implement it:
            // Sort descending, take first k, then sample from those.
            let sorted = logits.arg_sort_last_dim(false)?; // indices sorted descending
            let top_k_indices = sorted.narrow(1, 0, k)?; // (B, k)

            // Gather the top-k logits
            let top_k_logits = logits.gather(&top_k_indices, 1)?; // (B, k)

            // Apply temperature
            let top_k_logits = (top_k_logits / temperature)?;

            // Softmax to get probabilities
            let probs = candle_nn::ops::softmax_last_dim(&top_k_logits)?;

            // Multinomial sampling from the top-k distribution
            let sampled_idx = multinomial_sample(&probs)?; // (B, 1) indices into top-k

            // Map back to original vocabulary indices
            let result = top_k_indices.gather(&sampled_idx, 1)?; // (B, 1)
            return Ok(result);
        }
    }

    // No top-k: sample from full distribution
    let logits = (logits / temperature)?;
    let probs = candle_nn::ops::softmax_last_dim(&logits)?;
    multinomial_sample(&probs)
}

/// Sample one index per row from a probability distribution.
///
/// `probs` has shape `(B, V)`. Returns `(B, 1)` with sampled indices.
///
/// Uses inverse CDF (cumulative distribution function) sampling.
fn multinomial_sample(probs: &Tensor) -> Result<Tensor> {
    let (b, v) = probs.dims2()?;
    let probs_data = probs.to_vec2::<f32>()?;
    let mut result = Vec::with_capacity(b);

    for row in &probs_data {
        // Generate a random number in [0, 1)
        let r: f32 = rand::random();
        // Inverse CDF sampling
        let mut cumsum = 0.0f32;
        let mut chosen = v - 1; // default to last
        for (idx, &p) in row.iter().enumerate() {
            cumsum += p;
            if cumsum > r {
                chosen = idx;
                break;
            }
        }
        result.push(chosen as u32);
    }

    let result_tensor = Tensor::from_vec(result, (b, 1), probs.device())?;
    Ok(result_tensor)
}

// =============================================================================
// RowState: Per-row generation state tracking
// =============================================================================

/// Per-row state tracking during generation.
///
/// Each row in a batch can be at a different stage of generation, handling
/// forced tokens (from tool use results), python block detection, and
/// completion tracking.
pub struct RowState {
    /// Current token sequence for this row.
    pub current_tokens: Vec<u32>,
    /// Queue of tokens to force-inject (e.g., calculator results).
    pub forced_tokens: VecDeque<u32>,
    /// Whether we are inside a `<|python_start|>...<|python_end|>` block.
    pub in_python_block: bool,
    /// Tokens of the current python expression being collected.
    pub python_expr_tokens: Vec<u32>,
    /// Whether this row has completed generation (hit `<|assistant_end|>` or `<|bos|>`).
    pub completed: bool,
}

impl RowState {
    /// Create a new RowState, optionally initialized with existing tokens.
    pub fn new(current_tokens: Option<Vec<u32>>) -> Self {
        Self {
            current_tokens: current_tokens.unwrap_or_default(),
            forced_tokens: VecDeque::new(),
            in_python_block: false,
            python_expr_tokens: Vec::new(),
            completed: false,
        }
    }
}

// =============================================================================
// Traits for model and tokenizer abstraction
// =============================================================================

/// Trait abstracting the GPT model interface needed by the Engine.
///
/// This allows the Engine to work with any model that implements forward pass
/// and exposes its configuration.
pub trait Model {
    /// Run a forward pass. `ids` has shape `(B, T)`, returns logits `(B, T, vocab_size)`.
    fn forward(&self, ids: &Tensor, kv_cache: Option<&mut KVCache>) -> Result<Tensor>;

    /// Get the device this model is on.
    fn get_device(&self) -> &Device;

    /// Get model config values needed for KV cache allocation.
    fn n_kv_head(&self) -> usize;
    fn n_head(&self) -> usize;
    fn n_embd(&self) -> usize;
    fn n_layer(&self) -> usize;
    fn sequence_len(&self) -> usize;
}

/// Trait abstracting the tokenizer interface needed by the Engine.
///
/// The engine needs to encode special tokens, encode/decode text, and
/// retrieve the BOS token id.
pub trait Tokenizer {
    /// Encode a special token string to its token id.
    fn encode_special(&self, text: &str) -> Option<u32>;

    /// Get the BOS (beginning of sequence) token id.
    fn get_bos_token_id(&self) -> u32;

    /// Encode a text string into token ids (without special tokens).
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Decode token ids back into a text string.
    fn decode(&self, ids: &[u32]) -> String;
}

// =============================================================================
// Engine
// =============================================================================

/// A single step's output from the generation loop.
#[derive(Debug, Clone)]
pub struct GenerationStep {
    /// The next token id for each row in the batch.
    pub token_column: Vec<u32>,
    /// Mask for each row: 1 = sampled, 0 = forced (from tool use).
    pub token_masks: Vec<u8>,
}

/// Engine for efficient inference with KV cache, tool use, and batch support.
///
/// The engine orchestrates:
/// - Single-pass prefill followed by autoregressive decoding
/// - KV cache replication for multi-sample generation
/// - Calculator tool detection and result injection
/// - Per-row state tracking for batch generation
pub struct Engine<M: Model, T: Tokenizer> {
    pub model: M,
    pub tokenizer: T,
}

impl<M: Model, T: Tokenizer> Engine<M, T> {
    /// Create a new Engine with the given model and tokenizer.
    pub fn new(model: M, tokenizer: T) -> Self {
        Self { model, tokenizer }
    }

    /// Streaming generation with KV cache, tool use (calculator), and batch support.
    ///
    /// Performs a batch=1 prefill of the prompt, then replicates the KV cache for
    /// `num_samples` parallel generation streams.
    ///
    /// # Arguments
    /// * `tokens` - Prompt token ids (list of ints)
    /// * `num_samples` - Number of parallel samples to generate
    /// * `max_tokens` - Maximum number of tokens to generate (None = model's sequence_len)
    /// * `temperature` - Sampling temperature (0.0 = greedy)
    /// * `top_k` - Top-k filtering (None = no filtering)
    ///
    /// # Returns
    /// A vector of `GenerationStep` values, one per generation step. Each step
    /// contains the token column (one token per sample) and corresponding masks.
    pub fn generate(
        &self,
        tokens: &[u32],
        num_samples: usize,
        max_tokens: Option<usize>,
        temperature: f64,
        top_k: Option<usize>,
    ) -> Result<Vec<GenerationStep>> {
        let device = self.model.get_device().clone();
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };

        // Get the special tokens we need for tool use state machine
        let python_start = self.tokenizer.encode_special("<|python_start|>").expect("missing <|python_start|>");
        let python_end = self.tokenizer.encode_special("<|python_end|>").expect("missing <|python_end|>");
        let output_start = self.tokenizer.encode_special("<|output_start|>").expect("missing <|output_start|>");
        let output_end = self.tokenizer.encode_special("<|output_end|>").expect("missing <|output_end|>");
        let assistant_end = self.tokenizer.encode_special("<|assistant_end|>").expect("missing <|assistant_end|>");
        let bos = self.tokenizer.get_bos_token_id();

        // 1) Run batch=1 prefill of the prompt tokens
        let n_kv_head = self.model.n_kv_head();
        let head_dim = self.model.n_embd() / self.model.n_head();
        let n_layer = self.model.n_layer();

        let mut kv_cache_prefill = KVCache::new(
            1,          // batch_size=1 for prefill
            n_kv_head,
            tokens.len(),
            head_dim,
            n_layer,
            &device,
            dtype,
        )?;

        let ids_data: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let ids = Tensor::from_vec(ids_data, (1, tokens.len()), &device)?;
        let logits = self.model.forward(&ids, Some(&mut kv_cache_prefill))?; // (1, T, vocab_size)
        // Take logits for the last position, expand to num_samples
        let last_pos = tokens.len() - 1;
        let logits = logits.i((.., last_pos..=last_pos, ..))?.squeeze(1)?; // (1, vocab_size)
        let mut logits = if num_samples > 1 {
            logits.broadcast_as((num_samples, logits.dim(1)?))?
        } else {
            logits
        };

        // 2) Replicate the KV cache for each sample/row
        let kv_length_hint = if let Some(mt) = max_tokens {
            tokens.len() + mt
        } else {
            self.model.sequence_len()
        };
        let mut kv_cache_decode = KVCache::new(
            num_samples,
            n_kv_head,
            kv_length_hint,
            head_dim,
            n_layer,
            &device,
            dtype,
        )?;
        kv_cache_decode.prefill(&kv_cache_prefill)?;
        drop(kv_cache_prefill); // Free prefill memory

        // 3) Initialize states for each sample
        let mut row_states: Vec<RowState> = (0..num_samples)
            .map(|_| RowState::new(Some(tokens.to_vec())))
            .collect();

        // 4) Main generation loop
        let mut steps = Vec::new();
        let mut num_generated = 0;

        loop {
            // Stop condition: reached max tokens
            if let Some(mt) = max_tokens {
                if num_generated >= mt {
                    break;
                }
            }
            // Stop condition: all rows completed
            if row_states.iter().all(|s| s.completed) {
                break;
            }

            // Sample the next token for each row
            let next_ids = sample_next_token(&logits, temperature, top_k)?; // (B, 1)
            let sampled_tokens_tensor = next_ids.squeeze(1)?; // (B,)
            let sampled_tokens_vec = sampled_tokens_tensor.to_vec1::<i64>()?;
            let sampled_tokens: Vec<u32> = sampled_tokens_vec.iter().map(|&x| x as u32).collect();

            // Process each row: choose the next token, update state, optional tool use
            let mut token_column: Vec<u32> = Vec::with_capacity(num_samples);
            let mut token_masks: Vec<u8> = Vec::with_capacity(num_samples);

            for (i, state) in row_states.iter_mut().enumerate() {
                // Select the next token in this row
                let is_forced = !state.forced_tokens.is_empty();
                token_masks.push(if is_forced { 0 } else { 1 });
                let next_token = if is_forced {
                    state.forced_tokens.pop_front().unwrap()
                } else {
                    sampled_tokens[i]
                };
                token_column.push(next_token);

                // Update the state to include the next token
                state.current_tokens.push(next_token);

                // On <|assistant_end|> or <|bos|>, mark the row as completed
                if next_token == assistant_end || next_token == bos {
                    state.completed = true;
                }

                // Handle tool logic
                if next_token == python_start {
                    state.in_python_block = true;
                    state.python_expr_tokens.clear();
                } else if next_token == python_end && state.in_python_block {
                    state.in_python_block = false;
                    if !state.python_expr_tokens.is_empty() {
                        let expr = self.tokenizer.decode(&state.python_expr_tokens);
                        if let Some(result) = use_calculator(&expr) {
                            let result_tokens = self.tokenizer.encode(&result);
                            state.forced_tokens.push_back(output_start);
                            for t in result_tokens {
                                state.forced_tokens.push_back(t);
                            }
                            state.forced_tokens.push_back(output_end);
                        }
                    }
                    state.python_expr_tokens.clear();
                } else if state.in_python_block {
                    state.python_expr_tokens.push(next_token);
                }
            }

            // Yield (collect) the step
            steps.push(GenerationStep {
                token_column: token_column.clone(),
                token_masks,
            });
            num_generated += 1;

            // Prepare logits for next iteration
            let ids_data: Vec<i64> = token_column.iter().map(|&t| t as i64).collect();
            let ids = Tensor::from_vec(ids_data, (num_samples, 1), &device)?;
            logits = self.model.forward(&ids, Some(&mut kv_cache_decode))?;
            logits = logits.squeeze(1)?; // (B, vocab_size)
        }

        Ok(steps)
    }

    /// Non-streaming batch generation that returns the final token sequences.
    ///
    /// Returns `(results, masks)` where:
    /// - `results`: list of token sequences (one per sample), not including terminal tokens
    /// - `masks`: list of mask sequences (0 = forced, 1 = sampled)
    pub fn generate_batch(
        &self,
        tokens: &[u32],
        num_samples: usize,
        max_tokens: Option<usize>,
        temperature: f64,
        top_k: Option<usize>,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<u8>>)> {
        let assistant_end = self.tokenizer.encode_special("<|assistant_end|>").expect("missing <|assistant_end|>");
        let bos = self.tokenizer.get_bos_token_id();

        let mut results: Vec<Vec<u32>> = (0..num_samples).map(|_| tokens.to_vec()).collect();
        let mut masks: Vec<Vec<u8>> = (0..num_samples)
            .map(|_| vec![0u8; tokens.len()])
            .collect();
        let mut completed = vec![false; num_samples];

        let steps = self.generate(tokens, num_samples, max_tokens, temperature, top_k)?;

        for step in &steps {
            for (i, (&token, &mask)) in step
                .token_column
                .iter()
                .zip(step.token_masks.iter())
                .enumerate()
            {
                if !completed[i] {
                    if token == assistant_end || token == bos {
                        completed[i] = true;
                    } else {
                        results[i].push(token);
                        masks[i].push(mask);
                    }
                }
            }
            // Stop if all rows are completed
            if completed.iter().all(|&c| c) {
                break;
            }
        }

        Ok((results, masks))
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_math_basic() {
        assert_eq!(eval_math_expr("2 + 3"), Some(5.0));
        assert_eq!(eval_math_expr("10 - 4"), Some(6.0));
        assert_eq!(eval_math_expr("3 * 7"), Some(21.0));
        assert_eq!(eval_math_expr("20 / 4"), Some(5.0));
    }

    #[test]
    fn test_eval_math_parens() {
        assert_eq!(eval_math_expr("(2 + 3) * 4"), Some(20.0));
        assert_eq!(eval_math_expr("2 * (3 + 4)"), Some(14.0));
        assert_eq!(eval_math_expr("((1 + 2) * (3 + 4))"), Some(21.0));
    }

    #[test]
    fn test_eval_math_negation() {
        assert_eq!(eval_math_expr("-5"), Some(-5.0));
        assert_eq!(eval_math_expr("-(3 + 2)"), Some(-5.0));
        assert_eq!(eval_math_expr("3 + -2"), Some(1.0));
    }

    #[test]
    fn test_eval_math_precedence() {
        assert_eq!(eval_math_expr("2 + 3 * 4"), Some(14.0));
        assert_eq!(eval_math_expr("10 - 2 * 3"), Some(4.0));
    }

    #[test]
    fn test_eval_math_division_by_zero() {
        assert_eq!(eval_math_expr("1 / 0"), None);
    }

    #[test]
    fn test_eval_math_power_disallowed() {
        assert_eq!(eval_math_expr("2 ** 3"), None);
    }

    #[test]
    fn test_use_calculator_math() {
        assert_eq!(use_calculator("2 + 3"), Some("5".to_string()));
        assert_eq!(use_calculator("1000 * 3.14"), Some("3140".to_string()));
        assert_eq!(use_calculator("100 / 3"), Some("33.333333333333336".to_string()));
    }

    #[test]
    fn test_use_calculator_commas() {
        // Commas should be stripped from numbers
        assert_eq!(use_calculator("1,000 + 2,000"), Some("3000".to_string()));
    }

    #[test]
    fn test_use_calculator_string_count() {
        assert_eq!(
            use_calculator("'hello world'.count('l')"),
            Some("3".to_string())
        );
        assert_eq!(
            use_calculator("\"abcabc\".count(\"abc\")"),
            Some("2".to_string())
        );
    }

    #[test]
    fn test_use_calculator_dangerous_patterns() {
        assert_eq!(use_calculator("__import__('os')"), None);
        assert_eq!(use_calculator("exec('bad')"), None);
    }

    #[test]
    fn test_use_calculator_power_disallowed() {
        assert_eq!(use_calculator("2 ** 10"), None);
    }

    #[test]
    fn test_format_number() {
        assert_eq!(format_number(5.0), "5");
        assert_eq!(format_number(-3.0), "-3");
        assert_eq!(format_number(3.14), "3.14");
    }

    #[test]
    fn test_row_state_new() {
        let state = RowState::new(None);
        assert!(state.current_tokens.is_empty());
        assert!(state.forced_tokens.is_empty());
        assert!(!state.in_python_block);
        assert!(!state.completed);
    }

    #[test]
    fn test_row_state_forced_tokens() {
        let mut state = RowState::new(Some(vec![1, 2, 3]));
        state.forced_tokens.push_back(10);
        state.forced_tokens.push_back(11);
        assert_eq!(state.forced_tokens.pop_front(), Some(10));
        assert_eq!(state.forced_tokens.pop_front(), Some(11));
        assert_eq!(state.forced_tokens.pop_front(), None);
    }

    #[test]
    fn test_kv_cache_creation() -> Result<()> {
        let cache = KVCache::new(2, 4, 128, 64, 12, &Device::Cpu, DType::F32)?;
        assert_eq!(cache.batch_size, 2);
        assert_eq!(cache.max_seq_len, 128);
        assert_eq!(cache.n_layers, 12);
        assert_eq!(cache.n_heads, 4);
        assert_eq!(cache.head_dim, 64);
        assert_eq!(cache.k_cache.dims(), &[12, 2, 128, 4, 64]);
        assert_eq!(cache.v_cache.dims(), &[12, 2, 128, 4, 64]);
        Ok(())
    }

    #[test]
    fn test_kv_cache_get_pos() -> Result<()> {
        let cache = KVCache::new(1, 2, 16, 8, 4, &Device::Cpu, DType::F32)?;
        assert_eq!(cache.get_pos()?, 0);
        Ok(())
    }

    #[test]
    fn test_kv_cache_advance() -> Result<()> {
        let mut cache = KVCache::new(1, 2, 16, 8, 4, &Device::Cpu, DType::F32)?;
        cache.advance(5)?;
        assert_eq!(cache.get_pos()?, 5);
        cache.advance(3)?;
        assert_eq!(cache.get_pos()?, 8);
        Ok(())
    }

    #[test]
    fn test_kv_cache_reset() -> Result<()> {
        let mut cache = KVCache::new(1, 2, 16, 8, 4, &Device::Cpu, DType::F32)?;
        cache.advance(5)?;
        assert_eq!(cache.get_pos()?, 5);
        cache.reset()?;
        assert_eq!(cache.get_pos()?, 0);
        Ok(())
    }

    #[test]
    fn test_kv_cache_get_layer_cache() -> Result<()> {
        let cache = KVCache::new(2, 4, 16, 8, 6, &Device::Cpu, DType::F32)?;
        let (k, v) = cache.get_layer_cache(3)?;
        assert_eq!(k.dims(), &[2, 16, 4, 8]); // (B, T, H, D)
        assert_eq!(v.dims(), &[2, 16, 4, 8]);
        Ok(())
    }

    #[test]
    fn test_sample_next_token_greedy() -> Result<()> {
        // Create logits where position 5 has the highest value
        let mut logits_data = vec![0.0f32; 10];
        logits_data[5] = 10.0;
        let logits = Tensor::from_vec(logits_data, (1, 10), &Device::Cpu)?;
        let result = sample_next_token(&logits, 0.0, None)?;
        let token = result.i((0, 0))?.to_scalar::<u32>()?;
        assert_eq!(token, 5);
        Ok(())
    }

    #[test]
    fn test_sample_next_token_with_temperature() -> Result<()> {
        let logits = Tensor::randn(0.0f32, 1.0, (1, 100), &Device::Cpu)?;
        let result = sample_next_token(&logits, 1.0, None)?;
        assert_eq!(result.dims(), &[1, 1]);
        let token = result.i((0, 0))?.to_scalar::<u32>()?;
        assert!(token >= 0 && token < 100);
        Ok(())
    }

    #[test]
    fn test_sample_next_token_top_k() -> Result<()> {
        let logits = Tensor::randn(0.0f32, 1.0, (1, 100), &Device::Cpu)?;
        let result = sample_next_token(&logits, 1.0, Some(5))?;
        assert_eq!(result.dims(), &[1, 1]);
        Ok(())
    }

    #[test]
    fn test_eval_with_timeout_success() {
        assert_eq!(eval_with_timeout("2 + 3", 3000), Some(5.0));
    }

    #[test]
    fn test_strip_quotes() {
        assert_eq!(strip_quotes("\"hello\""), Some("hello".to_string()));
        assert_eq!(strip_quotes("'world'"), Some("world".to_string()));
        assert_eq!(strip_quotes("no quotes"), None);
    }
}
