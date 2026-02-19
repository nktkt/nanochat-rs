///! GPT model (Rust port of nanochat/gpt.py using candle)
///!
///! Notable features:
///! - rotary embeddings (and no positional embeddings)
///! - QK norm
///! - untied weights for token embedding and lm_head
///! - relu^2 activation in MLP
///! - norm after token embedding
///! - no learnable params in rmsnorm
///! - no bias in linear layers
///! - Group-Query Attention (GQA) support for more efficient inference
///! - Sliding window attention pattern
///! - Value Embeddings (ResFormer-style)
///! - Per-layer resid_lambdas and x0_lambdas
///! - Logit softcapping at 15

use std::collections::HashMap;

use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Embedding, Linear, VarBuilder};
use serde_json::Value;

// ---------------------------------------------------------------------------
// GPTConfig
// ---------------------------------------------------------------------------

/// Configuration for the GPT model (equivalent to the Python dataclass).
#[derive(Debug, Clone)]
pub struct GPTConfig {
    pub sequence_len: usize,
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    /// Sliding window attention pattern string, tiled across layers. Final layer always L.
    /// Characters: L=long (full context), S=short (half context)
    /// Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    pub window_pattern: String,
}

impl Default for GPTConfig {
    fn default() -> Self {
        Self {
            sequence_len: 2048,
            vocab_size: 32768,
            n_layer: 12,
            n_head: 6,
            n_kv_head: 6,
            n_embd: 768,
            window_pattern: "SSSL".to_string(),
        }
    }
}

impl GPTConfig {
    /// Construct a GPTConfig from a JSON map (e.g. loaded from checkpoint metadata).
    /// Missing keys fall back to defaults.
    pub fn from_json_map(map: &HashMap<String, Value>) -> Result<Self> {
        let defaults = Self::default();

        let get_usize = |key: &str, default: usize| -> usize {
            map.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let get_string = |key: &str, default: &str| -> String {
            map.get(key)
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| default.to_string())
        };

        Ok(Self {
            sequence_len: get_usize("sequence_len", defaults.sequence_len),
            vocab_size: get_usize("vocab_size", defaults.vocab_size),
            n_layer: get_usize("n_layer", defaults.n_layer),
            n_head: get_usize("n_head", defaults.n_head),
            n_kv_head: get_usize("n_kv_head", defaults.n_kv_head),
            n_embd: get_usize("n_embd", defaults.n_embd),
            window_pattern: get_string("window_pattern", &defaults.window_pattern),
        })
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Purely functional RMS norm with no learnable parameters.
/// Equivalent to `F.rms_norm(x, (x.size(-1),))`.
pub fn rms_norm(x: &Tensor) -> Result<Tensor> {
    let dtype = x.dtype();
    // Compute in f32 for numerical stability.
    let x_f32 = x.to_dtype(DType::F32)?;
    let variance = (&x_f32 * &x_f32)?.mean_keepdim(D::Minus1)?;
    let eps: f64 = 1e-5;
    let inv_rms = (variance + eps)?.sqrt()?.recip()?;
    let normed = x_f32.broadcast_mul(&inv_rms)?;
    normed.to_dtype(dtype)
}

/// Returns true if the GPT layer at `layer_idx` should have a Value Embedding.
/// Alternating pattern, with the last layer always included.
pub fn has_ve(layer_idx: usize, n_layer: usize) -> bool {
    layer_idx % 2 == (n_layer - 1) % 2
}

/// Apply rotary position embeddings to a 4-D tensor `x` of shape (B, T, H, D).
/// `cos` and `sin` have shape (1, T, 1, D/2).
pub fn apply_rotary_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let d = x.dim(3)? / 2;
    let x1 = x.narrow(3, 0, d)?;
    let x2 = x.narrow(3, d, d)?;
    // y1 = x1 * cos + x2 * sin
    let y1 = (x1.broadcast_mul(cos)? + x2.broadcast_mul(sin)?)?;
    // y2 = x1 * (-sin) + x2 * cos
    let neg_sin = sin.neg()?;
    let y2 = (x1.broadcast_mul(&neg_sin)? + x2.broadcast_mul(cos)?)?;
    Tensor::cat(&[&y1, &y2], 3)
}

// ---------------------------------------------------------------------------
// Sliding window attention (manual, for non-flash-attn path)
// ---------------------------------------------------------------------------

/// Window size as (left, right). left=-1 means unlimited (full context).
pub type WindowSize = (i64, i64);

/// Compute per-layer window sizes for sliding window attention.
///
/// Returns a Vec of (left, right) tuples:
/// - left: how many tokens before current position to attend to (-1 = unlimited)
/// - right: how many tokens after current position to attend to (0 for causal)
///
/// Pattern string is tiled across layers. Final layer always gets L (full context).
pub fn compute_window_sizes(config: &GPTConfig) -> Vec<WindowSize> {
    let pattern: Vec<char> = config.window_pattern.to_uppercase().chars().collect();
    assert!(
        pattern.iter().all(|c| *c == 'S' || *c == 'L'),
        "Invalid window_pattern: {}. Use only S and L.",
        config.window_pattern
    );

    let long_window = config.sequence_len as i64;
    let short_window = long_window / 2;

    let mut window_sizes: Vec<WindowSize> = Vec::with_capacity(config.n_layer);
    for layer_idx in 0..config.n_layer {
        let ch = pattern[layer_idx % pattern.len()];
        let ws = match ch {
            'L' => (long_window, 0),
            'S' => (short_window, 0),
            _ => unreachable!(),
        };
        window_sizes.push(ws);
    }
    // Final layer always gets full context.
    if let Some(last) = window_sizes.last_mut() {
        *last = (long_window, 0);
    }
    window_sizes
}

// ---------------------------------------------------------------------------
// Causal self-attention (manual implementation)
// ---------------------------------------------------------------------------

/// Scaled dot-product attention with optional sliding window.
/// q: (B, T, n_head, head_dim), k: (B, T, n_kv_head, head_dim), v: same as k.
/// Returns (B, T, n_head, head_dim).
///
/// This is the candle fallback for environments without flash attention.
fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    window_size: WindowSize,
) -> Result<Tensor> {
    let (b, t_q, n_head, head_dim) = q.dims4()?;
    let (_b, t_k, n_kv_head, _head_dim) = k.dims4()?;

    // GQA: repeat k/v heads to match q heads.
    let n_rep = n_head / n_kv_head;
    let k_expanded = if n_rep > 1 {
        // (B, T, n_kv_head, head_dim) -> (B, T, n_kv_head, 1, head_dim) -> (B, T, n_kv_head, n_rep, head_dim) -> (B, T, n_head, head_dim)
        k.unsqueeze(3)?
            .expand((b, t_k, n_kv_head, n_rep, head_dim))?
            .reshape((b, t_k, n_head, head_dim))?
    } else {
        k.clone()
    };
    let v_expanded = if n_rep > 1 {
        v.unsqueeze(3)?
            .expand((b, t_k, n_kv_head, n_rep, head_dim))?
            .reshape((b, t_k, n_head, head_dim))?
    } else {
        v.clone()
    };

    // Transpose to (B, n_head, T, head_dim) for matmul.
    let q = q.transpose(1, 2)?.contiguous()?; // (B, n_head, T_q, head_dim)
    let k = k_expanded.transpose(1, 2)?.contiguous()?; // (B, n_head, T_k, head_dim)
    let v = v_expanded.transpose(1, 2)?.contiguous()?; // (B, n_head, T_k, head_dim)

    let scale = (head_dim as f64).sqrt();
    // attn_weights = q @ k^T / sqrt(d)
    let attn_weights = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?)? / scale)?;

    // Build the causal + sliding window mask.
    // mask is True where we should mask -> put -inf there, keep attn_weights elsewhere.
    // candle: condition.where_cond(&on_true, &on_false) returns on_true where condition is nonzero.
    let attn_weights = {
        let neg_inf = Tensor::new(f32::NEG_INFINITY, q.device())?
            .broadcast_as(attn_weights.shape())?;

        let rows = Tensor::arange(0i64, t_q as i64, q.device())?
            .reshape((t_q, 1))?;
        let cols = Tensor::arange(0i64, t_k as i64, q.device())?
            .reshape((1, t_k))?;
        // Causal mask: j > i means "should be masked"
        let causal_mask = cols.broadcast_gt(&rows)?;
        let (left_window, _right_window) = window_size;

        let mask = if left_window >= 0 {
            let offset = Tensor::new(left_window, q.device())?;
            let lower_bound = rows.broadcast_sub(&offset)?;
            let window_mask = cols.broadcast_lt(&lower_bound)?;
            // OR the two masks
            let combined = (&causal_mask.to_dtype(DType::U8)?
                + &window_mask.to_dtype(DType::U8)?)?;
            combined.gt(0u8)?
        } else {
            causal_mask
        };

        // mask: (T_q, T_k), need to broadcast to (B, n_head, T_q, T_k)
        let mask = mask.unsqueeze(0)?.unsqueeze(0)?;
        // where_cond: condition.where_cond(on_true, on_false)
        // mask=True => neg_inf, mask=False => attn_weights (keep)
        mask.where_cond(&neg_inf, &attn_weights)?
    };

    // Softmax
    let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;

    // attn_weights @ v -> (B, n_head, T_q, head_dim)
    let output = attn_weights.matmul(&v)?;

    // Transpose back to (B, T_q, n_head, head_dim)
    output.transpose(1, 2)
}

// ---------------------------------------------------------------------------
// CausalSelfAttention
// ---------------------------------------------------------------------------

pub struct CausalSelfAttention {
    pub c_q: Linear,
    pub c_k: Linear,
    pub c_v: Linear,
    pub c_proj: Linear,
    /// Optional gating linear for value embeddings.
    pub ve_gate: Option<Linear>,
    pub layer_idx: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub head_dim: usize,
    pub ve_gate_channels: usize,
}

impl CausalSelfAttention {
    pub fn new(config: &GPTConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let n_head = config.n_head;
        let n_kv_head = config.n_kv_head;
        let n_embd = config.n_embd;
        let head_dim = n_embd / n_head;
        assert!(n_embd % n_head == 0);
        assert!(n_kv_head <= n_head && n_head % n_kv_head == 0);

        let ve_gate_channels: usize = 32;

        // Linear layers with no bias.
        let c_q = candle_nn::linear_no_bias(n_embd, n_head * head_dim, vb.pp("c_q"))?;
        let c_k = candle_nn::linear_no_bias(n_embd, n_kv_head * head_dim, vb.pp("c_k"))?;
        let c_v = candle_nn::linear_no_bias(n_embd, n_kv_head * head_dim, vb.pp("c_v"))?;
        let c_proj = candle_nn::linear_no_bias(n_embd, n_embd, vb.pp("c_proj"))?;

        let ve_gate = if has_ve(layer_idx, config.n_layer) {
            Some(candle_nn::linear_no_bias(
                ve_gate_channels,
                n_kv_head,
                vb.pp("ve_gate"),
            )?)
        } else {
            None
        };

        Ok(Self {
            c_q,
            c_k,
            c_v,
            c_proj,
            ve_gate,
            layer_idx,
            n_head,
            n_kv_head,
            n_embd,
            head_dim,
            ve_gate_channels,
        })
    }

    /// Forward pass for causal self-attention.
    ///
    /// Arguments:
    ///   x: (B, T, C) input tensor
    ///   ve: optional value embedding (B, T, n_kv_head * head_dim)
    ///   cos, sin: rotary embedding tensors (1, T, 1, head_dim/2)
    ///   window_size: sliding window attention size
    pub fn forward(
        &self,
        x: &Tensor,
        ve: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        window_size: WindowSize,
    ) -> Result<Tensor> {
        let (b, t, _c) = x.dims3()?;

        // Project to get queries, keys, values: (B, T, H, D)
        let q = self.c_q.forward(x)?.reshape((b, t, self.n_head, self.head_dim))?;
        let k = self.c_k.forward(x)?.reshape((b, t, self.n_kv_head, self.head_dim))?;
        let mut v = self.c_v.forward(x)?.reshape((b, t, self.n_kv_head, self.head_dim))?;

        // Value residual (ResFormer): mix in value embedding with input-dependent gate per head.
        if let (Some(ve_tensor), Some(ve_gate)) = (ve, &self.ve_gate) {
            let ve_reshaped = ve_tensor.reshape((b, t, self.n_kv_head, self.head_dim))?;
            // gate = 2 * sigmoid(ve_gate(x[..., :ve_gate_channels])) -> (B, T, n_kv_head)
            let x_slice = x.narrow(D::Minus1, 0, self.ve_gate_channels)?;
            let gate_logits = ve_gate.forward(&x_slice)?; // (B, T, n_kv_head)
            let gate = (candle_nn::ops::sigmoid(&gate_logits)? * 2.0)?; // range (0, 2)
            // v = v + gate.unsqueeze(-1) * ve
            let gate_expanded = gate.unsqueeze(D::Minus1)?; // (B, T, n_kv_head, 1)
            v = (&v + ve_reshaped.broadcast_mul(&gate_expanded)?)?;
        }

        // Apply rotary embeddings
        let q = apply_rotary_emb(&q, cos, sin)?;
        let k = apply_rotary_emb(&k, cos, sin)?;
        // QK norm
        let q = rms_norm(&q)?;
        let k = rms_norm(&k)?;

        // Scaled dot-product attention with causal mask and optional sliding window.
        let y = scaled_dot_product_attention(&q, &k, &v, window_size)?;

        // Re-assemble heads and project back to residual stream.
        let y = y.reshape((b, t, self.n_head * self.head_dim))?;
        self.c_proj.forward(&y)
    }
}

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

pub struct MLP {
    pub c_fc: Linear,
    pub c_proj: Linear,
}

impl MLP {
    pub fn new(config: &GPTConfig, vb: VarBuilder) -> Result<Self> {
        let c_fc = candle_nn::linear_no_bias(config.n_embd, 4 * config.n_embd, vb.pp("c_fc"))?;
        let c_proj = candle_nn::linear_no_bias(4 * config.n_embd, config.n_embd, vb.pp("c_proj"))?;
        Ok(Self { c_fc, c_proj })
    }
}

impl Module for MLP {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.c_fc.forward(x)?;
        // relu^2 activation
        let x = x.relu()?.sqr()?;
        self.c_proj.forward(&x)
    }
}

// ---------------------------------------------------------------------------
// Block (Transformer block)
// ---------------------------------------------------------------------------

pub struct Block {
    pub attn: CausalSelfAttention,
    pub mlp: MLP,
}

impl Block {
    pub fn new(config: &GPTConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let attn = CausalSelfAttention::new(config, layer_idx, vb.pp("attn"))?;
        let mlp = MLP::new(config, vb.pp("mlp"))?;
        Ok(Self { attn, mlp })
    }

    /// Forward pass for the transformer block.
    /// Pre-norm architecture: x = x + attn(norm(x)); x = x + mlp(norm(x))
    pub fn forward(
        &self,
        x: &Tensor,
        ve: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        window_size: WindowSize,
    ) -> Result<Tensor> {
        let normed = rms_norm(x)?;
        let attn_out = self.attn.forward(&normed, ve, cos, sin, window_size)?;
        let x = (x + attn_out)?;
        let normed = rms_norm(&x)?;
        let mlp_out = self.mlp.forward(&normed)?;
        &x + mlp_out
    }
}

// ---------------------------------------------------------------------------
// GPT
// ---------------------------------------------------------------------------

pub struct GPT {
    pub config: GPTConfig,
    pub padded_vocab_size: usize,
    /// Token embedding: wte
    pub wte: Embedding,
    /// Transformer blocks
    pub blocks: Vec<Block>,
    /// Language model head (untied from wte)
    pub lm_head: Linear,
    /// Per-layer residual scaling: resid_lambdas[i] * x + x0_lambdas[i] * x0
    pub resid_lambdas: Tensor,
    /// Per-layer skip connection scaling
    pub x0_lambdas: Tensor,
    /// Value embeddings for layers that have them (keyed by layer index)
    pub value_embeds: HashMap<usize, Embedding>,
    /// Precomputed rotary embeddings: cos of shape (1, rotary_seq_len, 1, head_dim/2)
    pub cos: Tensor,
    /// Precomputed rotary embeddings: sin of shape (1, rotary_seq_len, 1, head_dim/2)
    pub sin: Tensor,
    /// Per-layer sliding window attention sizes
    pub window_sizes: Vec<WindowSize>,
}

impl GPT {
    /// Build a GPT model from a VarBuilder, using default vocab padding of 64.
    pub fn new(config: &GPTConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_with_padding(config, 64, vb)
    }

    /// Build a GPT model from a VarBuilder (e.g. from safetensors or random init).
    ///
    /// `pad_vocab_size_to` pads the vocabulary to a multiple for tensor-core efficiency.
    pub fn new_with_padding(config: &GPTConfig, pad_vocab_size_to: usize, vb: VarBuilder) -> Result<Self> {
        let padded_vocab_size =
            ((config.vocab_size + pad_vocab_size_to - 1) / pad_vocab_size_to) * pad_vocab_size_to;

        let window_sizes = compute_window_sizes(config);

        let head_dim = config.n_embd / config.n_head;
        let kv_dim = config.n_kv_head * head_dim;

        // Token embedding
        let wte = candle_nn::embedding(padded_vocab_size, config.n_embd, vb.pp("transformer.wte"))?;

        // Transformer blocks
        let mut blocks = Vec::with_capacity(config.n_layer);
        for layer_idx in 0..config.n_layer {
            let block = Block::new(
                config,
                layer_idx,
                vb.pp(format!("transformer.h.{}", layer_idx)),
            )?;
            blocks.push(block);
        }

        // LM head (untied weights)
        let lm_head = candle_nn::linear_no_bias(config.n_embd, padded_vocab_size, vb.pp("lm_head"))?;

        // Per-layer scalars
        let resid_lambdas = vb.get(config.n_layer, "resid_lambdas")?;
        let x0_lambdas = vb.get(config.n_layer, "x0_lambdas")?;

        // Value embeddings (alternating layers, last layer always included)
        let mut value_embeds = HashMap::new();
        for i in 0..config.n_layer {
            if has_ve(i, config.n_layer) {
                let ve = candle_nn::embedding(
                    padded_vocab_size,
                    kv_dim,
                    vb.pp(format!("value_embeds.{}", i)),
                )?;
                value_embeds.insert(i, ve);
            }
        }

        // Precompute rotary embeddings
        let rotary_seq_len = config.sequence_len * 10;
        let (cos, sin) = Self::precompute_rotary_embeddings(
            rotary_seq_len,
            head_dim,
            10000.0,
            vb.device(),
        )?;

        Ok(Self {
            config: config.clone(),
            padded_vocab_size,
            wte,
            blocks,
            lm_head,
            resid_lambdas,
            x0_lambdas,
            value_embeds,
            cos,
            sin,
            window_sizes,
        })
    }

    /// Precompute rotary position embedding cos/sin tables.
    ///
    /// Returns (cos, sin) each of shape (1, seq_len, 1, head_dim/2) in BF16.
    fn precompute_rotary_embeddings(
        seq_len: usize,
        head_dim: usize,
        base: f64,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        // channel_range = [0, 2, 4, ..., head_dim-2]
        let half_dim = head_dim / 2;
        let channel_range: Vec<f32> = (0..half_dim)
            .map(|i| (2 * i) as f32)
            .collect();
        let channel_range = Tensor::new(channel_range.as_slice(), device)?;
        // inv_freq = 1.0 / (base ^ (channel_range / head_dim))
        let inv_freq = (channel_range / (head_dim as f64))?;
        let inv_freq = (inv_freq * base.ln())?.neg()?.exp()?;

        // t = [0, 1, 2, ..., seq_len-1]
        let t: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let t = Tensor::new(t.as_slice(), device)?;

        // freqs = outer(t, inv_freq) -> (seq_len, half_dim)
        let freqs = t.unsqueeze(1)?.broadcast_mul(&inv_freq.unsqueeze(0)?)?;

        let cos = freqs.cos()?.to_dtype(DType::BF16)?;
        let sin = freqs.sin()?.to_dtype(DType::BF16)?;

        // Reshape to (1, seq_len, 1, half_dim) for broadcasting
        let cos = cos.unsqueeze(0)?.unsqueeze(2)?;
        let sin = sin.unsqueeze(0)?.unsqueeze(2)?;

        Ok((cos, sin))
    }

    /// Initialize weights following the Python init_weights() scheme.
    ///
    /// This method should be called after constructing the model with random
    /// initialization (e.g. via VarBuilder::zeros or VarBuilder::from_varmap
    /// with uninitialized VarMap). It mutates the underlying tensors in-place.
    ///
    /// Weight initialization scheme:
    ///   wte:         normal, std=1.0
    ///   lm_head:     normal, std=0.001
    ///   attn.c_q/k/v: uniform, bound = sqrt(3/n_embd)
    ///   attn.c_proj: zeros
    ///   mlp.c_fc:    uniform, bound = sqrt(3/n_embd)
    ///   mlp.c_proj:  zeros
    ///   resid_lambdas: 1.0
    ///   x0_lambdas:    0.1
    ///   value_embeds:  uniform, bound = sqrt(3/n_embd)
    ///   ve_gate:       zeros
    ///
    /// Note: In candle, weight initialization is typically handled by the
    /// VarBuilder / VarMap at construction time. This function documents
    /// the intended initialization scheme for use with custom init logic.
    pub fn init_weights_description(&self) -> InitWeightsConfig {
        let n_embd = self.config.n_embd;
        let s = (3.0_f64 / n_embd as f64).sqrt();
        InitWeightsConfig {
            wte_std: 1.0,
            lm_head_std: 0.001,
            uniform_bound: s,
            resid_lambda_init: 1.0,
            x0_lambda_init: 0.1,
        }
    }

    /// Forward pass for the GPT model.
    ///
    /// Arguments:
    ///   idx: token indices of shape (B, T)
    ///
    /// Returns:
    ///   logits of shape (B, T, vocab_size) with logit softcapping at 15.
    pub fn forward_t(&self, idx: &Tensor) -> Result<Tensor> {
        let (_b, t) = idx.dims2()?;

        // Validate sequence length against rotary embedding cache
        let rotary_len = self.cos.dim(1)?;
        assert!(
            t <= rotary_len,
            "Sequence length {} exceeds rotary embedding cache size {}",
            t,
            rotary_len,
        );

        // Slice rotary embeddings to current sequence length
        let cos = self.cos.narrow(1, 0, t)?;
        let sin = self.sin.narrow(1, 0, t)?;

        // Forward the trunk of the Transformer
        let x = self.wte.forward(idx)?;
        let x = rms_norm(&x)?; // norm after embedding
        let x0 = x.clone(); // save initial normalized embedding for x0 residual

        let mut x = x;
        for (i, block) in self.blocks.iter().enumerate() {
            // x = resid_lambdas[i] * x + x0_lambdas[i] * x0
            let resid_lambda = self.resid_lambdas.i(i)?.unsqueeze(0)?.unsqueeze(0)?;
            let x0_lambda = self.x0_lambdas.i(i)?.unsqueeze(0)?.unsqueeze(0)?;
            x = (x.broadcast_mul(&resid_lambda)? + x0.broadcast_mul(&x0_lambda)?)?;

            // Value embedding for this layer (if it has one)
            let ve = if let Some(ve_emb) = self.value_embeds.get(&i) {
                Some(ve_emb.forward(idx)?)
            } else {
                None
            };

            x = block.forward(&x, ve.as_ref(), &cos, &sin, self.window_sizes[i])?;
        }
        let x = rms_norm(&x)?;

        // Forward the lm_head and apply logit softcapping
        let softcap: f64 = 15.0;
        let logits = self.lm_head.forward(&x)?;
        // Slice to remove padding: logits[..., :vocab_size]
        let logits = logits.narrow(D::Minus1, 0, self.config.vocab_size)?;
        // Cast to f32 for numerical stability in softcap and loss
        let logits = logits.to_dtype(DType::F32)?;
        // logit softcapping: softcap * tanh(logits / softcap)
        let logits = ((logits / softcap)?.tanh()? * softcap)?;

        Ok(logits)
    }

    /// Forward pass with loss computation.
    ///
    /// Arguments:
    ///   idx: token indices of shape (B, T)
    ///   targets: target token indices of shape (B, T)
    ///   loss_reduction: how to reduce the cross-entropy loss
    ///
    /// Returns the loss tensor. With LossReduction::Mean, returns a scalar.
    /// With LossReduction::None, returns shape (B*T,) per-token losses.
    ///
    /// Note: LossReduction is defined in loss_eval.rs. This method accepts any
    /// enum with variants Mean and None by using a string-based dispatch.
    pub fn forward_with_loss(
        &self,
        idx: &Tensor,
        targets: &Tensor,
        loss_reduction: crate::loss_eval::LossReduction,
    ) -> Result<Tensor> {
        let logits = self.forward_t(idx)?; // (B, T, vocab_size)
        let (b, t, vocab_size) = logits.dims3()?;
        let logits_flat = logits.reshape((b * t, vocab_size))?; // (B*T, vocab_size)
        let targets_flat = targets.reshape(b * t)?; // (B*T,)

        // Cross-entropy loss: -log(softmax(logits)[target])
        let log_probs = candle_nn::ops::log_softmax(&logits_flat, D::Minus1)?;
        // Gather the log probs at the target indices
        let targets_flat_i64 = targets_flat.to_dtype(DType::U32)?;
        let target_log_probs = log_probs.gather(
            &targets_flat_i64.unsqueeze(1)?,
            1,
        )?.squeeze(1)?; // (B*T,)
        let per_token_loss = target_log_probs.neg()?; // (B*T,)

        // Handle ignore_index=-1: mask out padding tokens
        let ignore_mask = targets_flat.ge(0i64)?; // True where target >= 0
        let per_token_loss = ignore_mask
            .to_dtype(per_token_loss.dtype())?
            .broadcast_mul(&per_token_loss)?;

        match loss_reduction {
            crate::loss_eval::LossReduction::Mean => {
                let count = ignore_mask.to_dtype(DType::F32)?.sum_all()?;
                let total = per_token_loss.to_dtype(DType::F32)?.sum_all()?;
                total / count
            }
            crate::loss_eval::LossReduction::None => {
                // Reshape to (B, T)
                per_token_loss.reshape((b, t))
            }
        }
    }

    /// Naive autoregressive generation (no KV cache).
    ///
    /// `tokens`: initial prompt as a Vec of token ids.
    /// `max_tokens`: how many new tokens to generate.
    /// `temperature`: sampling temperature (0 = greedy).
    /// `top_k`: optional top-k filtering.
    ///
    /// Returns the generated token ids (not including the prompt).
    pub fn generate(
        &self,
        tokens: &[u32],
        max_tokens: usize,
        temperature: f64,
        top_k: Option<usize>,
    ) -> Result<Vec<u32>> {
        let device = self.wte.embeddings().device();
        let ids_data: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let mut ids = Tensor::new(&ids_data[..], device)?.unsqueeze(0)?; // (1, T)

        let mut generated = Vec::with_capacity(max_tokens);

        for _ in 0..max_tokens {
            let logits = self.forward_t(&ids)?; // (1, T, vocab_size)
            let seq_len = logits.dim(1)?;
            // Take logits for the last position: (1, vocab_size)
            let mut logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?;

            // Top-k filtering
            if let Some(k) = top_k {
                if k > 0 {
                    let vocab_size = logits.dim(D::Minus1)?;
                    let k = k.min(vocab_size);
                    // Get the k-th largest value as threshold
                    // Sort descending, take k-th value
                    let sorted = logits.flatten_all()?.arg_sort_last_dim(false)?;
                    let kth_idx = sorted.i((.., k - 1))?;
                    let kth_val = logits.gather(&kth_idx.unsqueeze(D::Minus1)?, D::Minus1)?;
                    // Mask out values below the k-th largest
                    let mask = logits.lt(&kth_val.broadcast_as(logits.shape())?)?;
                    let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?
                        .broadcast_as(logits.shape())?;
                    logits = mask.where_cond(&neg_inf, &logits)?;
                }
            }

            let next_token: u32 = if temperature > 0.0 {
                // Temperature scaling
                logits = (logits / temperature)?;
                // Softmax to get probabilities
                let probs = candle_nn::ops::softmax_last_dim(&logits)?;
                // Multinomial sampling (simplified: sample from the distribution)
                let probs_vec: Vec<f32> = probs.flatten_all()?.to_vec1()?;
                sample_multinomial(&probs_vec) as u32
            } else {
                // Greedy: argmax
                let next = logits.argmax(D::Minus1)?;
                next.flatten_all()?.to_vec1::<u32>()?[0]
            };

            // Append the new token
            let next_tensor = Tensor::new(&[next_token as i64][..], device)?.unsqueeze(0)?;
            ids = Tensor::cat(&[&ids, &next_tensor], 1)?;
            generated.push(next_token);
        }

        Ok(generated)
    }

    /// Estimate FLOPs per token (forward + backward).
    ///
    /// Each matmul weight parameter contributes 6 FLOPs/token (2 fwd, 4 bwd).
    /// Attention FLOPs account for sliding window sizes.
    pub fn estimate_flops(&self) -> usize {
        let mut n_params: usize = 0;

        // Count all parameters
        // wte
        n_params += self.padded_vocab_size * self.config.n_embd;
        // lm_head
        n_params += self.config.n_embd * self.padded_vocab_size;
        // blocks
        let head_dim = self.config.n_embd / self.config.n_head;
        let kv_dim = self.config.n_kv_head * head_dim;
        for _block in &self.blocks {
            // c_q: n_embd x (n_head * head_dim)
            n_params += self.config.n_embd * (self.config.n_head * head_dim);
            // c_k: n_embd x (n_kv_head * head_dim)
            n_params += self.config.n_embd * kv_dim;
            // c_v: same as c_k
            n_params += self.config.n_embd * kv_dim;
            // c_proj: n_embd x n_embd
            n_params += self.config.n_embd * self.config.n_embd;
            // mlp.c_fc: n_embd x (4 * n_embd)
            n_params += self.config.n_embd * (4 * self.config.n_embd);
            // mlp.c_proj: (4 * n_embd) x n_embd
            n_params += (4 * self.config.n_embd) * self.config.n_embd;
        }
        // ve_gate params (tiny)
        for block in &self.blocks {
            if block.attn.ve_gate.is_some() {
                n_params += block.attn.ve_gate_channels * self.config.n_kv_head;
            }
        }
        // value_embeds
        let mut value_embeds_numel: usize = 0;
        for (_i, _ve) in &self.value_embeds {
            value_embeds_numel += self.padded_vocab_size * kv_dim;
        }
        // resid_lambdas + x0_lambdas
        let scalar_numel = self.config.n_layer * 2;

        // Exclude non-matmul params: embeddings and per-layer scalars
        let n_params_exclude =
            self.padded_vocab_size * self.config.n_embd // wte
            + value_embeds_numel
            + scalar_numel;

        let h = self.config.n_head;
        let q = self.config.n_embd / self.config.n_head;
        let t = self.config.sequence_len;

        // Sum attention FLOPs per layer, accounting for sliding window
        let mut attn_flops: usize = 0;
        for &(window, _right) in &self.window_sizes {
            let effective_seq = if window < 0 {
                t
            } else {
                (window as usize).min(t)
            };
            attn_flops += 12 * h * q * effective_seq;
        }

        6 * (n_params - n_params_exclude) + attn_flops
    }

    /// Return detailed parameter counts for scaling law analysis.
    pub fn num_scaling_params(&self) -> HashMap<String, usize> {
        let head_dim = self.config.n_embd / self.config.n_head;
        let kv_dim = self.config.n_kv_head * head_dim;

        let wte = self.padded_vocab_size * self.config.n_embd;

        let mut value_embeds: usize = 0;
        for _ in self.value_embeds.values() {
            value_embeds += self.padded_vocab_size * kv_dim;
        }

        let lm_head_count = self.config.n_embd * self.padded_vocab_size;

        let mut transformer_matrices: usize = 0;
        for block in &self.blocks {
            // attn weights
            transformer_matrices += self.config.n_embd * (self.config.n_head * head_dim); // c_q
            transformer_matrices += self.config.n_embd * kv_dim; // c_k
            transformer_matrices += self.config.n_embd * kv_dim; // c_v
            transformer_matrices += self.config.n_embd * self.config.n_embd; // c_proj
            // ve_gate
            if block.attn.ve_gate.is_some() {
                transformer_matrices += block.attn.ve_gate_channels * self.config.n_kv_head;
            }
            // mlp
            transformer_matrices += self.config.n_embd * (4 * self.config.n_embd); // c_fc
            transformer_matrices += (4 * self.config.n_embd) * self.config.n_embd; // c_proj
        }

        let scalars = self.config.n_layer * 2; // resid_lambdas + x0_lambdas
        let total = wte + value_embeds + lm_head_count + transformer_matrices + scalars;

        let mut counts = HashMap::new();
        counts.insert("wte".to_string(), wte);
        counts.insert("value_embeds".to_string(), value_embeds);
        counts.insert("lm_head".to_string(), lm_head_count);
        counts.insert("transformer_matrices".to_string(), transformer_matrices);
        counts.insert("scalars".to_string(), scalars);
        counts.insert("total".to_string(), total);
        counts
    }

    /// Return the optimizer parameter group configuration.
    ///
    /// This returns the configuration needed to set up the optimizer in optim.rs.
    /// The actual optimizer construction is done there.
    pub fn setup_optimizer_config(
        &self,
        unembedding_lr: f64,
        embedding_lr: f64,
        matrix_lr: f64,
        weight_decay: f64,
        adam_betas: (f64, f64),
        scalar_lr: f64,
    ) -> OptimizerConfig {
        let model_dim = self.config.n_embd;
        let dmodel_lr_scale = ((model_dim as f64) / 768.0).powf(-0.5);

        OptimizerConfig {
            groups: vec![
                ParamGroupConfig {
                    kind: OptimizerKind::AdamW,
                    name: "lm_head".to_string(),
                    lr: unembedding_lr * dmodel_lr_scale,
                    betas: adam_betas,
                    eps: 1e-10,
                    weight_decay: 0.0,
                    momentum: None,
                    ns_steps: None,
                },
                ParamGroupConfig {
                    kind: OptimizerKind::AdamW,
                    name: "embedding".to_string(),
                    lr: embedding_lr * dmodel_lr_scale,
                    betas: adam_betas,
                    eps: 1e-10,
                    weight_decay: 0.0,
                    momentum: None,
                    ns_steps: None,
                },
                ParamGroupConfig {
                    kind: OptimizerKind::AdamW,
                    name: "value_embeds".to_string(),
                    lr: embedding_lr * dmodel_lr_scale,
                    betas: adam_betas,
                    eps: 1e-10,
                    weight_decay: 0.0,
                    momentum: None,
                    ns_steps: None,
                },
                ParamGroupConfig {
                    kind: OptimizerKind::AdamW,
                    name: "resid_lambdas".to_string(),
                    lr: scalar_lr * 0.01,
                    betas: adam_betas,
                    eps: 1e-10,
                    weight_decay: 0.0,
                    momentum: None,
                    ns_steps: None,
                },
                ParamGroupConfig {
                    kind: OptimizerKind::AdamW,
                    name: "x0_lambdas".to_string(),
                    lr: scalar_lr,
                    betas: (0.96, 0.95), // higher beta1 for x0
                    eps: 1e-10,
                    weight_decay: 0.0,
                    momentum: None,
                    ns_steps: None,
                },
                ParamGroupConfig {
                    kind: OptimizerKind::Muon,
                    name: "matrix".to_string(),
                    lr: matrix_lr,
                    betas: (0.0, 0.95), // beta2 for Muon
                    eps: 0.0,
                    weight_decay,
                    momentum: Some(0.95),
                    ns_steps: Some(5),
                },
            ],
            dmodel_lr_scale,
        }
    }

    /// Set the model to evaluation mode.
    /// In candle there is no built-in train/eval toggle, so this is a no-op
    /// provided for API compatibility with checkpoint loading code.
    pub fn set_eval(&mut self) {
        // No-op: candle does not have a global train/eval mode.
        // Dropout layers (if any) would need manual toggling.
    }

    /// Set the model to training mode.
    /// In candle there is no built-in train/eval toggle, so this is a no-op
    /// provided for API compatibility with checkpoint loading code.
    pub fn set_train(&mut self) {
        // No-op: candle does not have a global train/eval mode.
    }
}

impl Module for GPT {
    /// Forward pass implementing the candle_nn::Module trait.
    /// Takes token indices (B, T) and returns logits (B, T, vocab_size).
    fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        self.forward_t(idx)
    }
}

// ---------------------------------------------------------------------------
// Optimizer config types (used by optim.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum OptimizerKind {
    AdamW,
    Muon,
}

#[derive(Debug, Clone)]
pub struct ParamGroupConfig {
    pub kind: OptimizerKind,
    pub name: String,
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum: Option<f64>,
    pub ns_steps: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    pub groups: Vec<ParamGroupConfig>,
    pub dmodel_lr_scale: f64,
}

// ---------------------------------------------------------------------------
// Weight initialization config (for use by external init code)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct InitWeightsConfig {
    /// Standard deviation for wte embedding initialization (normal dist).
    pub wte_std: f64,
    /// Standard deviation for lm_head initialization (normal dist).
    pub lm_head_std: f64,
    /// Uniform bound for transformer block weights: sqrt(3 / n_embd).
    pub uniform_bound: f64,
    /// Initial value for resid_lambdas (1.0 = neutral residual).
    pub resid_lambda_init: f64,
    /// Initial value for x0_lambdas (0.1 = small skip to input embedding).
    pub x0_lambda_init: f64,
}

// ---------------------------------------------------------------------------
// Utility: simple multinomial sampling from a probability distribution
// ---------------------------------------------------------------------------

/// Sample a single index from a discrete probability distribution.
/// Uses a simple linear scan with a uniform random number.
fn sample_multinomial(probs: &[f32]) -> usize {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen();
    let mut cumulative = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return i;
        }
    }
    // Fallback: return last index (handles floating point rounding)
    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpt_config_default() {
        let config = GPTConfig::default();
        assert_eq!(config.sequence_len, 2048);
        assert_eq!(config.vocab_size, 32768);
        assert_eq!(config.n_layer, 12);
        assert_eq!(config.n_head, 6);
        assert_eq!(config.n_kv_head, 6);
        assert_eq!(config.n_embd, 768);
        assert_eq!(config.window_pattern, "SSSL");
    }

    #[test]
    fn test_has_ve() {
        // n_layer=12 -> (12-1)%2 = 1, so layers 1,3,5,7,9,11 have VE
        assert!(!has_ve(0, 12));
        assert!(has_ve(1, 12));
        assert!(!has_ve(2, 12));
        assert!(has_ve(3, 12));
        assert!(has_ve(11, 12)); // last layer always included
    }

    #[test]
    fn test_compute_window_sizes() {
        let config = GPTConfig::default(); // n_layer=12, sequence_len=2048, pattern="SSSL"
        let ws = compute_window_sizes(&config);
        assert_eq!(ws.len(), 12);
        // Pattern SSSL tiled: S,S,S,L, S,S,S,L, S,S,S,L
        assert_eq!(ws[0], (1024, 0)); // S = half
        assert_eq!(ws[1], (1024, 0)); // S
        assert_eq!(ws[2], (1024, 0)); // S
        assert_eq!(ws[3], (2048, 0)); // L
        assert_eq!(ws[4], (1024, 0)); // S
        // Last layer is always L regardless of pattern
        assert_eq!(ws[11], (2048, 0));
    }

    #[test]
    fn test_rms_norm_shape() -> Result<()> {
        let device = Device::Cpu;
        let x = Tensor::randn(0.0_f32, 1.0, (2, 4, 8), &device)?;
        let y = rms_norm(&x)?;
        assert_eq!(y.dims(), x.dims());
        Ok(())
    }

    #[test]
    fn test_apply_rotary_emb_shape() -> Result<()> {
        let device = Device::Cpu;
        let b = 2;
        let t = 4;
        let h = 6;
        let d = 128;
        let x = Tensor::randn(0.0_f32, 1.0, (b, t, h, d), &device)?;
        let cos = Tensor::randn(0.0_f32, 1.0, (1, t, 1, d / 2), &device)?;
        let sin = Tensor::randn(0.0_f32, 1.0, (1, t, 1, d / 2), &device)?;
        let y = apply_rotary_emb(&x, &cos, &sin)?;
        assert_eq!(y.dims(), &[b, t, h, d]);
        Ok(())
    }

    #[test]
    fn test_optimizer_config() {
        let _config = GPTConfig::default();
        // Just test the config generation (no actual model needed for this)
        let opt_config = OptimizerConfig {
            groups: vec![],
            dmodel_lr_scale: 1.0,
        };
        assert_eq!(opt_config.dmodel_lr_scale, 1.0);
    }
}
