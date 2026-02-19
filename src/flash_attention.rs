//! Unified Flash Attention interface using Scaled Dot-Product Attention (SDPA).
//!
//! Port of nanochat/flash_attention.py.
//!
//! Since we don't have FA3 kernels in Rust, this module implements SDPA as the
//! default attention backend. The public API mirrors the FA3 interface exactly:
//!
//! ```text
//! // Training (no KV cache)
//! let y = flash_attn_func(&q, &k, &v, true, (-1, -1))?;
//!
//! // Inference (with KV cache)
//! let y = flash_attn_with_kvcache(&q, &k_cache, &v_cache, Some(&k), Some(&v),
//!                                  &cache_seqlens, true, (-1, -1))?;
//! ```

use candle_core::{Device, Result, Tensor};
use candle_nn;

// =============================================================================
// SDPA helpers
// =============================================================================

/// Scaled dot-product attention with optional sliding window and GQA support.
///
/// Inputs are in (B, H, T, D) layout (transposed from the public API's (B, T, H, D)).
///
/// `window_size` is `(left, right)` where -1 means unlimited.
/// `enable_gqa` indicates that the number of query heads differs from key/value heads,
/// requiring key/value heads to be repeated (grouped query attention).
fn sdpa_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    window_size: (i64, i64),
    enable_gqa: bool,
) -> Result<Tensor> {
    // q: (B, Hq, Tq, D), k: (B, Hkv, Tk, D), v: (B, Hkv, Tk, D)
    let tq = q.dim(2)?;
    let tk = k.dim(2)?;
    let d = q.dim(3)?;
    let window = window_size.0;

    // If GQA, repeat k/v heads to match q heads
    let (k, v) = if enable_gqa {
        let hq = q.dim(1)?;
        let hkv = k.dim(1)?;
        assert!(hq % hkv == 0, "n_head must be divisible by n_kv_head");
        let repeats = hq / hkv;
        // (B, Hkv, Tk, D) -> (B, Hkv, 1, Tk, D) -> (B, Hkv, repeats, Tk, D) -> (B, Hq, Tk, D)
        let k = k
            .unsqueeze(2)?
            .expand((k.dim(0)?, hkv, repeats, tk, d))?
            .reshape((k.dim(0)?, hq, tk, d))?;
        let v = v
            .unsqueeze(2)?
            .expand((v.dim(0)?, hkv, repeats, tk, d))?
            .reshape((v.dim(0)?, hq, tk, d))?;
        (k, v)
    } else {
        (k.clone(), v.clone())
    };

    let scale = 1.0 / (d as f64).sqrt();

    // Case 1: Full context, same length (standard causal attention)
    if (window < 0 || window as usize >= tq) && tq == tk {
        // scores = q @ k^T * scale
        let scores = q.matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?;
        // Apply causal mask: upper triangle = -inf
        let causal_mask = build_causal_mask(tq, tk, q.device())?;
        let scores = scores.broadcast_add(&causal_mask)?;
        let attn = candle_nn::ops::softmax_last_dim(&scores)?;
        let y = attn.matmul(&v)?;
        return Ok(y);
    }

    // Case 2: Single token generation (Tq == 1)
    if tq == 1 {
        let (k, v) = if window >= 0 && (window as usize) < tk {
            // window is "left" tokens to include, so we keep (window + 1) keys total
            let start = if tk > (window as usize + 1) {
                tk - (window as usize + 1)
            } else {
                0
            };
            (k.narrow(2, start, tk - start)?, v.narrow(2, start, tk - start)?)
        } else {
            (k, v)
        };
        // No causal mask needed for single-token (is_causal=False equivalent)
        let scores = q.matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?;
        let attn = candle_nn::ops::softmax_last_dim(&scores)?;
        let y = attn.matmul(&v)?;
        return Ok(y);
    }

    // Case 3: Explicit mask for sliding window / chunk inference (Tq != Tk or sliding window)
    let mask = build_sliding_window_mask(tq, tk, window, q.device())?;
    let scores = q.matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?;
    let scores = scores.broadcast_add(&mask)?;
    let attn = candle_nn::ops::softmax_last_dim(&scores)?;
    let y = attn.matmul(&v)?;
    Ok(y)
}

/// Build a causal mask of shape (1, 1, Tq, Tk) where positions above the diagonal are -inf.
fn build_causal_mask(tq: usize, tk: usize, device: &Device) -> Result<Tensor> {
    // Build a mask where entry (i, j) is 0.0 if j <= i + (Tk - Tq), else -inf
    let offset = (tk as i64) - (tq as i64);
    let mut mask_data = vec![0.0f32; tq * tk];
    for i in 0..tq {
        let row_idx = offset + i as i64;
        for j in 0..tk {
            if (j as i64) > row_idx {
                mask_data[i * tk + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(mask_data, (1, 1, tq, tk), device)
}

/// Build a sliding window + causal mask of shape (1, 1, Tq, Tk).
///
/// Causal: col_idx <= row_idx (where row_idx = (Tk - Tq) + i)
/// Window: (row_idx - col_idx) <= window
///
/// Positions outside the mask get -inf.
fn build_sliding_window_mask(tq: usize, tk: usize, window: i64, device: &Device) -> Result<Tensor> {
    let offset = (tk as i64) - (tq as i64);
    let mut mask_data = vec![0.0f32; tq * tk];
    for i in 0..tq {
        let row_idx = offset + i as i64;
        for j in 0..tk {
            let col_idx = j as i64;
            // Causal constraint: col must be <= row
            let causal_ok = col_idx <= row_idx;
            // Window constraint (if window >= 0): distance must be <= window
            let window_ok = if window >= 0 && window < tk as i64 {
                (row_idx - col_idx) <= window
            } else {
                true
            };
            if !(causal_ok && window_ok) {
                mask_data[i * tk + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(mask_data, (1, 1, tq, tk), device)
}

// =============================================================================
// Public API: Same interface as FA3
// =============================================================================

/// Flash Attention for training (no KV cache).
///
/// # Arguments
/// * `q`, `k`, `v` - Tensors of shape `(B, T, H, D)`
/// * `causal` - Whether to use causal masking (currently always builds causal mask when true)
/// * `window_size` - `(left, right)` sliding window. `-1` means unlimited.
///
/// # Returns
/// Output tensor of shape `(B, T, H, D)`.
pub fn flash_attn_func(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    _causal: bool,
    window_size: (i64, i64),
) -> Result<Tensor> {
    // SDPA: transpose (B, T, H, D) -> (B, H, T, D)
    let q = q.transpose(1, 2)?;
    let k = k.transpose(1, 2)?;
    let v = v.transpose(1, 2)?;

    let enable_gqa = q.dim(1)? != k.dim(1)?;
    let y = sdpa_attention(&q, &k, &v, window_size, enable_gqa)?;

    // Back to (B, T, H, D)
    y.transpose(1, 2)
}

/// Flash Attention with KV cache for inference.
///
/// Manually manages the KV cache: inserts new `k`, `v` into the cache at the
/// position indicated by `cache_seqlens`, then performs attention over the full
/// cache contents up to the new position.
///
/// # Arguments
/// * `q` - Queries, shape `(B, T_new, H, D)`
/// * `k_cache`, `v_cache` - Pre-allocated cache tensors, shape `(B, T_max, H_kv, D)`
/// * `k`, `v` - New keys/values to insert, shape `(B, T_new, H_kv, D)` (optional)
/// * `cache_seqlens` - Current position in cache, shape `(B,)` as i32
/// * `causal` - Whether to use causal masking
/// * `window_size` - `(left, right)` sliding window. `-1` means unlimited.
///
/// # Returns
/// Output tensor of shape `(B, T_new, H, D)`.
pub fn flash_attn_with_kvcache(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    k: Option<&Tensor>,
    v: Option<&Tensor>,
    cache_seqlens: &Tensor,
    _causal: bool,
    window_size: (i64, i64),
) -> Result<Tensor> {
    let (_b, t_new, _h, _d) = q.dims4()?;

    // Assume uniform position across batch (same as Python impl)
    let pos = cache_seqlens.get(0)?.to_scalar::<u32>()? as usize;

    // Insert new k, v into cache (matching FA3's in-place update behavior).
    // In candle we cannot do true in-place slice assignment on the original tensor,
    // so the caller must use the returned cache values. However, since our Engine
    // always reads back from these tensors, we build the full k/v by concatenation.
    //
    // NOTE: For correctness we build new k_full, v_full tensors rather than
    // mutating the cache in place (candle does not easily support slice_assign).
    // The Engine's KVCache struct handles the bookkeeping.

    let end_pos = pos + t_new;

    let (k_full, v_full) = if let (Some(k_new), Some(v_new)) = (k, v) {
        if pos == 0 {
            // First insertion: k_new IS the full cache content
            (k_new.clone(), v_new.clone())
        } else {
            // Concatenate existing cache [0..pos] with new [pos..pos+t_new]
            let k_existing = k_cache.narrow(1, 0, pos)?;
            let v_existing = v_cache.narrow(1, 0, pos)?;
            (
                Tensor::cat(&[&k_existing, k_new], 1)?,
                Tensor::cat(&[&v_existing, v_new], 1)?,
            )
        }
    } else {
        // No new k/v: use existing cache up to end_pos
        (
            k_cache.narrow(1, 0, end_pos)?,
            v_cache.narrow(1, 0, end_pos)?,
        )
    };

    // Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    let q_sdpa = q.transpose(1, 2)?;
    let k_sdpa = k_full.transpose(1, 2)?;
    let v_sdpa = v_full.transpose(1, 2)?;

    let enable_gqa = q_sdpa.dim(1)? != k_sdpa.dim(1)?;
    let y_sdpa = sdpa_attention(&q_sdpa, &k_sdpa, &v_sdpa, window_size, enable_gqa)?;

    // Back to (B, T, H, D)
    y_sdpa.transpose(1, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_causal_mask_shape() -> Result<()> {
        let mask = build_causal_mask(4, 4, &Device::Cpu)?;
        assert_eq!(mask.dims(), &[1, 1, 4, 4]);
        Ok(())
    }

    #[test]
    fn test_sliding_window_mask_shape() -> Result<()> {
        let mask = build_sliding_window_mask(4, 8, 2, &Device::Cpu)?;
        assert_eq!(mask.dims(), &[1, 1, 4, 8]);
        Ok(())
    }

    #[test]
    fn test_flash_attn_func_basic() -> Result<()> {
        // (B=1, T=4, H=2, D=8)
        let q = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &Device::Cpu)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &Device::Cpu)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &Device::Cpu)?;
        let y = flash_attn_func(&q, &k, &v, true, (-1, -1))?;
        assert_eq!(y.dims(), &[1, 4, 2, 8]);
        Ok(())
    }

    #[test]
    fn test_flash_attn_func_sliding_window() -> Result<()> {
        // (B=1, T=8, H=2, D=8) with window_size=(3, 0)
        let q = Tensor::randn(0.0f32, 1.0, (1, 8, 2, 8), &Device::Cpu)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 8, 2, 8), &Device::Cpu)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 8, 2, 8), &Device::Cpu)?;
        let y = flash_attn_func(&q, &k, &v, true, (3, 0))?;
        assert_eq!(y.dims(), &[1, 8, 2, 8]);
        Ok(())
    }

    #[test]
    fn test_flash_attn_func_gqa() -> Result<()> {
        // GQA: 4 query heads, 2 kv heads
        // (B=1, T=4, Hq=4, D=8), (B=1, T=4, Hkv=2, D=8)
        let q = Tensor::randn(0.0f32, 1.0, (1, 4, 4, 8), &Device::Cpu)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &Device::Cpu)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &Device::Cpu)?;
        let y = flash_attn_func(&q, &k, &v, true, (-1, -1))?;
        assert_eq!(y.dims(), &[1, 4, 4, 8]);
        Ok(())
    }

    #[test]
    fn test_flash_attn_with_kvcache_basic() -> Result<()> {
        let b = 1;
        let t_max = 16;
        let h = 2;
        let d = 8;

        // Pre-allocated cache
        let k_cache = Tensor::zeros((b, t_max, h, d), DType::F32, &Device::Cpu)?;
        let v_cache = Tensor::zeros((b, t_max, h, d), DType::F32, &Device::Cpu)?;
        let cache_seqlens = Tensor::new(&[0u32], &Device::Cpu)?;

        // Query: single new token
        let q = Tensor::randn(0.0f32, 1.0, (b, 1, h, d), &Device::Cpu)?;
        let k = Tensor::randn(0.0f32, 1.0, (b, 1, h, d), &Device::Cpu)?;
        let v = Tensor::randn(0.0f32, 1.0, (b, 1, h, d), &Device::Cpu)?;

        let y = flash_attn_with_kvcache(
            &q,
            &k_cache,
            &v_cache,
            Some(&k),
            Some(&v),
            &cache_seqlens,
            true,
            (-1, -1),
        )?;
        assert_eq!(y.dims(), &[1, 1, 2, 8]);
        Ok(())
    }
}
