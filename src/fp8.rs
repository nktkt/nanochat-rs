//! Minimal FP8 training stubs for nanochat-rs.
//!
//! The Python version (nanochat/fp8.py) implements FP8 (8-bit floating point) training
//! using PyTorch's `torch._scaled_mm` cuBLAS kernel for ~2x faster matmuls on NVIDIA
//! H100+ GPUs. It provides:
//!
//! - Dynamic tensorwise scaling (one scalar scale per tensor)
//! - `Float8Linear`: drop-in `nn.Linear` replacement with FP8 compute
//! - `_Float8Matmul`: custom autograd function for the three FP8 GEMMs of a Linear layer
//!
//! **Why stubs?**
//!
//! The candle framework does not currently support FP8 data types (`float8_e4m3fn`,
//! `float8_e5m2`) or the `_scaled_mm` kernel. FP8 training requires:
//!
//! 1. **Hardware**: NVIDIA H100 or newer (Hopper architecture) with FP8 tensor cores
//! 2. **Software**: CUDA 12.0+ with cuBLAS FP8 support
//! 3. **Framework**: PyTorch 2.1+ with `torch.float8_e4m3fn` and `torch._scaled_mm`
//!
//! Since none of these are available in the candle ecosystem, this module provides
//! stub types and functions that match the Python API surface for compatibility,
//! but do not perform actual FP8 computation.
//!
//! When candle adds FP8 support in the future, these stubs can be replaced with
//! real implementations following the same patterns as the Python version:
//!
//! ```text
//! FP8 training wraps each of three matmuls with:
//!   1. Compute scale = FP8_MAX / max(|tensor|) for each operand
//!   2. Quantize: fp8_tensor = clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)
//!   3. Matmul via _scaled_mm (cuBLAS FP8 kernel, ~2x faster than bf16)
//!   4. Dequantize: _scaled_mm handles this internally using the inverse scales
//! ```
//!
//! FP8 dtype reference:
//! - `float8_e4m3fn`: 4-bit exponent, 3-bit mantissa, range [-448, 448] (for input/weight)
//! - `float8_e5m2`: 5-bit exponent, 2-bit mantissa, range [-57344, 57344] (for gradients)

use anyhow::{bail, Result};
use candle_nn::Module;
use log::warn;

// =============================================================================
// Float8LinearConfig stub
// =============================================================================

/// Minimal config matching the Python `Float8LinearConfig` API.
///
/// Only the "tensorwise" recipe is conceptually supported (one scalar scale per tensor).
/// The "rowwise" and "axiswise" recipes would require the full torchao library.
///
/// In this stub implementation, the config is a marker type that does not affect computation.
#[derive(Debug, Clone, Default)]
pub struct Float8LinearConfig {
    /// The recipe name (only "tensorwise" is accepted).
    pub recipe_name: String,
}

impl Float8LinearConfig {
    /// Create a config from a recipe name.
    ///
    /// Only "tensorwise" is accepted. This mirrors the Python API:
    /// ```python
    /// config = Float8LinearConfig.from_recipe_name("tensorwise")
    /// ```
    ///
    /// # Errors
    /// Returns an error if the recipe name is not "tensorwise".
    pub fn from_recipe_name(recipe_name: &str) -> Result<Self> {
        if recipe_name != "tensorwise" {
            bail!(
                "Only 'tensorwise' recipe is supported, got '{}'. \
                 Rowwise/axiswise recipes require the full torchao library.",
                recipe_name
            );
        }
        Ok(Self {
            recipe_name: recipe_name.to_string(),
        })
    }
}

// =============================================================================
// convert_to_float8_training stub
// =============================================================================

/// Stub for converting a model to FP8 training.
///
/// In the Python version, this walks the module tree and replaces `nn.Linear` layers
/// with `Float8Linear` layers that perform FP8 compute via `torch._scaled_mm`.
///
/// **This is a no-op stub.** It prints a warning and returns without modifying anything.
///
/// FP8 training requires:
/// - NVIDIA H100+ GPU (Hopper architecture with FP8 tensor cores)
/// - CUDA 12.0+ with cuBLAS FP8 support
/// - PyTorch 2.1+ with `torch.float8_e4m3fn` dtype and `torch._scaled_mm`
/// - candle FP8 dtype support (not yet available)
///
/// # Arguments
/// * `_config` - Optional `Float8LinearConfig` (ignored in stub).
///
/// # Example
/// ```ignore
/// let config = Float8LinearConfig::from_recipe_name("tensorwise")?;
/// convert_to_float8_training(Some(&config));
/// // Prints warning, does nothing
/// ```
pub fn convert_to_float8_training(_config: Option<&Float8LinearConfig>) {
    warn!(
        "FP8 training is not available in the candle framework. \
         This is a no-op stub. FP8 requires NVIDIA H100+ hardware, \
         CUDA 12.0+, and framework support for float8 dtypes and _scaled_mm. \
         Model will continue training in the default precision (bf16/f32)."
    );
}

// =============================================================================
// Float8Linear stub
// =============================================================================

/// Stub for `Float8Linear` - a drop-in `nn.Linear` replacement with FP8 compute.
///
/// In the Python version, this performs matmuls in FP8 via `torch._scaled_mm` for
/// ~2x speedup on H100+ GPUs while keeping weights/biases in their original precision.
///
/// **This stub simply wraps a standard `candle_nn::Linear` layer.** No FP8 computation
/// is performed. When candle adds FP8 support, this can be replaced with a real
/// implementation.
///
/// The Python `Float8Linear` works as follows:
/// ```text
/// Forward:  output = _Float8Matmul.apply(input_2d, weight) + bias
///   - input and weight are quantized to float8_e4m3fn with dynamic scaling
///   - matmul via torch._scaled_mm with use_fast_accum=True
///   - result dequantized back to bf16/f32
///
/// Backward GEMM 1: grad_input = grad_output @ weight
///   - grad_output quantized to float8_e5m2 (wider range for gradients)
///   - weight reused from forward (already in float8_e4m3fn)
///
/// Backward GEMM 2: grad_weight = grad_output.T @ input
///   - Both operands reused from forward/grad quantization
/// ```
pub struct Float8Linear {
    /// The underlying standard linear layer.
    inner: candle_nn::Linear,
}

impl Float8Linear {
    /// Create a Float8Linear wrapping an existing Linear layer.
    ///
    /// In the Python version, `Float8Linear.from_float(mod)` shares the weight and bias
    /// tensors with the original module (no copy). Here we simply wrap the Linear.
    pub fn from_linear(linear: candle_nn::Linear) -> Self {
        Self { inner: linear }
    }

    /// Get a reference to the underlying linear layer.
    pub fn inner(&self) -> &candle_nn::Linear {
        &self.inner
    }
}

impl Module for Float8Linear {
    /// Forward pass - delegates to the inner linear layer.
    ///
    /// In a real FP8 implementation, this would:
    /// 1. Flatten batch dims to 2D
    /// 2. Quantize input and weight to float8_e4m3fn
    /// 3. Call _scaled_mm for the FP8 matmul
    /// 4. Reshape output back to original batch dims
    /// 5. Add bias
    fn forward(&self, xs: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
        self.inner.forward(xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_tensorwise() {
        let config = Float8LinearConfig::from_recipe_name("tensorwise");
        assert!(config.is_ok());
        assert_eq!(config.unwrap().recipe_name, "tensorwise");
    }

    #[test]
    fn test_config_invalid_recipe() {
        let config = Float8LinearConfig::from_recipe_name("rowwise");
        assert!(config.is_err());
    }

    #[test]
    fn test_convert_noop() {
        // Should not panic, just print a warning
        let config = Float8LinearConfig::from_recipe_name("tensorwise").unwrap();
        convert_to_float8_training(Some(&config));
        convert_to_float8_training(None);
    }

    #[test]
    fn test_float8_linear_forward() -> anyhow::Result<()> {
        use candle_core::{DType, Device, Tensor};

        let device = Device::Cpu;
        let weight = Tensor::randn(0.0f32, 1.0, &[8, 4], &device)?;
        let bias = Tensor::randn(0.0f32, 1.0, &[8], &device)?;
        let linear = candle_nn::Linear::new(weight, Some(bias));
        let fp8_linear = Float8Linear::from_linear(linear);

        let input = Tensor::randn(0.0f32, 1.0, &[2, 4], &device)?;
        let output = fp8_linear.forward(&input)?;
        assert_eq!(output.dims(), &[2, 8]);

        Ok(())
    }
}
