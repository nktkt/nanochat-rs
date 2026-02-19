//! A nice and efficient mixed AdamW/Muon Combined Optimizer.
//!
//! Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
//! Single-GPU MuonAdamW implementation only (no distributed version).
//!
//! Adapted from: <https://github.com/KellerJordan/modded-nanogpt>
//! Further contributions from @karpathy and @chrisjmccormick.

use anyhow::{bail, Result};
use candle_core::Tensor;

// =============================================================================
// Polar Express coefficients (computed for num_iters=5, safety_factor=2e-2, cushion=2)
// From https://arxiv.org/pdf/2505.16932
// =============================================================================

const POLAR_EXPRESS_COEFFS: [(f64, f64, f64); 5] = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
];

// =============================================================================
// ParamGroup: configuration for a group of parameters
// =============================================================================

/// The kind of optimizer to use for a parameter group.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamGroupKind {
    /// Standard AdamW optimizer (for embeddings, biases, scalars).
    AdamW,
    /// Muon optimizer (MomentUm Orthogonalized by Newton-schulz) for 2D matrix params.
    Muon,
}

/// Configuration and state for one group of parameters.
///
/// For AdamW groups: uses lr, betas, eps, weight_decay.
/// For Muon groups: uses lr, momentum, ns_steps, beta2, weight_decay.
#[derive(Debug, Clone)]
pub struct ParamGroup {
    /// Which optimizer algorithm to use.
    pub kind: ParamGroupKind,
    /// Learning rate.
    pub lr: f64,
    /// AdamW betas (beta1, beta2). Only used when kind == AdamW.
    pub betas: (f64, f64),
    /// AdamW epsilon for numerical stability. Only used when kind == AdamW.
    pub eps: f64,
    /// Weight decay coefficient (used by both AdamW and Muon).
    pub weight_decay: f64,
    /// Muon momentum coefficient. Only used when kind == Muon.
    pub momentum: f64,
    /// Number of Newton-Schulz / Polar Express iteration steps. Only used when kind == Muon.
    pub ns_steps: usize,
    /// Muon second moment beta for variance reduction (NorMuon). Only used when kind == Muon.
    pub beta2: f64,
}

impl Default for ParamGroup {
    fn default() -> Self {
        Self {
            kind: ParamGroupKind::AdamW,
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.95,
            ns_steps: 5,
            beta2: 0.95,
        }
    }
}

// =============================================================================
// AdamW optimizer state for a single parameter
// =============================================================================

/// Per-parameter state for AdamW.
#[derive(Debug)]
struct AdamWState {
    /// Step counter (number of updates applied).
    step: u64,
    /// First moment estimate (exponential moving average of gradients).
    exp_avg: Tensor,
    /// Second moment estimate (exponential moving average of squared gradients).
    exp_avg_sq: Tensor,
}

// =============================================================================
// Muon optimizer state for a group of parameters
// =============================================================================

/// Per-group state for Muon (shared across all params in the group).
#[derive(Debug)]
struct MuonState {
    /// Momentum buffer: shape (num_params, rows, cols).
    momentum_buffer: Tensor,
    /// Factored second moment buffer for variance reduction (NorMuon).
    /// Shape: (num_params, rows, 1) if rows >= cols, else (num_params, 1, cols).
    second_momentum_buffer: Tensor,
}

// =============================================================================
// AdamW step
// =============================================================================

/// AdamW step: weight_decay -> momentum update -> bias correction -> param update.
///
/// Implements the decoupled weight decay variant from
/// <https://arxiv.org/abs/1711.05101>.
///
/// # Arguments
/// * `param` - The parameter tensor to update (modified in-place via returned tensor).
/// * `grad` - Gradient tensor, same shape as `param`.
/// * `exp_avg` - First moment estimate, same shape as `param`.
/// * `exp_avg_sq` - Second moment estimate, same shape as `param`.
/// * `step` - Current step count (1-indexed after increment).
/// * `lr` - Learning rate.
/// * `beta1` - Exponential decay rate for first moment.
/// * `beta2` - Exponential decay rate for second moment.
/// * `eps` - Small constant for numerical stability.
/// * `wd` - Weight decay coefficient.
///
/// Returns the updated (param, exp_avg, exp_avg_sq) tensors.
pub fn adamw_step(
    param: &Tensor,
    grad: &Tensor,
    exp_avg: &Tensor,
    exp_avg_sq: &Tensor,
    step: u64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    // Weight decay (decoupled, applied before the update)
    // p = p * (1 - lr * wd)
    let param = (param * (1.0 - lr * wd))?;

    // Update running averages using lerp: exp_avg = exp_avg * beta1 + grad * (1 - beta1)
    let exp_avg = ((exp_avg * beta1)? + (grad * (1.0 - beta1))?)?;

    // exp_avg_sq = exp_avg_sq * beta2 + grad^2 * (1 - beta2)
    let grad_sq = grad.sqr()?;
    let exp_avg_sq = ((exp_avg_sq * beta2)? + (grad_sq * (1.0 - beta2))?)?;

    // Bias corrections
    let bias1 = 1.0 - beta1.powi(step as i32);
    let bias2 = 1.0 - beta2.powi(step as i32);

    // Compute denominator: sqrt(exp_avg_sq / bias2) + eps
    let denom = ((&exp_avg_sq / bias2)?.sqrt()? + eps)?;

    // Step size
    let step_size = lr / bias1;

    // param = param - step_size * (exp_avg / denom)
    let update = (&exp_avg / &denom)?;
    let param = (param - (update * step_size)?)?;

    Ok((param, exp_avg, exp_avg_sq))
}

// =============================================================================
// Polar Express orthogonalization
// =============================================================================

/// Polar Express orthogonalization with hardcoded coefficients.
///
/// Newton-Schulz iteration variant that computes an approximate polar decomposition.
/// Produces something like US'V^T where S' is diagonal with entries ~ Uniform(0.5, 1.5),
/// which empirically works as well as UV^T for training.
///
/// From: <https://arxiv.org/pdf/2505.16932>
///
/// # Arguments
/// * `g` - Input gradient tensor, shape (batch, rows, cols) in bf16/f32.
/// * `ns_steps` - Number of iteration steps (up to 5, using hardcoded coefficients).
///
/// Returns the orthogonalized tensor.
fn polar_express(g: &Tensor, ns_steps: usize) -> Result<Tensor> {
    let dims = g.dims();
    let ndim = dims.len();
    let rows = dims[ndim - 2];
    let cols = dims[ndim - 1];

    // Normalize: X = g / (||g||_F * 1.02 + 1e-6)
    // Compute Frobenius norm over last two dims
    let g_sq = g.sqr()?;
    // Sum over last dim, then over second-to-last dim
    let norm = g_sq.sum_keepdim(ndim - 1)?.sum_keepdim(ndim - 2)?.sqrt()?;
    let mut x = g.broadcast_div(&((&norm * 1.02)? + 1e-6)?)?;

    let steps = ns_steps.min(POLAR_EXPRESS_COEFFS.len());

    if rows > cols {
        // Tall matrix path: A = X^T @ X, B = b*A + c*(A@A), X = a*X + X@B
        for i in 0..steps {
            let (a, b, c) = POLAR_EXPRESS_COEFFS[i];
            // A = X^T @ X  (shape: ..., cols, cols)
            let a_mat = x.t()?.matmul(&x)?;
            // B = b * A + c * (A @ A)
            let a_sq = a_mat.matmul(&a_mat)?;
            let b_mat = ((&a_mat * b)? + (&a_sq * c)?)?;
            // X = a * X + X @ B
            x = ((&x * a)? + x.matmul(&b_mat)?)?;
        }
    } else {
        // Wide matrix (or square) path: A = X @ X^T, B = b*A + c*(A@A), X = a*X + B@X
        for i in 0..steps {
            let (a, b, c) = POLAR_EXPRESS_COEFFS[i];
            // A = X @ X^T  (shape: ..., rows, rows)
            let a_mat = x.matmul(&x.t()?)?;
            // B = b * A + c * (A @ A)
            let a_sq = a_mat.matmul(&a_mat)?;
            let b_mat = ((&a_mat * b)? + (&a_sq * c)?)?;
            // X = a * X + B @ X
            x = ((&x * a)? + b_mat.matmul(&x)?)?;
        }
    }

    Ok(x)
}

// =============================================================================
// Muon step
// =============================================================================

/// Muon step: Nesterov momentum -> Polar Express orthogonalization ->
/// NorMuon variance reduction -> cautious weight decay + parameter update.
///
/// MomentUm Orthogonalized by Newton-schulz.
/// <https://kellerjordan.github.io/posts/muon/>
///
/// Internally runs standard SGD-momentum, then performs orthogonalization
/// post-processing where each 2D parameter's update is replaced with
/// the nearest orthogonal matrix via Polar Express iteration.
///
/// # Arguments
/// * `stacked_grads` - Stacked gradients, shape (num_params, rows, cols).
/// * `stacked_params` - Stacked parameters, shape (num_params, rows, cols).
/// * `momentum_buffer` - First moment buffer, shape (num_params, rows, cols).
/// * `second_momentum_buffer` - Factored second moment for variance reduction.
/// * `momentum_coeff` - Momentum coefficient for Nesterov momentum.
/// * `lr` - Learning rate (already scaled by aspect ratio).
/// * `wd` - Weight decay coefficient.
/// * `beta2` - Beta2 for second moment EMA in variance reduction.
/// * `ns_steps` - Number of Polar Express iteration steps.
/// * `red_dim` - Reduction dimension for variance: -1 (last) or -2 (second-to-last).
///
/// Returns updated (stacked_params, momentum_buffer, second_momentum_buffer).
pub fn muon_step(
    stacked_grads: &Tensor,
    stacked_params: &Tensor,
    momentum_buffer: &Tensor,
    second_momentum_buffer: &Tensor,
    momentum_coeff: f64,
    lr: f64,
    wd: f64,
    beta2: f64,
    ns_steps: usize,
    red_dim: i64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dims = stacked_grads.dims();
    let ndim = dims.len();

    // ---- Nesterov momentum ----
    // momentum_buffer = momentum_buffer * momentum + grads * (1 - momentum)
    let momentum_buffer_new =
        ((momentum_buffer * momentum_coeff)? + (stacked_grads * (1.0 - momentum_coeff))?)?;
    // g = grads * (1 - momentum) + momentum_buffer * momentum  (Nesterov lookahead)
    let g = ((stacked_grads * (1.0 - momentum_coeff))? + (&momentum_buffer_new * momentum_coeff)?)?;

    // ---- Polar Express orthogonalization ----
    let g = polar_express(&g, ns_steps)?;

    // ---- NorMuon variance reduction ----
    // Compute per-neuron/column variance and normalize update scales
    // red_dim is -1 or -2 relative to the end

    // Determine the actual dimension index
    let actual_red_dim = if red_dim < 0 {
        (ndim as i64 + red_dim) as usize
    } else {
        red_dim as usize
    };
    let red_dim_size = dims[actual_red_dim] as f64;

    // v_mean = mean(g^2, dim=red_dim, keepdim=True)
    let g_sq = g.sqr()?;
    let v_mean = (g_sq.sum_keepdim(actual_red_dim)? / red_dim_size)?;

    // v_norm_sq = sum(v_mean, dim=(-2,-1), keepdim=True) * red_dim_size
    let v_norm_sq_inner = v_mean.sum_keepdim(ndim - 2)?.sum_keepdim(ndim - 1)?;
    let v_norm_sq = (&v_norm_sq_inner * red_dim_size)?;
    let v_norm = v_norm_sq.sqrt()?;

    // second_momentum_buffer = lerp(second_momentum_buffer, v_mean, 1 - beta2)
    let second_momentum_buffer_new =
        ((second_momentum_buffer * beta2)? + (&v_mean * (1.0 - beta2))?)?;

    // step_size = 1 / sqrt(clamp(second_momentum_buffer, min=1e-10))
    let step_size = second_momentum_buffer_new.clamp(1e-10, f64::MAX)?.sqrt()?.recip()?;

    // scaled_sq_sum = (v_mean * red_dim_size) * step_size^2
    let step_size_sq = step_size.sqr()?;
    let scaled_sq_sum = ((&v_mean * red_dim_size)? * &step_size_sq)?;

    // v_norm_new = sqrt(sum(scaled_sq_sum, dim=(-2,-1), keepdim=True))
    let v_norm_new = scaled_sq_sum
        .sum_keepdim(ndim - 2)?
        .sum_keepdim(ndim - 1)?
        .sqrt()?;

    // final_scale = step_size * (v_norm / clamp(v_norm_new, min=1e-10))
    let v_norm_new_clamped = v_norm_new.clamp(1e-10, f64::MAX)?;
    let ratio = v_norm.broadcast_div(&v_norm_new_clamped)?;
    let final_scale = step_size.broadcast_mul(&ratio)?;

    // g = g * final_scale
    let g = g.broadcast_mul(&final_scale)?;

    // ---- Cautious weight decay + parameter update ----
    // mask = (g * params) >= 0
    let alignment = (&g * stacked_params)?;
    let zeros = alignment.zeros_like()?;
    let mask = alignment.ge(&zeros)?.to_dtype(g.dtype())?;

    // params = params - lr * g - lr * wd * params * mask
    let wd_term = ((stacked_params * &mask)? * (lr * wd))?;
    let stacked_params_new = (stacked_params - (&g * lr)? - wd_term)?;

    Ok((stacked_params_new, momentum_buffer_new, second_momentum_buffer_new))
}

// =============================================================================
// MuonAdamW combined optimizer
// =============================================================================

/// Per-parameter AdamW state stored in the optimizer.
struct AdamWParamEntry {
    state: Option<AdamWState>,
}

/// Combined optimizer: Muon for 2D matrix params, AdamW for others.
///
/// Single-GPU version. Used mostly for reference, debugging and testing.
///
/// The Muon optimizer should not be used for the embedding layer, the final
/// fully connected layer, or any {0,1}-D parameters; those should all be
/// optimized by a standard method (e.g., AdamW).
///
/// # Example
/// ```ignore
/// let adamw_group = ParamGroup {
///     kind: ParamGroupKind::AdamW,
///     lr: 1e-3,
///     betas: (0.9, 0.999),
///     eps: 1e-8,
///     weight_decay: 0.01,
///     ..Default::default()
/// };
///
/// let muon_group = ParamGroup {
///     kind: ParamGroupKind::Muon,
///     lr: 0.02,
///     momentum: 0.95,
///     ns_steps: 5,
///     beta2: 0.95,
///     weight_decay: 0.01,
///     ..Default::default()
/// };
///
/// let mut optimizer = MuonAdamW::new(vec![
///     (adamw_group, embedding_params),
///     (muon_group, matrix_params),
/// ]);
///
/// // In training loop:
/// optimizer.step(&gradients)?;
/// ```
pub struct MuonAdamW {
    /// Parameter groups: each is a (config, params) pair.
    /// For AdamW groups, params are individual tensors.
    /// For Muon groups, all params must have the same shape (they get stacked).
    groups: Vec<OptimizerGroup>,
}

/// Internal representation of one parameter group with its state.
struct OptimizerGroup {
    /// Configuration for this group.
    config: ParamGroup,
    /// The parameter tensors in this group.
    params: Vec<Tensor>,
    /// Per-parameter AdamW state (only for AdamW groups).
    adamw_states: Vec<AdamWParamEntry>,
    /// Group-level Muon state (only for Muon groups).
    muon_state: Option<MuonState>,
}

impl MuonAdamW {
    /// Create a new MuonAdamW optimizer.
    ///
    /// # Arguments
    /// * `param_groups` - List of (ParamGroup config, Vec of parameter tensors).
    ///   For Muon groups, all parameters must have the same shape.
    pub fn new(param_groups: Vec<(ParamGroup, Vec<Tensor>)>) -> Self {
        let groups = param_groups
            .into_iter()
            .map(|(config, params)| {
                let adamw_states = if config.kind == ParamGroupKind::AdamW {
                    params.iter().map(|_| AdamWParamEntry { state: None }).collect()
                } else {
                    Vec::new()
                };
                OptimizerGroup {
                    config,
                    params,
                    adamw_states,
                    muon_state: None,
                }
            })
            .collect();
        Self { groups }
    }

    /// Perform one optimization step.
    ///
    /// # Arguments
    /// * `all_grads` - Gradients for each group, in the same order as param_groups.
    ///   Each inner Vec has one gradient tensor per parameter in that group.
    ///
    /// Returns updated parameter tensors in the same structure.
    pub fn step(&mut self, all_grads: &[Vec<Tensor>]) -> Result<Vec<Vec<Tensor>>> {
        if all_grads.len() != self.groups.len() {
            bail!(
                "Expected {} gradient groups, got {}",
                self.groups.len(),
                all_grads.len()
            );
        }

        let mut all_updated = Vec::with_capacity(self.groups.len());

        for (group_idx, grads) in all_grads.iter().enumerate() {
            let group = &mut self.groups[group_idx];
            match group.config.kind {
                ParamGroupKind::AdamW => {
                    let updated = Self::step_adamw(group, grads)?;
                    all_updated.push(updated);
                }
                ParamGroupKind::Muon => {
                    let updated = Self::step_muon(group, grads)?;
                    all_updated.push(updated);
                }
            }
        }

        Ok(all_updated)
    }

    /// AdamW update for each param in the group individually.
    ///
    /// Lazy-initializes state on first call, then applies:
    /// weight_decay -> momentum update -> bias correction -> param update.
    fn step_adamw(group: &mut OptimizerGroup, grads: &[Tensor]) -> Result<Vec<Tensor>> {
        let config = &group.config;
        let mut updated_params = Vec::with_capacity(group.params.len());

        for (i, (param, grad)) in group.params.iter().zip(grads.iter()).enumerate() {
            // Lazy init state
            let entry = &mut group.adamw_states[i];
            if entry.state.is_none() {
                entry.state = Some(AdamWState {
                    step: 0,
                    exp_avg: param.zeros_like()?,
                    exp_avg_sq: param.zeros_like()?,
                });
            }
            let state = entry.state.as_mut().unwrap();
            state.step += 1;

            // Run AdamW step
            let (new_param, new_exp_avg, new_exp_avg_sq) = adamw_step(
                param,
                grad,
                &state.exp_avg,
                &state.exp_avg_sq,
                state.step,
                config.lr,
                config.betas.0,
                config.betas.1,
                config.eps,
                config.weight_decay,
            )?;

            state.exp_avg = new_exp_avg;
            state.exp_avg_sq = new_exp_avg_sq;
            updated_params.push(new_param);
        }

        // Update stored params
        group.params = updated_params.clone();
        Ok(updated_params)
    }

    /// Muon update for all params in the group (stacked for efficiency).
    ///
    /// All params in the group must have the same shape. They are stacked
    /// into a single tensor, processed together through momentum -> polar express ->
    /// variance reduction -> cautious update, then unstacked back.
    fn step_muon(group: &mut OptimizerGroup, grads: &[Tensor]) -> Result<Vec<Tensor>> {
        if group.params.is_empty() {
            return Ok(Vec::new());
        }

        let config = &group.config;
        let num_params = group.params.len();
        let shape = group.params[0].dims().to_vec();
        let device = group.params[0].device().clone();
        let dtype = group.params[0].dtype();

        // Lazy init group-level Muon state
        if group.muon_state.is_none() {
            let rows = shape[shape.len() - 2];
            let cols = shape[shape.len() - 1];

            // Momentum buffer: (num_params, rows, cols)
            let momentum_shape: Vec<usize> =
                std::iter::once(num_params).chain(shape.iter().copied()).collect();
            let momentum_buffer =
                Tensor::zeros(&momentum_shape[..], dtype, &device)?;

            // Second momentum buffer is factored per-row or per-column
            let state_shape = if rows >= cols {
                vec![num_params, rows, 1]
            } else {
                vec![num_params, 1, cols]
            };
            let second_momentum_buffer =
                Tensor::zeros(&state_shape[..], dtype, &device)?;

            group.muon_state = Some(MuonState {
                momentum_buffer,
                second_momentum_buffer,
            });
        }

        let muon_state = group.muon_state.as_ref().unwrap();
        let rows = shape[shape.len() - 2];
        let cols = shape[shape.len() - 1];
        let red_dim: i64 = if rows >= cols { -1 } else { -2 };

        // Stack grads and params
        let stacked_grads = Tensor::stack(grads, 0)?;
        let stacked_params = Tensor::stack(&group.params, 0)?;

        // Scale learning rate by aspect ratio: lr * max(1.0, rows/cols)^0.5
        let aspect = (rows as f64 / cols as f64).max(1.0).sqrt();
        let scaled_lr = config.lr * aspect;

        // Run Muon step
        let (new_stacked_params, new_momentum_buffer, new_second_momentum_buffer) = muon_step(
            &stacked_grads,
            &stacked_params,
            &muon_state.momentum_buffer,
            &muon_state.second_momentum_buffer,
            config.momentum,
            scaled_lr,
            config.weight_decay,
            config.beta2,
            config.ns_steps,
            red_dim,
        )?;

        // Update Muon state
        let muon_state = group.muon_state.as_mut().unwrap();
        muon_state.momentum_buffer = new_momentum_buffer;
        muon_state.second_momentum_buffer = new_second_momentum_buffer;

        // Unstack back to individual params
        let mut updated_params = Vec::with_capacity(num_params);
        for i in 0..num_params {
            let p = new_stacked_params.get(i)?;
            updated_params.push(p);
        }

        // Update stored params
        group.params = updated_params.clone();
        Ok(updated_params)
    }

    /// Get a reference to the current parameter tensors for a given group index.
    pub fn params(&self, group_idx: usize) -> &[Tensor] {
        &self.groups[group_idx].params
    }

    /// Get the number of parameter groups.
    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// Update the learning rate for all groups (useful for learning rate scheduling).
    pub fn set_lr(&mut self, group_idx: usize, lr: f64) {
        self.groups[group_idx].config.lr = lr;
    }

    /// Get the current learning rate for a group.
    pub fn get_lr(&self, group_idx: usize) -> f64 {
        self.groups[group_idx].config.lr
    }

    /// Get a reference to the config for a given group.
    pub fn config(&self, group_idx: usize) -> &ParamGroup {
        &self.groups[group_idx].config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_adamw_step_basic() -> Result<()> {
        let device = Device::Cpu;
        let param = Tensor::randn(0.0f32, 1.0, &[4, 4], &device)?;
        let grad = Tensor::randn(0.0f32, 1.0, &[4, 4], &device)?;
        let exp_avg = Tensor::zeros(&[4, 4], DType::F32, &device)?;
        let exp_avg_sq = Tensor::zeros(&[4, 4], DType::F32, &device)?;

        let (new_param, new_exp_avg, new_exp_avg_sq) =
            adamw_step(&param, &grad, &exp_avg, &exp_avg_sq, 1, 1e-3, 0.9, 0.999, 1e-8, 0.01)?;

        // Verify shapes are preserved
        assert_eq!(new_param.dims(), &[4, 4]);
        assert_eq!(new_exp_avg.dims(), &[4, 4]);
        assert_eq!(new_exp_avg_sq.dims(), &[4, 4]);

        // Verify the parameter actually changed
        let diff = (&param - &new_param)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert!(diff > 0.0, "Parameter should have been updated");

        Ok(())
    }

    #[test]
    fn test_polar_express_shape() -> Result<()> {
        let device = Device::Cpu;

        // Test with wide matrix
        let g = Tensor::randn(0.0f32, 1.0, &[2, 4, 8], &device)?;
        let result = polar_express(&g, 5)?;
        assert_eq!(result.dims(), &[2, 4, 8]);

        // Test with tall matrix
        let g = Tensor::randn(0.0f32, 1.0, &[2, 8, 4], &device)?;
        let result = polar_express(&g, 5)?;
        assert_eq!(result.dims(), &[2, 8, 4]);

        Ok(())
    }

    #[test]
    fn test_muon_adamw_combined() -> Result<()> {
        let device = Device::Cpu;

        // Create some "embedding" params for AdamW
        let embed_param = Tensor::randn(0.0f32, 1.0, &[32, 16], &device)?;
        let embed_grad = Tensor::randn(0.0f32, 1.0, &[32, 16], &device)?;

        // Create some "matrix" params for Muon (same shape required)
        let mat_param1 = Tensor::randn(0.0f32, 1.0, &[8, 16], &device)?;
        let mat_param2 = Tensor::randn(0.0f32, 1.0, &[8, 16], &device)?;
        let mat_grad1 = Tensor::randn(0.0f32, 1.0, &[8, 16], &device)?;
        let mat_grad2 = Tensor::randn(0.0f32, 1.0, &[8, 16], &device)?;

        let adamw_config = ParamGroup {
            kind: ParamGroupKind::AdamW,
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.01,
            ..Default::default()
        };

        let muon_config = ParamGroup {
            kind: ParamGroupKind::Muon,
            lr: 0.02,
            momentum: 0.95,
            ns_steps: 5,
            beta2: 0.95,
            weight_decay: 0.01,
            ..Default::default()
        };

        let mut optimizer = MuonAdamW::new(vec![
            (adamw_config, vec![embed_param]),
            (muon_config, vec![mat_param1, mat_param2]),
        ]);

        // Run one step
        let grads = vec![
            vec![embed_grad],
            vec![mat_grad1, mat_grad2],
        ];

        let updated = optimizer.step(&grads)?;
        assert_eq!(updated.len(), 2);
        assert_eq!(updated[0].len(), 1);  // 1 AdamW param
        assert_eq!(updated[1].len(), 2);  // 2 Muon params

        // Verify shapes preserved
        assert_eq!(updated[0][0].dims(), &[32, 16]);
        assert_eq!(updated[1][0].dims(), &[8, 16]);
        assert_eq!(updated[1][1].dims(), &[8, 16]);

        Ok(())
    }
}
