//! Functions for evaluating the CORE metric, as described in the DCLM paper.
//!
//! Port of nanochat/core_eval.py.
//! <https://arxiv.org/abs/2406.11794>
//!
//! Handles multiple-choice, schema, and language-modeling task types.

use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Module, Tensor, D};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::gpt::GPT;
use crate::tokenizer::NanoChatTokenizer;

// ---------------------------------------------------------------------------
// Prompt rendering utilities
// ---------------------------------------------------------------------------

/// A single evaluation item loaded from a task dataset.
/// Fields correspond to the JSON structure used by each task type.
#[derive(Debug, Clone)]
pub struct EvalItem {
    /// For multiple-choice: the question text.
    pub query: Option<String>,
    /// For multiple-choice: the list of answer choices.
    pub choices: Option<Vec<String>>,
    /// For schema: list of context options.
    pub context_options: Option<Vec<String>>,
    /// For schema / language-modeling: continuation text.
    pub continuation: Option<String>,
    /// For language-modeling: context text.
    pub context: Option<String>,
    /// Index of the correct answer (multiple-choice and schema).
    pub gold: Option<usize>,
}

/// Metadata describing a task.
#[derive(Debug, Clone)]
pub struct TaskMeta {
    pub task_type: TaskType,
    pub num_fewshot: usize,
    pub continuation_delimiter: String,
}

/// The three supported task types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskType {
    MultipleChoice,
    Schema,
    LanguageModeling,
}

// ---------------------------------------------------------------------------
// Template rendering
//
// The Python code uses Jinja2 templates. We replicate the same logic with
// simple string formatting -- the templates are small and deterministic.
// ---------------------------------------------------------------------------

/// Render complete prompts for a **multiple choice** question.
///
/// Returns one prompt string per answer choice. The few-shot examples share
/// a common prefix; only the final continuation differs.
pub fn render_prompts_mc(
    item: &EvalItem,
    continuation_delimiter: &str,
    fewshot_examples: &[EvalItem],
) -> Vec<String> {
    let query = item.query.as_deref().unwrap_or("");
    let choices = item.choices.as_ref().map(|v| v.as_slice()).unwrap_or(&[]);

    // Build the few-shot prefix
    let mut prefix = String::new();
    for ex in fewshot_examples {
        let ex_query = ex.query.as_deref().unwrap_or("");
        let ex_gold = ex.gold.unwrap_or(0);
        let ex_answer = ex
            .choices
            .as_ref()
            .and_then(|c| c.get(ex_gold))
            .map(|s| s.as_str())
            .unwrap_or("");
        prefix.push_str(ex_query);
        prefix.push_str(continuation_delimiter);
        prefix.push_str(ex_answer);
        prefix.push_str("\n\n");
    }

    // One prompt per choice
    choices
        .iter()
        .map(|choice| {
            format!("{prefix}{query}{continuation_delimiter}{choice}")
        })
        .collect()
}

/// Render complete prompts for a **schema** question.
pub fn render_prompts_schema(
    item: &EvalItem,
    continuation_delimiter: &str,
    fewshot_examples: &[EvalItem],
) -> Vec<String> {
    let continuation = item.continuation.as_deref().unwrap_or("");
    let context_options = item
        .context_options
        .as_ref()
        .map(|v| v.as_slice())
        .unwrap_or(&[]);

    // Build the few-shot prefix
    let mut prefix = String::new();
    for ex in fewshot_examples {
        let ex_gold = ex.gold.unwrap_or(0);
        let ex_context = ex
            .context_options
            .as_ref()
            .and_then(|c| c.get(ex_gold))
            .map(|s| s.as_str())
            .unwrap_or("");
        let ex_cont = ex.continuation.as_deref().unwrap_or("");
        prefix.push_str(ex_context);
        prefix.push_str(continuation_delimiter);
        prefix.push_str(ex_cont);
        prefix.push_str("\n\n");
    }

    context_options
        .iter()
        .map(|ctx| {
            format!("{prefix}{ctx}{continuation_delimiter}{continuation}")
        })
        .collect()
}

/// Render complete prompts for a **language modeling** task.
///
/// Returns exactly two prompts: `[prompt_without_continuation, prompt_with_continuation]`.
pub fn render_prompts_lm(
    item: &EvalItem,
    continuation_delimiter: &str,
    fewshot_examples: &[EvalItem],
) -> Vec<String> {
    let item_context = item.context.as_deref().unwrap_or("").trim();
    let item_continuation = item.continuation.as_deref().unwrap_or("");

    let mut prefix = String::new();
    for ex in fewshot_examples {
        let ex_ctx = ex.context.as_deref().unwrap_or("").trim();
        let ex_cont = ex.continuation.as_deref().unwrap_or("");
        prefix.push_str(ex_ctx);
        prefix.push_str(continuation_delimiter);
        prefix.push_str(ex_cont);
        prefix.push_str("\n\n");
    }

    let prompt_without = format!("{prefix}{item_context}{continuation_delimiter}");
    let prompt_without = prompt_without.trim().to_string();
    let prompt_with = format!("{prefix}{item_context}{continuation_delimiter}{item_continuation}");

    vec![prompt_without, prompt_with]
}

// ---------------------------------------------------------------------------
// Sequence utilities
// ---------------------------------------------------------------------------

/// Find the length of the common prefix (direction=Left) or suffix
/// (direction=Right) across a set of token sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Left,
    Right,
}

pub fn find_common_length(token_sequences: &[Vec<u32>], direction: Direction) -> usize {
    if token_sequences.is_empty() {
        return 0;
    }
    let min_len = token_sequences.iter().map(|s| s.len()).min().unwrap_or(0);

    for i in 0..min_len {
        let _idx = match direction {
            Direction::Left => i,
            Direction::Right => {
                // Access from the end
                // We compare token_sequences[0][len-1-i] etc.
                0 // placeholder, handled below
            }
        };

        let token = match direction {
            Direction::Left => token_sequences[0][i],
            Direction::Right => {
                let len0 = token_sequences[0].len();
                token_sequences[0][len0 - 1 - i]
            }
        };

        let all_same = token_sequences.iter().all(|seq| {
            match direction {
                Direction::Left => seq[i] == token,
                Direction::Right => {
                    let len = seq.len();
                    seq[len - 1 - i] == token
                }
            }
        });

        if !all_same {
            return i;
        }
    }
    min_len
}

/// Stack a list of variable-length token sequences into a 2D tensor,
/// padding shorter sequences with `pad_token_id` on the right.
pub fn stack_sequences(tokens: &[Vec<u32>], pad_token_id: u32, device: &Device) -> Result<Tensor> {
    let bsz = tokens.len();
    let seq_len = tokens.iter().map(|x| x.len()).max().unwrap_or(0);

    // Create a flat vector filled with pad, then overlay actual tokens
    let mut data = vec![pad_token_id; bsz * seq_len];
    for (i, seq) in tokens.iter().enumerate() {
        for (j, &tok) in seq.iter().enumerate() {
            data[i * seq_len + j] = tok;
        }
    }

    let tensor = Tensor::from_vec(data, (bsz, seq_len), device)?;
    Ok(tensor)
}

// ---------------------------------------------------------------------------
// Batching utilities
// ---------------------------------------------------------------------------

/// Batch sequences for a **multiple-choice** task.
///
/// Returns `(tokens, start_indices, end_indices)`.
pub fn batch_sequences_mc(
    tokenizer: &NanoChatTokenizer,
    prompts: &[String],
) -> Result<(Vec<Vec<u32>>, Vec<usize>, Vec<usize>)> {
    let bos = tokenizer.bos_token_id();
    let tokens: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| tokenizer.encode_with_bos(p, bos))
        .collect();

    let answer_start_idx = find_common_length(&tokens, Direction::Left);
    let start_indices = vec![answer_start_idx; prompts.len()];
    let end_indices: Vec<usize> = tokens.iter().map(|t| t.len()).collect();

    Ok((tokens, start_indices, end_indices))
}

/// Batch sequences for a **schema** task.
pub fn batch_sequences_schema(
    tokenizer: &NanoChatTokenizer,
    prompts: &[String],
) -> Result<(Vec<Vec<u32>>, Vec<usize>, Vec<usize>)> {
    let bos = tokenizer.bos_token_id();
    let tokens: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| tokenizer.encode_with_bos(p, bos))
        .collect();

    let suffix_length = find_common_length(&tokens, Direction::Right);
    let end_indices: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
    let start_indices: Vec<usize> = end_indices.iter().map(|ei| ei - suffix_length).collect();

    Ok((tokens, start_indices, end_indices))
}

/// Batch sequences for a **language modeling** task.
///
/// Returns batch-size-1 tensors since LM tasks have only the "with continuation" prompt.
pub fn batch_sequences_lm(
    tokenizer: &NanoChatTokenizer,
    prompts: &[String],
) -> Result<(Vec<Vec<u32>>, Vec<usize>, Vec<usize>)> {
    assert!(
        prompts.len() == 2,
        "LM tasks require exactly 2 prompts (without/with continuation)"
    );

    let bos = tokenizer.bos_token_id();
    let tokens_without = tokenizer.encode_with_bos(&prompts[0], bos);
    let tokens_with = tokenizer.encode_with_bos(&prompts[1], bos);

    let start_idx = tokens_without.len();
    let end_idx = tokens_with.len();

    assert!(
        start_idx < end_idx,
        "prompt without is supposed to be a prefix of prompt with"
    );
    assert!(
        tokens_without == tokens_with[..start_idx],
        "prompt without is supposed to be a prefix of prompt with"
    );

    Ok((vec![tokens_with], vec![start_idx], vec![end_idx]))
}

// ---------------------------------------------------------------------------
// Model forward pass
// ---------------------------------------------------------------------------

/// Forward the model on a BxT tensor of token ids.
///
/// Returns `(losses, predictions)`:
/// - `losses`: BxT tensor of per-token cross-entropy losses. The last column
///   is set to NaN because there is no autoregressive target for it.
/// - `predictions`: BxT tensor of argmax token predictions.
pub fn forward_model(model: &GPT, input_ids: &Tensor, device: &Device) -> Result<(Tensor, Tensor)> {
    let (batch_size, seq_len) = input_ids.dims2()?;

    // Forward pass: get logits of shape (B, T, V)
    let logits = model.forward(input_ids)?;

    // Roll input_ids left by 1 to get autoregressive targets
    // target_ids[b][t] = input_ids[b][t+1], with the last position wrapping
    let target_ids = {
        let shifted = input_ids.i((.., 1..))?.contiguous()?;
        let first = input_ids.i((.., ..1))?;
        Tensor::cat(&[&shifted, &first], 1)?
    };

    // Compute cross-entropy loss at all positions
    let flat_logits = logits.reshape((batch_size * seq_len, ()))?;
    let flat_targets = target_ids.reshape(batch_size * seq_len)?;
    let flat_targets_u32 = flat_targets.to_dtype(DType::U32)?;

    let losses = candle_nn::loss::cross_entropy(&flat_logits, &flat_targets_u32)?;
    let losses = losses.reshape((batch_size, seq_len))?;

    // Set last column to NaN (no autoregressive loss there)
    // We do this by creating a mask
    let nan_col = Tensor::new(vec![f32::NAN; batch_size], device)?
        .reshape((batch_size, 1))?;
    let valid_losses = losses.i((.., ..seq_len - 1))?;
    let losses = Tensor::cat(&[&valid_losses, &nan_col], 1)?;

    // Argmax predictions at each position
    let predictions = logits.argmax(D::Minus1)?;

    Ok((losses, predictions))
}

// ---------------------------------------------------------------------------
// Single example evaluation
// ---------------------------------------------------------------------------

/// Evaluate a single example from a task dataset.
///
/// Returns `true` if the model's prediction is correct.
pub fn evaluate_example(
    idx: usize,
    model: &GPT,
    tokenizer: &NanoChatTokenizer,
    data: &[EvalItem],
    device: &Device,
    task_meta: &TaskMeta,
    max_seq_len: Option<usize>,
) -> Result<bool> {
    let item = &data[idx];
    let task_type = task_meta.task_type;
    let num_fewshot = task_meta.num_fewshot;
    let continuation_delimiter = &task_meta.continuation_delimiter;

    // Sample few-shot examples (excluding current item)
    let fewshot_examples: Vec<EvalItem> = if num_fewshot > 0 {
        let mut rng = StdRng::seed_from_u64(1234 + idx as u64);
        let mut available: Vec<usize> = (0..data.len()).filter(|&i| i != idx).collect();
        available.shuffle(&mut rng);
        available
            .into_iter()
            .take(num_fewshot)
            .map(|i| data[i].clone())
            .collect()
    } else {
        Vec::new()
    };

    // Render prompts and batch sequences based on task type
    let (mut tokens, mut start_idxs, mut end_idxs) = match task_type {
        TaskType::MultipleChoice => {
            let prompts = render_prompts_mc(item, continuation_delimiter, &fewshot_examples);
            batch_sequences_mc(tokenizer, &prompts)?
        }
        TaskType::Schema => {
            let prompts = render_prompts_schema(item, continuation_delimiter, &fewshot_examples);
            batch_sequences_schema(tokenizer, &prompts)?
        }
        TaskType::LanguageModeling => {
            let prompts = render_prompts_lm(item, continuation_delimiter, &fewshot_examples);
            batch_sequences_lm(tokenizer, &prompts)?
        }
    };

    // Truncate sequences that exceed the model's max sequence length
    if let Some(max_tokens) = max_seq_len {
        let mut new_tokens = Vec::new();
        let mut new_start = Vec::new();
        let mut new_end = Vec::new();
        for ((t, s), e) in tokens
            .iter()
            .zip(start_idxs.iter())
            .zip(end_idxs.iter())
        {
            if t.len() > max_tokens {
                let num_to_crop = t.len() - max_tokens;
                new_tokens.push(t[num_to_crop..].to_vec());
                new_start.push(s - num_to_crop);
                new_end.push(e - num_to_crop);
            } else {
                new_tokens.push(t.clone());
                new_start.push(*s);
                new_end.push(*e);
            }
        }
        tokens = new_tokens;
        start_idxs = new_start;
        end_idxs = new_end;
    }

    // Stack into a batch
    let pad_token_id = tokenizer.bos_token_id();
    let input_ids = stack_sequences(&tokens, pad_token_id, device)?;

    // Forward
    let (losses, predictions) = forward_model(model, &input_ids, device)?;

    // Evaluate correctness
    let is_correct = match task_type {
        TaskType::LanguageModeling => {
            // LM task is always batch size 1
            let si = start_idxs[0];
            let ei = end_idxs[0];
            // predictions[i] predicts input_ids[i+1] autoregressively
            let predicted = predictions.i((0, si - 1..ei - 1))?.to_vec1::<u32>()?;
            let actual = input_ids.i((0, si..ei))?.to_vec1::<u32>()?;
            predicted == actual
        }
        TaskType::MultipleChoice | TaskType::Schema => {
            // Find the option with the lowest average loss
            let mut mean_losses = Vec::new();
            for (i, (si, ei)) in start_idxs.iter().zip(end_idxs.iter()).enumerate() {
                let slice = losses.i((i, si - 1..*ei - 1))?;
                let mean = slice.mean_all()?.to_scalar::<f32>()?;
                mean_losses.push(mean);
            }
            let pred_idx = mean_losses
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            pred_idx == item.gold.unwrap_or(0)
        }
    };

    Ok(is_correct)
}

// ---------------------------------------------------------------------------
// Task-level evaluation
// ---------------------------------------------------------------------------

/// Evaluate a full task across many examples.
///
/// Returns the accuracy (fraction of correct examples).
///
/// In a distributed setting, examples are strided across ranks and results
/// are gathered. In single-process mode, all examples are evaluated locally.
pub fn evaluate_task(
    model: &GPT,
    tokenizer: &NanoChatTokenizer,
    data: &[EvalItem],
    device: &Device,
    task_meta: &TaskMeta,
    max_seq_len: Option<usize>,
) -> Result<f64> {
    let rank: usize = std::env::var("RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let world_size: usize = std::env::var("WORLD_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);

    let n = data.len();
    let mut correct = vec![0.0f32; n];

    // Stride examples across ranks
    let mut idx = rank;
    while idx < n {
        let is_correct = evaluate_example(idx, model, tokenizer, data, device, task_meta, max_seq_len)?;
        correct[idx] = if is_correct { 1.0 } else { 0.0 };
        idx += world_size;
    }

    // In a single-process setting, just compute the mean directly.
    // For distributed, we would need to all-reduce here. Since candle does
    // not have a built-in distributed runtime, we leave that to the caller.
    let sum: f32 = correct.iter().sum();
    let mean = sum / n as f32;

    Ok(mean as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_common_length_prefix() {
        let seqs = vec![
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 3, 6, 7],
            vec![1, 2, 3, 8, 9],
        ];
        assert_eq!(find_common_length(&seqs, Direction::Left), 3);
    }

    #[test]
    fn test_find_common_length_suffix() {
        let seqs = vec![
            vec![10, 20, 3, 4, 5],
            vec![30, 40, 3, 4, 5],
            vec![50, 60, 3, 4, 5],
        ];
        assert_eq!(find_common_length(&seqs, Direction::Right), 3);
    }

    #[test]
    fn test_find_common_length_all_same() {
        let seqs = vec![vec![1, 2, 3], vec![1, 2, 3]];
        assert_eq!(find_common_length(&seqs, Direction::Left), 3);
    }

    #[test]
    fn test_find_common_length_none() {
        let seqs = vec![vec![1, 2], vec![3, 4]];
        assert_eq!(find_common_length(&seqs, Direction::Left), 0);
    }

    #[test]
    fn test_find_common_length_empty() {
        let seqs: Vec<Vec<u32>> = vec![];
        assert_eq!(find_common_length(&seqs, Direction::Left), 0);
    }

    #[test]
    fn test_render_prompts_mc() {
        let item = EvalItem {
            query: Some("What is 2+2?".to_string()),
            choices: Some(vec!["3".to_string(), "4".to_string(), "5".to_string()]),
            context_options: None,
            continuation: None,
            context: None,
            gold: Some(1),
        };
        let prompts = render_prompts_mc(&item, " ", &[]);
        assert_eq!(prompts.len(), 3);
        assert!(prompts[0].contains("What is 2+2?"));
        assert!(prompts[0].ends_with("3"));
        assert!(prompts[1].ends_with("4"));
        assert!(prompts[2].ends_with("5"));
    }

    #[test]
    fn test_render_prompts_lm() {
        let item = EvalItem {
            query: None,
            choices: None,
            context_options: None,
            continuation: Some("world".to_string()),
            context: Some("hello".to_string()),
            gold: None,
        };
        let prompts = render_prompts_lm(&item, " ", &[]);
        assert_eq!(prompts.len(), 2);
        // Without continuation
        assert!(prompts[0].contains("hello"));
        assert!(!prompts[0].contains("world"));
        // With continuation
        assert!(prompts[1].contains("hello"));
        assert!(prompts[1].contains("world"));
    }

    #[test]
    fn test_stack_sequences() {
        let tokens = vec![vec![1u32, 2, 3], vec![4, 5]];
        let device = Device::Cpu;
        let tensor = stack_sequences(&tokens, 0, &device).unwrap();
        assert_eq!(tensor.dims(), &[2, 3]);
        let data: Vec<Vec<u32>> = tensor.to_vec2().unwrap();
        assert_eq!(data[0], vec![1, 2, 3]);
        assert_eq!(data[1], vec![4, 5, 0]); // padded
    }
}
