//! Base class for all Tasks.
//!
//! A Task is basically a dataset of conversations, together with some
//! metadata and often also evaluation criteria.
//! Example tasks: MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk.
//!
//! Rust port of tasks/common.py.

use anyhow::{bail, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Conversation types
// ---------------------------------------------------------------------------

/// A message part (for multi-part assistant messages with tool calls).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagePart {
    #[serde(rename = "type")]
    pub part_type: String, // "text", "python", "python_output"
    pub text: String,
}

/// Message content can be either a simple string or a list of parts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<MessagePart>),
}

/// A single message in a conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: MessageContent,
}

/// A conversation is a map with "messages" and optional metadata fields.
/// We use serde_json::Value for flexibility, mirroring Python's dict approach.
pub type Conversation = serde_json::Map<String, Value>;

/// Helper: create a Conversation from a list of messages.
pub fn make_conversation(messages: Vec<Message>) -> Conversation {
    let mut conv = Conversation::new();
    conv.insert(
        "messages".to_string(),
        serde_json::to_value(&messages).expect("failed to serialize messages"),
    );
    conv
}

/// Helper: create a Conversation from messages + extra fields.
pub fn make_conversation_with(messages: Vec<Message>, extras: Vec<(&str, Value)>) -> Conversation {
    let mut conv = make_conversation(messages);
    for (key, val) in extras {
        conv.insert(key.to_string(), val);
    }
    conv
}

/// Convenience function: create a simple two-message conversation (user, assistant).
pub fn simple_conversation(user_content: &str, assistant_content: &str) -> Conversation {
    let messages = vec![
        Message {
            role: "user".to_string(),
            content: MessageContent::Text(user_content.to_string()),
        },
        Message {
            role: "assistant".to_string(),
            content: MessageContent::Text(assistant_content.to_string()),
        },
    ];
    make_conversation(messages)
}

// ---------------------------------------------------------------------------
// EvalType
// ---------------------------------------------------------------------------

/// The type of evaluation a task supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalType {
    Generative,
    Categorical,
}

// ---------------------------------------------------------------------------
// Task trait
// ---------------------------------------------------------------------------

/// Base trait for a Task. Allows for lightweight slicing of the underlying dataset.
///
/// Mirrors Python's `Task` class with `start`, `stop`, `step` for logical views.
pub trait Task {
    /// One of `EvalType::Generative` or `EvalType::Categorical`.
    fn eval_type(&self) -> EvalType;

    /// Total number of examples in the underlying dataset (before slicing).
    fn num_examples(&self) -> usize;

    /// Get a single example at the given physical index.
    fn get_example(&self, index: usize) -> Result<Conversation>;

    /// Evaluate a completion against a conversation.
    /// Returns 1 for correct, 0 for incorrect (or a float reward).
    fn evaluate(&self, _conversation: &Conversation, _completion: &str) -> Result<i32> {
        bail!("evaluate() not implemented for this task")
    }

    /// Reward function for RL. Default: reuse evaluate().
    fn reward(&self, conversation: &Conversation, completion: &str) -> Result<f64> {
        let is_correct = self.evaluate(conversation, completion)?;
        Ok(is_correct as f64)
    }

    // Slicing parameters
    fn start(&self) -> usize;
    fn stop(&self) -> Option<usize>;
    fn step(&self) -> usize;

    /// Number of examples visible through the slice view.
    fn len(&self) -> usize {
        let start = self.start();
        let stop = self.stop().unwrap_or_else(|| self.num_examples());
        let step = self.step();
        let span = stop.saturating_sub(start);
        (span + step - 1) / step // ceil_div(span, step)
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get example at logical index (accounts for start/stop/step slicing).
    fn get_item(&self, index: usize) -> Result<Conversation> {
        let physical_index = self.start() + index * self.step();
        self.get_example(physical_index)
    }
}

// ---------------------------------------------------------------------------
// SliceParams: common slicing state
// ---------------------------------------------------------------------------

/// Shared slicing parameters for Task implementations.
#[derive(Debug, Clone)]
pub struct SliceParams {
    pub start: usize,
    pub stop: Option<usize>,
    pub step: usize,
}

impl SliceParams {
    pub fn new(start: usize, stop: Option<usize>, step: usize) -> Self {
        assert!(step >= 1, "Step must be strictly positive, got {}", step);
        if let Some(s) = stop {
            assert!(
                s >= start,
                "Stop should be >= start, got stop={} start={}",
                s,
                start
            );
        }
        Self { start, stop, step }
    }
}

impl Default for SliceParams {
    fn default() -> Self {
        Self {
            start: 0,
            stop: None,
            step: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// TaskMixture
// ---------------------------------------------------------------------------

/// For SFT Training it becomes useful to train on a mixture of datasets.
/// Fun trick: if you wish to oversample any task, just pass it in multiple times.
///
/// The index_map is deterministically shuffled with seed 42 to mix tasks
/// throughout training, regardless of dataset size.
pub struct TaskMixture {
    pub tasks: Vec<Box<dyn Task>>,
    pub index_map: Vec<(usize, usize)>, // (task_idx, local_idx)
    pub num_conversations: usize,
    pub slice: SliceParams,
}

impl TaskMixture {
    pub fn new(tasks: Vec<Box<dyn Task>>, slice: SliceParams) -> Self {
        let lengths: Vec<usize> = tasks.iter().map(|t| t.len()).collect();
        let num_conversations: usize = lengths.iter().sum();

        // Build list of all (task_idx, local_idx) pairs
        let mut index_map = Vec::with_capacity(num_conversations);
        for (task_idx, &task_length) in lengths.iter().enumerate() {
            for local_idx in 0..task_length {
                index_map.push((task_idx, local_idx));
            }
        }

        // Deterministically shuffle to mix tasks throughout training
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        index_map.shuffle(&mut rng);

        Self {
            tasks,
            index_map,
            num_conversations,
            slice,
        }
    }

    pub fn with_default_slice(tasks: Vec<Box<dyn Task>>) -> Self {
        Self::new(tasks, SliceParams::default())
    }
}

impl Task for TaskMixture {
    fn eval_type(&self) -> EvalType {
        // Mixture doesn't have a single eval type; use the first task's type
        if let Some(t) = self.tasks.first() {
            t.eval_type()
        } else {
            EvalType::Generative
        }
    }

    fn num_examples(&self) -> usize {
        self.num_conversations
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        assert!(
            index < self.num_conversations,
            "Index {} out of range for mixture with {} conversations",
            index,
            self.num_conversations
        );
        let (task_idx, local_idx) = self.index_map[index];
        self.tasks[task_idx].get_item(local_idx)
    }

    fn start(&self) -> usize {
        self.slice.start
    }
    fn stop(&self) -> Option<usize> {
        self.slice.stop
    }
    fn step(&self) -> usize {
        self.slice.step
    }
}

// ---------------------------------------------------------------------------
// TaskSequence
// ---------------------------------------------------------------------------

/// For SFT Training sometimes we want to sequentially train on a list of tasks.
/// This is useful for cases that require a training curriculum.
pub struct TaskSequence {
    pub tasks: Vec<Box<dyn Task>>,
    pub lengths: Vec<usize>,
    pub num_conversations: usize,
    pub slice: SliceParams,
}

impl TaskSequence {
    pub fn new(tasks: Vec<Box<dyn Task>>, slice: SliceParams) -> Self {
        let lengths: Vec<usize> = tasks.iter().map(|t| t.len()).collect();
        let num_conversations: usize = lengths.iter().sum();
        Self {
            tasks,
            lengths,
            num_conversations,
            slice,
        }
    }

    pub fn with_default_slice(tasks: Vec<Box<dyn Task>>) -> Self {
        Self::new(tasks, SliceParams::default())
    }
}

impl Task for TaskSequence {
    fn eval_type(&self) -> EvalType {
        if let Some(t) = self.tasks.first() {
            t.eval_type()
        } else {
            EvalType::Generative
        }
    }

    fn num_examples(&self) -> usize {
        self.num_conversations
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        assert!(
            index < self.num_conversations,
            "Index {} out of range for sequence with {} conversations",
            index,
            self.num_conversations
        );
        let mut remaining = index;
        for (task_idx, &task_length) in self.lengths.iter().enumerate() {
            if remaining < task_length {
                return self.tasks[task_idx].get_item(remaining);
            }
            remaining -= task_length;
        }
        bail!(
            "Index {} fell through TaskSequence iteration (should not happen)",
            index
        )
    }

    fn start(&self) -> usize {
        self.slice.start
    }
    fn stop(&self) -> Option<usize> {
        self.slice.stop
    }
    fn step(&self) -> usize {
        self.slice.step
    }
}

// ---------------------------------------------------------------------------
// render_mc: multiple choice formatting
// ---------------------------------------------------------------------------

/// The common multiple choice rendering format.
///
/// Design decisions:
/// 1. The letter comes *after* the choice text (e.g. "- Paris=A") for better
///    binding with smaller models.
/// 2. No whitespace between `=` and the letter. This is critical because
///    tokenizers encode " A" and "A" as different tokens.
pub fn render_mc(question: &str, letters: &[String], choices: &[String]) -> String {
    let mut query = format!("Multiple Choice question: {}\n", question);
    for (letter, choice) in letters.iter().zip(choices.iter()) {
        query.push_str(&format!("- {}={}\n", choice, letter));
    }
    query.push_str("\nRespond only with the letter of the correct answer.");
    query
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_mc() {
        let letters: Vec<String> = vec!["A", "B", "C", "D"]
            .into_iter()
            .map(String::from)
            .collect();
        let choices: Vec<String> = vec!["Paris", "London", "Berlin", "Madrid"]
            .into_iter()
            .map(String::from)
            .collect();
        let result = render_mc("What is the capital of France?", &letters, &choices);
        assert!(result.contains("Multiple Choice question:"));
        assert!(result.contains("- Paris=A"));
        assert!(result.contains("Respond only with the letter"));
    }

    #[test]
    fn test_simple_conversation() {
        let conv = simple_conversation("Hello", "Hi there!");
        assert!(conv.contains_key("messages"));
    }

    #[test]
    fn test_slice_params_default() {
        let s = SliceParams::default();
        assert_eq!(s.start, 0);
        assert!(s.stop.is_none());
        assert_eq!(s.step, 1);
    }
}
