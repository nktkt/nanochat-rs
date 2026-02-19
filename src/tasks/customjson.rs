//! CustomJSON task for loading conversations from JSONL files.
//!
//! Each line in the JSONL file should be a JSON array of messages.
//! Example line: [{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]
//!
//! Rust port of tasks/customjson.py.

use std::fs;
use std::path::Path;

use anyhow::Result;
use serde_json::Value;

use crate::tasks::common::{Conversation, EvalType, SliceParams, Task};

// ---------------------------------------------------------------------------
// CustomJSON Task
// ---------------------------------------------------------------------------

/// Load conversations from a JSONL file.
/// Each line should be a JSON array of message objects with 'role' and 'content' fields.
pub struct CustomJSON {
    conversations: Vec<Vec<Value>>,
    pub slice: SliceParams,
}

impl CustomJSON {
    /// Create a new CustomJSON task from a JSONL file.
    pub fn new(filepath: &str, slice: SliceParams) -> Result<Self> {
        let mut conversations = Vec::new();

        if !Path::new(filepath).exists() {
            // Helpful error message matching Python version
            eprintln!("{}", "-".repeat(80));
            eprintln!("Warning: File {} does not exist", filepath);
            eprintln!("HINT (Oct 21 2025)");
            eprintln!("If you recently did a git pull and suddenly see this, it might be due to the new addition of identity conversations");
            eprintln!("See this discussion for more details: https://github.com/karpathy/nanochat/discussions/139");
            eprintln!("Quick fix: simply run the following command to download the file and you're done:");
            eprintln!(
                "curl -L -o {} https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl",
                filepath
            );
            eprintln!("{}", "-".repeat(80));
        } else {
            let content = fs::read_to_string(filepath)?;
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }

                let messages: Vec<Value> = serde_json::from_str(line)?;

                // Validate the conversation structure
                assert!(
                    messages.len() >= 2,
                    "Conversation must have at least 2 messages, got {}",
                    messages.len()
                );

                // Validate message structure and alternating roles
                for (i, message) in messages.iter().enumerate() {
                    assert!(
                        message.get("role").is_some(),
                        "Message {} missing 'role' field",
                        i
                    );
                    assert!(
                        message.get("content").is_some(),
                        "Message {} missing 'content' field",
                        i
                    );

                    let expected_role = if i % 2 == 0 { "user" } else { "assistant" };
                    let actual_role = message
                        .get("role")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    assert!(
                        actual_role == expected_role,
                        "Message {} has role {} but should be {}",
                        i,
                        actual_role,
                        expected_role
                    );

                    assert!(
                        message
                            .get("content")
                            .and_then(|v| v.as_str())
                            .is_some(),
                        "Message {} content must be a string",
                        i
                    );
                }

                conversations.push(messages);
            }
        }

        Ok(Self {
            conversations,
            slice,
        })
    }

    pub fn with_default_slice(filepath: &str) -> Result<Self> {
        Self::new(filepath, SliceParams::default())
    }
}

impl Task for CustomJSON {
    fn eval_type(&self) -> EvalType {
        // CustomJSON is primarily for training, not evaluation
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.conversations.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let messages = &self.conversations[index];

        let mut conv = Conversation::new();
        conv.insert("messages".to_string(), Value::Array(messages.clone()));
        Ok(conv)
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
