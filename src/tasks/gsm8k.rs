//! GSM8K evaluation.
//!
//! <https://huggingface.co/datasets/openai/gsm8k>
//!
//! Example problem instance:
//!
//! Question:
//! Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes
//! of babysitting. How much did she earn?
//! Answer:
//! Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
//! Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
//! #### 10
//!
//! Notice that GSM8K uses tool calls inside << >> tags.
//!
//! Rust port of tasks/gsm8k.py.

use anyhow::Result;
use regex::Regex;
use serde_json::Value;

use crate::tasks::common::{
    Conversation, EvalType, Message, MessageContent, MessagePart, SliceParams, Task,
    make_conversation_with,
};

// ---------------------------------------------------------------------------
// Answer extraction
// ---------------------------------------------------------------------------

lazy_static::lazy_static! {
    static ref GSM_RE: Regex = Regex::new(r"#### (\-?[0-9\.\,]+)").unwrap();
}

/// Extract the numerical answer after the `####` marker.
/// Follows the official normalization from OpenAI's GSM codebase.
pub fn extract_answer(completion: &str) -> Option<String> {
    GSM_RE.captures(completion).map(|caps| {
        let match_str = caps.get(1).unwrap().as_str().trim().replace(',', "");
        match_str
    })
}

// ---------------------------------------------------------------------------
// GSM8K Task
// ---------------------------------------------------------------------------

/// GSM8K math dataset with tool calls.
pub struct GSM8K {
    /// Loaded dataset rows: Vec of (question, answer).
    data: Vec<(String, String)>,
    pub slice: SliceParams,
}

impl GSM8K {
    /// Create a new GSM8K task.
    ///
    /// `subset` must be "main" or "socratic".
    /// `split` must be "train" or "test".
    ///
    /// Data is loaded from HuggingFace via the datasets API (HTTP).
    pub fn new(subset: &str, split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            subset == "main" || subset == "socratic",
            "GSM8K subset must be main|socratic"
        );
        assert!(
            split == "train" || split == "test",
            "GSM8K split must be train|test"
        );

        let data = load_gsm8k_data(subset, split)?;

        Ok(Self { data, slice })
    }

    pub fn with_default_slice(subset: &str, split: &str) -> Result<Self> {
        Self::new(subset, split, SliceParams::default())
    }
}

impl Task for GSM8K {
    fn eval_type(&self) -> EvalType {
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.data.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let (question, answer) = &self.data[index];

        // Parse the answer to extract tool calls (<<expr=result>>)
        let mut assistant_parts: Vec<MessagePart> = Vec::new();
        let tool_re = Regex::new(r"(<<[^>]+>>)").unwrap();

        let parts_raw: Vec<&str> = tool_re.split(answer).collect();
        let tool_matches: Vec<&str> = tool_re.find_iter(answer).map(|m| m.as_str()).collect();

        // Interleave text parts and tool call parts
        for (i, text_part) in parts_raw.iter().enumerate() {
            // Add text part
            assistant_parts.push(MessagePart {
                part_type: "text".to_string(),
                text: text_part.to_string(),
            });

            // Add tool call part if there is one
            if i < tool_matches.len() {
                let tool_str = tool_matches[i];
                let inner = &tool_str[2..tool_str.len() - 2]; // Remove << >>
                let (expr, result) = if let Some(eq_pos) = inner.rfind('=') {
                    (&inner[..eq_pos], &inner[eq_pos + 1..])
                } else {
                    (inner, "")
                };
                assistant_parts.push(MessagePart {
                    part_type: "python".to_string(),
                    text: expr.to_string(),
                });
                assistant_parts.push(MessagePart {
                    part_type: "python_output".to_string(),
                    text: result.to_string(),
                });
            }
        }

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(question.clone()),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Parts(assistant_parts),
            },
        ];

        Ok(make_conversation_with(messages, vec![]))
    }

    fn evaluate(&self, conversation: &Conversation, assistant_response: &str) -> Result<i32> {
        // Extract ground truth from the conversation's last assistant message
        let messages = conversation
            .get("messages")
            .and_then(|v| v.as_array())
            .expect("conversation must have messages array");
        let last_msg = messages.last().expect("must have at least one message");
        let content = last_msg.get("content").expect("message must have content");

        // Content should be a list of parts; extract the last text part
        let last_text = if let Some(parts) = content.as_array() {
            parts
                .last()
                .and_then(|p| p.get("text"))
                .and_then(|t| t.as_str())
                .unwrap_or("")
        } else if let Some(s) = content.as_str() {
            s
        } else {
            ""
        };

        let ref_num = extract_answer(last_text);
        let pred_num = extract_answer(assistant_response);

        Ok(if pred_num == ref_num && ref_num.is_some() {
            1
        } else {
            0
        })
    }

    fn reward(&self, conversation: &Conversation, completion: &str) -> Result<f64> {
        let is_correct = self.evaluate(conversation, completion)?;
        Ok(is_correct as f64)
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
// Data loading from HuggingFace
// ---------------------------------------------------------------------------

/// Load GSM8K data from HuggingFace datasets API.
/// Returns Vec of (question, answer) tuples, deterministically shuffled with seed 42.
fn load_gsm8k_data(subset: &str, split: &str) -> Result<Vec<(String, String)>> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config={}&split={}&offset=0&length=10000",
        subset, split
    );

    log::info!("Loading GSM8K dataset from HuggingFace: {} / {}", subset, split);

    let response = reqwest::blocking::get(&url)?;
    let json: Value = response.json::<Value>()?;

    let rows = json
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("Expected rows array in response");

    let mut data: Vec<(String, String)> = rows
        .iter()
        .map(|row| {
            let row_data = row.get("row").expect("Expected row field");
            let question = row_data
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let answer = row_data
                .get("answer")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            (question, answer)
        })
        .collect();

    // Deterministically shuffle with seed 42
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    data.shuffle(&mut rng);

    log::info!("Loaded {} GSM8K examples", data.len());
    Ok(data)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_answer_basic() {
        assert_eq!(extract_answer("#### 10"), Some("10".to_string()));
        assert_eq!(extract_answer("#### 1,234"), Some("1234".to_string()));
        assert_eq!(extract_answer("#### -5"), Some("-5".to_string()));
        assert_eq!(extract_answer("no answer here"), None);
    }
}
