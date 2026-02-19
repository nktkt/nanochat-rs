//! SmolTalk by HuggingFace. Good "general" conversational dataset.
//!
//! <https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk>
//!
//! We use the "smol" version, which is more appropriate for smaller models.
//! Train split: ~460K rows, test split: ~24K rows.
//!
//! Rust port of tasks/smoltalk.py.

use anyhow::Result;
use serde_json::Value;

use crate::tasks::common::{Conversation, EvalType, SliceParams, Task};

// ---------------------------------------------------------------------------
// SmolTalk Task
// ---------------------------------------------------------------------------

/// SmolTalk conversational dataset task.
pub struct SmolTalk {
    /// Loaded dataset rows: each is a list of messages (role, content).
    data: Vec<Vec<SmolTalkMessage>>,
    pub slice: SliceParams,
}

#[derive(Debug, Clone)]
struct SmolTalkMessage {
    role: String,
    content: String,
}

impl SmolTalk {
    /// Create a new SmolTalk task.
    ///
    /// `split` must be "train" or "test".
    pub fn new(split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            split == "train" || split == "test",
            "SmolTalk split must be train|test"
        );

        let data = load_smoltalk_data(split)?;

        Ok(Self { data, slice })
    }

    pub fn with_default_slice(split: &str) -> Result<Self> {
        Self::new(split, SliceParams::default())
    }
}

impl Task for SmolTalk {
    fn eval_type(&self) -> EvalType {
        // SmolTalk doesn't have evaluation; it's a training-only dataset.
        // Default to generative since it's conversational.
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.data.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let messages = &self.data[index];

        // Sanity checks matching the Python version
        assert!(!messages.is_empty(), "SmolTalk messages must be non-empty");

        let first_msg = &messages[0];
        let rest_messages = if first_msg.role == "system" {
            &messages[1..]
        } else {
            &messages[..]
        };

        assert!(
            rest_messages.len() >= 2,
            "SmolTalk messages must have at least 2 messages (after optional system)"
        );

        for (i, msg) in rest_messages.iter().enumerate() {
            let expected_role = if i % 2 == 0 { "user" } else { "assistant" };
            assert!(
                msg.role == expected_role,
                "Message {} has role {} but should be {}",
                i,
                msg.role,
                expected_role
            );
        }

        // Build the Conversation object
        let mut conv = Conversation::new();
        let msg_values: Vec<Value> = messages
            .iter()
            .map(|m| {
                serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                })
            })
            .collect();
        conv.insert("messages".to_string(), Value::Array(msg_values));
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

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

fn load_smoltalk_data(split: &str) -> Result<Vec<Vec<SmolTalkMessage>>> {
    // SmolTalk is large, so we paginate. Start with first batch.
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB/smol-smoltalk&config=default&split={}&offset=0&length=100",
        split
    );

    log::info!("Loading SmolTalk dataset from HuggingFace: {}", split);

    let response = reqwest::blocking::get(&url)?;
    let json: Value = response.json::<Value>()?;

    let rows = json
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("Expected rows array in response");

    let mut data: Vec<Vec<SmolTalkMessage>> = rows
        .iter()
        .filter_map(|row| {
            let row_data = row.get("row")?;
            let messages_val = row_data.get("messages")?;
            let messages_arr = messages_val.as_array()?;

            let messages: Vec<SmolTalkMessage> = messages_arr
                .iter()
                .filter_map(|m| {
                    let role = m.get("role")?.as_str()?.to_string();
                    let content = m.get("content")?.as_str()?.to_string();
                    Some(SmolTalkMessage { role, content })
                })
                .collect();

            if messages.len() >= 2 {
                Some(messages)
            } else {
                None
            }
        })
        .collect();

    // Deterministically shuffle with seed 42
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    data.shuffle(&mut rng);

    log::info!("Loaded {} SmolTalk conversations", data.len());
    Ok(data)
}
