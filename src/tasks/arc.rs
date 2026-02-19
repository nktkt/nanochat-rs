//! The ARC dataset from Allen AI.
//!
//! <https://huggingface.co/datasets/allenai/ai2_arc>
//!
//! Rust port of tasks/arc.py.

use anyhow::Result;
use serde_json::Value;

use crate::tasks::common::{
    render_mc, Conversation, EvalType, Message, MessageContent, SliceParams, Task,
    make_conversation_with,
};

// ---------------------------------------------------------------------------
// ARC Task
// ---------------------------------------------------------------------------

/// ARC (AI2 Reasoning Challenge) multiple-choice task.
pub struct ARC {
    /// Loaded dataset rows: Vec of (question, choices_text, choices_labels, answer_key).
    data: Vec<ArcRow>,
    pub slice: SliceParams,
}

#[derive(Debug, Clone)]
struct ArcRow {
    question: String,
    choices_text: Vec<String>,
    choices_labels: Vec<String>,
    answer_key: String,
}

impl ARC {
    /// Create a new ARC task.
    ///
    /// `subset` must be "ARC-Easy" or "ARC-Challenge".
    /// `split` must be "train", "validation", or "test".
    pub fn new(subset: &str, split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            subset == "ARC-Easy" || subset == "ARC-Challenge",
            "ARC subset must be ARC-Easy or ARC-Challenge"
        );
        assert!(
            split == "train" || split == "validation" || split == "test",
            "ARC split must be train|validation|test"
        );

        let data = load_arc_data(subset, split)?;

        Ok(Self { data, slice })
    }

    pub fn with_default_slice(subset: &str, split: &str) -> Result<Self> {
        Self::new(subset, split, SliceParams::default())
    }
}

impl Task for ARC {
    fn eval_type(&self) -> EvalType {
        EvalType::Categorical
    }

    fn num_examples(&self) -> usize {
        self.data.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let row = &self.data[index];

        assert!(
            row.choices_labels.contains(&row.answer_key),
            "ARC answer {} must be one of {:?}",
            row.answer_key,
            row.choices_labels
        );

        let user_message = render_mc(&row.question, &row.choices_labels, &row.choices_text);
        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(user_message),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Text(row.answer_key.clone()),
            },
        ];

        Ok(make_conversation_with(
            messages,
            vec![(
                "letters",
                serde_json::to_value(&row.choices_labels)?,
            )],
        ))
    }

    fn evaluate(&self, conversation: &Conversation, assistant_response: &str) -> Result<i32> {
        // Validate the response is one of the valid letter choices
        let letters = conversation
            .get("letters")
            .and_then(|v| v.as_array())
            .expect("conversation must have letters");
        let valid: Vec<&str> = letters.iter().filter_map(|v| v.as_str()).collect();
        assert!(
            valid.contains(&assistant_response),
            "ARC answer {} is expected to be one of {:?}",
            assistant_response,
            valid
        );

        let messages = conversation
            .get("messages")
            .and_then(|v| v.as_array())
            .expect("conversation must have messages");
        let last_msg = messages.last().unwrap();
        let expected = last_msg
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");

        Ok(if assistant_response == expected { 1 } else { 0 })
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

fn load_arc_data(subset: &str, split: &str) -> Result<Vec<ArcRow>> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config={}&split={}&offset=0&length=10000",
        subset, split
    );

    log::info!("Loading ARC dataset from HuggingFace: {} / {}", subset, split);

    let response = reqwest::blocking::get(&url)?;
    let json: Value = response.json::<Value>()?;

    let rows = json
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("Expected rows array in response");

    let mut data: Vec<ArcRow> = rows
        .iter()
        .map(|row| {
            let row_data = row.get("row").expect("Expected row field");
            let question = row_data
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let choices = row_data.get("choices").expect("Expected choices field");
            let choices_text: Vec<String> = choices
                .get("text")
                .and_then(|v| v.as_array())
                .unwrap_or(&vec![])
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let choices_labels: Vec<String> = choices
                .get("label")
                .and_then(|v| v.as_array())
                .unwrap_or(&vec![])
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let answer_key = row_data
                .get("answerKey")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            ArcRow {
                question,
                choices_text,
                choices_labels,
                answer_key,
            }
        })
        .collect();

    // Deterministically shuffle with seed 42
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    data.shuffle(&mut rng);

    log::info!("Loaded {} ARC examples", data.len());
    Ok(data)
}
