//! The MMLU dataset.
//!
//! <https://huggingface.co/datasets/cais/mmlu>
//!
//! Rust port of tasks/mmlu.py.

use anyhow::Result;
use serde_json::Value;

use crate::tasks::common::{
    render_mc, Conversation, EvalType, Message, MessageContent, SliceParams, Task,
    make_conversation_with,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

pub const LETTERS: &[&str] = &["A", "B", "C", "D"];

pub const GROUPS: &[&str] = &[
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging",
    "human_sexuality", "international_law", "jurisprudence",
    "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
];

// ---------------------------------------------------------------------------
// MMLU Task
// ---------------------------------------------------------------------------

/// MMLU multiple-choice task.
pub struct MMLU {
    /// Loaded dataset rows.
    data: Vec<MmluRow>,
    pub slice: SliceParams,
}

#[derive(Debug, Clone)]
struct MmluRow {
    question: String,
    choices: Vec<String>,
    answer: usize, // index 0-3 corresponding to A-D
    subject: String,
}

impl MMLU {
    /// Create a new MMLU task.
    ///
    /// `subset` must be "all" or "auxiliary_train".
    /// `split` must be "train", "validation", "dev", or "test".
    pub fn new(subset: &str, split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            subset == "all" || subset == "auxiliary_train",
            "subset {} must be all|auxiliary_train",
            subset
        );
        assert!(
            split == "train" || split == "validation" || split == "dev" || split == "test",
            "split {} must be train|validation|dev|test",
            split
        );
        if subset == "auxiliary_train" {
            assert!(
                split == "train",
                "auxiliary_train must be split into train"
            );
        }

        let data = load_mmlu_data(subset, split)?;

        Ok(Self { data, slice })
    }

    pub fn with_default_slice(subset: &str, split: &str) -> Result<Self> {
        Self::new(subset, split, SliceParams::default())
    }
}

impl Task for MMLU {
    fn eval_type(&self) -> EvalType {
        EvalType::Categorical
    }

    fn num_examples(&self) -> usize {
        self.data.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let row = &self.data[index];
        assert!(row.choices.len() == 4, "MMLU should have 4 choices");

        let letters: Vec<String> = LETTERS.iter().map(|s| s.to_string()).collect();
        let user_message = render_mc(&row.question, &letters, &row.choices);
        let assistant_message = LETTERS[row.answer].to_string();

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(user_message),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Text(assistant_message),
            },
        ];

        Ok(make_conversation_with(
            messages,
            vec![
                ("subject", Value::String(row.subject.clone())),
                ("letters", serde_json::to_value(&letters)?),
            ],
        ))
    }

    fn evaluate(&self, conversation: &Conversation, assistant_response: &str) -> Result<i32> {
        assert!(
            LETTERS.contains(&assistant_response),
            "MMLU answer {} is expected to be one of {:?}",
            assistant_response,
            LETTERS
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

fn load_mmlu_data(subset: &str, split: &str) -> Result<Vec<MmluRow>> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config={}&split={}&offset=0&length=10000",
        subset, split
    );

    log::info!("Loading MMLU dataset from HuggingFace: {} / {}", subset, split);

    let response = reqwest::blocking::get(&url)?;
    let json: Value = response.json::<Value>()?;

    let rows = json
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("Expected rows array in response");

    let is_auxiliary = subset == "auxiliary_train";

    let mut data: Vec<MmluRow> = rows
        .iter()
        .filter_map(|row| {
            let row_data = row.get("row")?;

            // auxiliary_train has a nested 'train' wrapper
            let actual_data = if is_auxiliary {
                row_data.get("train").unwrap_or(row_data)
            } else {
                row_data
            };

            let question = actual_data.get("question")?.as_str()?.to_string();
            let choices: Vec<String> = actual_data
                .get("choices")?
                .as_array()?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let answer = actual_data.get("answer")?.as_u64()? as usize;
            let subject = actual_data
                .get("subject")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();

            Some(MmluRow {
                question,
                choices,
                answer,
                subject,
            })
        })
        .collect();

    // Deterministically shuffle with seed 42
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    data.shuffle(&mut rng);

    log::info!("Loaded {} MMLU examples", data.len());
    Ok(data)
}
