//! Evaluate the Chat model on HumanEval dataset.
//!
//! This dataset is a coding benchmark (despite the name, it has nothing to do
//! with humans). Each problem provides a Python function signature and
//! docstring; the model must produce a working implementation.
//!
//! Rust port of tasks/humaneval.py.

use anyhow::Result;
use regex::Regex;
use serde_json::Value;

use crate::tasks::common::{
    Conversation, EvalType, Message, MessageContent, SliceParams, Task,
    make_conversation_with,
};

// ---------------------------------------------------------------------------
// Code extraction helpers
// ---------------------------------------------------------------------------

/// Extract import statements from the beginning of a code block.
pub fn extract_imports(prompt: &str) -> String {
    let mut imports = Vec::new();
    for line in prompt.lines() {
        let stripped = line.trim();
        if stripped.starts_with("import ") || stripped.starts_with("from ") {
            imports.push(stripped.to_string());
        } else if !stripped.is_empty() && !stripped.starts_with('#') {
            break; // Stop at first non-import, non-comment line
        }
    }
    imports.join("\n")
}

/// Extract Python code from LLM completion.
///
/// Handles various output formats:
/// - Code wrapped in \`\`\`python ... \`\`\` or \`\`\` ... \`\`\` blocks
/// - Plain code without markdown blocks
/// - Extra text before/after code blocks
///
/// Returns the first code block if found, otherwise returns the whole completion.
pub fn extract_program(completion: &str) -> String {
    let pattern = Regex::new(r"(?s)```(?:python)?\s*\n(.*?)\n```").unwrap();
    if let Some(caps) = pattern.captures(completion) {
        return caps.get(1).unwrap().as_str().trim().to_string();
    }
    // No code blocks found, return the whole completion
    completion.trim().to_string()
}

// ---------------------------------------------------------------------------
// HumanEval Task
// ---------------------------------------------------------------------------

/// HumanEval coding benchmark task.
pub struct HumanEval {
    /// Loaded dataset rows.
    data: Vec<HumanEvalRow>,
    pub slice: SliceParams,
}

#[derive(Debug, Clone)]
struct HumanEvalRow {
    prompt: String,
    canonical_solution: String,
    entry_point: String,
    test: String,
}

impl HumanEval {
    /// Create a new HumanEval task (always uses the "test" split).
    pub fn new(slice: SliceParams) -> Result<Self> {
        let data = load_humaneval_data()?;
        Ok(Self { data, slice })
    }

    pub fn with_default_slice() -> Result<Self> {
        Self::new(SliceParams::default())
    }
}

impl Task for HumanEval {
    fn eval_type(&self) -> EvalType {
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.data.len()
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let row = &self.data[index];
        let complete_solution = format!("{}\n{}", row.prompt, row.canonical_solution);

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(row.prompt.clone()),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Text(complete_solution),
            },
        ];

        Ok(make_conversation_with(
            messages,
            vec![
                ("entry_point", Value::String(row.entry_point.clone())),
                ("test", Value::String(row.test.clone())),
            ],
        ))
    }

    fn evaluate(&self, conversation: &Conversation, completion: &str) -> Result<i32> {
        // Extract imports from the prompt
        let messages = conversation
            .get("messages")
            .and_then(|v| v.as_array())
            .expect("conversation must have messages");
        let prompt = messages[0]
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let imports = extract_imports(prompt);

        let entry_point = conversation
            .get("entry_point")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let test = conversation
            .get("test")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let completion_code = extract_program(completion);

        let program = format!(
            "{}\n\n{}\n\n{}\ncheck({})",
            imports, completion_code, test, entry_point
        );

        // Execute the program (uses the execution module)
        // For now, we use a stub that returns false since code execution
        // in Rust requires a Python subprocess or similar mechanism.
        let success = crate::execution::execute_code(&program, None, None).success;
        Ok(if success { 1 } else { 0 })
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

fn load_humaneval_data() -> Result<Vec<HumanEvalRow>> {
    let url = "https://datasets-server.huggingface.co/rows?dataset=openai/openai_humaneval&config=openai_humaneval&split=test&offset=0&length=200";

    log::info!("Loading HumanEval dataset from HuggingFace");

    let response = reqwest::blocking::get(url)?;
    let json: Value = response.json::<Value>()?;

    let rows = json
        .get("rows")
        .and_then(|v| v.as_array())
        .expect("Expected rows array in response");

    let mut data: Vec<HumanEvalRow> = rows
        .iter()
        .filter_map(|row| {
            let row_data = row.get("row")?;
            let prompt = row_data.get("prompt")?.as_str()?.to_string();
            let canonical_solution = row_data
                .get("canonical_solution")?
                .as_str()?
                .to_string();
            let entry_point = row_data.get("entry_point")?.as_str()?.to_string();
            let test = row_data.get("test")?.as_str()?.to_string();
            Some(HumanEvalRow {
                prompt,
                canonical_solution,
                entry_point,
                test,
            })
        })
        .collect();

    // Deterministically shuffle with seed 42
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    data.shuffle(&mut rng);

    log::info!("Loaded {} HumanEval examples", data.len());
    Ok(data)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_imports() {
        let prompt = "import os\nfrom collections import defaultdict\n\ndef foo():\n    pass";
        let result = extract_imports(prompt);
        assert!(result.contains("import os"));
        assert!(result.contains("from collections import defaultdict"));
        assert!(!result.contains("def foo"));
    }

    #[test]
    fn test_extract_program_with_markdown() {
        let completion = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone!";
        let result = extract_program(completion);
        assert_eq!(result, "def add(a, b):\n    return a + b");
    }

    #[test]
    fn test_extract_program_no_markdown() {
        let completion = "def add(a, b):\n    return a + b";
        let result = extract_program(completion);
        assert_eq!(result, "def add(a, b):\n    return a + b");
    }
}
