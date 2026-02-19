//! Task to make nanochat better in spelling and counting.
//!
//! Two tasks:
//! 1. SpellingBee: Count occurrences of a letter in a word (with tool calls)
//! 2. SimpleSpelling: Simply spell words character by character
//!
//! Rust port of tasks/spellingbee.py.

use anyhow::Result;
use rand::Rng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use regex::Regex;

use crate::common::download_file_with_lock;
use crate::tasks::common::{
    Conversation, EvalType, Message, MessageContent, MessagePart, SliceParams, Task,
    make_conversation,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz";
const WORD_LIST_URL: &str =
    "https://raw.githubusercontent.com/dwyl/english-words/refs/heads/master/words_alpha.txt";
const TEST_RANDOM_SEED_OFFSET: u64 = 10_000_000;

lazy_static::lazy_static! {
    static ref ANSWER_RE: Regex = Regex::new(r"#### (\-?[0-9\.\,]+)").unwrap();
}

/// Extract the numerical answer after `####` marker (identical to GSM8K).
fn extract_answer(completion: &str) -> Option<String> {
    ANSWER_RE.captures(completion).map(|caps| {
        caps.get(1)
            .unwrap()
            .as_str()
            .trim()
            .replace(',', "")
    })
}

// User message templates for data augmentation
const USER_MSG_TEMPLATES: &[&str] = &[
    "How many {letter} are in the word {word}",
    "How many {letter} are in {word}",
    "Count the number of {letter} in {word}",
    "How many times does {letter} appear in {word}",
    "What's the count of {letter} in {word}",
    "In the word {word}, how many {letter} are there",
    "How many letter {letter} are in the word {word}",
    "Count how many {letter} appear in {word}",
    "Tell me the number of {letter} in {word}",
    "How many occurrences of {letter} are in {word}",
    "Find the count of {letter} in {word}",
    "Can you count the {letter} letters in {word}",
    "What is the frequency of {letter} in {word}",
    "How many {letter}s are in {word}",
    "How many {letter}'s are in {word}",
    "Count all the {letter} in {word}",
    "How many times is {letter} in {word}",
    "Number of {letter} in {word}",
    "Total count of {letter} in {word}",
    "How many {letter} does {word} have",
    "How many {letter} does {word} contain",
    "What's the number of {letter} in {word}",
    "{word} has how many {letter}",
    "In {word}, count the {letter}",
    "How many {letter} appear in {word}",
    "Count the {letter} in {word}",
    "Give me the count of {letter} in {word}",
    "How many instances of {letter} in {word}",
    "Show me how many {letter} are in {word}",
    "Calculate the number of {letter} in {word}",
    // Spanish
    "\u{00bf}Cu\u{00e1}ntas {letter} hay en {word}?",
    "\u{00bf}Cu\u{00e1}ntas veces aparece {letter} en {word}?",
    "Cuenta las {letter} en {word}",
    "\u{00bf}Cu\u{00e1}ntas letras {letter} tiene {word}?",
    // Chinese (Simplified)
    "{word}\u{4e2d}\u{6709}\u{591a}\u{5c11}\u{4e2a}{letter}",
    "{word}\u{91cc}\u{6709}\u{51e0}\u{4e2a}{letter}",
    "\u{6570}\u{4e00}\u{4e0b}{word}\u{4e2d}\u{7684}{letter}",
    "{word}\u{8fd9}\u{4e2a}\u{8bcd}\u{91cc}\u{6709}\u{591a}\u{5c11}{letter}",
    // Korean
    "{word}\u{c5d0} {letter}\u{ac00} \u{ba87} \u{ac1c} \u{c788}\u{b098}\u{c694}",
    "{word}\u{c5d0}\u{c11c} {letter}\u{c758} \u{ac1c}\u{c218}\u{b294}",
    "{word}\u{c5d0} {letter}\u{ac00} \u{ba87} \u{bc88} \u{b098}\u{c624}\u{b098}\u{c694}",
    "{word}\u{b77c}\u{b294} \u{b2e8}\u{c5b4}\u{c5d0} {letter}\u{ac00} \u{ba87} \u{ac1c}",
    // French
    "Combien de {letter} dans {word}",
    "Combien de fois {letter} appara\u{00ee}t dans {word}",
    "Compte les {letter} dans {word}",
    // German
    "Wie viele {letter} sind in {word}",
    "Wie oft kommt {letter} in {word} vor",
    "Z\u{00e4}hle die {letter} in {word}",
    // Japanese
    "{word}\u{306b}{letter}\u{306f}\u{4f55}\u{500b}\u{3042}\u{308a}\u{307e}\u{3059}\u{304b}",
    "{word}\u{306e}\u{4e2d}\u{306b}{letter}\u{304c}\u{3044}\u{304f}\u{3064}",
    "{word}\u{306b}{letter}\u{304c}\u{4f55}\u{56de}\u{51fa}\u{3066}\u{304f}\u{308b}",
];

// ---------------------------------------------------------------------------
// Word list loading helper
// ---------------------------------------------------------------------------

fn load_word_list() -> Result<Vec<String>> {
    let filename = WORD_LIST_URL.split('/').last().unwrap_or("words_alpha.txt");
    let word_list_path = download_file_with_lock(
        WORD_LIST_URL,
        filename,
        None::<fn(&std::path::PathBuf) -> Result<()>>,
    )?;
    let content = std::fs::read_to_string(&word_list_path)?;
    let words: Vec<String> = content
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    Ok(words)
}

// ---------------------------------------------------------------------------
// SpellingBee Task
// ---------------------------------------------------------------------------

/// SpellingBee: Count the number of occurrences of a letter in a word.
/// Uses tool calls (Python verification) in the assistant response.
pub struct SpellingBee {
    words: Vec<String>,
    pub size: usize,
    pub split: String,
    pub slice: SliceParams,
}

impl SpellingBee {
    pub fn new(size: usize, split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            split == "train" || split == "test",
            "SpellingBee split must be train|test"
        );
        let words = load_word_list()?;
        Ok(Self {
            words,
            size,
            split: split.to_string(),
            slice,
        })
    }

    pub fn with_default_slice(size: usize, split: &str) -> Result<Self> {
        Self::new(size, split, SliceParams::default())
    }
}

impl Task for SpellingBee {
    fn eval_type(&self) -> EvalType {
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.size
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let seed = if self.split == "train" {
            index as u64
        } else {
            TEST_RANDOM_SEED_OFFSET + index as u64
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Pick a random word
        let word = self.words.choose(&mut rng).unwrap().clone();

        // Pick a letter from it (90%) or a random letter (10%)
        let letters_vec: Vec<char> = LETTERS.chars().collect();
        let word_chars: Vec<char> = word.chars().collect();
        let letter = if rng.gen::<f64>() < 0.9 && !word_chars.is_empty() {
            *word_chars.choose(&mut rng).unwrap()
        } else {
            *letters_vec.choose(&mut rng).unwrap()
        };

        // Count occurrences
        let count = word.chars().filter(|&c| c == letter).count();

        // Create user message with template variation
        let template_idx = rng.gen_range(0..USER_MSG_TEMPLATES.len());
        let mut template = USER_MSG_TEMPLATES[template_idx].to_string();

        // 30% chance to lowercase
        if rng.gen::<f64>() < 0.3 {
            template = template.to_lowercase();
        }

        let quote_options = ["", "'", "\""];
        let letter_quote = *quote_options.choose(&mut rng).unwrap();
        let word_quote = *quote_options.choose(&mut rng).unwrap();
        let letter_wrapped = format!("{}{}{}", letter_quote, letter, letter_quote);
        let word_wrapped = format!("{}{}{}", word_quote, word, word_quote);

        let mut user_msg = template
            .replace("{letter}", &letter_wrapped)
            .replace("{word}", &word_wrapped);

        if rng.gen::<f64>() < 0.5 {
            user_msg.push('?');
        }

        // Build assistant response parts
        let mut assistant_parts: Vec<MessagePart> = Vec::new();

        let word_letters = word
            .chars()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");

        let mut manual_text = format!(
            "We are asked to find the number '{}' in the word '{}'. Let me try a manual approach first.\n\nFirst spell the word out:\n{}:{}\n\nThen count the occurrences of '{}':\n",
            letter, word, word, word_letters, letter
        );

        let mut running_count = 0;
        for (i, ch) in word.chars().enumerate() {
            if ch == letter {
                running_count += 1;
                manual_text.push_str(&format!("{}:{} hit! count={}\n", i + 1, ch, running_count));
            } else {
                manual_text.push_str(&format!("{}:{}\n", i + 1, ch));
            }
        }

        manual_text.push_str(&format!("\nThis gives us {}.", running_count));
        assistant_parts.push(MessagePart {
            part_type: "text".to_string(),
            text: manual_text,
        });

        // Python verification part
        assistant_parts.push(MessagePart {
            part_type: "text".to_string(),
            text: "\n\nLet me double check this using Python:\n\n".to_string(),
        });

        let python_expr = format!("'{}'.count('{}')", word, letter);
        assistant_parts.push(MessagePart {
            part_type: "python".to_string(),
            text: python_expr,
        });
        assistant_parts.push(MessagePart {
            part_type: "python_output".to_string(),
            text: count.to_string(),
        });

        // Final answer
        assistant_parts.push(MessagePart {
            part_type: "text".to_string(),
            text: format!(
                "\n\nPython gives us {}.\n\nMy final answer is:\n\n#### {}",
                count, count
            ),
        });

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(user_msg),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Parts(assistant_parts),
            },
        ];

        Ok(make_conversation(messages))
    }

    fn evaluate(&self, conversation: &Conversation, assistant_response: &str) -> Result<i32> {
        // Extract ground truth from conversation's last assistant message
        let messages = conversation
            .get("messages")
            .and_then(|v| v.as_array())
            .expect("conversation must have messages");
        let last_msg = messages.last().unwrap();
        let content = last_msg.get("content").unwrap();

        let last_text = if let Some(parts) = content.as_array() {
            parts
                .last()
                .and_then(|p| p.get("text"))
                .and_then(|t| t.as_str())
                .unwrap_or("")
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
// SimpleSpelling Task
// ---------------------------------------------------------------------------

/// Much simpler task: just practice spelling words character by character.
pub struct SimpleSpelling {
    words: Vec<String>,
    pub size: usize,
    pub split: String,
    pub slice: SliceParams,
}

impl SimpleSpelling {
    pub fn new(size: usize, split: &str, slice: SliceParams) -> Result<Self> {
        assert!(
            split == "train" || split == "test",
            "SimpleSpelling split must be train|test"
        );
        let mut words = load_word_list()?;

        // Use a different word order than SpellingBee
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        words.shuffle(&mut rng);

        Ok(Self {
            words,
            size,
            split: split.to_string(),
            slice,
        })
    }

    pub fn with_default_slice(size: usize, split: &str) -> Result<Self> {
        Self::new(size, split, SliceParams::default())
    }
}

impl Task for SimpleSpelling {
    fn eval_type(&self) -> EvalType {
        EvalType::Generative
    }

    fn num_examples(&self) -> usize {
        self.size
    }

    fn get_example(&self, index: usize) -> Result<Conversation> {
        let seed = if self.split == "train" {
            index as u64
        } else {
            TEST_RANDOM_SEED_OFFSET + index as u64
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let word = self.words.choose(&mut rng).unwrap().clone();
        let word_letters = word
            .chars()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: MessageContent::Text(format!("Spell the word: {}", word)),
            },
            Message {
                role: "assistant".to_string(),
                content: MessageContent::Text(format!("{}:{}", word, word_letters)),
            },
        ];

        Ok(make_conversation(messages))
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
