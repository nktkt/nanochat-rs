//! BPE Tokenizer in the style of GPT-4.
//!
//! Two implementations are available:
//! 1) HuggingFace Tokenizer that can do both training and inference but is really confusing
//! 2) Our own RustBPE Tokenizer for training and tiktoken for efficient inference
//!
//! This is a Rust port of nanochat/tokenizer.py.

use anyhow::{anyhow, bail, Context, Result};
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Every document begins with the Beginning of Sequence (BOS) token that
/// delimits documents. The remaining tokens are only used during finetuning
/// to render Conversations into token ids.
pub const SPECIAL_TOKENS: &[&str] = &[
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
];

/// GPT-4-style regex split pattern.
///
/// NOTE: this split pattern deviates from GPT-4 in that we use `\p{N}{1,2}`
/// instead of `\p{N}{1,3}`. This is because we don't want to "waste" too many
/// tokens on numbers for smaller vocab sizes. 2 is the sweet spot for vocab
/// size of 32K.
pub const SPLIT_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

// ---------------------------------------------------------------------------
// Conversation types (for render_conversation / render_for_completion)
// ---------------------------------------------------------------------------

/// A single part inside an assistant message that may contain tool calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagePart {
    /// One of "text", "python", "python_output"
    #[serde(rename = "type")]
    pub part_type: String,
    pub text: String,
}

/// The content of a message: either a plain string or a list of parts.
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

/// A conversation is a list of messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    pub messages: Vec<Message>,
}

// ---------------------------------------------------------------------------
// NanochatTokenizer trait
// ---------------------------------------------------------------------------

/// Trait that all nanochat tokenizer implementations must satisfy.
pub trait NanochatTokenizer {
    /// Total vocabulary size (regular tokens + special tokens).
    fn get_vocab_size(&self) -> usize;

    /// Encode a string into a list of token ids (no special tokens prepended/appended).
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Encode a string with an optional prepend and/or append token id.
    fn encode_with_options(
        &self,
        text: &str,
        prepend: Option<u32>,
        append: Option<u32>,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(p) = prepend {
            ids.push(p);
        }
        ids.extend(self.encode(text));
        if let Some(a) = append {
            ids.push(a);
        }
        ids
    }

    /// Encode a single special token string (e.g. "<|bos|>") into its token id.
    fn encode_special(&self, text: &str) -> u32;

    /// Return the BOS token id.
    fn get_bos_token_id(&self) -> u32;

    /// Decode a slice of token ids back into a string.
    fn decode(&self, ids: &[u32]) -> String;

    /// Return the string representation of a single token id.
    fn id_to_token(&self, id: u32) -> String;

    // -----------------------------------------------------------------------
    // Default implementations that build on the required methods above.
    // -----------------------------------------------------------------------

    /// Tokenize a single Chat conversation into `(ids, mask)` where
    /// `mask[i] == 1` for tokens the assistant should train on.
    ///
    /// Handles:
    /// - System messages merged into first user message
    /// - user_start / user_end delimiters (mask=0)
    /// - assistant_start / assistant_end delimiters
    /// - Python tool call parts (python_start / python_end with mask=1)
    /// - Python output parts (output_start / output_end with mask=0)
    /// - Truncation to `max_tokens`
    fn render_conversation(
        &self,
        conversation: &Conversation,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u8>)> {
        let mut ids: Vec<u32> = Vec::new();
        let mut mask: Vec<u8> = Vec::new();

        // Helper closure to extend ids and mask.
        let mut add_tokens = |token_ids: &[u32], mask_val: u8| {
            ids.extend_from_slice(token_ids);
            mask.extend(std::iter::repeat(mask_val).take(token_ids.len()));
        };

        // If the first message is a system message, merge it with the second
        // (user) message. We clone the messages to avoid mutating the original.
        let messages: Vec<Message> = {
            let msgs = &conversation.messages;
            if !msgs.is_empty() && msgs[0].role == "system" {
                if msgs.len() < 2 || msgs[1].role != "user" {
                    bail!("System message must be followed by a user message");
                }
                let system_text = match &msgs[0].content {
                    MessageContent::Text(s) => s.clone(),
                    _ => bail!("System message content must be a plain string"),
                };
                let user_text = match &msgs[1].content {
                    MessageContent::Text(s) => s.clone(),
                    _ => bail!("User message content must be a plain string"),
                };
                let merged_content = format!("{}\n\n{}", system_text, user_text);
                let mut merged = vec![Message {
                    role: "user".to_string(),
                    content: MessageContent::Text(merged_content),
                }];
                merged.extend_from_slice(&msgs[2..]);
                merged
            } else {
                msgs.clone()
            }
        };

        if messages.is_empty() {
            bail!("Conversation has less than 1 message");
        }

        // Fetch all the special tokens we need.
        let bos = self.get_bos_token_id();
        let user_start = self.encode_special("<|user_start|>");
        let user_end = self.encode_special("<|user_end|>");
        let assistant_start = self.encode_special("<|assistant_start|>");
        let assistant_end = self.encode_special("<|assistant_end|>");
        let python_start = self.encode_special("<|python_start|>");
        let python_end = self.encode_special("<|python_end|>");
        let output_start = self.encode_special("<|output_start|>");
        let output_end = self.encode_special("<|output_end|>");

        // Begin with BOS token (mask=0).
        add_tokens(&[bos], 0);

        for (i, message) in messages.iter().enumerate() {
            // Sanity checking: messages must alternate user / assistant.
            let must_be_from = if i % 2 == 0 { "user" } else { "assistant" };
            if message.role != must_be_from {
                bail!(
                    "Message {} is from {} but should be from {}",
                    i,
                    message.role,
                    must_be_from
                );
            }

            if message.role == "user" {
                let text = match &message.content {
                    MessageContent::Text(s) => s.as_str(),
                    _ => bail!("User messages are simply expected to be strings"),
                };
                let value_ids = self.encode(text);
                add_tokens(&[user_start], 0);
                add_tokens(&value_ids, 0);
                add_tokens(&[user_end], 0);
            } else if message.role == "assistant" {
                add_tokens(&[assistant_start], 0);
                match &message.content {
                    MessageContent::Text(s) => {
                        let value_ids = self.encode(s);
                        add_tokens(&value_ids, 1);
                    }
                    MessageContent::Parts(parts) => {
                        for part in parts {
                            let value_ids = self.encode(&part.text);
                            match part.part_type.as_str() {
                                "text" => {
                                    add_tokens(&value_ids, 1);
                                }
                                "python" => {
                                    add_tokens(&[python_start], 1);
                                    add_tokens(&value_ids, 1);
                                    add_tokens(&[python_end], 1);
                                }
                                "python_output" => {
                                    add_tokens(&[output_start], 0);
                                    add_tokens(&value_ids, 0);
                                    add_tokens(&[output_end], 0);
                                }
                                other => bail!("Unknown part type: {}", other),
                            }
                        }
                    }
                }
                add_tokens(&[assistant_end], 1);
            }
        }

        // Truncate to max_tokens.
        ids.truncate(max_tokens);
        mask.truncate(max_tokens);

        Ok((ids, mask))
    }

    /// Used during Reinforcement Learning. Render the conversation, remove the
    /// last assistant message, and append the assistant_start token so the model
    /// is primed for a completion.
    fn render_for_completion(&self, conversation: &Conversation) -> Result<Vec<u32>> {
        // Clone and pop the last message (must be from the assistant).
        let mut conv = conversation.clone();
        let last = conv
            .messages
            .last()
            .ok_or_else(|| anyhow!("Conversation has no messages"))?;
        if last.role != "assistant" {
            bail!("Last message must be from the Assistant");
        }
        conv.messages.pop();

        // Tokenize the conversation without the last assistant message.
        let (mut ids, _mask) = self.render_conversation(&conv, 2048)?;

        // Prime the assistant for a completion.
        let assistant_start = self.encode_special("<|assistant_start|>");
        ids.push(assistant_start);

        Ok(ids)
    }

    /// Debug helper: visualize the tokenization with colored output.
    ///
    /// Green = mask 1 (tokens the model trains on), Red = mask 0.
    fn visualize_tokenization(
        &self,
        ids: &[u32],
        mask: &[u8],
        with_token_id: bool,
    ) -> String {
        const RED: &str = "\x1b[91m";
        const GREEN: &str = "\x1b[92m";
        const RESET: &str = "\x1b[0m";
        const GRAY: &str = "\x1b[90m";

        let mut tokens: Vec<String> = Vec::new();
        for (&token_id, &mask_val) in ids.iter().zip(mask.iter()) {
            let token_str = self.decode(&[token_id]);
            let color = if mask_val == 1 { GREEN } else { RED };
            tokens.push(format!("{}{}{}", color, token_str, RESET));
            if with_token_id {
                tokens.push(format!("{}({}){}", GRAY, token_id, RESET));
            }
        }
        tokens.join("|")
    }
}

// ---------------------------------------------------------------------------
// HuggingFaceTokenizer
// ---------------------------------------------------------------------------

/// Wrapper around the HuggingFace `tokenizers` crate.
pub struct HuggingFaceTokenizer {
    tokenizer: tokenizers::Tokenizer,
}

impl HuggingFaceTokenizer {
    /// Load from a HuggingFace Hub pretrained tokenizer (e.g. "gpt2").
    ///
    /// Requires the `http` feature on the `tokenizers` crate. If the feature
    /// is not enabled this will download the tokenizer.json manually via HTTP.
    pub fn from_pretrained(hf_path: &str) -> Result<Self> {
        // Attempt to download tokenizer.json from the Hugging Face Hub directly
        // This avoids requiring the `http` feature on the `tokenizers` crate.
        let url = format!(
            "https://huggingface.co/{}/resolve/main/tokenizer.json",
            hf_path
        );
        let response = reqwest::blocking::get(&url)
            .with_context(|| format!("Failed to download tokenizer from {}", url))?;
        if !response.status().is_success() {
            bail!(
                "Failed to download tokenizer from {} (HTTP {})",
                url,
                response.status()
            );
        }
        let json_bytes = response
            .bytes()
            .with_context(|| "Failed to read tokenizer response body")?;

        // Write to a temporary file and load from there
        let tmp_dir = tempfile::tempdir()
            .with_context(|| "Failed to create temporary directory")?;
        let tmp_path = tmp_dir.path().join("tokenizer.json");
        std::fs::write(&tmp_path, &json_bytes)
            .with_context(|| format!("Failed to write tokenizer to {:?}", tmp_path))?;

        let tokenizer = tokenizers::Tokenizer::from_file(&tmp_path)
            .map_err(|e| anyhow!("Failed to load tokenizer from {:?}: {}", tmp_path, e))?;
        Ok(Self { tokenizer })
    }

    /// Load from a local directory containing `tokenizer.json`.
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let path = dir.as_ref().join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| anyhow!("Failed to load tokenizer from {:?}: {}", path, e))?;
        Ok(Self { tokenizer })
    }

    /// Return a reference to the inner HuggingFace tokenizer.
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    /// Return the list of special tokens registered in this tokenizer.
    pub fn get_special_tokens(&self) -> Vec<String> {
        let special_tokens_map = self.tokenizer.get_added_tokens_decoder();
        special_tokens_map
            .values()
            .map(|t| t.content.clone())
            .collect()
    }

    /// Save the tokenizer to a directory on disk.
    pub fn save<P: AsRef<Path>>(&self, tokenizer_dir: P) -> Result<()> {
        let dir = tokenizer_dir.as_ref();
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create directory {:?}", dir))?;
        let path = dir.join("tokenizer.json");
        self.tokenizer
            .save(&path, false)
            .map_err(|e| anyhow!("Failed to save tokenizer to {:?}: {}", path, e))?;
        log::info!("Saved tokenizer to {:?}", path);
        Ok(())
    }
}

impl NanochatTokenizer for HuggingFaceTokenizer {
    fn get_vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .expect("HuggingFace tokenizer encode failed");
        encoding.get_ids().to_vec()
    }

    fn encode_special(&self, text: &str) -> u32 {
        self.tokenizer
            .token_to_id(text)
            .unwrap_or_else(|| panic!("Special token '{}' not found in tokenizer", text))
    }

    fn get_bos_token_id(&self) -> u32 {
        // 1) Attempt to find a <|bos|> token
        if let Some(id) = self.tokenizer.token_to_id("<|bos|>") {
            return id;
        }
        // 2) If that fails, attempt to find a <|endoftext|> token (e.g. GPT-2 models)
        if let Some(id) = self.tokenizer.token_to_id("<|endoftext|>") {
            return id;
        }
        // 3) If these fail, it's better to crash than to silently return a wrong value
        panic!("Failed to find BOS token in tokenizer");
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer
            .decode(ids, false) // skip_special_tokens = false
            .expect("HuggingFace tokenizer decode failed")
    }

    fn id_to_token(&self, id: u32) -> String {
        self.tokenizer
            .id_to_token(id)
            .unwrap_or_else(|| format!("<unk:{}>", id))
    }
}

// ---------------------------------------------------------------------------
// TiktokenTokenizer (RustBPE-equivalent using tiktoken-rs)
// ---------------------------------------------------------------------------

/// Wrapper around `tiktoken-rs` for efficient BPE inference.
/// This is the Rust equivalent of the Python `RustBPETokenizer` class which
/// uses tiktoken for inference.
pub struct TiktokenTokenizer {
    bpe: tiktoken_rs::CoreBPE,
    /// Map from special token string to token id.
    special_tokens: HashMap<String, u32>,
    /// Reverse map from token id to special token string.
    id_to_special: HashMap<u32, String>,
    /// The BOS token id (cached).
    bos_token_id: u32,
    /// Total vocabulary size.
    vocab_size: usize,
}

impl TiktokenTokenizer {
    /// Create from a pretrained tiktoken encoding name (e.g. "gpt2", "gpt-4").
    pub fn from_pretrained(tiktoken_name: &str) -> Result<Self> {
        // Use the known encoding constructors from tiktoken-rs to get both the
        // CoreBPE and the vocab size. We build the BPE from the model name.
        let bpe = tiktoken_rs::get_bpe_from_model(tiktoken_name)
            .map_err(|e| anyhow!("Failed to load tiktoken encoding '{}': {}", tiktoken_name, e))?;

        // For pretrained tiktoken encodings the BOS token is "<|endoftext|>"
        let mut special_tokens = HashMap::new();
        let mut id_to_special = HashMap::new();

        // tiktoken's special tokens are built in; we map the standard one.
        // encode_with_special_tokens returns Vec<Rank> where Rank = u32.
        let eot_ids = bpe.encode_with_special_tokens("<|endoftext|>");
        let eot_id = *eot_ids
            .first()
            .ok_or_else(|| anyhow!("Failed to encode <|endoftext|> in tiktoken"))?;
        special_tokens.insert("<|endoftext|>".to_string(), eot_id);
        id_to_special.insert(eot_id, "<|endoftext|>".to_string());

        // Compute vocab size: we cannot access CoreBPE internal fields from
        // outside the crate, so we use the known vocab sizes for standard
        // tiktoken encodings. The eot_id is typically at the end of the
        // regular vocab, and it is the first special token. For common
        // encodings: cl100k_base = 100256+1 special = 100257,
        // r50k_base/p50k = 50257, o200k_base = 200000+1 = 200001.
        // We approximate by finding eot_id + number of known specials.
        // For the standard OpenAI encodings, eot_id IS the vocab_size - 1
        // (the endoftext token is the last token). So vocab_size = eot_id + 1.
        // This is a best-effort; for custom encodings, use from_huggingface.
        let vocab_size = (eot_id + 1) as usize;

        Ok(Self {
            bos_token_id: eot_id,
            special_tokens,
            id_to_special,
            bpe,
            vocab_size,
        })
    }

    /// Load from a local directory containing `tokenizer.json`.
    /// We load via the HuggingFace tokenizer format and reconstruct the
    /// tiktoken-rs CoreBPE from the vocabulary.
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let hf = HuggingFaceTokenizer::from_directory(dir)?;
        Self::from_huggingface(&hf)
    }

    /// Construct a TiktokenTokenizer from an existing HuggingFaceTokenizer by
    /// extracting its vocabulary and special tokens.
    pub fn from_huggingface(hf: &HuggingFaceTokenizer) -> Result<Self> {
        let vocab = hf.tokenizer.get_vocab(true);
        let vocab_size = hf.get_vocab_size();

        // Separate regular tokens (mergeable_ranks) from special tokens.
        let added = hf.tokenizer.get_added_tokens_decoder();
        let added_ids: std::collections::HashSet<u32> =
            added.keys().copied().collect();

        // tiktoken-rs Rank = u32. CoreBPE::new requires FxHashMap (from rustc_hash).
        let mut mergeable_ranks: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        for (token_str, &id) in &vocab {
            if !added_ids.contains(&id) {
                mergeable_ranks.insert(token_str.as_bytes().to_vec(), id);
            }
        }

        let mut special_tokens_encoder: FxHashMap<String, u32> = FxHashMap::default();
        for (id, added_token) in &added {
            special_tokens_encoder.insert(added_token.content.clone(), *id);
        }

        let bpe = tiktoken_rs::CoreBPE::new(
            mergeable_ranks,
            special_tokens_encoder.clone(),
            SPLIT_PATTERN,
        )
        .map_err(|e| anyhow!("Failed to create CoreBPE: {}", e))?;

        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        let mut id_to_special: HashMap<u32, String> = HashMap::new();
        for (name, &rank) in &special_tokens_encoder {
            special_tokens.insert(name.clone(), rank);
            id_to_special.insert(rank, name.clone());
        }

        let bos_token_id = special_tokens
            .get("<|bos|>")
            .copied()
            .or_else(|| special_tokens.get("<|endoftext|>").copied())
            .ok_or_else(|| anyhow!("Failed to find BOS token in tokenizer"))?;

        Ok(Self {
            bpe,
            special_tokens,
            id_to_special,
            bos_token_id,
            vocab_size,
        })
    }
}

impl NanochatTokenizer for TiktokenTokenizer {
    fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        // encode_ordinary returns Vec<Rank> where Rank = u32
        self.bpe.encode_ordinary(text)
    }

    fn encode_special(&self, text: &str) -> u32 {
        *self
            .special_tokens
            .get(text)
            .unwrap_or_else(|| panic!("Special token '{}' not found in tokenizer", text))
    }

    fn get_bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    fn decode(&self, ids: &[u32]) -> String {
        // Check if any id is a special token; if so, decode piece by piece.
        // This is needed because CoreBPE::decode does not handle special tokens
        // in the same way as the Python tiktoken library.
        let mut result = String::new();
        for &id in ids {
            if let Some(special) = self.id_to_special.get(&id) {
                result.push_str(special);
            } else {
                // CoreBPE::decode takes Vec<Rank> where Rank = u32
                match self.bpe.decode(vec![id]) {
                    Ok(s) => result.push_str(&s),
                    Err(_) => result.push_str(&format!("<unk:{}>", id)),
                }
            }
        }
        result
    }

    fn id_to_token(&self, id: u32) -> String {
        if let Some(special) = self.id_to_special.get(&id) {
            return special.clone();
        }
        self.decode(&[id])
    }
}

// ---------------------------------------------------------------------------
// Convenience functions
// ---------------------------------------------------------------------------

/// Return the nanochat base directory (default: `~/.cache/nanochat`).
/// Respects the `NANOCHAT_BASE_DIR` environment variable.
pub fn get_base_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NANOCHAT_BASE_DIR") {
        let p = PathBuf::from(dir);
        std::fs::create_dir_all(&p).ok();
        return p;
    }
    let home = dirs_or_home();
    let cache_dir = home.join(".cache");
    let nanochat_dir = cache_dir.join("nanochat");
    std::fs::create_dir_all(&nanochat_dir).ok();
    nanochat_dir
}

/// Best-effort home directory resolution.
fn dirs_or_home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Load the default nanochat tokenizer from `~/.cache/nanochat/tokenizer/`.
///
/// Tries HuggingFace format first (tokenizer.json).
pub fn get_tokenizer() -> Result<HuggingFaceTokenizer> {
    let base_dir = get_base_dir();
    let tokenizer_dir = base_dir.join("tokenizer");
    HuggingFaceTokenizer::from_directory(&tokenizer_dir)
        .with_context(|| format!("Failed to load tokenizer from {:?}", tokenizer_dir))
}

/// Load the default nanochat tokenizer and return it as a boxed trait object.
pub fn get_tokenizer_dyn() -> Result<Box<dyn NanochatTokenizer>> {
    Ok(Box::new(get_tokenizer()?))
}

// ---------------------------------------------------------------------------
// NanoChatTokenizer - concrete convenience wrapper
// ---------------------------------------------------------------------------

/// Concrete tokenizer struct used throughout the nanochat codebase.
///
/// Wraps [`HuggingFaceTokenizer`] and provides a convenient API that matches
/// what the rest of the crate expects (e.g. `NanoChatTokenizer::new()`).
pub struct NanoChatTokenizer {
    inner: HuggingFaceTokenizer,
}

impl NanoChatTokenizer {
    /// Load the default tokenizer from `~/.cache/nanochat/tokenizer/`.
    pub fn new() -> Result<Self> {
        let inner = get_tokenizer()?;
        Ok(Self { inner })
    }

    /// Load from a specific directory containing `tokenizer.json`.
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let inner = HuggingFaceTokenizer::from_directory(dir)?;
        Ok(Self { inner })
    }

    /// Total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size()
    }

    /// Return the BOS token id.
    pub fn bos_token_id(&self) -> u32 {
        self.inner.get_bos_token_id()
    }

    /// Encode text into token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Encode text with BOS token prepended.
    pub fn encode_with_bos(&self, text: &str, bos: u32) -> Vec<u32> {
        self.inner.encode_with_options(text, Some(bos), None)
    }

    /// Encode with optional prepend/append token ids.
    pub fn encode_with_options(
        &self,
        text: &str,
        prepend: Option<u32>,
        append: Option<u32>,
    ) -> Vec<u32> {
        self.inner.encode_with_options(text, prepend, append)
    }

    /// Encode a single special token string into its token id.
    pub fn encode_special(&self, text: &str) -> u32 {
        self.inner.encode_special(text)
    }

    /// Decode token ids back into a string.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids)
    }

    /// Return the string representation of a single token id.
    pub fn id_to_token(&self, id: u32) -> String {
        self.inner.id_to_token(id)
    }

    /// Render a conversation into (ids, mask).
    pub fn render_conversation(
        &self,
        conversation: &Conversation,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u8>)> {
        self.inner.render_conversation(conversation, max_tokens)
    }

    /// Render a conversation for RL completion.
    pub fn render_for_completion(&self, conversation: &Conversation) -> Result<Vec<u32>> {
        self.inner.render_for_completion(conversation)
    }

    /// Visualize tokenization with colored output.
    pub fn visualize_tokenization(
        &self,
        ids: &[u32],
        mask: &[u8],
        with_token_id: bool,
    ) -> String {
        self.inner.visualize_tokenization(ids, mask, with_token_id)
    }

    /// Access the underlying HuggingFace tokenizer.
    pub fn inner(&self) -> &HuggingFaceTokenizer {
        &self.inner
    }
}

/// Load the `token_bytes.pt`-equivalent data: a 1-D tensor of byte lengths per
/// token id.
///
/// For each token id `i`, `result[i]` is the number of bytes in the UTF-8
/// representation of that token.
pub fn get_token_bytes(device: &Device) -> Result<Tensor> {
    let base_dir = get_base_dir();
    let tokenizer_dir = base_dir.join("tokenizer");

    // We compute it from the tokenizer directly rather than loading a separate file.
    let tok = HuggingFaceTokenizer::from_directory(&tokenizer_dir)?;
    let vocab_size = tok.get_vocab_size();
    let mut byte_lengths: Vec<u32> = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size as u32 {
        let token_str = tok.id_to_token(id);
        byte_lengths.push(token_str.len() as u32);
    }
    let tensor = Tensor::from_vec(byte_lengths, (vocab_size,), device)?;
    Ok(tensor)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_special_tokens_count() {
        assert_eq!(SPECIAL_TOKENS.len(), 9);
    }

    #[test]
    fn test_special_tokens_values() {
        assert_eq!(SPECIAL_TOKENS[0], "<|bos|>");
        assert_eq!(SPECIAL_TOKENS[1], "<|user_start|>");
        assert_eq!(SPECIAL_TOKENS[2], "<|user_end|>");
        assert_eq!(SPECIAL_TOKENS[3], "<|assistant_start|>");
        assert_eq!(SPECIAL_TOKENS[4], "<|assistant_end|>");
        assert_eq!(SPECIAL_TOKENS[5], "<|python_start|>");
        assert_eq!(SPECIAL_TOKENS[6], "<|python_end|>");
        assert_eq!(SPECIAL_TOKENS[7], "<|output_start|>");
        assert_eq!(SPECIAL_TOKENS[8], "<|output_end|>");
    }

    #[test]
    fn test_split_pattern_is_nonempty() {
        assert!(!SPLIT_PATTERN.is_empty());
    }

    #[test]
    fn test_message_content_serde() {
        // Plain text
        let json = r#""hello world""#;
        let content: MessageContent = serde_json::from_str(json).unwrap();
        match content {
            MessageContent::Text(s) => assert_eq!(s, "hello world"),
            _ => panic!("Expected Text variant"),
        }

        // Parts
        let json = r#"[{"type":"text","text":"hello"},{"type":"python","text":"print(1)"}]"#;
        let content: MessageContent = serde_json::from_str(json).unwrap();
        match content {
            MessageContent::Parts(parts) => {
                assert_eq!(parts.len(), 2);
                assert_eq!(parts[0].part_type, "text");
                assert_eq!(parts[1].part_type, "python");
            }
            _ => panic!("Expected Parts variant"),
        }
    }

    #[test]
    fn test_conversation_serde() {
        let json = r#"{
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"}
            ]
        }"#;
        let conv: Conversation = serde_json::from_str(json).unwrap();
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(conv.messages[0].role, "user");
        assert_eq!(conv.messages[1].role, "assistant");
    }

    #[test]
    fn test_conversation_with_system_serde() {
        let json = r#"{
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"}
            ]
        }"#;
        let conv: Conversation = serde_json::from_str(json).unwrap();
        assert_eq!(conv.messages.len(), 3);
        assert_eq!(conv.messages[0].role, "system");
    }

    #[test]
    fn test_conversation_with_parts_serde() {
        let json = r#"{
            "messages": [
                {"role": "user", "content": "Compute 2+2"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Let me compute that."},
                    {"type": "python", "text": "print(2+2)"},
                    {"type": "python_output", "text": "4"},
                    {"type": "text", "text": "The answer is 4."}
                ]}
            ]
        }"#;
        let conv: Conversation = serde_json::from_str(json).unwrap();
        assert_eq!(conv.messages.len(), 2);
        match &conv.messages[1].content {
            MessageContent::Parts(parts) => {
                assert_eq!(parts.len(), 4);
                assert_eq!(parts[0].part_type, "text");
                assert_eq!(parts[1].part_type, "python");
                assert_eq!(parts[2].part_type, "python_output");
                assert_eq!(parts[3].part_type, "text");
            }
            _ => panic!("Expected Parts variant"),
        }
    }

    #[test]
    fn test_get_base_dir() {
        let dir = get_base_dir();
        assert!(dir.to_str().unwrap().contains("nanochat"));
    }
}
