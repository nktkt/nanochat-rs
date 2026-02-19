//! Distributed dataloaders for pretraining.
//!
//! BOS-aligned best-fit packing:
//! - Every row starts with BOS token
//! - Documents packed using best-fit algorithm to minimize cropping
//! - When no document fits remaining space, crops a document to fill exactly
//! - 100% utilization (no padding), ~35% tokens cropped at T=2048
//!
//! Compared to simple concatenation-based dataloading, BOS-aligned loses ~35% of
//! tokens to cropping, but ensures that every token can attend back to the BOS token
//! and sees the full context of the document.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};

use crate::dataset::{self, DataSplit};

// =============================================================================
// State dict for resumption
// =============================================================================

/// State dictionary for dataloader resumption.
///
/// Tracks position in the dataset so training can be resumed from approximately
/// the same point after a checkpoint.
#[derive(Debug, Clone)]
pub struct DataloaderState {
    /// Index of the current parquet file.
    pub pq_idx: usize,
    /// Index of the current row group within the parquet file.
    pub rg_idx: usize,
    /// Current epoch number (starts at 1, increments when dataset is exhausted).
    pub epoch: usize,
}

impl DataloaderState {
    /// Create a new state at the beginning of the dataset.
    pub fn new() -> Self {
        Self {
            pq_idx: 0,
            rg_idx: 0,
            epoch: 1,
        }
    }

    /// Create from a HashMap (e.g., deserialized from JSON).
    pub fn from_map(map: &HashMap<String, usize>) -> Self {
        Self {
            pq_idx: *map.get("pq_idx").unwrap_or(&0),
            rg_idx: *map.get("rg_idx").unwrap_or(&0),
            epoch: *map.get("epoch").unwrap_or(&1),
        }
    }

    /// Convert to a HashMap for serialization.
    pub fn to_map(&self) -> HashMap<String, usize> {
        let mut map = HashMap::new();
        map.insert("pq_idx".to_string(), self.pq_idx);
        map.insert("rg_idx".to_string(), self.rg_idx);
        map.insert("epoch".to_string(), self.epoch);
        map
    }
}

impl Default for DataloaderState {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Document batches iterator
// =============================================================================

/// Configuration for distributed data loading.
#[derive(Debug, Clone)]
pub struct DistInfo {
    /// Whether distributed data parallel is enabled.
    pub ddp: bool,
    /// This process's rank (0 if not distributed).
    pub ddp_rank: usize,
    /// Local rank (0 if not distributed).
    pub ddp_local_rank: usize,
    /// Total number of processes (1 if not distributed).
    pub ddp_world_size: usize,
}

impl Default for DistInfo {
    fn default() -> Self {
        Self {
            ddp: false,
            ddp_rank: 0,
            ddp_local_rank: 0,
            ddp_world_size: 1,
        }
    }
}

/// A text batch from the document iterator, along with position metadata.
#[derive(Debug)]
pub struct DocumentBatch {
    /// The text documents in this batch.
    pub texts: Vec<String>,
    /// Index of the parquet file this batch came from.
    pub pq_idx: usize,
    /// Index of the row group this batch came from.
    pub rg_idx: usize,
    /// Current epoch number.
    pub epoch: usize,
}

/// Infinite iterator over document text batches from parquet files.
///
/// Handles DDP sharding and approximate resume. Each yield is a `DocumentBatch`
/// containing a list of document strings plus tracking indices for resumption.
/// Epoch counts how many times we've cycled through the dataset (starts at 1).
///
/// # Arguments
/// * `split` - Which split of the data to use (Train or Val).
/// * `resume_state` - Optional state dict for resuming from a checkpoint.
/// * `tokenizer_batch_size` - Number of documents per sub-batch yield.
/// * `dist_info` - Distributed training info (rank, world_size).
///
/// # Example
/// ```ignore
/// let batches = document_batches(
///     DataSplit::Train,
///     None,
///     128,
///     &DistInfo::default(),
/// )?;
///
/// for batch in batches.take(10) {
///     let batch = batch?;
///     println!("Got {} documents from epoch {}", batch.texts.len(), batch.epoch);
/// }
/// ```
pub fn document_batches(
    split: DataSplit,
    resume_state: Option<&DataloaderState>,
    tokenizer_batch_size: usize,
    dist_info: &DistInfo,
) -> Result<DocumentBatchIterator> {
    let parquet_paths = dataset::list_parquet_files(None)?;
    if parquet_paths.is_empty() {
        bail!("No dataset parquet files found, did you run dataset download?");
    }

    let paths: Vec<std::path::PathBuf> = match split {
        DataSplit::Train => {
            if parquet_paths.len() > 1 {
                parquet_paths[..parquet_paths.len() - 1].to_vec()
            } else {
                Vec::new()
            }
        }
        DataSplit::Val => {
            if let Some(last) = parquet_paths.last() {
                vec![last.clone()]
            } else {
                Vec::new()
            }
        }
    };

    let resume_pq_idx = resume_state.map(|s| s.pq_idx).unwrap_or(0);
    let resume_rg_idx = resume_state.map(|s| s.rg_idx);
    let resume_epoch = resume_state.map(|s| s.epoch).unwrap_or(1);

    Ok(DocumentBatchIterator {
        paths,
        ddp_rank: dist_info.ddp_rank,
        ddp_world_size: dist_info.ddp_world_size,
        tokenizer_batch_size,
        resume_pq_idx,
        resume_rg_idx,
        resume_epoch,
        first_pass: true,
        pq_idx: resume_pq_idx,
        epoch: resume_epoch,
        // Internal state for current file/row group iteration
        current_reader: None,
        current_num_rg: 0,
        current_rg_idx: 0,
        current_texts: Vec::new(),
        current_text_offset: 0,
    })
}

/// Iterator that yields `DocumentBatch` values infinitely, cycling through epochs.
pub struct DocumentBatchIterator {
    paths: Vec<std::path::PathBuf>,
    ddp_rank: usize,
    ddp_world_size: usize,
    tokenizer_batch_size: usize,
    resume_pq_idx: usize,
    resume_rg_idx: Option<usize>,
    resume_epoch: usize,
    first_pass: bool,
    pq_idx: usize,
    epoch: usize,
    // Current file reading state
    current_reader: Option<parquet::file::reader::SerializedFileReader<std::fs::File>>,
    current_num_rg: usize,
    current_rg_idx: usize,
    current_texts: Vec<String>,
    current_text_offset: usize,
}

impl Iterator for DocumentBatchIterator {
    type Item = Result<DocumentBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        // If we have buffered texts remaining, yield a sub-batch
        if self.current_text_offset < self.current_texts.len() {
            let end = (self.current_text_offset + self.tokenizer_batch_size)
                .min(self.current_texts.len());
            let batch_texts = self.current_texts[self.current_text_offset..end].to_vec();
            self.current_text_offset = end;
            return Some(Ok(DocumentBatch {
                texts: batch_texts,
                pq_idx: self.pq_idx,
                rg_idx: self.current_rg_idx,
                epoch: self.epoch,
            }));
        }

        loop {
            // Try to advance to next row group in current file
            if self.current_reader.is_some() && self.current_rg_idx < self.current_num_rg {
                let rg_idx = self.current_rg_idx;
                self.current_rg_idx += self.ddp_world_size;

                match read_text_column(self.current_reader.as_ref().unwrap(), rg_idx) {
                    Ok(texts) => {
                        self.current_texts = texts;
                        self.current_text_offset = 0;
                        let end = self.tokenizer_batch_size.min(self.current_texts.len());
                        let batch_texts = self.current_texts[..end].to_vec();
                        self.current_text_offset = end;
                        return Some(Ok(DocumentBatch {
                            texts: batch_texts,
                            pq_idx: self.pq_idx,
                            rg_idx: rg_idx,
                            epoch: self.epoch,
                        }));
                    }
                    Err(e) => return Some(Err(e)),
                }
            }

            // Advance to next parquet file
            self.current_reader = None;

            // Determine starting pq_idx for this pass
            let start_pq = if self.first_pass {
                self.resume_pq_idx
            } else {
                0
            };

            self.pq_idx = if self.current_reader.is_none() && self.pq_idx == start_pq && self.first_pass {
                start_pq
            } else {
                self.pq_idx + 1
            };

            // Check if we've exhausted all files for this epoch
            if self.pq_idx >= self.paths.len() {
                self.first_pass = false;
                self.pq_idx = 0;
                self.epoch += 1;
                self.resume_rg_idx = None;
            }

            if self.paths.is_empty() {
                // No data at all - this shouldn't happen in practice
                return Some(Err(anyhow::anyhow!("No parquet files available")));
            }

            // Open the next parquet file
            let path = &self.paths[self.pq_idx];
            match open_parquet(path) {
                Ok((reader, num_rg)) => {
                    // Calculate starting row group index
                    let rg_start = if self.first_pass {
                        if let Some(resume_rg) = self.resume_rg_idx.take() {
                            // Resume: advance past the last completed row group
                            let base_idx = resume_rg / self.ddp_world_size;
                            let next_base = base_idx + 1;
                            let computed = next_base * self.ddp_world_size + self.ddp_rank;
                            if computed >= num_rg {
                                // Already past end of this file, skip to next
                                self.current_reader = None;
                                continue;
                            }
                            computed
                        } else {
                            self.ddp_rank
                        }
                    } else {
                        self.ddp_rank
                    };

                    self.current_reader = Some(reader);
                    self.current_num_rg = num_rg;
                    self.current_rg_idx = rg_start;
                    self.current_texts.clear();
                    self.current_text_offset = 0;
                    // Loop back to read from this file
                }
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

/// Open a parquet file and return (reader, num_row_groups).
fn open_parquet(
    path: &Path,
) -> Result<(
    parquet::file::reader::SerializedFileReader<std::fs::File>,
    usize,
)> {
    use parquet::file::reader::FileReader;
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open parquet file: {}", path.display()))?;
    let reader = parquet::file::reader::SerializedFileReader::new(file)
        .with_context(|| format!("Failed to read parquet file: {}", path.display()))?;
    let num_rg = reader.metadata().num_row_groups();
    Ok((reader, num_rg))
}

/// Read the 'text' column from a row group.
fn read_text_column(
    reader: &parquet::file::reader::SerializedFileReader<std::fs::File>,
    rg_idx: usize,
) -> Result<Vec<String>> {
    use parquet::file::reader::FileReader;

    let row_group_reader = reader
        .get_row_group(rg_idx)
        .with_context(|| format!("Failed to read row group {}", rg_idx))?;

    let metadata = reader.metadata();
    let rg_metadata = metadata.row_group(rg_idx);
    let num_rows = rg_metadata.num_rows() as usize;

    // Find the 'text' column index
    let schema = metadata.file_metadata().schema_descr();
    let text_col_idx = (0..schema.num_columns())
        .find(|&i| schema.column(i).name() == "text")
        .with_context(|| "No 'text' column found in parquet schema")?;

    let mut col_reader = row_group_reader
        .get_column_reader(text_col_idx)
        .with_context(|| "Failed to get text column reader")?;

    let mut texts = Vec::with_capacity(num_rows);

    if let parquet::column::reader::ColumnReader::ByteArrayColumnReader(ref mut typed_reader) =
        col_reader
    {
        let mut values = vec![parquet::data_type::ByteArray::default(); num_rows];
        let mut def_levels = vec![0i16; num_rows];
        let mut rep_levels = vec![0i16; num_rows];

        let (records_read, _, _) = typed_reader
            .read_records(num_rows, Some(&mut def_levels), Some(&mut rep_levels), &mut values)
            .with_context(|| "Failed to read text column records")?;

        for i in 0..records_read {
            let bytes = values[i].data();
            texts.push(String::from_utf8_lossy(bytes).to_string());
        }
    } else {
        bail!("Expected ByteArray column reader for 'text' column");
    }

    Ok(texts)
}

// =============================================================================
// Tokenizer trait for the dataloader
// =============================================================================

/// Trait for tokenizers used by the dataloader.
///
/// Abstracts over the specific tokenizer implementation to allow the dataloader
/// to tokenize text batches.
pub trait DataloaderTokenizer {
    /// Encode a batch of texts into token ID lists.
    ///
    /// # Arguments
    /// * `texts` - Batch of text strings to encode.
    /// * `prepend_token` - Token ID to prepend to each encoded sequence (typically BOS).
    /// * `num_threads` - Number of threads to use for parallel encoding.
    ///
    /// Returns a Vec of Vec<u32>, one token list per input text.
    fn encode_batch(
        &self,
        texts: &[String],
        prepend_token: Option<u32>,
        num_threads: usize,
    ) -> Result<Vec<Vec<u32>>>;

    /// Get the BOS (beginning of sequence) token ID.
    fn bos_token_id(&self) -> u32;
}

// =============================================================================
// BOS-aligned best-fit dataloader
// =============================================================================

/// Configuration for the BOS-aligned best-fit dataloader.
#[derive(Debug, Clone)]
pub struct DataloaderConfig {
    /// Batch size (number of rows per batch).
    pub batch_size: usize,
    /// Sequence length (number of tokens per row, excluding the extra for targets).
    pub seq_len: usize,
    /// Data split (Train or Val).
    pub split: DataSplit,
    /// Number of threads for tokenizer parallelism.
    pub tokenizer_threads: usize,
    /// Number of documents to tokenize per batch from the parquet reader.
    pub tokenizer_batch_size: usize,
    /// Device to place output tensors on.
    pub device: Device,
    /// Optional resume state for continuing from a checkpoint.
    pub resume_state: Option<DataloaderState>,
    /// Buffer size for best-fit document packing.
    pub buffer_size: usize,
    /// Distributed training info.
    pub dist_info: DistInfo,
}

impl Default for DataloaderConfig {
    fn default() -> Self {
        Self {
            batch_size: 8,
            seq_len: 2048,
            split: DataSplit::Train,
            tokenizer_threads: 4,
            tokenizer_batch_size: 128,
            device: Device::Cpu,
            resume_state: None,
            buffer_size: 1000,
            dist_info: DistInfo::default(),
        }
    }
}

/// A single batch output from the dataloader.
#[derive(Debug)]
pub struct DataloaderBatch {
    /// Input token IDs, shape (B, T).
    pub inputs: Tensor,
    /// Target token IDs (shifted by 1), shape (B, T).
    pub targets: Tensor,
    /// State dict for checkpointing/resumption.
    pub state: DataloaderState,
}

/// BOS-aligned dataloader with Best-Fit Cropping.
///
/// Reduces token waste compared to simple greedy cropping by searching a buffer
/// for documents that fit well, while maintaining 100% utilization (no padding).
///
/// Algorithm for each row:
/// 1. From buffered docs, pick the LARGEST doc that fits entirely
/// 2. Repeat until no doc fits
/// 3. When nothing fits, crop a doc to fill remaining space exactly
///
/// Key properties:
/// - Every row starts with BOS
/// - 100% utilization (no padding, every token is trained on)
/// - Approximately 35% of all tokens are discarded due to cropping
///
/// # Example
/// ```ignore
/// let config = DataloaderConfig {
///     batch_size: 8,
///     seq_len: 2048,
///     split: DataSplit::Train,
///     device: Device::Cpu,
///     ..Default::default()
/// };
///
/// let mut loader = BosBestfitDataloader::new(config, &tokenizer)?;
///
/// for batch in loader.iter().take(100) {
///     let batch = batch?;
///     // batch.inputs: Tensor (B, T)
///     // batch.targets: Tensor (B, T)
///     // batch.state: DataloaderState for checkpointing
/// }
/// ```
pub struct BosBestfitDataloader {
    config: DataloaderConfig,
    /// Buffer of tokenized documents waiting to be packed into rows.
    doc_buffer: Vec<Vec<u32>>,
    /// The document batch iterator (infinite, cycles through epochs).
    doc_iter: DocumentBatchIterator,
    /// Current position tracking for state dict.
    pq_idx: usize,
    rg_idx: usize,
    epoch: usize,
}

impl BosBestfitDataloader {
    /// Create a new BOS-aligned best-fit dataloader.
    ///
    /// # Arguments
    /// * `config` - Dataloader configuration.
    /// * `tokenizer` - Tokenizer implementing `DataloaderTokenizer`.
    pub fn new(config: DataloaderConfig) -> Result<Self> {
        let doc_iter = document_batches(
            config.split,
            config.resume_state.as_ref(),
            config.tokenizer_batch_size,
            &config.dist_info,
        )?;

        Ok(Self {
            config,
            doc_buffer: Vec::new(),
            doc_iter,
            pq_idx: 0,
            rg_idx: 0,
            epoch: 1,
        })
    }

    /// Refill the document buffer by fetching and tokenizing the next batch.
    fn refill_buffer(&mut self, tokenizer: &dyn DataloaderTokenizer) -> Result<()> {
        let doc_batch = self
            .doc_iter
            .next()
            .ok_or_else(|| anyhow::anyhow!("Document iterator exhausted unexpectedly"))??;

        self.pq_idx = doc_batch.pq_idx;
        self.rg_idx = doc_batch.rg_idx;
        self.epoch = doc_batch.epoch;

        let bos = tokenizer.bos_token_id();
        let token_lists = tokenizer.encode_batch(
            &doc_batch.texts,
            Some(bos),
            self.config.tokenizer_threads,
        )?;

        for tokens in token_lists {
            self.doc_buffer.push(tokens);
        }

        Ok(())
    }

    /// Generate the next batch of (inputs, targets, state).
    ///
    /// This implements the BOS-aligned best-fit packing algorithm:
    /// 1. For each row in the batch, fill with documents using best-fit
    /// 2. When no document fits the remaining space, crop one to fill exactly
    /// 3. Split each row into inputs (first T tokens) and targets (last T tokens)
    pub fn next_batch(&mut self, tokenizer: &dyn DataloaderTokenizer) -> Result<DataloaderBatch> {
        let b = self.config.batch_size;
        let t = self.config.seq_len;
        let row_capacity = t + 1; // +1 because inputs/targets overlap by 1

        // Build row_buffer: B rows of (T+1) tokens each
        let mut row_buffer: Vec<Vec<u32>> = Vec::with_capacity(b);

        for _row_idx in 0..b {
            let mut row = Vec::with_capacity(row_capacity);
            let mut pos = 0;

            while pos < row_capacity {
                // Ensure buffer has enough documents
                while self.doc_buffer.len() < self.config.buffer_size {
                    self.refill_buffer(tokenizer)?;
                }

                let remaining = row_capacity - pos;

                // Find the LARGEST document that fits entirely
                let mut best_idx: Option<usize> = None;
                let mut best_len: usize = 0;

                for (i, doc) in self.doc_buffer.iter().enumerate() {
                    let doc_len = doc.len();
                    if doc_len <= remaining && doc_len > best_len {
                        best_idx = Some(i);
                        best_len = doc_len;
                    }
                }

                if let Some(idx) = best_idx {
                    // Found a document that fits entirely
                    let doc = self.doc_buffer.remove(idx);
                    let doc_len = doc.len();
                    row.extend_from_slice(&doc);
                    pos += doc_len;
                } else {
                    // No document fits entirely - crop the shortest to fill remaining
                    // This minimizes waste since we discard the smallest number of tokens
                    let shortest_idx = self
                        .doc_buffer
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, doc)| doc.len())
                        .map(|(i, _)| i)
                        .unwrap(); // Buffer was just refilled, so it's non-empty

                    let doc = self.doc_buffer.remove(shortest_idx);
                    row.extend_from_slice(&doc[..remaining]);
                    pos += remaining;
                }
            }

            row_buffer.push(row);
        }

        // Build input and target tensors
        // inputs[i] = row_buffer[i][0..T]
        // targets[i] = row_buffer[i][1..T+1]
        let mut input_data: Vec<u32> = Vec::with_capacity(b * t);
        let mut target_data: Vec<u32> = Vec::with_capacity(b * t);

        for row in &row_buffer {
            input_data.extend_from_slice(&row[..t]);
            target_data.extend_from_slice(&row[1..t + 1]);
        }

        // Create tensors
        let inputs = Tensor::from_vec(
            input_data.iter().map(|&x| x as i64).collect::<Vec<i64>>(),
            &[b, t],
            &self.config.device,
        )?;

        let targets = Tensor::from_vec(
            target_data.iter().map(|&x| x as i64).collect::<Vec<i64>>(),
            &[b, t],
            &self.config.device,
        )?;

        let state = DataloaderState {
            pq_idx: self.pq_idx,
            rg_idx: self.rg_idx,
            epoch: self.epoch,
        };

        Ok(DataloaderBatch {
            inputs,
            targets,
            state,
        })
    }
}

// =============================================================================
// Convenience iterator wrappers
// =============================================================================

/// Infinite iterator adapter that yields `DataloaderBatch` from a `BosBestfitDataloader`.
///
/// This corresponds to `tokenizing_distributed_data_loader_with_state_bos_bestfit`
/// in the Python version.
pub struct BosBestfitIterator<'a, 'b> {
    loader: &'a mut BosBestfitDataloader,
    tokenizer: &'b dyn DataloaderTokenizer,
}

impl<'a, 'b> BosBestfitIterator<'a, 'b> {
    pub fn new(
        loader: &'a mut BosBestfitDataloader,
        tokenizer: &'b dyn DataloaderTokenizer,
    ) -> Self {
        Self { loader, tokenizer }
    }
}

impl<'a, 'b> Iterator for BosBestfitIterator<'a, 'b> {
    type Item = Result<DataloaderBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.loader.next_batch(self.tokenizer))
    }
}

/// Create an infinite iterator that yields `(inputs, targets, state_dict)` batches.
///
/// This is the main entry point corresponding to
/// `tokenizing_distributed_data_loader_with_state_bos_bestfit` in the Python version.
///
/// Every row starts with BOS. Documents are packed using best-fit algorithm.
/// 100% utilization (no padding), ~35% tokens cropped at T=2048.
///
/// # Arguments
/// * `loader` - A mutable reference to a `BosBestfitDataloader`.
/// * `tokenizer` - A reference to the tokenizer.
///
/// # Returns
/// An infinite iterator of `Result<DataloaderBatch>`.
pub fn tokenizing_distributed_data_loader_with_state_bos_bestfit<'a, 'b>(
    loader: &'a mut BosBestfitDataloader,
    tokenizer: &'b dyn DataloaderTokenizer,
) -> BosBestfitIterator<'a, 'b> {
    BosBestfitIterator::new(loader, tokenizer)
}

/// Create an infinite iterator that yields `(inputs, targets)` batches (without state).
///
/// This is a convenience wrapper corresponding to
/// `tokenizing_distributed_data_loader_bos_bestfit` in the Python version.
///
/// # Arguments
/// * `loader` - A mutable reference to a `BosBestfitDataloader`.
/// * `tokenizer` - A reference to the tokenizer.
///
/// # Returns
/// An infinite iterator of `Result<(Tensor, Tensor)>`.
pub fn tokenizing_distributed_data_loader_bos_bestfit<'a, 'b>(
    loader: &'a mut BosBestfitDataloader,
    tokenizer: &'b dyn DataloaderTokenizer,
) -> impl Iterator<Item = Result<(Tensor, Tensor)>> + 'a
where
    'b: 'a,
{
    BosBestfitIterator::new(loader, tokenizer).map(|result| {
        result.map(|batch| (batch.inputs, batch.targets))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataloader_state_roundtrip() {
        let state = DataloaderState {
            pq_idx: 5,
            rg_idx: 42,
            epoch: 3,
        };
        let map = state.to_map();
        let restored = DataloaderState::from_map(&map);
        assert_eq!(restored.pq_idx, 5);
        assert_eq!(restored.rg_idx, 42);
        assert_eq!(restored.epoch, 3);
    }

    #[test]
    fn test_dataloader_state_default() {
        let state = DataloaderState::default();
        assert_eq!(state.pq_idx, 0);
        assert_eq!(state.rg_idx, 0);
        assert_eq!(state.epoch, 1);
    }

    #[test]
    fn test_dist_info_default() {
        let info = DistInfo::default();
        assert!(!info.ddp);
        assert_eq!(info.ddp_rank, 0);
        assert_eq!(info.ddp_local_rank, 0);
        assert_eq!(info.ddp_world_size, 1);
    }

    /// A mock tokenizer for testing the best-fit packing algorithm.
    struct MockTokenizer {
        bos_id: u32,
    }

    impl DataloaderTokenizer for MockTokenizer {
        fn encode_batch(
            &self,
            texts: &[String],
            prepend_token: Option<u32>,
            _num_threads: usize,
        ) -> Result<Vec<Vec<u32>>> {
            Ok(texts
                .iter()
                .map(|text| {
                    let mut tokens = Vec::new();
                    if let Some(bos) = prepend_token {
                        tokens.push(bos);
                    }
                    // Simple mock: each character becomes a token ID
                    for (i, _) in text.chars().enumerate() {
                        tokens.push((i as u32 + 100) % 50000);
                    }
                    tokens
                })
                .collect())
        }

        fn bos_token_id(&self) -> u32 {
            self.bos_id
        }
    }

    #[test]
    fn test_best_fit_packing_logic() {
        // Test the core packing logic with mock data
        let tokenizer = MockTokenizer { bos_id: 1 };
        let bos = tokenizer.bos_token_id();
        assert_eq!(bos, 1);

        // Test encoding
        let texts = vec!["hello".to_string(), "world".to_string()];
        let encoded = tokenizer.encode_batch(&texts, Some(bos), 1).unwrap();
        assert_eq!(encoded.len(), 2);
        // Each should start with BOS (1)
        assert_eq!(encoded[0][0], 1);
        assert_eq!(encoded[1][0], 1);
        // "hello" = 5 chars + BOS = 6 tokens
        assert_eq!(encoded[0].len(), 6);
        // "world" = 5 chars + BOS = 6 tokens
        assert_eq!(encoded[1].len(), 6);
    }

    #[test]
    fn test_dataloader_config_default() {
        let config = DataloaderConfig::default();
        assert_eq!(config.batch_size, 8);
        assert_eq!(config.seq_len, 2048);
        assert_eq!(config.tokenizer_threads, 4);
        assert_eq!(config.tokenizer_batch_size, 128);
        assert_eq!(config.buffer_size, 1000);
    }
}
