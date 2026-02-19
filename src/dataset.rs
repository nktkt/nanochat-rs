//! The base/pretraining dataset is a set of parquet files.
//!
//! This module contains utilities for:
//! - Iterating over the parquet files and yielding documents from them
//! - Downloading the files on demand if they are not on disk
//!
//! For details of how the dataset was prepared, see `repackage_data_reference.py`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use log::{info, warn};
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::common::get_base_dir;

// =============================================================================
// Dataset constants
// =============================================================================

/// The URL on the internet where the data is hosted and downloaded from on demand.
pub const BASE_URL: &str =
    "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main";

/// The last datashard index (shard_01822.parquet).
pub const MAX_SHARD: usize = 1822;

/// Maximum number of retry attempts when downloading a file.
const MAX_DOWNLOAD_ATTEMPTS: u32 = 5;

/// Returns the data directory path: `<base_dir>/base_data`.
///
/// Creates the directory if it does not exist.
pub fn get_data_dir() -> Result<PathBuf> {
    let base_dir = get_base_dir()?;
    let data_dir = base_dir.join("base_data");
    fs::create_dir_all(&data_dir)
        .with_context(|| format!("Failed to create data directory: {}", data_dir.display()))?;
    Ok(data_dir)
}

/// Convert a shard index to its filename.
///
/// # Example
/// ```ignore
/// assert_eq!(index_to_filename(42), "shard_00042.parquet");
/// ```
pub fn index_to_filename(index: usize) -> String {
    format!("shard_{:05}.parquet", index)
}

// =============================================================================
// Listing parquet files
// =============================================================================

/// List all parquet files in the given data directory.
///
/// Returns sorted full paths to all `.parquet` files (excluding `.tmp` files).
/// If `data_dir` is `None`, uses the default `DATA_DIR`.
///
/// # Example
/// ```ignore
/// let files = list_parquet_files(None)?;
/// for f in &files {
///     println!("{}", f.display());
/// }
/// ```
pub fn list_parquet_files(data_dir: Option<&Path>) -> Result<Vec<PathBuf>> {
    let default_dir = get_data_dir()?;
    let dir = data_dir.unwrap_or(&default_dir);

    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut parquet_files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("Failed to read directory: {}", dir.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().map_or(false, |ext| ext == "parquet")
                && !path
                    .to_string_lossy()
                    .ends_with(".tmp")
        })
        .collect();

    parquet_files.sort();
    Ok(parquet_files)
}

// =============================================================================
// Iterating over parquet files in batches
// =============================================================================

/// The split of the dataset to iterate over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DataSplit {
    /// Training split: all parquet files except the last one.
    Train,
    /// Validation split: only the last parquet file.
    Val,
}

/// Iterate through the dataset, yielding batches of text from row groups.
///
/// - `split`: "train" uses all files except the last, "val" uses only the last.
/// - `start`/`step`: useful for DDP sharding (e.g., start=rank, step=world_size).
///
/// Each yielded batch is a `Vec<String>` containing the text column values from
/// one row group.
///
/// # Example
/// ```ignore
/// for batch in parquets_iter_batched(DataSplit::Train, 0, 1)? {
///     let texts = batch?;
///     for text in &texts {
///         println!("Document: {} chars", text.len());
///     }
/// }
/// ```
pub fn parquets_iter_batched(
    split: DataSplit,
    start: usize,
    step: usize,
) -> Result<impl Iterator<Item = Result<Vec<String>>>> {
    let parquet_paths = list_parquet_files(None)?;

    let paths: Vec<PathBuf> = match split {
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

    Ok(ParquetBatchIterator {
        paths,
        start,
        step,
        current_file_idx: 0,
        current_reader: None,
        current_rg_idx: 0,
        num_row_groups: 0,
    })
}

/// Iterator that yields text batches from row groups across multiple parquet files.
struct ParquetBatchIterator {
    paths: Vec<PathBuf>,
    start: usize,
    step: usize,
    current_file_idx: usize,
    current_reader: Option<SerializedFileReader<std::fs::File>>,
    current_rg_idx: usize,
    num_row_groups: usize,
}

impl Iterator for ParquetBatchIterator {
    type Item = Result<Vec<String>>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            // If we have a reader, try to get the next row group
            if self.current_reader.is_some() {
                if self.current_rg_idx < self.num_row_groups {
                    let rg_idx = self.current_rg_idx;
                    self.current_rg_idx += self.step;

                    let reader = self.current_reader.as_ref().unwrap();
                    match read_text_column_from_row_group(reader, rg_idx) {
                        Ok(texts) => return Some(Ok(texts)),
                        Err(e) => return Some(Err(e)),
                    }
                } else {
                    // Move to next file
                    self.current_reader = None;
                    self.current_file_idx += 1;
                }
            }

            // Try to open the next file
            if self.current_file_idx >= self.paths.len() {
                return None;
            }

            let path = &self.paths[self.current_file_idx];
            match open_parquet_reader(path) {
                Ok((reader, num_rg)) => {
                    self.num_row_groups = num_rg;
                    self.current_rg_idx = self.start;
                    self.current_reader = Some(reader);
                    // Loop back to read from this new reader
                }
                Err(e) => {
                    self.current_file_idx += 1;
                    return Some(Err(e));
                }
            }
        }
    }
}

/// Open a parquet file and return (reader, num_row_groups).
fn open_parquet_reader(
    path: &Path,
) -> Result<(SerializedFileReader<std::fs::File>, usize)> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open parquet file: {}", path.display()))?;
    let reader = SerializedFileReader::new(file)
        .with_context(|| format!("Failed to create parquet reader: {}", path.display()))?;
    let num_rg = reader.metadata().num_row_groups();
    Ok((reader, num_rg))
}

/// Read the 'text' column from a specific row group in a parquet file.
fn read_text_column_from_row_group(
    reader: &SerializedFileReader<std::fs::File>,
    rg_idx: usize,
) -> Result<Vec<String>> {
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

    // Read the text column
    let mut col_reader = row_group_reader
        .get_column_reader(text_col_idx)
        .with_context(|| format!("Failed to get column reader for column {}", text_col_idx))?;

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
            let text = String::from_utf8_lossy(bytes).to_string();
            texts.push(text);
        }
    } else {
        bail!("Expected ByteArray column reader for 'text' column");
    }

    Ok(texts)
}

// =============================================================================
// Downloading parquet files
// =============================================================================

/// Download a single parquet file shard by index.
///
/// Downloads from `BASE_URL` with retry logic and exponential backoff.
/// Writes to a temporary file first, then atomically renames to the final path.
/// Skips download if the file already exists.
///
/// # Arguments
/// * `index` - Shard index (0 to MAX_SHARD).
///
/// # Returns
/// `true` if the file was successfully downloaded (or already existed), `false` on failure.
///
/// # Example
/// ```ignore
/// if download_single_file(0)? {
///     println!("Shard 0 ready!");
/// }
/// ```
pub fn download_single_file(index: usize) -> bool {
    let data_dir = match get_data_dir() {
        Ok(d) => d,
        Err(e) => {
            warn!("Failed to get data directory: {}", e);
            return false;
        }
    };

    let filename = index_to_filename(index);
    let filepath = data_dir.join(&filename);

    // Skip if already exists
    if filepath.exists() {
        info!("Skipping {} (already exists)", filepath.display());
        return true;
    }

    let url = format!("{}/{}", BASE_URL, filename);
    info!("Downloading {}...", filename);

    for attempt in 1..=MAX_DOWNLOAD_ATTEMPTS {
        match download_file_attempt(&url, &filepath) {
            Ok(()) => {
                info!("Successfully downloaded {}", filename);
                return true;
            }
            Err(e) => {
                warn!(
                    "Attempt {}/{} failed for {}: {}",
                    attempt, MAX_DOWNLOAD_ATTEMPTS, filename, e
                );

                // Clean up any partial files
                cleanup_partial_files(&filepath);

                if attempt < MAX_DOWNLOAD_ATTEMPTS {
                    let wait_secs = 2u64.pow(attempt);
                    info!("Waiting {} seconds before retry...", wait_secs);
                    thread::sleep(Duration::from_secs(wait_secs));
                } else {
                    warn!(
                        "Failed to download {} after {} attempts",
                        filename, MAX_DOWNLOAD_ATTEMPTS
                    );
                }
            }
        }
    }

    false
}

/// Attempt to download a file from a URL to a local path.
///
/// Uses a temporary file with `.tmp` extension, then atomically renames on success.
fn download_file_attempt(url: &str, filepath: &Path) -> Result<()> {
    let temp_path = PathBuf::from(format!("{}.tmp", filepath.display()));

    // Download using reqwest blocking client
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .context("Failed to create HTTP client")?;

    let response = client
        .get(url)
        .send()
        .with_context(|| format!("Failed to send request to {}", url))?;

    if !response.status().is_success() {
        bail!("HTTP error {}: {}", response.status(), url);
    }

    let bytes = response
        .bytes()
        .with_context(|| format!("Failed to read response body from {}", url))?;

    // Write to temporary file
    let mut file = std::fs::File::create(&temp_path)
        .with_context(|| format!("Failed to create temp file: {}", temp_path.display()))?;
    file.write_all(&bytes)
        .with_context(|| format!("Failed to write to temp file: {}", temp_path.display()))?;
    file.flush()?;

    // Atomic rename
    fs::rename(&temp_path, filepath).with_context(|| {
        format!(
            "Failed to rename {} -> {}",
            temp_path.display(),
            filepath.display()
        )
    })?;

    Ok(())
}

/// Clean up partial/temporary download files.
fn cleanup_partial_files(filepath: &Path) {
    let temp_path = PathBuf::from(format!("{}.tmp", filepath.display()));

    for path in &[&temp_path, &filepath.to_path_buf()] {
        if path.exists() {
            if let Err(e) = fs::remove_file(path) {
                warn!("Failed to clean up {}: {}", path.display(), e);
            }
        }
    }
}

// =============================================================================
// Batch download (parallel)
// =============================================================================

/// Download multiple parquet shards in parallel.
///
/// # Arguments
/// * `num_files` - Number of shards to download. If `None`, downloads all (MAX_SHARD + 1).
/// * `num_workers` - Number of parallel download threads.
///
/// # Returns
/// The number of successfully downloaded shards.
pub fn download_shards(num_files: Option<usize>, num_workers: usize) -> Result<usize> {
    let num = num_files.unwrap_or(MAX_SHARD + 1).min(MAX_SHARD + 1);
    let indices: Vec<usize> = (0..num).collect();

    let data_dir = get_data_dir()?;
    info!(
        "Downloading {} shards using {} workers...",
        indices.len(),
        num_workers
    );
    info!("Target directory: {}", data_dir.display());

    // Use a thread pool for parallel downloads
    let results: Vec<bool> = if num_workers <= 1 {
        indices.iter().map(|&idx| download_single_file(idx)).collect()
    } else {
        // Simple chunked parallelism using std threads
        let chunk_size = (indices.len() + num_workers - 1) / num_workers;
        let chunks: Vec<Vec<usize>> = indices
            .chunks(chunk_size)
            .map(|c| c.to_vec())
            .collect();

        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                thread::spawn(move || {
                    chunk
                        .iter()
                        .map(|&idx| download_single_file(idx))
                        .collect::<Vec<bool>>()
                })
            })
            .collect();

        let mut all_results = Vec::with_capacity(num);
        for handle in handles {
            match handle.join() {
                Ok(results) => all_results.extend(results),
                Err(_) => {
                    warn!("A download worker thread panicked");
                    all_results.push(false);
                }
            }
        }
        all_results
    };

    let successful = results.iter().filter(|&&s| s).count();
    info!(
        "Done! Downloaded: {}/{} shards to {}",
        successful,
        indices.len(),
        data_dir.display()
    );

    Ok(successful)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_to_filename() {
        assert_eq!(index_to_filename(0), "shard_00000.parquet");
        assert_eq!(index_to_filename(42), "shard_00042.parquet");
        assert_eq!(index_to_filename(1822), "shard_01822.parquet");
    }

    #[test]
    fn test_constants() {
        assert_eq!(MAX_SHARD, 1822);
        assert!(BASE_URL.starts_with("https://huggingface.co/"));
    }

    #[test]
    fn test_list_parquet_files_empty_dir() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let files = list_parquet_files(Some(temp_dir.path()))?;
        assert!(files.is_empty());
        Ok(())
    }

    #[test]
    fn test_list_parquet_files_filters_correctly() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;

        // Create some test files
        std::fs::File::create(temp_dir.path().join("shard_00000.parquet"))?;
        std::fs::File::create(temp_dir.path().join("shard_00001.parquet"))?;
        std::fs::File::create(temp_dir.path().join("shard_00002.parquet.tmp"))?; // Should be excluded
        std::fs::File::create(temp_dir.path().join("readme.txt"))?; // Should be excluded

        let files = list_parquet_files(Some(temp_dir.path()))?;
        assert_eq!(files.len(), 2);
        assert!(files[0].to_string_lossy().contains("shard_00000"));
        assert!(files[1].to_string_lossy().contains("shard_00001"));

        Ok(())
    }

    #[test]
    fn test_data_split() {
        assert_ne!(DataSplit::Train, DataSplit::Val);
        assert_eq!(DataSplit::Train, DataSplit::Train);
    }
}
