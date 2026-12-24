//! Streaming Parquet / JSONL / TSV dataset loader with zero-raw-string
//! retention, 2-pass per-language capping, and parallel featurization.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use arrow_array::{Array, LargeStringArray, RecordBatch, StringArray, StringViewArray};
use arrow_schema::DataType;
use fearless_simd::Level;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::Deserialize;
use spellman_detector::features::{FeatureConfig, push_packed_tokens_capped, token_keys};
use spellman_detector::hash::FeatureHasher;
use spellman_detector::{Lang, MODEL_LANGS, NUM_MODEL_LANGS};

use crate::rng::Rng;

/// Chunk size (rows) for streaming Parquet/JSONL/TSV reads and parallel
/// featurization.
const STREAM_CHUNK: usize = 65_536;

/// Sentinel stored in Pass-1 `lang` arrays for rows with missing or unknown
/// language codes.
const INVALID_LANG: u8 = u8::MAX;

#[derive(Debug)]
pub enum DataError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Parquet {
        path: PathBuf,
        source: parquet::errors::ParquetError,
    },
    Arrow {
        path: PathBuf,
        source: arrow_schema::ArrowError,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    MissingColumn {
        path: PathBuf,
        column: &'static str,
    },
    UnsupportedColumnType {
        path: PathBuf,
        column: &'static str,
        dtype: DataType,
    },
    UnsupportedFormat {
        path: PathBuf,
    },
    MissingSplit {
        dir: PathBuf,
        split: String,
    },
    Empty {
        context: String,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::Io { path, source } => write!(f, "io ({}): {source}", path.display()),
            DataError::Parquet { path, source } => {
                write!(f, "parquet ({}): {source}", path.display())
            }
            DataError::Arrow { path, source } => write!(f, "arrow ({}): {source}", path.display()),
            DataError::Json { path, source } => write!(f, "json ({}): {source}", path.display()),
            DataError::MissingColumn { path, column } => {
                write!(f, "missing column `{column}` in {}", path.display())
            }
            DataError::UnsupportedColumnType {
                path,
                column,
                dtype,
            } => write!(
                f,
                "column `{column}` in {} has unsupported type {dtype:?}",
                path.display()
            ),
            DataError::UnsupportedFormat { path } => {
                write!(f, "unsupported file extension: {}", path.display())
            }
            DataError::MissingSplit { dir, split } => {
                write!(
                    f,
                    "no files found for split `{split}` under {}",
                    dir.display()
                )
            }
            DataError::Empty { context } => write!(f, "empty dataset: {context}"),
        }
    }
}

impl std::error::Error for DataError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DataError::Io { source, .. } => Some(source),
            DataError::Parquet { source, .. } => Some(source),
            DataError::Arrow { source, .. } => Some(source),
            DataError::Json { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl DataError {
    fn io(path: &Path, source: std::io::Error) -> Self {
        DataError::Io {
            path: path.to_path_buf(),
            source,
        }
    }

    fn parquet(path: &Path, source: parquet::errors::ParquetError) -> Self {
        DataError::Parquet {
            path: path.to_path_buf(),
            source,
        }
    }

    fn arrow(path: &Path, source: arrow_schema::ArrowError) -> Self {
        DataError::Arrow {
            path: path.to_path_buf(),
            source,
        }
    }

    fn json(path: &Path, source: serde_json::Error) -> Self {
        DataError::Json {
            path: path.to_path_buf(),
            source,
        }
    }
}

/// Flat ragged representation of featurized training/validation/test rows.
///
/// Row `i`'s packed tokens live at `tokens[offsets[i]..offsets[i + 1]]`:
/// - bits `0..log2_d`: bucket index
/// - bit 30: `LEXICAL_FLAG` (set when loaded with `tag_lexical = true`)
/// - bit 31: sign (`1` = negative, `0` = positive)
#[derive(Clone, Debug)]
pub struct Ragged {
    pub tokens: Vec<u32>,
    pub offsets: Vec<u64>,
    pub y: Vec<u8>,
    pub log2_d: u32,
}

impl Ragged {
    pub fn empty(log2_d: u32) -> Self {
        Self {
            tokens: Vec::new(),
            offsets: vec![0],
            y: Vec::new(),
            log2_d,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.y.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn row_tokens(&self, i: usize) -> &[u32] {
        let start = self.offsets[i] as usize;
        let end = self.offsets[i + 1] as usize;
        &self.tokens[start..end]
    }

    fn append_chunk(&mut self, rows: &[(u8, Vec<u32>)]) {
        let add_tokens: usize = rows.iter().map(|(_, t)| t.len()).sum();
        self.tokens.reserve(add_tokens);
        self.offsets.reserve(rows.len());
        self.y.reserve(rows.len());
        for (label, toks) in rows {
            self.tokens.extend_from_slice(toks);
            self.offsets.push(self.tokens.len() as u64);
            self.y.push(*label);
        }
    }
}

/// Compact bitset for Pass-2 row filtering.
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
        }
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.words[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        let word = self.words.get(i >> 6).copied().unwrap_or(0);
        (word & (1u64 << (i & 63))) != 0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FileFormat {
    Parquet,
    Jsonl,
    Tsv,
}

fn detect_format(path: &Path) -> Result<FileFormat, DataError> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("parquet") => Ok(FileFormat::Parquet),
        Some("jsonl" | "ndjson") => Ok(FileFormat::Jsonl),
        Some("tsv") => Ok(FileFormat::Tsv),
        _ => Err(DataError::UnsupportedFormat {
            path: path.to_path_buf(),
        }),
    }
}

/// Expand a list of file/directory arguments into sorted data file paths.
pub fn expand_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, DataError> {
    let mut out = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut entries = Vec::new();
            for entry in fs::read_dir(path).map_err(|e| DataError::io(path, e))? {
                let p = entry.map_err(|e| DataError::io(path, e))?.path();
                if p.is_file() && detect_format(&p).is_ok() {
                    entries.push(p);
                }
            }
            entries.sort();
            out.extend(entries);
        } else {
            detect_format(path)?;
            out.push(path.clone());
        }
    }
    Ok(out)
}

/// Discover shard files for `split` (`"train"`, `"val"`, `"test"`) under
/// `data_dir`, matching the Hugging Face / legacy spellman layout.
pub fn discover_split_files(data_dir: &Path, split: &str) -> Result<Vec<PathBuf>, DataError> {
    let prefix = format!("{split}-");
    // 1. data_dir/data/{split}-*.parquet  2. data_dir/{split}-*.parquet
    for dir in [data_dir.join("data"), data_dir.to_path_buf()] {
        if !dir.is_dir() {
            continue;
        }
        let mut shards = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|e| DataError::io(&dir, e))? {
            let p = entry.map_err(|e| DataError::io(&dir, e))?.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|n| n.to_str())
                && name.starts_with(&prefix)
                && name.ends_with(".parquet")
            {
                shards.push(p);
            }
        }
        if !shards.is_empty() {
            shards.sort();
            return Ok(shards);
        }
    }
    // 3. Single file fallbacks.
    for candidate in [
        data_dir.join("data").join(format!("{split}.parquet")),
        data_dir.join(format!("{split}.parquet")),
        data_dir.join(format!("{split}.jsonl")),
        data_dir.join(format!("{split}.ndjson")),
        data_dir.join(format!("{split}.tsv")),
    ] {
        if candidate.is_file() {
            return Ok(vec![candidate]);
        }
    }
    Err(DataError::MissingSplit {
        dir: data_dir.to_path_buf(),
        split: split.to_string(),
    })
}

/// Parse an ISO 639-3 code (`"kaz"`, `"aze"`) or NLLB code (`"kaz_Latn"`,
/// `"azj_Latn"`) into its model column index `0..NUM_MODEL_LANGS`.
/// Direct-script languages have no trained column and return `None`.
#[inline]
pub fn lang_to_idx(code: &str) -> Option<u8> {
    let trimmed = code.trim();
    let lang = trimmed
        .parse::<Lang>()
        .ok()
        .or_else(|| Lang::from_nllb(trimmed).map(|(lang, _)| lang))?;
    MODEL_LANGS.iter().position(|&l| l == lang).map(|i| i as u8)
}

#[derive(Deserialize)]
struct JsonlRow<'a> {
    lang: &'a str,
    text: &'a str,
}

#[derive(Deserialize)]
struct JsonlLang<'a> {
    lang: &'a str,
}

/// Extract a `&str` slice from `Utf8`, `LargeUtf8`, or `Utf8View` Arrow arrays.
#[inline]
fn str_at<'a>(
    col: &'a dyn Array,
    row: usize,
    path: &Path,
    name: &'static str,
) -> Result<Option<&'a str>, DataError> {
    if col.is_null(row) {
        return Ok(None);
    }
    match col.data_type() {
        DataType::Utf8 => {
            let arr = col.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
                DataError::UnsupportedColumnType {
                    path: path.to_path_buf(),
                    column: name,
                    dtype: col.data_type().clone(),
                }
            })?;
            Ok(Some(arr.value(row)))
        }
        DataType::LargeUtf8 => {
            let arr = col
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| DataError::UnsupportedColumnType {
                    path: path.to_path_buf(),
                    column: name,
                    dtype: col.data_type().clone(),
                })?;
            Ok(Some(arr.value(row)))
        }
        DataType::Utf8View => {
            let arr = col
                .as_any()
                .downcast_ref::<StringViewArray>()
                .ok_or_else(|| DataError::UnsupportedColumnType {
                    path: path.to_path_buf(),
                    column: name,
                    dtype: col.data_type().clone(),
                })?;
            Ok(Some(arr.value(row)))
        }
        other => Err(DataError::UnsupportedColumnType {
            path: path.to_path_buf(),
            column: name,
            dtype: other.clone(),
        }),
    }
}

fn validate_string_col(col: &dyn Array, path: &Path, name: &'static str) -> Result<(), DataError> {
    match col.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(()),
        other => Err(DataError::UnsupportedColumnType {
            path: path.to_path_buf(),
            column: name,
            dtype: other.clone(),
        }),
    }
}

fn parquet_root_col(
    builder: &ParquetRecordBatchReaderBuilder<File>,
    path: &Path,
    name: &'static str,
) -> Result<usize, DataError> {
    builder
        .parquet_schema()
        .root_schema()
        .get_fields()
        .iter()
        .position(|f| f.name() == name)
        .ok_or_else(|| DataError::MissingColumn {
            path: path.to_path_buf(),
            column: name,
        })
}

fn arrow_col_index(
    batch: &RecordBatch,
    path: &Path,
    name: &'static str,
) -> Result<usize, DataError> {
    batch
        .schema()
        .index_of(name)
        .map_err(|_| DataError::MissingColumn {
            path: path.to_path_buf(),
            column: name,
        })
}

/// Pass-1 scan over all files reading ONLY language labels.
fn scan_labels(files: &[PathBuf]) -> Result<(Vec<u8>, usize), DataError> {
    let mut labels = Vec::new();
    let mut skipped = 0usize;
    for path in files {
        match detect_format(path)? {
            FileFormat::Parquet => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| DataError::parquet(path, e))?;
                let lang_root = parquet_root_col(&builder, path, "lang")?;
                let mask = ProjectionMask::roots(builder.parquet_schema(), [lang_root]);
                let reader = builder
                    .with_projection(mask)
                    .with_batch_size(STREAM_CHUNK)
                    .build()
                    .map_err(|e| DataError::parquet(path, e))?;
                for batch in reader {
                    let batch = batch.map_err(|e| DataError::arrow(path, e))?;
                    let lang_idx = arrow_col_index(&batch, path, "lang")?;
                    let lang_col = batch.column(lang_idx);
                    validate_string_col(lang_col.as_ref(), path, "lang")?;
                    labels.reserve(batch.num_rows());
                    for row in 0..batch.num_rows() {
                        match str_at(lang_col.as_ref(), row, path, "lang")?.and_then(lang_to_idx) {
                            Some(id) => labels.push(id),
                            None => {
                                labels.push(INVALID_LANG);
                                skipped += 1;
                            }
                        }
                    }
                }
            }
            FileFormat::Jsonl => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader
                        .read_line(&mut line)
                        .map_err(|e| DataError::io(path, e))?
                        == 0
                    {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let row: JsonlLang<'_> =
                        serde_json::from_str(trimmed).map_err(|e| DataError::json(path, e))?;
                    match lang_to_idx(row.lang) {
                        Some(id) => labels.push(id),
                        None => {
                            labels.push(INVALID_LANG);
                            skipped += 1;
                        }
                    }
                }
            }
            FileFormat::Tsv => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader
                        .read_line(&mut line)
                        .map_err(|e| DataError::io(path, e))?
                        == 0
                    {
                        break;
                    }
                    let trimmed = line.trim_end_matches(['\n', '\r']);
                    let Some((code, _)) = trimmed.split_once('\t') else {
                        continue;
                    };
                    match lang_to_idx(code) {
                        Some(id) => labels.push(id),
                        None => {
                            labels.push(INVALID_LANG);
                            skipped += 1;
                        }
                    }
                }
            }
        }
    }
    Ok((labels, skipped))
}

type ChunkCallback<'a> = &'a mut dyn FnMut(usize, &[(u8, String)]);

/// Stream `(lang, text)` rows in chunks of [`STREAM_CHUNK`], invoking `on_chunk`
/// with `(global_row_start, chunk_rows)`. Raw strings are dropped immediately
/// after `on_chunk` returns.
fn stream_rows(
    files: &[PathBuf],
    mut on_chunk: impl FnMut(usize, &[(u8, String)]),
) -> Result<(usize, usize), DataError> {
    let mut global_idx = 0usize;
    let mut skipped = 0usize;
    let mut chunk: Vec<(u8, String)> = Vec::with_capacity(STREAM_CHUNK);
    let mut chunk_start = 0usize;

    let flush = |chunk: &mut Vec<(u8, String)>,
                 chunk_start: &mut usize,
                 next_start: usize,
                 cb: ChunkCallback<'_>| {
        if !chunk.is_empty() {
            cb(*chunk_start, chunk);
            chunk.clear();
        }
        *chunk_start = next_start;
    };

    for path in files {
        match detect_format(path)? {
            FileFormat::Parquet => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| DataError::parquet(path, e))?;
                let lang_root = parquet_root_col(&builder, path, "lang")?;
                let text_root = parquet_root_col(&builder, path, "text")?;
                let mask = ProjectionMask::roots(builder.parquet_schema(), [lang_root, text_root]);
                let reader = builder
                    .with_projection(mask)
                    .with_batch_size(STREAM_CHUNK)
                    .build()
                    .map_err(|e| DataError::parquet(path, e))?;
                for batch in reader {
                    let batch = batch.map_err(|e| DataError::arrow(path, e))?;
                    let lang_col = batch.column(arrow_col_index(&batch, path, "lang")?);
                    let text_col = batch.column(arrow_col_index(&batch, path, "text")?);
                    validate_string_col(lang_col.as_ref(), path, "lang")?;
                    validate_string_col(text_col.as_ref(), path, "text")?;
                    for row in 0..batch.num_rows() {
                        let label = str_at(lang_col.as_ref(), row, path, "lang")?
                            .and_then(lang_to_idx)
                            .unwrap_or(INVALID_LANG);
                        let text = str_at(text_col.as_ref(), row, path, "text")?.unwrap_or("");
                        if label == INVALID_LANG {
                            skipped += 1;
                        }
                        chunk.push((label, text.to_string()));
                        global_idx += 1;
                        if chunk.len() >= STREAM_CHUNK {
                            flush(&mut chunk, &mut chunk_start, global_idx, &mut on_chunk);
                        }
                    }
                }
            }
            FileFormat::Jsonl => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader
                        .read_line(&mut line)
                        .map_err(|e| DataError::io(path, e))?
                        == 0
                    {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let row: JsonlRow<'_> =
                        serde_json::from_str(trimmed).map_err(|e| DataError::json(path, e))?;
                    let label = lang_to_idx(row.lang).unwrap_or(INVALID_LANG);
                    if label == INVALID_LANG {
                        skipped += 1;
                    }
                    chunk.push((label, row.text.to_string()));
                    global_idx += 1;
                    if chunk.len() >= STREAM_CHUNK {
                        flush(&mut chunk, &mut chunk_start, global_idx, &mut on_chunk);
                    }
                }
            }
            FileFormat::Tsv => {
                let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader
                        .read_line(&mut line)
                        .map_err(|e| DataError::io(path, e))?
                        == 0
                    {
                        break;
                    }
                    let trimmed = line.trim_end_matches(['\n', '\r']);
                    let Some((code, text)) = trimmed.split_once('\t') else {
                        continue;
                    };
                    let label = lang_to_idx(code).unwrap_or(INVALID_LANG);
                    if label == INVALID_LANG {
                        skipped += 1;
                    }
                    chunk.push((label, text.to_string()));
                    global_idx += 1;
                    if chunk.len() >= STREAM_CHUNK {
                        flush(&mut chunk, &mut chunk_start, global_idx, &mut on_chunk);
                    }
                }
            }
        }
    }
    flush(&mut chunk, &mut chunk_start, global_idx, &mut on_chunk);
    Ok((global_idx, skipped))
}

/// Featurize a raw chunk in parallel using `rayon` and append kept rows into
/// `target`.
fn featurize_into(
    chunk: &[(u8, String)],
    start_idx: usize,
    filter: Option<&BitSet>,
    opts: &LoadOptions<'_>,
    target: &mut Ragged,
) {
    let encoded: Vec<(u8, Vec<u32>)> = chunk
        .par_iter()
        .enumerate()
        .filter_map(|(offset, (label, text))| {
            if *label == INVALID_LANG {
                return None;
            }
            if let Some(bs) = filter
                && !bs.get(start_idx + offset)
            {
                return None;
            }
            let mut toks = Vec::new();
            push_packed_tokens_capped(
                text,
                opts.cfg,
                opts.hasher,
                opts.log2_d,
                opts.level,
                opts.max_tokens,
                opts.tag_lexical,
                &mut toks,
            );
            Some((*label, toks))
        })
        .collect();
    target.append_chunk(&encoded);
}

/// Options for loading & featurizing a split.
pub struct LoadOptions<'a> {
    pub cfg: &'a FeatureConfig,
    pub hasher: &'a FeatureHasher,
    pub log2_d: u32,
    pub level: Level,
    pub max_tokens: usize,
    pub tag_lexical: bool,
    pub per_lang_cap: usize,
    pub cap_overrides: &'a HashMap<u8, usize>,
    pub seed: u64,
}

/// Load a split in a single streaming pass (no balancing / capping).
pub fn load_split(files: &[PathBuf], opts: &LoadOptions<'_>) -> Result<Ragged, DataError> {
    if opts.per_lang_cap > 0 || !opts.cap_overrides.is_empty() {
        return load_split_balanced(files, opts);
    }
    let mut ragged = Ragged::empty(opts.log2_d);
    let (_, skipped) = stream_rows(files, |start_idx, chunk| {
        featurize_into(chunk, start_idx, None, opts, &mut ragged);
    })?;
    if skipped > 0 {
        eprintln!("warning: skipped {skipped} rows with unknown/null language codes");
    }
    Ok(ragged)
}

/// Load a split with 2-pass per-language capping and zero raw-string retention.
fn load_split_balanced(files: &[PathBuf], opts: &LoadOptions<'_>) -> Result<Ragged, DataError> {
    let (labels, skipped) = scan_labels(files)?;
    if skipped > 0 {
        eprintln!("warning: skipping {skipped} rows with unknown/null language codes");
    }

    let mut by_lang: Vec<Vec<usize>> = vec![Vec::new(); NUM_MODEL_LANGS];
    for (i, &lbl) in labels.iter().enumerate() {
        if (lbl as usize) < NUM_MODEL_LANGS {
            by_lang[lbl as usize].push(i);
        }
    }

    let mut rng = Rng::seed_from_u64(opts.seed);
    let mut keep = BitSet::new(labels.len());
    for (lang_id, indices) in by_lang.iter().enumerate() {
        let cap = opts
            .cap_overrides
            .get(&(lang_id as u8))
            .copied()
            .unwrap_or(opts.per_lang_cap);
        if cap == 0 || indices.len() <= cap {
            for &row_idx in indices {
                keep.set(row_idx);
            }
        } else {
            for pos in rng.sample_indices(indices.len(), cap) {
                keep.set(indices[pos]);
            }
        }
    }

    let mut ragged = Ragged::empty(opts.log2_d);
    stream_rows(files, |start_idx, chunk| {
        featurize_into(chunk, start_idx, Some(&keep), opts, &mut ragged);
    })?;
    Ok(ragged)
}

/// Load `train` files and deterministically split off `val_fraction` per
/// language into a validation set (applying `per_lang_cap`/`cap_overrides` to
/// the remaining train rows), in two streaming passes with zero raw-string
/// retention.
pub fn load_train_with_val_split(
    files: &[PathBuf],
    val_fraction: f32,
    opts: &LoadOptions<'_>,
) -> Result<(Ragged, Ragged), DataError> {
    assert!((0.0..1.0).contains(&val_fraction));
    let (labels, skipped) = scan_labels(files)?;
    if skipped > 0 {
        eprintln!("warning: skipping {skipped} rows with unknown/null language codes");
    }

    let mut by_lang: Vec<Vec<usize>> = vec![Vec::new(); NUM_MODEL_LANGS];
    for (i, &lbl) in labels.iter().enumerate() {
        if (lbl as usize) < NUM_MODEL_LANGS {
            by_lang[lbl as usize].push(i);
        }
    }

    let mut rng = Rng::seed_from_u64(opts.seed);
    let mut train_keep = BitSet::new(labels.len());
    let mut val_keep = BitSet::new(labels.len());

    for (lang_id, indices) in by_lang.iter().enumerate() {
        if indices.is_empty() {
            continue;
        }
        let mut val_n = ((indices.len() as f64) * (val_fraction as f64)).round() as usize;
        if val_fraction > 0.0 && indices.len() >= 2 && val_n == 0 {
            val_n = 1;
        }
        if val_n >= indices.len() {
            val_n = indices.len().saturating_sub(1);
        }
        let val_pos = rng.sample_indices(indices.len(), val_n);
        let mut vp = 0usize;
        let mut train_candidates = Vec::with_capacity(indices.len() - val_n);
        for (pos, &row_idx) in indices.iter().enumerate() {
            if vp < val_pos.len() && val_pos[vp] == pos {
                val_keep.set(row_idx);
                vp += 1;
            } else {
                train_candidates.push(row_idx);
            }
        }
        let cap = opts
            .cap_overrides
            .get(&(lang_id as u8))
            .copied()
            .unwrap_or(opts.per_lang_cap);
        if cap == 0 || train_candidates.len() <= cap {
            for row_idx in train_candidates {
                train_keep.set(row_idx);
            }
        } else {
            for pos in rng.sample_indices(train_candidates.len(), cap) {
                train_keep.set(train_candidates[pos]);
            }
        }
    }

    let mut train = Ragged::empty(opts.log2_d);
    let mut val = Ragged::empty(opts.log2_d);
    stream_rows(files, |start_idx, chunk| {
        featurize_into(chunk, start_idx, Some(&train_keep), opts, &mut train);
        featurize_into(chunk, start_idx, Some(&val_keep), opts, &mut val);
    })?;
    Ok((train, val))
}

/// Hash uniformity check over distinct n-gram keys from the first 20,000 rows
/// (matching `train.py:chi_square_stats`).
pub fn chi_square_stats(
    files: &[PathBuf],
    cfg: &FeatureConfig,
    hasher: &FeatureHasher,
    log2_d: u32,
) -> Result<f64, DataError> {
    const MAX_ROWS: usize = 20_000;
    let mut seen_keys: HashSet<u64> = HashSet::new();
    let mut seen_rows = 0usize;
    stream_rows(files, |_, chunk| {
        if seen_rows >= MAX_ROWS {
            return;
        }
        for (_, text) in chunk {
            if seen_rows >= MAX_ROWS {
                break;
            }
            for key in token_keys(text, cfg) {
                seen_keys.insert(key);
            }
            seen_rows += 1;
        }
    })?;
    let d = 1usize << log2_d;
    let mut counts = vec![0u64; d];
    for &key in &seen_keys {
        let (bucket, _) = hasher.bucket(key, log2_d);
        counts[bucket as usize] += 1;
    }
    let total = seen_keys.len() as f64;
    let expected = total / d as f64;
    let chi2: f64 = counts
        .iter()
        .map(|&c| {
            let diff = c as f64 - expected;
            diff * diff / expected
        })
        .sum();
    let dof = (d - 1).max(1) as f64;
    let ratio = chi2 / dof;
    let max_occ = counts.iter().copied().max().unwrap_or(0);
    println!(
        "hash={}: {} distinct keys, chi2/dof = {ratio:.3} (uniform ≈ 1.0), max bucket occupancy = {max_occ} (mean {expected:.1})",
        hasher.id.id(),
        seen_keys.len()
    );
    Ok(ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::RecordBatch;
    use arrow_schema::{Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, ZstdLevel};
    use parquet::file::properties::WriterProperties;
    use spellman_detector::features::LEXICAL_FLAG;

    fn write_parquet_utf8(path: &Path, rows: &[(&str, &str)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lang", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let langs = StringArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>());
        let texts = StringArray::from(rows.iter().map(|r| r.1).collect::<Vec<_>>());
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(langs), Arc::new(texts)]).unwrap();
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
            .build();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn write_parquet_large_utf8(path: &Path, rows: &[(&str, &str)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lang", DataType::LargeUtf8, false),
            Field::new("text", DataType::LargeUtf8, false),
        ]));
        let langs = LargeStringArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>());
        let texts = LargeStringArray::from(rows.iter().map(|r| r.1).collect::<Vec<_>>());
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(langs), Arc::new(texts)]).unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn write_parquet_utf8_view(path: &Path, rows: &[(&str, &str)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lang", DataType::Utf8View, false),
            Field::new("text", DataType::Utf8View, false),
        ]));
        let langs = StringViewArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>());
        let texts = StringViewArray::from(rows.iter().map(|r| r.1).collect::<Vec<_>>());
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(langs), Arc::new(texts)]).unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn loads_multi_shard_parquet_all_string_types_and_balances() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();

        let shard0 = data_dir.join("train-00000-of-00003.parquet");
        let shard1 = data_dir.join("train-00001-of-00003.parquet");
        let shard2 = data_dir.join("train-00002-of-00003.parquet");
        write_parquet_utf8(
            &shard0,
            &[
                ("rus", "Привет мир один"),
                ("rus", "Привет мир два"),
                ("eng", "Hello world one"),
                ("zzz", "unknown lang row skipped"),
            ],
        );
        write_parquet_large_utf8(
            &shard1,
            &[("rus", "Привет мир три"), ("eng", "Hello world two")],
        );
        write_parquet_utf8_view(
            &shard2,
            &[
                ("rus", "Привет мир четыре"),
                ("eng", "Hello world three"),
                ("ukr", "Привіт світ"),
            ],
        );

        let files = discover_split_files(tmp.path(), "train").unwrap();
        assert_eq!(files.len(), 3);

        let cfg = FeatureConfig::default();
        let hasher = FeatureHasher::default();
        let level = Level::new();
        let mut overrides = HashMap::new();
        overrides.insert(lang_to_idx("rus").unwrap(), 2);

        let opts = LoadOptions {
            cfg: &cfg,
            hasher: &hasher,
            log2_d: 14,
            level,
            max_tokens: 64,
            tag_lexical: true,
            per_lang_cap: 10,
            cap_overrides: &overrides,
            seed: 7,
        };
        let ragged = load_split(&files, &opts).unwrap();
        assert_eq!(ragged.len(), 6); // 2 rus (override) + 3 eng + 1 ukr

        let mut counts = [0usize; NUM_MODEL_LANGS];
        for &y in &ragged.y {
            counts[y as usize] += 1;
        }
        assert_eq!(counts[lang_to_idx("rus").unwrap() as usize], 2);
        assert_eq!(counts[lang_to_idx("eng").unwrap() as usize], 3);
        assert_eq!(counts[lang_to_idx("ukr").unwrap() as usize], 1);

        // Verify token parity with spellman-detector.
        let mut expected = Vec::new();
        push_packed_tokens_capped(
            "Привіт світ",
            &cfg,
            &hasher,
            14,
            level,
            64,
            true,
            &mut expected,
        );
        let ukr_pos = ragged
            .y
            .iter()
            .position(|&y| y == lang_to_idx("ukr").unwrap())
            .unwrap();
        assert_eq!(ragged.row_tokens(ukr_pos), expected.as_slice());
        assert!(expected.iter().any(|&t| (t & LEXICAL_FLAG) != 0));
    }

    #[test]
    fn loads_jsonl_and_tsv_identically() {
        let tmp = tempfile::tempdir().unwrap();
        let jsonl = tmp.path().join("val.jsonl");
        let tsv = tmp.path().join("val.tsv");
        fs::write(
            &jsonl,
            "{\"lang\":\"rus\",\"text\":\"Привет мир\"}\n{\"lang\":\"eng\",\"text\":\"Hello world\"}\n",
        )
        .unwrap();
        fs::write(&tsv, "rus\tПривет мир\neng\tHello world\n").unwrap();

        let cfg = FeatureConfig::default();
        let hasher = FeatureHasher::default();
        let empty = HashMap::new();
        let opts = LoadOptions {
            cfg: &cfg,
            hasher: &hasher,
            log2_d: 14,
            level: Level::new(),
            max_tokens: 0,
            tag_lexical: false,
            per_lang_cap: 0,
            cap_overrides: &empty,
            seed: 1,
        };
        let a = load_split(&[jsonl], &opts).unwrap();
        let b = load_split(&[tsv], &opts).unwrap();
        assert_eq!(a.y, b.y);
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.tokens, b.tokens);
    }

    #[test]
    fn auto_val_split_is_stratified_and_disjoint() {
        let tmp = tempfile::tempdir().unwrap();
        let tsv = tmp.path().join("all.tsv");
        let mut content = String::new();
        for i in 0..20 {
            content.push_str(&format!("rus\tПривет мир номер {i}\n"));
            content.push_str(&format!("eng\tHello world number {i}\n"));
        }
        fs::write(&tsv, content).unwrap();

        let cfg = FeatureConfig::default();
        let hasher = FeatureHasher::default();
        let empty = HashMap::new();
        let opts = LoadOptions {
            cfg: &cfg,
            hasher: &hasher,
            log2_d: 14,
            level: Level::new(),
            max_tokens: 0,
            tag_lexical: false,
            per_lang_cap: 15,
            cap_overrides: &empty,
            seed: 99,
        };
        let (train, val) = load_train_with_val_split(&[tsv], 0.1, &opts).unwrap();
        assert_eq!(val.len(), 4); // 2 rus + 2 eng
        assert_eq!(train.len(), 30); // capped at 15 rus + 15 eng from remaining 18 each
    }
}
