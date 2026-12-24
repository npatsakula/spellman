//! Streaming readers (Parquet, JSONL, RFC 4180 CSV/TSV with `.gz`/`.zst`
//! auto-decompression) and Zstd Parquet cache/export writers.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, Int32Array, Int64Array, LargeStringArray, ListArray, RecordBatch, StringArray,
    StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use flate2::read::MultiGzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::ChunkReader;
use serde_json::Value;
use spellman_detector::{Lang, Script};

use crate::recipe::SourceSpec;
use crate::{DataError, DataRow};

const WRITE_CHUNK: usize = 65_536;

/// Lightweight record yielded by streaming readers.
#[derive(Default)]
pub struct RawRecord {
    pub texts: Vec<String>,
    pub lang: Option<String>,
    pub fields: HashMap<String, String>,
}

/// Open a local file as a buffered reader with transparent `.gz` / `.zst`
/// decompression.
pub fn open_local_bufread(path: &Path) -> Result<Box<dyn BufRead>, DataError> {
    let file = File::open(path).map_err(|e| DataError::io(path, e))?;
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".gz") {
        Ok(Box::new(BufReader::with_capacity(
            256 * 1024,
            MultiGzDecoder::new(file),
        )))
    } else if lower.ends_with(".zst") || lower.ends_with(".zstd") {
        let dec = zstd::stream::read::Decoder::new(file).map_err(|e| DataError::io(path, e))?;
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, file)))
    }
}

fn needed_filter_fields(spec: &SourceSpec) -> HashSet<&str> {
    let mut s = HashSet::new();
    for k in spec.where_eq.keys() {
        s.insert(k.as_str());
    }
    for k in spec.exclude_prefix.keys() {
        s.insert(k.as_str());
    }
    s
}

fn extract_json_string(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn extract_texts_from_json(val: &Value, spec: &SourceSpec, out: &mut Vec<String>) {
    out.clear();
    if spec.conversation_user_turns {
        if let Value::Array(turns) = val {
            for turn in turns {
                if turn.get("role").and_then(Value::as_str) == Some("user")
                    && let Some(content) = turn.get("content").and_then(Value::as_str)
                {
                    out.push(content.to_owned());
                }
            }
        }
        return;
    }
    if spec.tokens_join {
        if let Value::Array(toks) = val {
            let mut joined = String::new();
            for tok in toks {
                if let Some(t) = tok.as_str() {
                    if !joined.is_empty() {
                        joined.push(' ');
                    }
                    joined.push_str(t);
                }
            }
            if !joined.is_empty() {
                out.push(joined);
            }
        }
        return;
    }
    if let Some(s) = val.as_str() {
        out.push(s.to_owned());
    }
}

/// Stream a JSONL source; stops immediately when `on_record` returns `false`.
pub fn stream_jsonl_reader<R: BufRead>(
    mut reader: R,
    label: &str,
    spec: &SourceSpec,
    mut on_record: impl FnMut(&RawRecord) -> bool,
) -> Result<(), DataError> {
    let filter_fields = needed_filter_fields(spec);
    let mut line = String::new();
    let mut rec = RawRecord::default();
    let mut lines_parsed = 0usize;
    let mut text_hits = 0usize;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| DataError::io(label, e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj: Value = serde_json::from_str(trimmed).map_err(|e| DataError::json(label, e))?;
        lines_parsed += 1;
        let Some(map) = obj.as_object() else {
            if lines_parsed >= 500 && text_hits == 0 {
                return Err(DataError::recipe(format!(
                    "no records contained text column `{}` in first {lines_parsed} JSONL lines of {label}",
                    spec.text_column
                )));
            }
            continue;
        };
        let Some(text_val) = map.get(&spec.text_column) else {
            if lines_parsed >= 500 && text_hits == 0 {
                return Err(DataError::recipe(format!(
                    "no records contained text column `{}` in first {lines_parsed} JSONL lines of {label}",
                    spec.text_column
                )));
            }
            continue;
        };
        extract_texts_from_json(text_val, spec, &mut rec.texts);
        if rec.texts.is_empty() {
            if lines_parsed >= 500 && text_hits == 0 {
                return Err(DataError::recipe(format!(
                    "no records contained text column `{}` in first {lines_parsed} JSONL lines of {label}",
                    spec.text_column
                )));
            }
            continue;
        }
        text_hits += 1;
        rec.lang = spec
            .lang_column
            .as_deref()
            .and_then(|c| map.get(c))
            .and_then(extract_json_string);
        rec.fields.clear();
        for &col in &filter_fields {
            if let Some(v) = map.get(col).and_then(extract_json_string) {
                rec.fields.insert(col.to_owned(), v);
            }
        }
        if !on_record(&rec) {
            break;
        }
    }
    Ok(())
}

/// Parse one RFC 4180 record (supports quotes, `""` escapes, and embedded
/// newlines inside quoted fields). Returns `Ok(false)` at EOF.
fn read_delimited_record<R: BufRead>(
    reader: &mut R,
    delimiter: u8,
    fields: &mut Vec<String>,
) -> Result<bool, std::io::Error> {
    fields.clear();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut started = false;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if started {
                fields.push(std::mem::take(&mut current));
                return Ok(true);
            }
            return Ok(false);
        }
        started = true;
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_quotes {
                if b == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        current.push('"');
                        i += 2;
                    } else {
                        in_quotes = false;
                        i += 1;
                    }
                } else {
                    let ch = line[i..].chars().next().unwrap();
                    current.push(ch);
                    i += ch.len_utf8();
                }
            } else if b == b'"' && current.is_empty() {
                in_quotes = true;
                i += 1;
            } else if b == delimiter {
                fields.push(std::mem::take(&mut current));
                i += 1;
            } else if b == b'\n' {
                fields.push(std::mem::take(&mut current));
                return Ok(true);
            } else if b == b'\r' {
                i += 1;
            } else {
                let ch = line[i..].chars().next().unwrap();
                current.push(ch);
                i += ch.len_utf8();
            }
        }
        if !in_quotes {
            fields.push(std::mem::take(&mut current));
            return Ok(true);
        }
    }
}

/// Stream a CSV or TSV source. TSV files without a header row matching
/// `spec.text_column` fall back to positional `lang<TAB>text` (2+ cols).
pub fn stream_delimited_reader<R: BufRead>(
    mut reader: R,
    delimiter: u8,
    label: &str,
    spec: &SourceSpec,
    mut on_record: impl FnMut(&RawRecord) -> bool,
) -> Result<(), DataError> {
    let filter_fields = needed_filter_fields(spec);
    let mut cols = Vec::new();
    if !read_delimited_record(&mut reader, delimiter, &mut cols)
        .map_err(|e| DataError::io(label, e))?
    {
        return Ok(());
    }

    let mut rec = RawRecord::default();
    let header_text_idx = cols.iter().position(|c| c == &spec.text_column);
    let (text_idx, lang_idx, filter_idxs, first_is_data) = if let Some(ti) = header_text_idx {
        let li = spec
            .lang_column
            .as_deref()
            .and_then(|name| cols.iter().position(|c| c == name));
        let fis: Vec<(String, usize)> = filter_fields
            .iter()
            .filter_map(|&name| {
                cols.iter()
                    .position(|c| c == name)
                    .map(|idx| (name.to_owned(), idx))
            })
            .collect();
        (ti, li, fis, false)
    } else if delimiter == b'\t' && cols.len() >= 2 && spec.lang_column.is_some() {
        // Headerless eval/train TSV: `lang<TAB>text`.
        (1, Some(0), Vec::new(), true)
    } else {
        return Err(DataError::recipe(format!(
            "missing column `{}` in delimited source {label}",
            spec.text_column
        )));
    };

    let mut emit = |row_cols: &[String]| -> bool {
        let Some(text) = row_cols.get(text_idx) else {
            return true;
        };
        rec.texts.clear();
        rec.texts.push(text.clone());
        rec.lang = lang_idx.and_then(|idx| row_cols.get(idx).cloned());
        rec.fields.clear();
        for (name, idx) in &filter_idxs {
            if let Some(v) = row_cols.get(*idx) {
                rec.fields.insert(name.clone(), v.clone());
            }
        }
        on_record(&rec)
    };

    if first_is_data && !emit(&cols) {
        return Ok(());
    }
    while read_delimited_record(&mut reader, delimiter, &mut cols)
        .map_err(|e| DataError::io(label, e))?
    {
        if cols.len() == 1 && cols[0].is_empty() {
            continue;
        }
        if !emit(&cols) {
            break;
        }
    }
    Ok(())
}

fn scalar_at(col: &dyn Array, row: usize) -> Option<String> {
    if col.is_null(row) {
        return None;
    }
    match col.data_type() {
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .map(|a| a.value(row).to_owned()),
        DataType::LargeUtf8 => col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map(|a| a.value(row).to_owned()),
        DataType::Utf8View => col
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map(|a| a.value(row).to_owned()),
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(|a| a.value(row).to_string()),
        DataType::Int32 => col
            .as_any()
            .downcast_ref::<Int32Array>()
            .map(|a| a.value(row).to_string()),
        _ => None,
    }
}

fn texts_at(col: &dyn Array, row: usize, spec: &SourceSpec, out: &mut Vec<String>) {
    out.clear();
    if col.is_null(row) {
        return;
    }
    if spec.tokens_join
        && let Some(list) = col.as_any().downcast_ref::<ListArray>()
    {
        let arr = list.value(row);
        let mut joined = String::new();
        for i in 0..arr.len() {
            if let Some(s) = scalar_at(arr.as_ref(), i) {
                if !joined.is_empty() {
                    joined.push(' ');
                }
                joined.push_str(&s);
            }
        }
        if !joined.is_empty() {
            out.push(joined);
        }
        return;
    }
    if let Some(s) = scalar_at(col, row) {
        if spec.conversation_user_turns
            && let Ok(val) = serde_json::from_str::<Value>(&s)
        {
            extract_texts_from_json(&val, spec, out);
            return;
        }
        out.push(s);
    }
}

/// Stream a Parquet source (local `File` or remote `HttpRangeReader`) with
/// column projection and early stop when `on_record` returns `false`.
pub fn stream_parquet_reader<R: ChunkReader + 'static>(
    reader: R,
    label: &str,
    spec: &SourceSpec,
    mut on_record: impl FnMut(&RawRecord) -> bool,
) -> Result<(), DataError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(reader)
        .map_err(|e| DataError::parquet(label, e))?;
    let arrow_schema = builder.schema().clone();
    let parquet_schema = builder.parquet_schema();

    let mut needed: Vec<String> = vec![spec.text_column.clone()];
    if let Some(lc) = &spec.lang_column
        && !needed.contains(lc)
    {
        needed.push(lc.clone());
    }
    for k in needed_filter_fields(spec) {
        if !needed.iter().any(|n| n == k) {
            needed.push(k.to_owned());
        }
    }

    let mut root_indices = Vec::new();
    for name in &needed {
        if let Ok(idx) = arrow_schema.index_of(name) {
            root_indices.push(idx);
        } else if name == &spec.text_column {
            return Err(DataError::recipe(format!(
                "missing text column `{name}` in parquet source {label}"
            )));
        }
    }
    let mask = ProjectionMask::roots(parquet_schema, root_indices);
    let batch_reader = builder
        .with_projection(mask)
        .with_batch_size(16_384)
        .build()
        .map_err(|e| DataError::parquet(label, e))?;

    let filter_fields: Vec<String> = needed_filter_fields(spec)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut rec = RawRecord::default();

    for batch_res in batch_reader {
        let batch = batch_res.map_err(|e| DataError::arrow(label, e))?;
        let text_col = batch.column_by_name(&spec.text_column).ok_or_else(|| {
            DataError::recipe(format!(
                "projected column `{}` missing in batch from {label}",
                spec.text_column
            ))
        })?;
        let lang_col = spec
            .lang_column
            .as_deref()
            .and_then(|name| batch.column_by_name(name));
        let filter_cols: Vec<(&str, &Arc<dyn Array>)> = filter_fields
            .iter()
            .filter_map(|name| batch.column_by_name(name).map(|c| (name.as_str(), c)))
            .collect();

        for row in 0..batch.num_rows() {
            texts_at(text_col.as_ref(), row, spec, &mut rec.texts);
            if rec.texts.is_empty() {
                continue;
            }
            rec.lang = lang_col.and_then(|c| scalar_at(c.as_ref(), row));
            rec.fields.clear();
            for &(name, col) in &filter_cols {
                if let Some(v) = scalar_at(col.as_ref(), row) {
                    rec.fields.insert(name.to_owned(), v);
                }
            }
            if !on_record(&rec) {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Write `rows` to a Zstd-compressed Parquet file with columns
/// `lang`, `text`, `source`, `script`, `register` (plus `split_key` when
/// `include_split_key` is true for intermediate cache shards).
pub fn write_rows_parquet(
    path: &Path,
    rows: &[DataRow],
    zstd_level: i32,
    include_split_key: bool,
) -> Result<(), DataError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| DataError::io(parent, e))?;
    }
    let mut fields = vec![
        Field::new("lang", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("source", DataType::Utf8, false),
        Field::new("script", DataType::Utf8, false),
        Field::new("register", DataType::Utf8, false),
    ];
    if include_split_key {
        fields.push(Field::new("split_key", DataType::Utf8, true));
    }
    let schema = Arc::new(Schema::new(fields));
    let level = ZstdLevel::try_new(zstd_level)
        .map_err(|e| DataError::parquet(path.display().to_string(), e))?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(level))
        .build();
    let file = File::create(path).map_err(|e| DataError::io(path, e))?;
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))
        .map_err(|e| DataError::parquet(path.display().to_string(), e))?;

    for chunk in rows.chunks(WRITE_CHUNK) {
        let langs = StringArray::from(chunk.iter().map(|r| r.lang.code()).collect::<Vec<_>>());
        let texts = StringArray::from(chunk.iter().map(|r| r.text.as_str()).collect::<Vec<_>>());
        let sources =
            StringArray::from(chunk.iter().map(|r| r.source.as_str()).collect::<Vec<_>>());
        let scripts = StringArray::from(chunk.iter().map(|r| r.script.code()).collect::<Vec<_>>());
        let registers = StringArray::from(
            chunk
                .iter()
                .map(|r| r.register.as_str())
                .collect::<Vec<_>>(),
        );
        let mut cols: Vec<Arc<dyn Array>> = vec![
            Arc::new(langs),
            Arc::new(texts),
            Arc::new(sources),
            Arc::new(scripts),
            Arc::new(registers),
        ];
        if include_split_key {
            let keys = StringArray::from(
                chunk
                    .iter()
                    .map(|r| r.split_key.as_deref())
                    .collect::<Vec<_>>(),
            );
            cols.push(Arc::new(keys));
        }
        let batch = RecordBatch::try_new(schema.clone(), cols)
            .map_err(|e| DataError::arrow(path.display().to_string(), e))?;
        writer
            .write(&batch)
            .map_err(|e| DataError::parquet(path.display().to_string(), e))?;
    }
    writer
        .close()
        .map_err(|e| DataError::parquet(path.display().to_string(), e))?;
    Ok(())
}

/// Read an intermediate cache Parquet shard back into `Vec<DataRow>`.
pub fn read_cached_parquet(path: &Path) -> Result<Vec<DataRow>, DataError> {
    let label = path.display().to_string();
    let file = File::open(path).map_err(|e| DataError::io(path, e))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| DataError::parquet(&label, e))?;
    let reader = builder
        .with_batch_size(65_536)
        .build()
        .map_err(|e| DataError::parquet(&label, e))?;

    let mut out = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| DataError::arrow(&label, e))?;
        let lang_col = batch
            .column_by_name("lang")
            .ok_or_else(|| DataError::recipe(format!("missing `lang` in {label}")))?;
        let text_col = batch
            .column_by_name("text")
            .ok_or_else(|| DataError::recipe(format!("missing `text` in {label}")))?;
        let source_col = batch.column_by_name("source");
        let script_col = batch.column_by_name("script");
        let reg_col = batch.column_by_name("register");
        let sk_col = batch.column_by_name("split_key");

        for row in 0..batch.num_rows() {
            let Some(lang_s) = scalar_at(lang_col.as_ref(), row) else {
                continue;
            };
            let Ok(lang) = lang_s.parse::<Lang>() else {
                continue;
            };
            let Some(text) = scalar_at(text_col.as_ref(), row) else {
                continue;
            };
            let source = source_col
                .and_then(|c| scalar_at(c.as_ref(), row))
                .unwrap_or_default();
            let script = script_col
                .and_then(|c| scalar_at(c.as_ref(), row))
                .and_then(|s| s.parse::<Script>().ok())
                .unwrap_or_else(|| lang.scripts()[0]);
            let register = reg_col
                .and_then(|c| scalar_at(c.as_ref(), row))
                .unwrap_or_else(|| "web".into());
            let split_key = sk_col.and_then(|c| scalar_at(c.as_ref(), row));
            out.push(DataRow {
                lang,
                text,
                source,
                script,
                register,
                split_key,
            });
        }
    }
    Ok(out)
}
