//! Source fetching, filtering, windowing, transliteration, and cached Parquet
//! materialization.

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use parquet::file::reader::Length;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use spellman_detector::{Lang, Script, char_script};
use ureq::Agent;

use crate::diverse::select_diverse_algo6;
use crate::formats::{
    RawRecord, open_local_bufread, stream_delimited_reader, stream_jsonl_reader,
    stream_parquet_reader, write_rows_parquet,
};
use crate::http_parquet::{
    HttpRangeReader, build_http_agent, download_to_file, hf_list_files, hf_resolve_url,
    hf_token_from_env, open_http_bufread,
};
use crate::recipe::{
    DataFormat, IngestMode, Recipe, SourceKind, SourceSpec, TranslitMode, parse_lang_code,
};
use crate::translit::{select_kaz_orthography, transliterate_kaz_cyrl};
use crate::{DataError, DataRow, Rng, collapse_whitespace, dedup_key, sha256_hex};

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Remote Parquet shards at or below this size are downloaded once to a temp
/// file even when `max_docs`/`max_rows` are set, avoiding many small HTTP
/// range round-trips across fragmented row groups.
const FULL_DOWNLOAD_MAX_BYTES: u64 = 256 * 1024 * 1024;

fn download_and_stream_parquet(
    agent: &Agent,
    url: &str,
    hf_token: Option<&str>,
    cache_dir: &Path,
    spec: &SourceSpec,
    file_idx: usize,
    cb: &mut impl FnMut(&RawRecord) -> bool,
) -> Result<(), DataError> {
    let tmp_path = cache_dir.join(format!(".{}.{file_idx}.tmp.parquet", spec.name));
    let _guard = TempFileGuard(tmp_path.clone());
    let bytes = download_to_file(agent, url, hf_token, &tmp_path)?;
    eprintln!(
        "downloaded: {} shard {file_idx} ({:.1} MB)",
        spec.name,
        bytes as f64 / (1024.0 * 1024.0)
    );
    let file = File::open(&tmp_path).map_err(|e| DataError::io(&tmp_path, e))?;
    stream_parquet_reader(file, url, spec, cb)
}

fn stream_remote_parquet(
    agent: &Agent,
    url: &str,
    hf_token: Option<&str>,
    cache_dir: &Path,
    spec: &SourceSpec,
    file_idx: usize,
    cb: &mut impl FnMut(&RawRecord) -> bool,
) -> Result<(), DataError> {
    if spec.max_docs == 0 && spec.max_rows == 0 {
        return download_and_stream_parquet(agent, url, hf_token, cache_dir, spec, file_idx, cb);
    }
    let reader = HttpRangeReader::open(agent.clone(), url.to_owned(), hf_token.map(str::to_owned))?;
    if reader.len() <= FULL_DOWNLOAD_MAX_BYTES {
        return download_and_stream_parquet(agent, url, hf_token, cache_dir, spec, file_idx, cb);
    }
    stream_parquet_reader(reader, url, spec, cb)
}

/// Metadata sidecar written next to every cached source Parquet shard.
#[derive(Serialize, Deserialize)]
pub struct CacheMeta {
    pub name: String,
    pub fingerprint: String,
    pub rows: usize,
    pub license: String,
}

/// Cache Parquet path for a source inside `cache_dir`.
pub fn cache_shard_path(cache_dir: &Path, name: &str) -> PathBuf {
    cache_dir.join(format!("{name}.parquet"))
}

fn cache_meta_path(cache_dir: &Path, name: &str) -> PathBuf {
    cache_dir.join(format!("{name}.meta.json"))
}

fn source_fingerprint(spec: &SourceSpec, seed: u64) -> String {
    let mut payload = serde_json::to_vec(spec).unwrap_or_default();
    payload.extend_from_slice(&seed.to_le_bytes());
    sha256_hex(&payload)
}

/// Sample `per_doc` windows from a multi-line document: 40% document prefix or
/// random line, 60% 1–5 consecutive lines; filters `>= min_chars`, clamps to
/// `max_chars` on char boundaries.
pub fn windows_from_doc(
    doc: &str,
    per_doc: usize,
    min_chars: usize,
    max_chars: usize,
    rng: &mut Rng,
) -> Vec<String> {
    let lines: Vec<String> = doc
        .lines()
        .map(collapse_whitespace)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(per_doc);
    for _ in 0..per_doc {
        let candidate = if rng.next_f64() < 0.40 {
            if rng.next_f64() < 0.50 {
                collapse_whitespace(doc)
            } else {
                lines[rng.gen_range(lines.len())].clone()
            }
        } else {
            let span = 1 + rng.gen_range(5.min(lines.len()));
            let start = rng.gen_range(lines.len() - span + 1);
            lines[start..start + span].join(" ")
        };
        let char_len = candidate.chars().count();
        if char_len < min_chars {
            continue;
        }
        let clamped = if char_len > max_chars {
            candidate.chars().take(max_chars).collect()
        } else {
            candidate
        };
        out.push(clamped);
    }
    out
}

/// Check script ratio, forbidden scripts, and excluded characters in one pass,
/// returning the dominant observed [`Script`] on pass.
pub fn passes_script_and_ortho(
    text: &str,
    required_script: Option<Script>,
    min_script_ratio: f32,
    forbid_scripts: &[Script],
    no_chars: Option<&HashSet<char>>,
) -> Option<Script> {
    let mut counts = [0usize; 12];
    let mut total = 0usize;
    for c in text.chars() {
        if no_chars.is_some_and(|set| set.contains(&c)) {
            return None;
        }
        if let Some(script) = char_script(c) {
            if forbid_scripts.contains(&script) {
                return None;
            }
            let idx = Script::ALL.iter().position(|&s| s == script)?;
            counts[idx] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return None;
    }
    if let Some(req) = required_script {
        let idx = Script::ALL.iter().position(|&s| s == req)?;
        let ratio = counts[idx] as f32 / total as f32;
        if counts[idx] == 0 || ratio < min_script_ratio {
            return None;
        }
        return Some(req);
    }
    let (best_idx, _) = counts
        .iter()
        .enumerate()
        .max_by_key(|(_, n)| **n)
        .filter(|(_, n)| **n > 0)?;
    Some(Script::ALL[best_idx])
}

/// Remove `<tag>...</tag>` blocks and literal placeholder substrings.
fn strip_markup(mut text: String, strip_tags: &[String], strip_literals: &[String]) -> String {
    for tag in strip_tags {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        while let Some(start) = text.find(&open) {
            if let Some(rel_end) = text[start..].find(&close) {
                text.replace_range(start..start + rel_end + close.len(), " ");
            } else {
                text.replace_range(start..start + open.len(), " ");
            }
        }
    }
    for lit in strip_literals {
        if !lit.is_empty() && text.contains(lit.as_str()) {
            text = text.replace(lit.as_str(), " ");
        }
    }
    text
}

fn record_passes_field_filters(rec: &RawRecord, spec: &SourceSpec) -> bool {
    for (col, expected) in &spec.where_eq {
        if rec.fields.get(col).map(String::as_str) != Some(expected.as_str()) {
            return false;
        }
    }
    for (col, prefixes) in &spec.exclude_prefix {
        if let Some(val) = rec.fields.get(col)
            && prefixes.iter().any(|p| val.starts_with(p.as_str()))
        {
            return false;
        }
    }
    true
}

/// Fetch, filter, window, optionally transliterate, and cache one source.
pub fn fetch_source(
    spec: &SourceSpec,
    cache_dir: &Path,
    seed: u64,
    force: bool,
    agent: &Agent,
    hf_token: Option<&str>,
) -> Result<PathBuf, DataError> {
    fs::create_dir_all(cache_dir).map_err(|e| DataError::io(cache_dir, e))?;
    let shard_path = cache_shard_path(cache_dir, &spec.name);
    let meta_path = cache_meta_path(cache_dir, &spec.name);
    let fp = source_fingerprint(spec, seed);

    if !force && shard_path.exists() && meta_path.exists() {
        let meta_bytes =
            fs::read_to_string(&meta_path).map_err(|e| DataError::io(&meta_path, e))?;
        if let Ok(meta) = serde_json::from_str::<CacheMeta>(&meta_bytes)
            && meta.fingerprint == fp
        {
            println!(
                "cache hit: {} ({} rows) -> {}",
                spec.name,
                meta.rows,
                shard_path.display()
            );
            return Ok(shard_path);
        }
    }

    eprintln!("fetching: {} ...", spec.name);

    let fixed_lang: Option<(Lang, Option<Script>)> = spec.lang.as_deref().and_then(parse_lang_code);
    let required_script: Option<Script> = spec
        .required_script
        .as_deref()
        .and_then(|s| s.parse().ok())
        .or_else(|| fixed_lang.and_then(|(_, sc)| sc));
    let forbid_scripts: Vec<Script> = spec
        .forbid_scripts
        .iter()
        .filter_map(|s| s.parse().ok())
        .collect();
    let no_chars: Option<HashSet<char>> = spec
        .no_chars
        .as_deref()
        .map(|s| s.chars().collect::<HashSet<char>>());

    let mut rng = Rng::seed_from_u64(seed ^ crc32fast::hash(spec.name.as_bytes()) as u64);
    let mut rows: Vec<DataRow> = Vec::new();
    let mut seen_docs = 0usize;

    let handle_record =
        |rec: &RawRecord, seen_docs: &mut usize, rows: &mut Vec<DataRow>, rng: &mut Rng| -> bool {
            if spec.max_docs > 0 && *seen_docs >= spec.max_docs {
                return false;
            }
            if spec.max_rows > 0 && rows.len() >= spec.max_rows {
                return false;
            }
            *seen_docs += 1;
            if !record_passes_field_filters(rec, spec) {
                return true;
            }
            let Some((lang, _lang_script)) =
                rec.lang.as_deref().and_then(parse_lang_code).or(fixed_lang)
            else {
                return true;
            };

            for raw_text in &rec.texts {
                let cleaned = if spec.strip_tags.is_empty() && spec.strip_literals.is_empty() {
                    raw_text.clone()
                } else {
                    strip_markup(raw_text.clone(), &spec.strip_tags, &spec.strip_literals)
                };
                let candidates: Vec<String> = match spec.ingest {
                    IngestMode::Raw {
                        min_chars,
                        max_chars,
                        drop_long,
                    } => {
                        let text = collapse_whitespace(&cleaned);
                        let len = text.chars().count();
                        if len < min_chars {
                            continue;
                        }
                        if len > max_chars {
                            if drop_long {
                                continue;
                            }
                            vec![text.chars().take(max_chars).collect()]
                        } else {
                            vec![text]
                        }
                    }
                    IngestMode::Window {
                        per_doc,
                        min_chars,
                        max_chars,
                    } => windows_from_doc(&cleaned, per_doc, min_chars, max_chars, rng),
                };

                for cand in candidates {
                    let Some(observed_script) = passes_script_and_ortho(
                        &cand,
                        required_script,
                        spec.min_script_ratio,
                        &forbid_scripts,
                        no_chars.as_ref(),
                    ) else {
                        continue;
                    };
                    let (final_text, final_script, split_key) = match spec.transliterate {
                        Some(TranslitMode::KazCyrlToLatn) => {
                            let (ortho, var_bit) = select_kaz_orthography(&cand);
                            let lat = transliterate_kaz_cyrl(&cand, ortho, var_bit);
                            (lat, Script::Latin, Some(cand))
                        }
                        None => (cand, observed_script, None),
                    };
                    rows.push(DataRow {
                        lang,
                        text: final_text,
                        source: spec.name.clone(),
                        script: final_script,
                        register: spec.register.clone(),
                        split_key,
                    });
                    if spec.max_rows > 0 && rows.len() >= spec.max_rows {
                        return false;
                    }
                }
            }
            true
        };

    match &spec.kind {
        SourceKind::Local { paths, format } => {
            for path in paths {
                if (spec.max_docs > 0 && seen_docs >= spec.max_docs)
                    || (spec.max_rows > 0 && rows.len() >= spec.max_rows)
                {
                    break;
                }
                let label = path.display().to_string();
                let fmt = format
                    .or_else(|| DataFormat::infer_from_path(&label))
                    .ok_or_else(|| {
                        DataError::recipe(format!("cannot infer format for `{label}`"))
                    })?;
                let mut cb =
                    |rec: &RawRecord| handle_record(rec, &mut seen_docs, &mut rows, &mut rng);
                match fmt {
                    DataFormat::Parquet => {
                        let file = File::open(path).map_err(|e| DataError::io(path, e))?;
                        stream_parquet_reader(file, &label, spec, &mut cb)?;
                    }
                    DataFormat::Jsonl => {
                        let reader = open_local_bufread(path)?;
                        stream_jsonl_reader(reader, &label, spec, &mut cb)?;
                    }
                    DataFormat::Csv => {
                        let reader = open_local_bufread(path)?;
                        stream_delimited_reader(reader, b',', &label, spec, &mut cb)?;
                    }
                    DataFormat::Tsv => {
                        let reader = open_local_bufread(path)?;
                        stream_delimited_reader(reader, b'\t', &label, spec, &mut cb)?;
                    }
                }
            }
        }
        SourceKind::HttpUrl { url, format } => {
            let fmt = format
                .or_else(|| DataFormat::infer_from_path(url))
                .ok_or_else(|| DataError::recipe(format!("cannot infer format for `{url}`")))?;
            let mut cb = |rec: &RawRecord| handle_record(rec, &mut seen_docs, &mut rows, &mut rng);
            match fmt {
                DataFormat::Parquet => {
                    stream_remote_parquet(agent, url, hf_token, cache_dir, spec, 0, &mut cb)?;
                }
                DataFormat::Jsonl => {
                    let reader = open_http_bufread(agent, url, hf_token)?;
                    stream_jsonl_reader(reader, url, spec, &mut cb)?;
                }
                DataFormat::Csv => {
                    let reader = open_http_bufread(agent, url, hf_token)?;
                    stream_delimited_reader(reader, b',', url, spec, &mut cb)?;
                }
                DataFormat::Tsv => {
                    let reader = open_http_bufread(agent, url, hf_token)?;
                    stream_delimited_reader(reader, b'\t', url, spec, &mut cb)?;
                }
            }
        }
        SourceKind::HfDataset {
            repo,
            revision,
            path_prefix,
            files,
            format,
        } => {
            let rel_files = if !files.is_empty() {
                files.clone()
            } else {
                hf_list_files(agent, repo, revision, path_prefix, hf_token)?
            };
            for (file_idx, rel) in rel_files.into_iter().enumerate() {
                if (spec.max_docs > 0 && seen_docs >= spec.max_docs)
                    || (spec.max_rows > 0 && rows.len() >= spec.max_rows)
                {
                    break;
                }
                let Some(fmt) = format.or_else(|| DataFormat::infer_from_path(&rel)) else {
                    continue;
                };
                let url = hf_resolve_url(repo, revision, &rel);
                let mut cb =
                    |rec: &RawRecord| handle_record(rec, &mut seen_docs, &mut rows, &mut rng);
                match fmt {
                    DataFormat::Parquet => {
                        stream_remote_parquet(
                            agent, &url, hf_token, cache_dir, spec, file_idx, &mut cb,
                        )?;
                    }
                    DataFormat::Jsonl => {
                        let reader = open_http_bufread(agent, &url, hf_token)?;
                        stream_jsonl_reader(reader, &url, spec, &mut cb)?;
                    }
                    DataFormat::Csv => {
                        let reader = open_http_bufread(agent, &url, hf_token)?;
                        stream_delimited_reader(reader, b',', &url, spec, &mut cb)?;
                    }
                    DataFormat::Tsv => {
                        let reader = open_http_bufread(agent, &url, hf_token)?;
                        stream_delimited_reader(reader, b'\t', &url, spec, &mut cb)?;
                    }
                }
            }
        }
    }

    // Exact dedup within source using compact hash keys.
    let mut seen: HashSet<(u8, u64, u64)> = HashSet::with_capacity(rows.len());
    rows.retain(|r| seen.insert(dedup_key(r.lang, &r.text)));

    // Optional seeded sampling cap.
    if spec.sample > 0 && rows.len() > spec.sample {
        let mut idxs = rng.sample_indices(rows.len(), spec.sample);
        idxs.sort_unstable();
        rows = idxs.into_iter().map(|i| rows[i].clone()).collect();
    }

    // Optional algo=6 diverse selection.
    if let Some(div_cfg) = &spec.diverse {
        rows = select_diverse_algo6(rows, div_cfg, seed);
    }

    write_rows_parquet(&shard_path, &rows, 6, true)?;
    let meta = CacheMeta {
        name: spec.name.clone(),
        fingerprint: fp,
        rows: rows.len(),
        license: spec.license.clone(),
    };
    fs::write(
        &meta_path,
        serde_json::to_string_pretty(&meta).map_err(|e| DataError::json(&spec.name, e))?,
    )
    .map_err(|e| DataError::io(&meta_path, e))?;
    println!(
        "fetched: {} ({} rows, {} scanned) -> {}",
        spec.name,
        rows.len(),
        seen_docs,
        shard_path.display()
    );
    Ok(shard_path)
}

/// Fetch all (or `--only` filtered) sources from a recipe into `cache_dir`
/// using up to `jobs` concurrent worker threads.
pub fn fetch_recipe(
    recipe: &Recipe,
    cache_dir: &Path,
    only: &[String],
    force: bool,
    jobs: usize,
) -> Result<Vec<PathBuf>, DataError> {
    fs::create_dir_all(cache_dir).map_err(|e| DataError::io(cache_dir, e))?;
    let agent = build_http_agent();
    let token = hf_token_from_env();
    let selected: Vec<&SourceSpec> = recipe
        .sources
        .iter()
        .filter(|spec| only.is_empty() || only.iter().any(|n| n == &spec.name))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.max(1))
        .build()
        .map_err(|e| DataError::recipe(format!("failed to build fetch thread pool: {e}")))?;
    pool.install(|| {
        selected
            .par_iter()
            .map(|spec| {
                fetch_source(
                    spec,
                    cache_dir,
                    recipe.seed,
                    force,
                    &agent,
                    token.as_deref(),
                )
            })
            .collect()
    })
}
