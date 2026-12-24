//! Declarative JSON recipe schema and commercial-license validation.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use spellman_detector::{Lang, Script};

use crate::DataError;
use crate::diverse::DiverseConfig;

/// Complete dataset build recipe (e.g. `recipes/v17.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Recipe {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_cap")]
    pub cap_per_lang: usize,
    #[serde(default)]
    pub cap_overrides: HashMap<String, usize>,
    /// Per-`(lang, script)` train caps keyed by NLLB-style tags (e.g.
    /// `"kaz_Cyrl"`, `"kaz_Latn"`, `"uzn_Cyrl"`, `"uzn_Latn"`, `"azj_Cyrl"`).
    #[serde(default)]
    pub script_caps: HashMap<String, usize>,
    /// Target fraction of rows with `<= 19` chars inside each capped bucket.
    #[serde(default = "default_short_floor")]
    pub short_floor: f64,
    /// Fraction of `train`/`val` rows duplicated with synthetic social noise.
    #[serde(default = "default_aug_frac")]
    pub wild_augment_frac: f64,
    /// Fraction of `train`/`val` rows duplicated as short 1–3 word fragments.
    #[serde(default = "default_aug_frac")]
    pub short_augment_frac: f64,
    /// When `true`, also apply `short_augment_frac` to `base_v16` rows so
    /// base and newly added languages share symmetric short-fragment priors.
    #[serde(default)]
    pub augment_base_short: bool,
    /// Frozen evaluation TSV files whose rows are dropped from all splits.
    #[serde(default)]
    pub holdout_files: Vec<PathBuf>,
    /// Ordered list of data sources (first source wins on exact dedup).
    pub sources: Vec<SourceSpec>,
}

fn default_version() -> u32 {
    1
}
fn default_seed() -> u64 {
    42
}
fn default_cap() -> usize {
    120_000
}
fn default_short_floor() -> f64 {
    0.50
}
fn default_aug_frac() -> f64 {
    0.05
}
fn default_text_column() -> String {
    "text".into()
}
fn default_register() -> String {
    "web".into()
}
fn default_revision() -> String {
    "main".into()
}

/// Supported source input formats.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataFormat {
    Parquet,
    Jsonl,
    Csv,
    Tsv,
}

impl DataFormat {
    pub fn infer_from_path(path: &str) -> Option<Self> {
        let lower = path.to_ascii_lowercase();
        let trimmed = lower
            .strip_suffix(".gz")
            .or_else(|| lower.strip_suffix(".zst"))
            .or_else(|| lower.strip_suffix(".zstd"))
            .unwrap_or(&lower);
        if trimmed.ends_with(".parquet") {
            Some(DataFormat::Parquet)
        } else if trimmed.ends_with(".jsonl") || trimmed.ends_with(".ndjson") {
            Some(DataFormat::Jsonl)
        } else if trimmed.ends_with(".csv") {
            Some(DataFormat::Csv)
        } else if trimmed.ends_with(".tsv") {
            Some(DataFormat::Tsv)
        } else {
            None
        }
    }
}

/// Source transport / location.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceKind {
    HfDataset {
        repo: String,
        #[serde(default = "default_revision")]
        revision: String,
        #[serde(default)]
        path_prefix: String,
        #[serde(default)]
        files: Vec<String>,
        #[serde(default)]
        format: Option<DataFormat>,
    },
    HttpUrl {
        url: String,
        #[serde(default)]
        format: Option<DataFormat>,
    },
    Local {
        paths: Vec<PathBuf>,
        #[serde(default)]
        format: Option<DataFormat>,
    },
}

/// Text ingestion mode: raw rows (optionally clamped or length-dropped) or
/// random line/paragraph windows from document-level corpora.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum IngestMode {
    Raw {
        #[serde(default = "default_min_raw")]
        min_chars: usize,
        #[serde(default = "default_max_raw")]
        max_chars: usize,
        #[serde(default)]
        drop_long: bool,
    },
    Window {
        #[serde(default = "default_per_doc")]
        per_doc: usize,
        #[serde(default = "default_min_window")]
        min_chars: usize,
        #[serde(default = "default_max_window")]
        max_chars: usize,
    },
}

impl Default for IngestMode {
    fn default() -> Self {
        IngestMode::Raw {
            min_chars: default_min_raw(),
            max_chars: default_max_raw(),
            drop_long: false,
        }
    }
}

fn default_min_raw() -> usize {
    3
}
fn default_max_raw() -> usize {
    512
}
fn default_per_doc() -> usize {
    4
}
fn default_min_window() -> usize {
    20
}
fn default_max_window() -> usize {
    200
}

/// Optional deterministic transliteration step executed during fetch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslitMode {
    /// Kazakh Cyrillic → Latin (50% Apr-2021 / 25% Feb-2018 / 25% informal ASCII).
    KazCyrlToLatn,
}

/// One source specification inside a [`Recipe`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceSpec {
    pub name: String,
    /// Explicit commercial SPDX/upstream license string (checked by `validate`).
    pub license: String,
    pub kind: SourceKind,
    /// Fixed target language (ISO 639-3 or NLLB tag); mutually optional with `lang_column`.
    #[serde(default)]
    pub lang: Option<String>,
    /// Column/field containing per-row language codes.
    #[serde(default)]
    pub lang_column: Option<String>,
    #[serde(default = "default_text_column")]
    pub text_column: String,
    /// Extract `role == "user"` turns from JSON chat-conversation arrays.
    #[serde(default)]
    pub conversation_user_turns: bool,
    /// Join an array of string tokens with single spaces (e.g. `reldi_sr`).
    #[serde(default)]
    pub tokens_join: bool,
    #[serde(default = "default_register")]
    pub register: String,
    /// Exact-match equality filters (`column -> expected value`).
    #[serde(default)]
    pub where_eq: HashMap<String, String>,
    /// Prefix-exclusion filters (`column -> forbidden prefixes`).
    #[serde(default)]
    pub exclude_prefix: HashMap<String, Vec<String>>,
    /// Required dominant script ISO 15924 code (e.g. `"Latn"`, `"Cyrl"`).
    #[serde(default)]
    pub required_script: Option<String>,
    /// Minimum fraction of supported-script letters belonging to `required_script`.
    #[serde(default)]
    pub min_script_ratio: f32,
    /// Scripts that must have zero letters in the row (e.g. `["Cyrl"]`).
    #[serde(default)]
    pub forbid_scripts: Vec<String>,
    /// Reject rows containing any character from this string.
    #[serde(default)]
    pub no_chars: Option<String>,
    /// XML/markup tags to strip (e.g. `["<think>...</think>"]` or tag names).
    #[serde(default)]
    pub strip_tags: Vec<String>,
    /// Literal placeholder strings to remove (e.g. `["[PHONE]", "[NAME]"]`).
    #[serde(default)]
    pub strip_literals: Vec<String>,
    #[serde(default)]
    pub ingest: IngestMode,
    /// Stop reading input documents after this many rows (`0` = unlimited).
    #[serde(default)]
    pub max_docs: usize,
    /// Stop emitting normalized rows after this many (`0` = unlimited).
    #[serde(default)]
    pub max_rows: usize,
    /// Dedup-then-seeded-sample cap applied at the end of fetch (`0` = keep all).
    #[serde(default)]
    pub sample: usize,
    #[serde(default)]
    pub transliterate: Option<TranslitMode>,
    #[serde(default)]
    pub diverse: Option<DiverseConfig>,
}

/// Check that a license string is explicitly stated and commercially clean.
pub fn validate_license(source_name: &str, license: &str) -> Result<(), DataError> {
    let trimmed = license.trim();
    if trimmed.is_empty() {
        return Err(DataError::recipe(format!(
            "source `{source_name}` is missing a license"
        )));
    }
    let lower = trimmed.to_ascii_lowercase();
    for banned in [
        "non-commercial",
        "noncommercial",
        "academic",
        "unstated",
        "unknown",
        "openrail",
        "research-only",
        "no-production",
    ] {
        if lower.contains(banned) {
            return Err(DataError::recipe(format!(
                "source `{source_name}` has non-allowed license `{trimmed}` (matched `{banned}`)"
            )));
        }
    }
    // Check standalone/delimited `nc` token (avoids matching words like "license").
    let is_nc = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "nc");
    if is_nc {
        return Err(DataError::recipe(format!(
            "source `{source_name}` has non-commercial (NC) license `{trimmed}`"
        )));
    }
    Ok(())
}

/// Parse a `lang` string accepting either ISO 639-3 (`"kaz"`) or NLLB (`"kaz_Latn"`).
pub fn parse_lang_code(code: &str) -> Option<(Lang, Option<Script>)> {
    let trimmed = code.trim();
    if let Ok(lang) = trimmed.parse::<Lang>() {
        return Some((lang, None));
    }
    Lang::from_nllb(trimmed).map(|(lang, script)| (lang, Some(script)))
}

impl Recipe {
    pub fn load(path: &Path) -> Result<Self, DataError> {
        let content = fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
        let recipe: Recipe = serde_json::from_str(&content)
            .map_err(|e| DataError::json(path.display().to_string(), e))?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.sources.is_empty() {
            return Err(DataError::recipe("recipe contains no sources"));
        }
        if !(0.0..=1.0).contains(&self.short_floor) {
            return Err(DataError::recipe(format!(
                "short_floor must be in [0, 1], got {}",
                self.short_floor
            )));
        }
        if !(0.0..=1.0).contains(&self.wild_augment_frac)
            || !(0.0..=1.0).contains(&self.short_augment_frac)
        {
            return Err(DataError::recipe("augment fractions must be in [0, 1]"));
        }
        for code in self.cap_overrides.keys() {
            code.parse::<Lang>().map_err(|_| {
                DataError::recipe(format!("unknown language in cap_overrides: `{code}`"))
            })?;
        }
        for tag in self.script_caps.keys() {
            if Lang::from_nllb(tag).is_none() {
                return Err(DataError::recipe(format!(
                    "unknown NLLB script tag in script_caps: `{tag}`"
                )));
            }
        }

        let mut seen_names = HashSet::with_capacity(self.sources.len());
        for src in &self.sources {
            if src.name.trim().is_empty() {
                return Err(DataError::recipe("source name cannot be empty"));
            }
            if !seen_names.insert(src.name.as_str()) {
                return Err(DataError::recipe(format!(
                    "duplicate source name: `{}`",
                    src.name
                )));
            }
            validate_license(&src.name, &src.license)?;
            if src.lang.is_none() && src.lang_column.is_none() {
                return Err(DataError::recipe(format!(
                    "source `{}` must specify `lang` or `lang_column`",
                    src.name
                )));
            }
            if let Some(code) = &src.lang
                && parse_lang_code(code).is_none()
            {
                return Err(DataError::recipe(format!(
                    "source `{}` has unknown lang code `{code}`",
                    src.name
                )));
            }
            if let Some(s) = &src.required_script {
                s.parse::<Script>().map_err(|_| {
                    DataError::recipe(format!(
                        "source `{}` has unknown required_script `{s}`",
                        src.name
                    ))
                })?;
            }
            for s in &src.forbid_scripts {
                s.parse::<Script>().map_err(|_| {
                    DataError::recipe(format!(
                        "source `{}` has unknown forbid_scripts entry `{s}`",
                        src.name
                    ))
                })?;
            }
            if !(0.0..=1.0).contains(&src.min_script_ratio) {
                return Err(DataError::recipe(format!(
                    "source `{}` min_script_ratio must be in [0, 1]",
                    src.name
                )));
            }
            if let Some(d) = &src.diverse
                && d.budget == 0
            {
                return Err(DataError::recipe(format!(
                    "source `{}` diverse.budget must be > 0",
                    src.name
                )));
            }
            match &src.kind {
                SourceKind::HfDataset { repo, .. } if repo.trim().is_empty() => {
                    return Err(DataError::recipe(format!(
                        "source `{}` has empty HF repo",
                        src.name
                    )));
                }
                SourceKind::HttpUrl { url, .. } if url.trim().is_empty() => {
                    return Err(DataError::recipe(format!(
                        "source `{}` has empty URL",
                        src.name
                    )));
                }
                SourceKind::Local { paths, .. } if paths.is_empty() => {
                    return Err(DataError::recipe(format!(
                        "source `{}` has empty local paths",
                        src.name
                    )));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn license_validator_accepts_clean_and_rejects_nc() {
        for ok in [
            "ODC-By-1.0",
            "CC0-1.0",
            "MIT",
            "Apache-2.0",
            "CC-BY-4.0",
            "CC-BY-SA-3.0",
            "BSD-3-Clause",
            "GPL-3.0",
            "Public Domain",
        ] {
            assert!(validate_license("src", ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "CC-BY-NC-4.0",
            "CC-BY-NC-SA-4.0",
            "Non-Commercial",
            "academic-only",
            "unstated",
            "unknown",
            "openrail",
            "research-only",
        ] {
            assert!(validate_license("src", bad).is_err(), "{bad}");
        }
    }
}
