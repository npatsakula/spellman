//! Dataset mixing: encounter-order exact dedup, eval `--holdout` exclusion,
//! CRC32 split assignment (using `split_key` for zero cross-script leakage),
//! deterministic wild/short augmentation (`train`/`val` only), script-balanced
//! per-`(lang, script)` capping with `short_floor`, and Zstd-19 Parquet export.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;
use spellman_detector::{Lang, MODEL_LANGS, Script};

use crate::fetch::cache_shard_path;
use crate::formats::{read_cached_parquet, write_rows_parquet};
use crate::recipe::Recipe;
use crate::{DataError, DataRow, Rng, Split, collapse_whitespace, crc32_split, dedup_key};

const SHORT_MAX_CHARS: usize = 19;

/// Summary emitted by [`mix_recipe`] and written to `manifest.json`.
#[derive(Clone, Debug, Serialize)]
pub struct MixManifest {
    pub version: u32,
    pub seed: u64,
    pub cap_per_lang: usize,
    pub short_floor: f64,
    pub split_counts: BTreeMap<String, usize>,
    pub holdout_dropped: usize,
    pub dedup_dropped: usize,
    pub off_script_dropped: usize,
    pub per_bucket_train: BTreeMap<String, BucketStats>,
    pub sources: Vec<ManifestSource>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BucketStats {
    pub total: usize,
    pub short_le19: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ManifestSource {
    pub name: String,
    pub license: String,
    pub register: String,
}

/// Load eval TSV holdout texts (whitespace-normalized).
pub fn load_holdout(paths: &[std::path::PathBuf]) -> Result<HashSet<String>, DataError> {
    let mut holdout = HashSet::new();
    for path in paths {
        let file = File::open(path).map_err(|e| DataError::io(path, e))?;
        let reader = BufReader::new(file);
        for line_res in reader.lines() {
            let line = line_res.map_err(|e| DataError::io(path, e))?;
            let text = match line.split_once('\t') {
                Some((_, t)) => t,
                None => continue,
            };
            let norm = collapse_whitespace(text);
            if !norm.is_empty() {
                holdout.insert(norm);
            }
        }
    }
    Ok(holdout)
}

/// Deterministic social-media perturbation (`train`/`val` only).
pub fn wild_augment(text: &str, rng: &mut Rng) -> String {
    const HANDLES: [&str; 6] = ["@alex", "@maria", "@user42", "@news", "@dev_io", "@bot"];
    const URLS: [&str; 4] = [
        "https://t.co/x9a2",
        "https://example.com/p",
        "http://bit.ly/3k",
        "www.site.org",
    ];
    const EMOJI: [&str; 6] = ["🔥", "😂", "👍", "✨", "❤️", "😅"];

    let mut out = match rng.gen_range(5) {
        0 => text.to_lowercase(),
        1 => text.to_uppercase(),
        2 => format!("RT {}: {text}", HANDLES[rng.gen_range(HANDLES.len())]),
        3 => format!("{text} {}", URLS[rng.gen_range(URLS.len())]),
        _ => format!(
            "{} {text} {}",
            HANDLES[rng.gen_range(HANDLES.len())],
            EMOJI[rng.gen_range(EMOJI.len())]
        ),
    };
    if rng.next_f64() < 0.35 {
        out.push('!');
        out.push('!');
    }
    collapse_whitespace(&out)
}

/// Extract a random 1–3 word fragment guaranteed to fit within
/// `3..=SHORT_MAX_CHARS` chars for short-text robustness.
pub fn short_augment(text: &str, rng: &mut Rng) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let mut span = 1 + rng.gen_range(3.min(words.len()));
    let start = rng.gen_range(words.len() - span + 1);
    while span > 0 {
        let frag = words[start..start + span].join(" ");
        let n = frag.chars().count();
        if (3..=SHORT_MAX_CHARS).contains(&n) {
            return Some(frag);
        }
        span -= 1;
    }
    let short_words: Vec<&str> = words
        .into_iter()
        .filter(|w| {
            let n = w.chars().count();
            (3..=SHORT_MAX_CHARS).contains(&n)
        })
        .collect();
    if short_words.is_empty() {
        return None;
    }
    Some(short_words[rng.gen_range(short_words.len())].to_owned())
}

fn bucket_cap(recipe: &Recipe, lang: Lang, script: Script) -> usize {
    if let Some(tag) = lang.nllb_for(script)
        && let Some(&cap) = recipe.script_caps.get(tag)
    {
        return cap;
    }
    let fallback_tag = format!("{}_{}", lang.code(), script.code());
    if let Some(&cap) = recipe.script_caps.get(&fallback_tag) {
        return cap;
    }
    if let Some(&cap) = recipe.cap_overrides.get(lang.code()) {
        return cap;
    }
    recipe.cap_per_lang
}

fn cap_bucket_with_short_floor(
    rows: Vec<DataRow>,
    cap: usize,
    short_floor: f64,
    rng: &mut Rng,
) -> Vec<DataRow> {
    if cap == 0 || rows.len() <= cap {
        return rows;
    }
    let mut short_rows = Vec::new();
    let mut long_rows = Vec::new();
    for r in rows {
        if r.text.chars().count() <= SHORT_MAX_CHARS {
            short_rows.push(r);
        } else {
            long_rows.push(r);
        }
    }
    rng.shuffle(&mut short_rows);
    rng.shuffle(&mut long_rows);

    let short_target = ((cap as f64) * short_floor).round() as usize;
    let take_short = short_rows.len().min(short_target);
    let take_long = long_rows.len().min(cap - take_short);
    let short_extra = short_rows
        .len()
        .saturating_sub(take_short)
        .min(cap - take_short - take_long);

    let mut out = Vec::with_capacity(cap);
    out.extend(short_rows.into_iter().take(take_short + short_extra));
    out.extend(long_rows.into_iter().take(take_long));
    out
}

fn row_rng(seed: u64, tag: u8, lang: Lang, text: &str) -> Rng {
    let mut h = crc32fast::Hasher::new();
    h.update(&seed.to_le_bytes());
    h.update(&[tag]);
    h.update(lang.code().as_bytes());
    h.update(b"\0");
    h.update(text.as_bytes());
    Rng::seed_from_u64(h.finalize() as u64 ^ seed.rotate_left(17))
}

fn bucket_label(lang: Lang, script: Script) -> String {
    lang.nllb_for(script)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}_{}", lang.code(), script.code()))
}

/// Mix cached source shards into Zstd-compressed `data/{train,val,test}-00000-of-00001.parquet`.
pub fn mix_recipe(
    recipe: &Recipe,
    cache_dir: &Path,
    out_dir: &Path,
    zstd_level: i32,
) -> Result<MixManifest, DataError> {
    recipe.validate()?;
    let holdout = load_holdout(&recipe.holdout_files)?;
    let trained: HashSet<Lang> = MODEL_LANGS.iter().copied().collect();

    // Read all cached shards in parallel, then consume in recipe order so
    // encounter-order dedup stays deterministic.
    let shard_batches: Vec<Vec<DataRow>> = recipe
        .sources
        .par_iter()
        .map(|spec| {
            let shard = cache_shard_path(cache_dir, &spec.name);
            if !shard.exists() {
                return Err(DataError::recipe(format!(
                    "missing cached shard {} (run `spellman-data fetch` first)",
                    shard.display()
                )));
            }
            read_cached_parquet(&shard)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut seen: HashSet<(u8, u64, u64)> = HashSet::new();
    let mut train_rows = Vec::new();
    let mut val_rows = Vec::new();
    let mut test_rows = Vec::new();
    let mut holdout_dropped = 0usize;
    let mut dedup_dropped = 0usize;
    let mut off_script_dropped = 0usize;

    for rows in shard_batches {
        for row in rows {
            if !trained.contains(&row.lang) {
                continue;
            }
            // Drop unreachable non-Latin/non-Cyrillic noise rows (direct-script
            // routing never sends them to the 32-column model).
            if !matches!(row.script, Script::Latin | Script::Cyrillic) {
                off_script_dropped += 1;
                continue;
            }
            if holdout.contains(&row.text) {
                holdout_dropped += 1;
                continue;
            }
            if !seen.insert(dedup_key(row.lang, &row.text)) {
                dedup_dropped += 1;
                continue;
            }
            let key = row.split_key.as_deref().unwrap_or(&row.text);
            match crc32_split(row.lang, key) {
                Split::Train => train_rows.push(row),
                Split::Val => val_rows.push(row),
                Split::Test => test_rows.push(row),
            }
        }
    }

    // Deterministic wild & short augmentation on train/val only (test pristine).
    let mut aug_train = Vec::new();
    let mut aug_val = Vec::new();
    for (rows, aug_out, is_train) in [
        (&train_rows, &mut aug_train, true),
        (&val_rows, &mut aug_val, false),
    ] {
        let reg_tag = if is_train { "aug_train" } else { "aug_val" };
        for row in rows {
            let is_base = row.register == "base_v16";
            if !is_base && recipe.wild_augment_frac > 0.0 {
                let mut r = row_rng(recipe.seed, b'w', row.lang, &row.text);
                if r.next_f64() < recipe.wild_augment_frac {
                    let cand = wild_augment(&row.text, &mut r);
                    if !holdout.contains(&cand) && seen.insert(dedup_key(row.lang, &cand)) {
                        aug_out.push(DataRow {
                            lang: row.lang,
                            text: cand,
                            source: format!("{}+wild", row.source),
                            script: row.script,
                            register: reg_tag.to_owned(),
                            split_key: row.split_key.clone(),
                        });
                    }
                }
            }
            if (!is_base || recipe.augment_base_short) && recipe.short_augment_frac > 0.0 {
                let mut r = row_rng(recipe.seed, b's', row.lang, &row.text);
                if r.next_f64() < recipe.short_augment_frac
                    && let Some(cand) = short_augment(&row.text, &mut r)
                    && !holdout.contains(&cand)
                    && seen.insert(dedup_key(row.lang, &cand))
                {
                    aug_out.push(DataRow {
                        lang: row.lang,
                        text: cand,
                        source: format!("{}+short", row.source),
                        script: row.script,
                        register: reg_tag.to_owned(),
                        split_key: row.split_key.clone(),
                    });
                }
            }
        }
    }
    train_rows.extend(aug_train);
    val_rows.extend(aug_val);

    // Script-balanced per-(lang, script) capping + short_floor on train.
    let mut by_bucket: BTreeMap<(Lang, Script), Vec<DataRow>> = BTreeMap::new();
    for row in train_rows {
        by_bucket
            .entry((row.lang, row.script))
            .or_default()
            .push(row);
    }
    let mut rng = Rng::seed_from_u64(recipe.seed);
    let mut capped_train = Vec::new();
    let mut per_bucket_train = BTreeMap::new();
    for ((lang, script), rows) in by_bucket {
        let cap = bucket_cap(recipe, lang, script);
        let picked = cap_bucket_with_short_floor(rows, cap, recipe.short_floor, &mut rng);
        let short_le19 = picked
            .iter()
            .filter(|r| r.text.chars().count() <= SHORT_MAX_CHARS)
            .count();
        per_bucket_train.insert(
            bucket_label(lang, script),
            BucketStats {
                total: picked.len(),
                short_le19,
            },
        );
        capped_train.extend(picked);
    }
    train_rows = capped_train;

    // Shuffle all three splits deterministically.
    rng.shuffle(&mut train_rows);
    rng.shuffle(&mut val_rows);
    rng.shuffle(&mut test_rows);

    let data_dir = out_dir.join("data");
    fs::create_dir_all(&data_dir).map_err(|e| DataError::io(&data_dir, e))?;
    let exports: [(&str, &[DataRow]); 3] = [
        ("train-00000-of-00001.parquet", &train_rows),
        ("val-00000-of-00001.parquet", &val_rows),
        ("test-00000-of-00001.parquet", &test_rows),
    ];
    exports.par_iter().try_for_each(|(name, rows)| {
        write_rows_parquet(&data_dir.join(name), rows, zstd_level, false)
    })?;

    let mut split_counts = BTreeMap::new();
    split_counts.insert("train".into(), train_rows.len());
    split_counts.insert("val".into(), val_rows.len());
    split_counts.insert("test".into(), test_rows.len());

    let sources: Vec<ManifestSource> = recipe
        .sources
        .iter()
        .map(|s| ManifestSource {
            name: s.name.clone(),
            license: s.license.clone(),
            register: s.register.clone(),
        })
        .collect();

    let manifest = MixManifest {
        version: recipe.version,
        seed: recipe.seed,
        cap_per_lang: recipe.cap_per_lang,
        short_floor: recipe.short_floor,
        split_counts,
        holdout_dropped,
        dedup_dropped,
        off_script_dropped,
        per_bucket_train,
        sources,
    };

    let manifest_path = out_dir.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            "{}\n",
            serde_json::to_string_pretty(&manifest).map_err(|e| DataError::json("manifest", e))?
        ),
    )
    .map_err(|e| DataError::io(&manifest_path, e))?;

    let mut licenses_md =
        String::from("# Upstream Licenses\n\n| source | register | license |\n|---|---|---|\n");
    for s in &manifest.sources {
        licenses_md.push_str(&format!(
            "| `{}` | {} | {} |\n",
            s.name, s.register, s.license
        ));
    }
    let lic_path = out_dir.join("LICENSES.md");
    fs::write(&lic_path, licenses_md).map_err(|e| DataError::io(&lic_path, e))?;

    Ok(manifest)
}
