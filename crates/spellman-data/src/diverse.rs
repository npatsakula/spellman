//! Pure-Rust diverse sentence selection (`algo=6` from `docs/experiments.md`).
//!
//! Length-stratified first-come acceptance over `df >= 2` stemmed tokens,
//! exposure spread across 20-char bands for top vocabulary, uncapped coverage
//! drain, and a shuffled fill pass so register breadth never collapses.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use spellman_detector::features::{WordClass, classify_word};

use crate::{DataRow, Rng};

/// Configuration for `algo=6` diverse selection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiverseConfig {
    pub budget: usize,
    #[serde(default = "default_band_width")]
    pub band_width: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_min_exposures")]
    pub min_exposures: usize,
    #[serde(default = "default_min_bands")]
    pub min_bands: usize,
    #[serde(default = "default_max_lemmas")]
    pub max_lemmas_per_row: usize,
    #[serde(default = "default_fill_pass")]
    pub fill_pass: bool,
}

fn default_band_width() -> usize {
    20
}
fn default_top_k() -> usize {
    15_000
}
fn default_min_exposures() -> usize {
    3
}
fn default_min_bands() -> usize {
    3
}
fn default_max_lemmas() -> usize {
    40
}
fn default_fill_pass() -> bool {
    true
}

impl DiverseConfig {
    pub fn with_budget(budget: usize) -> Self {
        Self {
            budget,
            band_width: default_band_width(),
            top_k: default_top_k(),
            min_exposures: default_min_exposures(),
            min_bands: default_min_bands(),
            max_lemmas_per_row: default_max_lemmas(),
            fill_pass: default_fill_pass(),
        }
    }
}

/// Tokenize one row into normalized lowercase word stems for coverage tracking.
fn extract_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let stripped = raw.strip_prefix('#').unwrap_or(raw);
        if stripped.is_empty() || classify_word(stripped) != WordClass::Word {
            continue;
        }
        let cleaned: String = stripped
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    out
}

/// Sorted-vocabulary transitive prefix clustering (`cp >= 3`,
/// `cp >= min(len) - 2`, `|Δlen| <= 6`) — matches `normalize.py`'s
/// pure-corpus stemmer used for 13/21 Cyrillic languages.
pub fn stem_corpus(words: &[String]) -> HashMap<String, String> {
    let mut uniq: Vec<&str> = words.iter().map(String::as_str).collect();
    uniq.sort_unstable();
    uniq.dedup();

    let mut stems = HashMap::with_capacity(uniq.len());
    let mut prev: Option<(&str, usize, &str)> = None; // (word, char_len, stem)
    for w in uniq {
        let w_len = w.chars().count();
        let stem = if let Some((pw, p_len, p_stem)) = prev {
            let cp = pw
                .chars()
                .zip(w.chars())
                .take_while(|(a, b)| a == b)
                .count();
            let min_len = p_len.min(w_len);
            if cp >= 3 && cp >= min_len.saturating_sub(2) && p_len.abs_diff(w_len) <= 6 {
                p_stem
            } else {
                w
            }
        } else {
            w
        };
        stems.insert(w.to_owned(), stem.to_owned());
        prev = Some((w, w_len, stem));
    }
    stems
}

/// Select up to `cfg.budget` diverse rows using the 3-pass `algo=6` filter.
pub fn select_diverse_algo6(rows: Vec<DataRow>, cfg: &DiverseConfig, seed: u64) -> Vec<DataRow> {
    if rows.len() <= cfg.budget {
        return rows;
    }

    let mut all_words = Vec::new();
    let row_words: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let ws = extract_words(&r.text);
            all_words.extend(ws.iter().cloned());
            ws
        })
        .collect();
    let stem_map = stem_corpus(&all_words);

    // Map each row to unique lemma IDs, dropping overly long rows (> max_lemmas_per_row).
    let mut lemma_to_id: HashMap<&str, u32> = HashMap::new();
    let mut doc_freq: Vec<u32> = Vec::new();
    let mut row_lemmas: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    let mut band_of: Vec<usize> = Vec::with_capacity(rows.len());
    let bw = cfg.band_width.max(1);

    for (r, ws) in rows.iter().zip(&row_words) {
        let mut ids: Vec<u32> = Vec::with_capacity(ws.len());
        for w in ws {
            if let Some(stem) = stem_map.get(w.as_str()) {
                let next_id = doc_freq.len() as u32;
                let id = *lemma_to_id.entry(stem.as_str()).or_insert_with(|| {
                    doc_freq.push(0);
                    next_id
                });
                ids.push(id);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        if ids.len() > cfg.max_lemmas_per_row {
            ids.clear();
        } else {
            for &id in &ids {
                doc_freq[id as usize] += 1;
            }
        }
        row_lemmas.push(ids);
        band_of.push(r.text.chars().count() / bw);
    }

    // Identify top-K vocabulary by document frequency (only df >= 2).
    let mut freq_order: Vec<(u32, u32)> = doc_freq
        .iter()
        .enumerate()
        .filter_map(|(id, &df)| (df >= 2).then_some((id as u32, df)))
        .collect();
    freq_order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_set: HashSet<u32> = freq_order
        .iter()
        .take(cfg.top_k)
        .map(|&(id, _)| id)
        .collect();

    // Seeded shuffle + proportional per-band caps.
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let mut rng = Rng::seed_from_u64(seed);
    rng.shuffle(&mut order);

    let mut band_counts: HashMap<usize, usize> = HashMap::new();
    for &b in &band_of {
        *band_counts.entry(b).or_default() += 1;
    }
    let total_rows = rows.len().max(1);
    let band_caps: HashMap<usize, usize> = band_counts
        .into_iter()
        .map(|(b, n)| {
            let cap = ((n as f64 / total_rows as f64) * cfg.budget as f64).ceil() as usize;
            (b, cap.max(1))
        })
        .collect();

    let mut accepted = vec![false; rows.len()];
    let mut band_used: HashMap<usize, usize> = HashMap::new();
    let mut seen_df2 = vec![false; doc_freq.len()];
    let mut top_exposures: HashMap<u32, usize> = HashMap::new();
    let mut top_bands: HashMap<u32, HashSet<usize>> = HashMap::new();
    let mut selected_count = 0usize;

    let accepts_coverage = |idx: usize,
                            seen_df2: &[bool],
                            top_exposures: &HashMap<u32, usize>,
                            top_bands: &HashMap<u32, HashSet<usize>>|
     -> bool {
        let ids = &row_lemmas[idx];
        if ids.is_empty() {
            return false;
        }
        let mut new_df2 = 0usize;
        let mut needs_top = false;
        for &id in ids {
            if doc_freq[id as usize] < 2 {
                continue;
            }
            if !seen_df2[id as usize] {
                new_df2 += 1;
            }
            if top_set.contains(&id) {
                let exp = top_exposures.get(&id).copied().unwrap_or(0);
                let nb = top_bands.get(&id).map_or(0, HashSet::len);
                if exp < cfg.min_exposures || nb < cfg.min_bands {
                    needs_top = true;
                }
            }
        }
        new_df2 >= 2 || (needs_top && new_df2 >= 1)
    };

    let commit = |idx: usize,
                  accepted: &mut [bool],
                  band_used: &mut HashMap<usize, usize>,
                  seen_df2: &mut [bool],
                  top_exposures: &mut HashMap<u32, usize>,
                  top_bands: &mut HashMap<u32, HashSet<usize>>,
                  selected_count: &mut usize| {
        accepted[idx] = true;
        *selected_count += 1;
        let band = band_of[idx];
        *band_used.entry(band).or_default() += 1;
        for &id in &row_lemmas[idx] {
            if doc_freq[id as usize] >= 2 {
                seen_df2[id as usize] = true;
                if top_set.contains(&id) {
                    *top_exposures.entry(id).or_default() += 1;
                    top_bands.entry(id).or_default().insert(band);
                }
            }
        }
    };

    // Pass 1: coverage filter respecting proportional length-band caps.
    for &idx in &order {
        if selected_count >= cfg.budget {
            break;
        }
        let band = band_of[idx];
        let used = band_used.get(&band).copied().unwrap_or(0);
        if used >= band_caps[&band] {
            continue;
        }
        if accepts_coverage(idx, &seen_df2, &top_exposures, &top_bands) {
            commit(
                idx,
                &mut accepted,
                &mut band_used,
                &mut seen_df2,
                &mut top_exposures,
                &mut top_bands,
                &mut selected_count,
            );
        }
    }

    // Pass 2: drain remaining coverage-qualified rows with band caps lifted.
    if selected_count < cfg.budget {
        for &idx in &order {
            if selected_count >= cfg.budget {
                break;
            }
            if accepted[idx] {
                continue;
            }
            if accepts_coverage(idx, &seen_df2, &top_exposures, &top_bands) {
                commit(
                    idx,
                    &mut accepted,
                    &mut band_used,
                    &mut seen_df2,
                    &mut top_exposures,
                    &mut top_bands,
                    &mut selected_count,
                );
            }
        }
    }

    // Pass 3 (algo=6): shuffled fill pass to preserve register breadth.
    if cfg.fill_pass && selected_count < cfg.budget {
        for &idx in &order {
            if selected_count >= cfg.budget {
                break;
            }
            if !accepted[idx] {
                accepted[idx] = true;
                selected_count += 1;
            }
        }
    }

    rows.into_iter()
        .enumerate()
        .filter_map(|(i, r)| accepted[i].then_some(r))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use spellman_detector::{Lang, Script};

    fn mk_row(text: &str) -> DataRow {
        DataRow {
            lang: Lang::Tur,
            text: text.to_owned(),
            source: "test".to_owned(),
            script: Script::Latin,
            register: "web".to_owned(),
            split_key: None,
        }
    }

    #[test]
    fn stem_corpus_clusters_inflections() {
        let words: Vec<String> = ["kitap", "kitaplar", "kitabı", "masa", "x"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let stems = stem_corpus(&words);
        assert_eq!(stems["kitap"], stems["kitaplar"]);
        assert_ne!(stems["kitap"], stems["masa"]);
        assert_eq!(stems["x"], "x");
    }

    #[test]
    fn algo6_respects_budget_and_determinism() {
        let rows: Vec<DataRow> = (0..40)
            .map(|i| {
                if i < 20 {
                    mk_row(&format!("merhaba dunya kelime{} ortak{}", i % 5, i % 4))
                } else {
                    mk_row(&format!("tekil{} benzersiz{}", i, i * 3))
                }
            })
            .collect();
        let cfg = DiverseConfig {
            budget: 15,
            fill_pass: true,
            ..DiverseConfig::with_budget(15)
        };
        let a = select_diverse_algo6(rows.clone(), &cfg, 7);
        let b = select_diverse_algo6(rows, &cfg, 7);
        assert_eq!(a.len(), 15);
        assert_eq!(a, b);
    }

    #[test]
    fn algo6_skips_singletons_without_fill_pass() {
        let rows: Vec<DataRow> = (0..10)
            .map(|i| mk_row(&format!("uniquealpha{i} uniquebeta{i}")))
            .collect();
        let cfg = DiverseConfig {
            budget: 5,
            fill_pass: false,
            ..DiverseConfig::with_budget(5)
        };
        let picked = select_diverse_algo6(rows, &cfg, 1);
        assert!(picked.is_empty());
    }
}
