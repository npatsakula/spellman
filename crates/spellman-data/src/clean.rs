//! Data hygiene: twin-aware SIMD model-judge filtering and lexical log-odds
//! twin gating (reusing `spellman_detector::features::classify_word`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;
use spellman_detector::features::{WordClass, classify_word};
use spellman_detector::{Detector, Lang};

use crate::formats::open_local_bufread;
use crate::{DataError, DataRow};

/// Twin groups protected from model-judge cross-drops (where a detector
/// could confuse genuine close siblings for label noise).
pub const TWIN_GROUPS: &[&[Lang]] = &[
    &[Lang::Rus, Lang::Ukr, Lang::Bel],
    &[Lang::Bul, Lang::Mkd, Lang::Srp],
    &[
        Lang::Kaz,
        Lang::Kir,
        Lang::Tat,
        Lang::Bak,
        Lang::Sah,
        Lang::Tyv,
        Lang::Chv,
        Lang::Uzn,
        Lang::Aze,
        Lang::Tuk,
    ],
    &[Lang::Udm, Lang::Mhr, Lang::Kpv],
    &[Lang::Aze, Lang::Tur, Lang::Tuk, Lang::Uzn, Lang::Kaz],
    &[Lang::Spa, Lang::Por, Lang::Fra, Lang::Ita, Lang::Ron],
];

/// Return true if `a` and `b` share any twin group.
pub fn are_twins(a: Lang, b: Lang) -> bool {
    TWIN_GROUPS
        .iter()
        .any(|group| group.contains(&a) && group.contains(&b))
}

/// Parallel SIMD model-judge hygiene pass.
///
/// Scores the first 1,200 characters of rows with at least `min_tokens`
/// whitespace tokens; drops rows where `pred != gold && confidence >=
/// conf_threshold` unless `(gold, pred)` share a twin group.
pub fn hygiene_judge_rows(
    rows: Vec<DataRow>,
    detector: &Detector,
    conf_threshold: f32,
    min_tokens: usize,
) -> (Vec<DataRow>, usize) {
    let keep: Vec<bool> = rows
        .par_iter()
        .map(|row| {
            let tok_count = row.text.split_whitespace().take(min_tokens).count();
            if tok_count < min_tokens {
                return true;
            }
            let prefix: &str = match row.text.char_indices().nth(1200) {
                Some((byte_idx, _)) => &row.text[..byte_idx],
                None => row.text.as_str(),
            };
            let Some(det) = detector.detect(prefix) else {
                return true;
            };
            if det.lang == row.lang || are_twins(row.lang, det.lang) {
                return true;
            }
            det.confidence < conf_threshold
        })
        .collect();

    let mut kept = Vec::with_capacity(rows.len());
    let mut dropped = 0usize;
    for (row, ok) in rows.into_iter().zip(keep) {
        if ok {
            kept.push(row);
        } else {
            dropped += 1;
        }
    }
    (kept, dropped)
}

/// Pairwise lexical log-odds gate (e.g. `rus-ukr.tsv.gz` or `tur-aze.tsv.gz`).
///
/// TSV format: `word<TAB>llr` where positive `llr` leans toward `pos_lang` and
/// negative `llr` leans toward `neg_lang`.
pub struct LexiconGate {
    pos_lang: Lang,
    neg_lang: Lang,
    llr: HashMap<String, f32>,
    clip_abs: f32,
}

impl LexiconGate {
    pub fn load(
        path: &Path,
        pos_lang: Lang,
        neg_lang: Lang,
        clip_abs: f32,
    ) -> Result<Self, DataError> {
        let mut reader = open_local_bufread(path)?;
        let mut line = String::new();
        let mut llr = HashMap::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| DataError::io(path, e))?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((word, score_s)) = trimmed.split_once('\t') else {
                continue;
            };
            let Ok(score) = score_s.trim().parse::<f32>() else {
                continue;
            };
            llr.insert(word.to_lowercase(), score.clamp(-clip_abs, clip_abs));
        }
        Ok(Self {
            pos_lang,
            neg_lang,
            llr,
            clip_abs,
        })
    }

    /// Build a lexicon gate from an in-memory map (used by tests).
    pub fn from_map(
        pos_lang: Lang,
        neg_lang: Lang,
        llr: HashMap<String, f32>,
        clip_abs: f32,
    ) -> Self {
        Self {
            pos_lang,
            neg_lang,
            llr,
            clip_abs,
        }
    }

    /// Sum clipped LLRs over distinct real words (skipping URLs/mentions/emails/digits).
    pub fn score(&self, text: &str) -> f32 {
        let mut seen: HashSet<String> = HashSet::new();
        let mut total = 0.0f32;
        for raw in text.split_whitespace() {
            let bare = raw.strip_prefix('#').unwrap_or(raw);
            if bare.is_empty() || classify_word(bare) != WordClass::Word {
                continue;
            }
            let lower: String = bare
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect();
            if lower.is_empty() || !seen.insert(lower.clone()) {
                continue;
            }
            if let Some(&w) = self.llr.get(&lower) {
                total += w.clamp(-self.clip_abs, self.clip_abs);
            }
        }
        total
    }

    /// Return `true` if `row` should be kept at `threshold_nats`.
    pub fn keeps(&self, row: &DataRow, threshold_nats: f32) -> bool {
        let s = self.score(&row.text);
        if row.lang == self.neg_lang {
            // Positive score strongly favors `pos_lang`.
            s < threshold_nats
        } else if row.lang == self.pos_lang {
            // Negative score strongly favors `neg_lang`.
            s > -threshold_nats
        } else {
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spellman_detector::Script;

    #[test]
    fn twin_groups_include_new_latin_pairs() {
        assert!(are_twins(Lang::Rus, Lang::Ukr));
        assert!(are_twins(Lang::Aze, Lang::Tur));
        assert!(are_twins(Lang::Ita, Lang::Ron));
        assert!(!are_twins(Lang::Rus, Lang::Ita));
    }

    #[test]
    fn lexicon_gate_skips_urls_and_catches_twins() {
        let mut map = HashMap::new();
        map.insert("yaxşı".into(), 5.0);
        map.insert("deyil".into(), 4.0);
        map.insert("harika".into(), -5.0);
        let gate = LexiconGate::from_map(Lang::Aze, Lang::Tur, map, 4.0);

        let tur_bad = DataRow {
            lang: Lang::Tur,
            text: "bu çox yaxşı deyil @yaxşı https://deyil.com".into(),
            source: "t".into(),
            script: Script::Latin,
            register: "ugc".into(),
            split_key: None,
        };
        assert!(!gate.keeps(&tur_bad, 4.0));

        let tur_ok = DataRow {
            lang: Lang::Tur,
            text: "bu harika bir ürün".into(),
            source: "t".into(),
            script: Script::Latin,
            register: "ugc".into(),
            split_key: None,
        };
        assert!(gate.keeps(&tur_ok, 4.0));
    }
}
