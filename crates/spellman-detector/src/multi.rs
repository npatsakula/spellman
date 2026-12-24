//! Zero-retrain multi-language span detection over [`Detector`].
//!
//! Because spellman's folded score table `P = E·W` is strictly linear before
//! softmax, scoring each word-level atom once and running exact minimum-duration
//! Viterbi dynamic programming segments mixed-language documents without
//! retraining or duplicating model weights.
//!
//! Key design choices:
//! - **Lives directly on [`Detector`]:** shares the aligned `[D, 32]` int8
//!   table in RAM and scores atoms with the existing `fearless_simd` kernels;
//!   calibration is computed lazily on first call.
//! - **Script-native `(Lang, Script)` states:** digraphic languages (e.g.
//!   `kaz`, `uzn`, `srp`, `aze`, `tuk`) get one state per supported script so
//!   switches like `rus_Cyrl → kaz_Latn` or `kaz_Cyrl → kaz_Latn` preserve
//!   exact script tracking and cross-script discounts. All 10 direct-script
//!   languages (`cmn`, `jpn`, `hin`, `ara`, `hye`, `kat`, `kor`, `ell`, `heb`,
//!   `tha`) are first-class states alongside `None` (`und`) for unsupported
//!   alphabetic scripts.
//! - **Concave DP weighting + within-script calibration:** inside the Viterbi
//!   DP, each atom's mean logit is weighted by `sqrt(n_uni * 25)` so short
//!   English function words aren't starved by long foreign words, and
//!   same-script penalties scale with column-centered within-script RMS
//!   rather than cross-script magnitude.
//! - **Stage-2 exact consensus verification:** candidate same-script spans are
//!   verified with exact unweighted spellman confidence plus word-level
//!   majority vote, rejecting single-word-driven false splits while keeping
//!   short quotations sensitive.
//! - **Bounded memory & drift-free arithmetic:** rolling `min_len` ring buffers
//!   replace prefix arrays (eliminating `f32` cancellation), per-step max
//!   normalization keeps DP values bounded, and huge documents flush at
//!   paragraph/sentence breaks.

use std::ops::Range;

use spellman_language::{Lang, Script, char_script};

use crate::Detection;
use crate::detector::Detector;
use crate::features::{WordClass, classify_word, push_word_unigram_keys, word_bigram_key};
use crate::hash::HashId;
use crate::route::ScriptGroup;
use crate::simd::{self, TABLE_COLS};

/// Maximum Viterbi states supported in stack-resident ring arrays.
/// v17 uses 32 trained × 2 scripts + 10 direct + 1 `und` = 75 states.
const MAX_STATES: usize = 80;

/// Maximum atoms per DP chunk before flushing at a strong boundary so peak
/// backpointer memory stays bounded (~3 MB) even on huge files.
const CHUNK_TARGET_ATOMS: usize = 32_768;

/// Window after `CHUNK_TARGET_ATOMS` within which we look for a strong boundary.
const CHUNK_LOOKAHEAD_ATOMS: usize = 4_096;

/// Reference key count where concave DP weight equals raw token count (`w = 25`).
const REF_WORD_KEYS: f32 = 25.0;

/// A contiguous UTF-8 byte span assigned to one detected `(lang, script)` (or
/// `None` for punctuation-only or unsupported-script spans).
///
/// For any non-empty `text`, spans returned by [`Detector::detect_spans`] and
/// its variants partition `0..text.len()` with no gaps or overlaps, and every
/// `start`/`end` lies on a UTF-8 char boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageSpan {
    /// Start byte offset in the input `&str` (inclusive).
    pub start: usize,
    /// End byte offset in the input `&str` (exclusive).
    pub end: usize,
    /// Per-span detection (`None` for punctuation-only or unsupported-script
    /// spans, matching [`Detector::detect`]).
    pub detection: Option<Detection>,
}

impl LanguageSpan {
    /// Convenience byte range for slicing `&text[self.range()]`.
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// Aggregated share of one `(lang, script)` pair (or `(None, None)` for
/// undetermined/unsupported spans) across a segmented document.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageShare {
    /// Language (`None` for unsupported-script / undetermined spans).
    pub lang: Option<Lang>,
    /// Observed writing system (`None` when `lang` is `None`).
    pub script: Option<Script>,
    /// Fraction of the document's alphabetic characters (or bytes when no
    /// letters exist) belonging to this `(lang, script)`, in `0.0..=1.0`.
    pub share: f32,
    /// Total byte length across all spans with this `(lang, script)`.
    pub bytes: usize,
    /// Number of contiguous spans with this `(lang, script)`.
    pub span_count: usize,
}

/// Summarize a slice of [`LanguageSpan`]s into per-`(lang, script)` document
/// shares, sorted descending by `(share, bytes)`.
pub fn summarize_spans(text: &str, spans: &[LanguageSpan]) -> Vec<LanguageShare> {
    if spans.is_empty() {
        return Vec::new();
    }

    struct ShareAcc {
        lang: Option<Lang>,
        script: Option<Script>,
        letters: usize,
        bytes: usize,
        span_count: usize,
    }
    let mut entries: Vec<ShareAcc> = Vec::new();
    let mut total_letters = 0usize;
    let mut total_bytes = 0usize;

    for span in spans {
        let (lang, script) = match span.detection {
            Some(d) => (Some(d.lang), Some(d.script)),
            None => (None, None),
        };
        let slice = &text[span.start..span.end];
        let letters = slice.chars().filter(|c| c.is_alphabetic()).count();
        total_letters += letters;
        total_bytes += slice.len();

        if let Some(entry) = entries
            .iter_mut()
            .find(|e| e.lang == lang && e.script == script)
        {
            entry.letters += letters;
            entry.bytes += slice.len();
            entry.span_count += 1;
        } else {
            entries.push(ShareAcc {
                lang,
                script,
                letters,
                bytes: slice.len(),
                span_count: 1,
            });
        }
    }

    let use_letters = total_letters > 0;
    let denom = if use_letters {
        total_letters as f32
    } else {
        total_bytes.max(1) as f32
    };

    let mut out: Vec<LanguageShare> = entries
        .into_iter()
        .map(|e| {
            let num = if use_letters { e.letters } else { e.bytes } as f32;
            LanguageShare {
                lang: e.lang,
                script: e.script,
                share: num / denom,
                bytes: e.bytes,
                span_count: e.span_count,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.share
            .total_cmp(&a.share)
            .then_with(|| b.bytes.cmp(&a.bytes))
    });
    out
}

/// Named sensitivity presets for multi-language span detection.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultiLangPreset {
    /// Strict monolingual stability for noisy UGC (tweets, chat, comments):
    /// absorbs 1–2 word foreign terms and requires strong evidence before
    /// splitting same-script text.
    Conservative,
    /// General-purpose default balancing monolingual stability with high
    /// recall on embedded quotations (both cross-script and same-script) and
    /// full language switches.
    #[default]
    Balanced,
    /// High recall for short quotations and short mixed-script messages (allows
    /// 2-word cross-script spans such as `"Ошибка: access denied"`).
    Sensitive,
}

impl MultiLangPreset {
    /// Expand this preset into its concrete [`MultiLangConfig`].
    pub const fn config(self) -> MultiLangConfig {
        match self {
            MultiLangPreset::Conservative => MultiLangConfig::conservative(),
            MultiLangPreset::Balanced => MultiLangConfig::balanced(),
            MultiLangPreset::Sensitive => MultiLangConfig::sensitive(),
        }
    }
}

impl From<MultiLangPreset> for MultiLangConfig {
    fn from(preset: MultiLangPreset) -> Self {
        preset.config()
    }
}

/// Configuration knobs for multi-language segmentation.
///
/// Start from [`Self::balanced`] (the [`Default`]), [`Self::conservative`], or
/// [`Self::sensitive`] (or convert a [`MultiLangPreset`]), and customize with
/// the `with_*` builders.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiLangConfig {
    /// Hard minimum span length in word-equivalents for same-script switches.
    /// Default: `3`.
    pub min_words: usize,
    /// Hard minimum span length in word-equivalents at clean writing-system
    /// changes (e.g. Cyrillic ↔ Latin or Cyrillic ↔ Thai/CJK). Clamped to
    /// `<= min_words`.
    /// Default: `3` (`Conservative`/`Balanced`), `2` (`Sensitive`).
    pub min_words_cross_script: usize,
    /// Same-script switch resistance in within-script word-scale units.
    /// An embedded quotation (`A → B → A`) pays `2 × switch_penalty`; a
    /// permanent switch (`A → B`) pays `1 × switch_penalty`.
    pub switch_penalty: f32,
    /// Cross-script switch resistance at clean writing-system changes, in
    /// global word-scale units.
    pub cross_script_penalty: f32,
    /// Multiplier applied to switch penalties at soft boundaries (quotes,
    /// parentheses, colons, dashes, internal script transitions).
    pub soft_boundary_discount: f32,
    /// Multiplier applied to switch penalties at strong boundaries (newlines
    /// and sentence terminators `. ! ? …`).
    pub strong_boundary_discount: f32,
    /// Enable Stage-2 exact unweighted confidence and word-level consensus
    /// verification for candidate same-script spans.
    pub verify_same_script: bool,
}

impl MultiLangConfig {
    /// Strict monolingual stability for noisy UGC.
    pub const fn conservative() -> Self {
        MultiLangConfig {
            min_words: 3,
            min_words_cross_script: 3,
            switch_penalty: 3.2,
            cross_script_penalty: 1.4,
            soft_boundary_discount: 0.65,
            strong_boundary_discount: 0.55,
            verify_same_script: true,
        }
    }

    /// General-purpose default (identical to [`Default::default`]).
    pub const fn balanced() -> Self {
        MultiLangConfig {
            min_words: 3,
            min_words_cross_script: 3,
            switch_penalty: 2.1,
            cross_script_penalty: 1.05,
            soft_boundary_discount: 0.60,
            strong_boundary_discount: 0.50,
            verify_same_script: true,
        }
    }

    /// High recall for short quotations and short mixed-script phrases.
    pub const fn sensitive() -> Self {
        MultiLangConfig {
            min_words: 3,
            min_words_cross_script: 2,
            switch_penalty: 1.6,
            cross_script_penalty: 0.80,
            soft_boundary_discount: 0.60,
            strong_boundary_discount: 0.50,
            verify_same_script: true,
        }
    }

    /// Override [`Self::min_words`].
    pub const fn with_min_words(mut self, min_words: usize) -> Self {
        self.min_words = min_words;
        self
    }

    /// Override [`Self::min_words_cross_script`].
    pub const fn with_min_words_cross_script(mut self, min_words_cross_script: usize) -> Self {
        self.min_words_cross_script = min_words_cross_script;
        self
    }

    /// Override [`Self::switch_penalty`].
    pub const fn with_switch_penalty(mut self, switch_penalty: f32) -> Self {
        self.switch_penalty = switch_penalty;
        self
    }

    /// Override [`Self::cross_script_penalty`].
    pub const fn with_cross_script_penalty(mut self, cross_script_penalty: f32) -> Self {
        self.cross_script_penalty = cross_script_penalty;
        self
    }

    /// Override [`Self::soft_boundary_discount`].
    pub const fn with_soft_boundary_discount(mut self, soft_boundary_discount: f32) -> Self {
        self.soft_boundary_discount = soft_boundary_discount;
        self
    }

    /// Override [`Self::strong_boundary_discount`].
    pub const fn with_strong_boundary_discount(mut self, strong_boundary_discount: f32) -> Self {
        self.strong_boundary_discount = strong_boundary_discount;
        self
    }

    /// Override [`Self::verify_same_script`].
    pub const fn with_verify_same_script(mut self, verify_same_script: bool) -> Self {
        self.verify_same_script = verify_same_script;
        self
    }
}

impl Default for MultiLangConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StateSpec {
    Trained { lang: Lang, script: Script, col: u8 },
    Direct { lang: Lang, script: Script },
    Und,
}

impl StateSpec {
    #[inline]
    fn is_trained_script(self, script: Script) -> Option<u8> {
        match self {
            StateSpec::Trained { script: s, col, .. } if s == script => Some(col),
            _ => None,
        }
    }
}

/// Cached, model-derived state mapping and per-script calibration scales.
pub(crate) struct MultiCalibration {
    states: Vec<StateSpec>,
    cyrl_cols: Vec<usize>,
    latn_cols: Vec<usize>,
    cmn_state: Option<usize>,
    jpn_state: Option<usize>,
    direct_state_by_script: [Option<usize>; 12],
    und_state: usize,
    within_cyrl_scale: f32,
    within_latn_scale: f32,
    global_scale: f32,
}

impl MultiCalibration {
    fn build(detector: &Detector) -> Self {
        let mut states = Vec::with_capacity(MAX_STATES);
        let mut cyrl_cols = Vec::new();
        let mut latn_cols = Vec::new();

        for (col, &opt_lang) in detector
            .col_langs
            .iter()
            .enumerate()
            .take(detector.num_cols)
        {
            let Some(lang) = opt_lang else {
                continue;
            };
            // Register both Cyrillic and Latin states for every active trained
            // column for full `Detector::detect` parity (e.g. `tat_Latn` or
            // transliterated text), while keeping `cyrl_cols`/`latn_cols`
            // strictly limited to each language's declared scripts so
            // within-script scale calibration and `opp_floor` stay clean.
            states.push(StateSpec::Trained {
                lang,
                script: Script::Cyrillic,
                col: col as u8,
            });
            states.push(StateSpec::Trained {
                lang,
                script: Script::Latin,
                col: col as u8,
            });
            let mut has_cyrl = false;
            let mut has_latn = false;
            for &script in lang.scripts() {
                match script {
                    Script::Cyrillic => has_cyrl = true,
                    Script::Latin => has_latn = true,
                    _ => {}
                }
            }
            if has_cyrl {
                cyrl_cols.push(col);
            }
            if has_latn {
                latn_cols.push(col);
            }
        }

        let mut direct_state_by_script = [None; 12];
        let mut cmn_state = None;
        let mut jpn_state = None;
        for &lang in ScriptGroup::Direct.languages() {
            let script = lang.scripts()[0];
            let idx = states.len();
            states.push(StateSpec::Direct { lang, script });
            if lang == Lang::Cmn {
                cmn_state = Some(idx);
            } else if lang == Lang::Jpn {
                jpn_state = Some(idx);
            }
            direct_state_by_script[script_slot(script)] = Some(idx);
        }

        let und_state = states.len();
        states.push(StateSpec::Und);
        assert!(
            states.len() <= MAX_STATES,
            "multi-lang state count {} exceeds MAX_STATES {MAX_STATES}",
            states.len()
        );

        let (global_scale, within_cyrl_scale, within_latn_scale) =
            compute_scales(detector, &cyrl_cols, &latn_cols);

        MultiCalibration {
            states,
            cyrl_cols,
            latn_cols,
            cmn_state,
            jpn_state,
            direct_state_by_script,
            und_state,
            within_cyrl_scale,
            within_latn_scale,
            global_scale,
        }
    }

    #[inline]
    fn num_states(&self) -> usize {
        self.states.len()
    }

    #[inline]
    fn state_matches_script(&self, state: usize, bucket: CharBucket) -> bool {
        match self.states[state] {
            StateSpec::Trained { script, .. } => match bucket {
                CharBucket::Cyrillic => script == Script::Cyrillic,
                CharBucket::Latin => script == Script::Latin,
                _ => false,
            },
            StateSpec::Direct { script, .. } => char_bucket_of_script(script) == bucket,
            StateSpec::Und => matches!(bucket, CharBucket::OtherAlpha),
        }
    }

    #[inline]
    fn within_word_scale(&self, bucket: CharBucket) -> f32 {
        let s = match bucket {
            CharBucket::Cyrillic => self.within_cyrl_scale,
            CharBucket::Latin => self.within_latn_scale,
            _ => self.global_scale,
        };
        REF_WORD_KEYS * s
    }
}

#[inline]
fn script_slot(script: Script) -> usize {
    match script {
        Script::Latin => 0,
        Script::Cyrillic => 1,
        Script::Devanagari => 2,
        Script::Arabic => 3,
        Script::Armenian => 4,
        Script::Georgian => 5,
        Script::Hangul => 6,
        Script::Greek => 7,
        Script::Hebrew => 8,
        Script::Thai => 9,
        Script::Han => 10,
        Script::Kana => 11,
    }
}

fn median_in_place(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f32::total_cmp);
    vals[vals.len() / 2]
}

/// Stride-sample up to ~16k buckets to derive global raw RMS and
/// column-centered within-script RMS for Cyrillic and Latin.
fn compute_scales(
    detector: &Detector,
    cyrl_cols: &[usize],
    latn_cols: &[usize],
) -> (f32, f32, f32) {
    let num_buckets = detector.table.len();
    let num_cols = detector.num_cols;
    if num_buckets == 0 || num_cols == 0 {
        return (1.0, 1.0, 1.0);
    }

    let stride = (num_buckets / 16_384).max(1);
    let mut raw_sq = [0.0f64; TABLE_COLS];
    let mut cyrl_sq = [0.0f64; TABLE_COLS];
    let mut latn_sq = [0.0f64; TABLE_COLS];
    let mut sampled = 0usize;

    let mut r = 0usize;
    while r < num_buckets {
        let row = &detector.table[r].0;
        let mut vals = [0.0f32; TABLE_COLS];
        for c in 0..num_cols {
            let v = f32::from(row[c]) * detector.scales[c];
            vals[c] = v;
            let vf = f64::from(v);
            raw_sq[c] += vf * vf;
        }
        if !cyrl_cols.is_empty() {
            let mean: f64 =
                cyrl_cols.iter().map(|&c| f64::from(vals[c])).sum::<f64>() / cyrl_cols.len() as f64;
            for &c in cyrl_cols {
                let d = f64::from(vals[c]) - mean;
                cyrl_sq[c] += d * d;
            }
        }
        if !latn_cols.is_empty() {
            let mean: f64 =
                latn_cols.iter().map(|&c| f64::from(vals[c])).sum::<f64>() / latn_cols.len() as f64;
            for &c in latn_cols {
                let d = f64::from(vals[c]) - mean;
                latn_sq[c] += d * d;
            }
        }
        sampled += 1;
        r += stride;
    }

    if sampled == 0 {
        return (1.0, 1.0, 1.0);
    }

    let inv_n = 1.0 / sampled as f64;
    let mut raw_rms: Vec<f32> = (0..num_cols)
        .map(|c| (raw_sq[c] * inv_n).sqrt() as f32)
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    let global = if raw_rms.is_empty() {
        1.0
    } else {
        median_in_place(&mut raw_rms).max(1e-4)
    };

    let mut c_rms: Vec<f32> = cyrl_cols
        .iter()
        .map(|&c| (cyrl_sq[c] * inv_n).sqrt() as f32)
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    let within_cyrl = if c_rms.is_empty() {
        global
    } else {
        median_in_place(&mut c_rms).max(1e-4)
    };

    let mut l_rms: Vec<f32> = latn_cols
        .iter()
        .map(|&c| (latn_sq[c] * inv_n).sqrt() as f32)
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    let within_latn = if l_rms.is_empty() {
        global
    } else {
        median_in_place(&mut l_rms).max(1e-4)
    };

    (global, within_cyrl, within_latn)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Boundary {
    None,
    Soft,
    Strong,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CharBucket {
    Latin,
    Cyrillic,
    Cjk,
    Devanagari,
    Arabic,
    Armenian,
    Georgian,
    Hangul,
    Greek,
    Hebrew,
    Thai,
    OtherAlpha,
}

#[inline]
fn char_bucket_of_script(script: Script) -> CharBucket {
    match script {
        Script::Latin => CharBucket::Latin,
        Script::Cyrillic => CharBucket::Cyrillic,
        Script::Han | Script::Kana => CharBucket::Cjk,
        Script::Devanagari => CharBucket::Devanagari,
        Script::Arabic => CharBucket::Arabic,
        Script::Armenian => CharBucket::Armenian,
        Script::Georgian => CharBucket::Georgian,
        Script::Hangul => CharBucket::Hangul,
        Script::Greek => CharBucket::Greek,
        Script::Hebrew => CharBucket::Hebrew,
        Script::Thai => CharBucket::Thai,
    }
}

#[inline]
fn char_bucket(c: char) -> Option<CharBucket> {
    if let Some(script) = char_script(c) {
        Some(char_bucket_of_script(script))
    } else if c.is_alphabetic() {
        Some(CharBucket::OtherAlpha)
    } else {
        None
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomKind {
    Trained(Script),
    Cjk { n_han: u16, n_kana: u16 },
    DirectAlpha { script: Script, n_chars: u16 },
    Unsupported { n_chars: u16 },
}

#[derive(Clone, Debug)]
struct Atom {
    byte_start: usize,
    byte_end: usize,
    kind: AtomKind,
    script_class: CharBucket,
    boundary: Boundary,
    bigram_break: bool,
}

#[derive(Clone, Copy)]
struct AtomRaw {
    acc: [i32; TABLE_COLS],
    n_uni: u32,
    bi_key: Option<u64>,
}

impl Default for AtomRaw {
    fn default() -> Self {
        Self {
            acc: [0i32; TABLE_COLS],
            n_uni: 0,
            bi_key: None,
        }
    }
}

#[derive(Clone, Copy)]
struct Segment {
    atom_start: usize,
    atom_end: usize,
    state: usize,
    exact_acc: [i32; TABLE_COLS],
    exact_toks: usize,
}

/// Scratch buffers reused across atom scoring and readout to avoid per-atom
/// heap allocations.
struct ScorerScratch {
    keys: Vec<u64>,
    tok_buf: Vec<u32>,
}

impl Default for ScorerScratch {
    fn default() -> Self {
        Self {
            keys: Vec::with_capacity(128),
            tok_buf: vec![0u32; 256],
        }
    }
}

/// Compact backpointer: `jump_len == 0` means `STAY`; otherwise jump back
/// `jump_len` atoms into `prev_state`.
#[inline]
fn pack_back(prev_state: usize, jump_len: usize) -> u16 {
    ((jump_len as u16) << 8) | (prev_state as u16)
}

#[inline]
fn unpack_back(bp: u16) -> (usize, usize) {
    ((bp & 0xFF) as usize, (bp >> 8) as usize)
}

impl Detector {
    #[inline]
    fn multi_cal(&self) -> &MultiCalibration {
        self.multi_cal.get_or_init(|| MultiCalibration::build(self))
    }

    /// Segment `text` into contiguous language spans using
    /// [`MultiLangPreset::Balanced`].
    pub fn detect_spans(&self, text: &str) -> Vec<LanguageSpan> {
        self.detect_spans_with_config(text, &MultiLangConfig::default())
    }

    /// Segment `text` into contiguous language spans using a named
    /// [`MultiLangPreset`].
    pub fn detect_spans_with_preset(
        &self,
        text: &str,
        preset: MultiLangPreset,
    ) -> Vec<LanguageSpan> {
        self.detect_spans_with_config(text, &preset.config())
    }

    /// Segment `text` into contiguous language spans using an explicit
    /// [`MultiLangConfig`].
    pub fn detect_spans_with_config(
        &self,
        text: &str,
        config: &MultiLangConfig,
    ) -> Vec<LanguageSpan> {
        if text.is_empty() {
            return Vec::new();
        }
        let cal = self.multi_cal();
        let atoms = tokenize_atoms(text);
        if atoms.is_empty() {
            return vec![LanguageSpan {
                start: 0,
                end: text.len(),
                detection: None,
            }];
        }

        let mut scratch = ScorerScratch::default();
        let mut all_segments: Vec<Segment> = Vec::new();

        // Process in bounded chunks split at strong boundaries for huge docs.
        let mut chunk_start = 0usize;
        while chunk_start < atoms.len() {
            let remaining = atoms.len() - chunk_start;
            let chunk_end = if remaining <= CHUNK_TARGET_ATOMS + CHUNK_LOOKAHEAD_ATOMS {
                atoms.len()
            } else {
                let search_from = chunk_start + CHUNK_TARGET_ATOMS;
                let search_to = (search_from + CHUNK_LOOKAHEAD_ATOMS).min(atoms.len());
                // Prefer a strong boundary (newline / sentence terminator);
                // otherwise split at the end of the target window.
                let mut split = search_from;
                for (offset, atom) in atoms[search_from..search_to].iter().enumerate() {
                    if atom.boundary == Boundary::Strong {
                        split = search_from + offset;
                        break;
                    }
                }
                split
            };

            let mut segs = self.segment_atoms_chunk(
                text,
                &atoms[chunk_start..chunk_end],
                cal,
                config,
                &mut scratch,
            );
            for seg in &mut segs {
                seg.atom_start += chunk_start;
                seg.atom_end += chunk_start;
            }
            if let (Some(last), Some(first)) = (all_segments.last_mut(), segs.first())
                && last.state == first.state
            {
                last.atom_end = first.atom_end;
                for (a, b) in last.exact_acc.iter_mut().zip(&first.exact_acc) {
                    *a += *b;
                }
                last.exact_toks += first.exact_toks;
                all_segments.extend_from_slice(&segs[1..]);
            } else {
                all_segments.extend(segs);
            }
            chunk_start = chunk_end;
        }

        // Convert final segments to contiguous UTF-8 byte spans with exact
        // unweighted spellman `Detection` (zero re-featurization).
        let mut out = Vec::with_capacity(all_segments.len());
        let mut cur_byte_start = 0usize;
        for (idx, seg) in all_segments.iter().enumerate() {
            let byte_end = if idx + 1 == all_segments.len() {
                text.len()
            } else {
                let prev_end = atoms[seg.atom_end - 1].byte_end;
                let next_start = atoms[seg.atom_end].byte_start;
                choose_byte_cut(text, prev_end, next_start)
            };
            let detection = self.readout_segment(seg, cal);
            out.push(LanguageSpan {
                start: cur_byte_start,
                end: byte_end,
                detection,
            });
            cur_byte_start = byte_end;
        }
        out
    }

    fn segment_atoms_chunk(
        &self,
        text: &str,
        atoms: &[Atom],
        cal: &MultiCalibration,
        config: &MultiLangConfig,
        scratch: &mut ScorerScratch,
    ) -> Vec<Segment> {
        let m = atoms.len();
        let num_states = cal.num_states();
        let min_same = config.min_words.clamp(1, 255);
        let min_cross = config.min_words_cross_script.clamp(1, min_same);

        let soft_disc = config.soft_boundary_discount.clamp(0.0, 1.0);
        let strong_disc = config.strong_boundary_discount.clamp(0.0, 1.0);
        let switch_pen = config.switch_penalty.max(0.0);
        let cross_pen = config.cross_script_penalty.max(0.0);
        let global_word_scale = REF_WORD_KEYS * cal.global_scale;

        // Fast path: too short to hold even a 1-word punctuated prefix plus a
        // `min_cross`-word span.
        if m <= min_cross {
            let mut total = [0.0f32; MAX_STATES];
            let mut uni_buf = [0.0f32; MAX_STATES];
            let mut bi_buf = [0.0f32; MAX_STATES];
            let mut exact_acc = [0i32; TABLE_COLS];
            let mut exact_toks = 0usize;
            let mut prev_hash: Option<(Script, u64)> = None;
            for (idx, atom) in atoms.iter().enumerate() {
                let mut raw = AtomRaw::default();
                prev_hash = self.score_atom_dp(
                    text,
                    atom,
                    prev_hash,
                    cal,
                    scratch,
                    &mut uni_buf,
                    &mut bi_buf,
                    &mut raw,
                );
                for c in 0..num_states {
                    total[c] += uni_buf[c] + bi_buf[c];
                }
                for (a, &v) in exact_acc[..self.num_cols]
                    .iter_mut()
                    .zip(&raw.acc[..self.num_cols])
                {
                    *a += v;
                }
                exact_toks += raw.n_uni as usize;
                if idx > 0
                    && let Some(bi_key) = raw.bi_key
                {
                    self.accumulate_one_key_into(bi_key, &mut exact_acc);
                    exact_toks += 1;
                }
            }
            let best_c = argmax_slice(&total[..num_states]);
            return vec![Segment {
                atom_start: 0,
                atom_end: m,
                state: best_c,
                exact_acc,
                exact_toks,
            }];
        }

        // Rolling window buffers of size `min_same + 1` (zero `pref_stay`!).
        let ring_len = min_same + 1;
        let mut dp_ring = vec![[f32::NEG_INFINITY; MAX_STATES]; ring_len];
        let mut uni_ring = vec![[0.0f32; MAX_STATES]; ring_len];
        let mut bi_ring = vec![[0.0f32; MAX_STATES]; ring_len];
        let mut shift_ring = vec![0.0f32; ring_len];
        let mut raw_cache = vec![AtomRaw::default(); m];
        // Length of the initial homogeneous script run starting at atom 0.
        let first_script = atoms[0].script_class;
        let first_script_run_len = atoms
            .iter()
            .take_while(|a| a.script_class == first_script)
            .count();

        // Flat backpointer table: 2 bytes per (atom, state).
        let mut back = vec![0u16; m * num_states];
        let mut prev_hash: Option<(Script, u64)> = None;
        let mut script_run_len = 0usize;

        for (i, atom) in atoms.iter().enumerate() {
            if i > 0 && atoms[i - 1].script_class == atom.script_class {
                script_run_len += 1;
            } else {
                script_run_len = 1;
            }

            let slot = i % ring_len;
            prev_hash = self.score_atom_dp(
                text,
                atom,
                prev_hash,
                cal,
                scratch,
                &mut uni_ring[slot],
                &mut bi_ring[slot],
                &mut raw_cache[i],
            );

            let mut cur_dp = [f32::NEG_INFINITY; MAX_STATES];
            let bp_row = &mut back[i * num_states..(i + 1) * num_states];

            if i == 0 {
                cur_dp[..num_states].copy_from_slice(&uni_ring[slot][..num_states]);
            } else {
                let prev_dp = &dp_ring[(i - 1) % ring_len];
                // Candidate 0: STAY (extend previous segment by 1 atom).
                for c in 0..num_states {
                    cur_dp[c] = prev_dp[c] + uni_ring[slot][c] + bi_ring[slot][c];
                }

                // Helper to evaluate a switch transition of fixed jump length `len`.
                let eval_switch = |len: usize,
                                   cross_only: bool,
                                   cur_dp: &mut [f32; MAX_STATES],
                                   bp_row: &mut [u16]| {
                    if i + 1 < len {
                        return;
                    }
                    let seg_start = i + 1 - len;
                    if seg_start == 0 {
                        return;
                    }
                    let sw_idx = seg_start - 1;
                    let prev_script = atoms[sw_idx].script_class;
                    let cur_script = atoms[seg_start].script_class;
                    let is_clean_edge = prev_script != cur_script && script_run_len >= len;

                    // Allow a short homogeneous opening prefix (1..min_cross)
                    // to exit across a clean, punctuated cross-script boundary
                    // into a full >= min_cross span (e.g. `Он сказал: "This is..."`).
                    let is_punct_short_prefix = seg_start < min_cross
                        && is_clean_edge
                        && seg_start <= first_script_run_len
                        && atoms[seg_start].boundary >= Boundary::Soft;
                    if seg_start < min_cross && !is_punct_short_prefix {
                        return;
                    }
                    if cross_only && !is_clean_edge {
                        return;
                    }
                    // If jumping from a short initial segment (< min_same), only
                    // allow it when the prefix is homogeneous and we're exiting
                    // across a clean cross-script edge.
                    let from_short_prefix = seg_start < min_same;
                    if from_short_prefix && (!is_clean_edge || seg_start > first_script_run_len) {
                        return;
                    }

                    // Shift adjustment: S[i - 1] - S[sw_idx] = sum shift[sw_idx+1 ..= i-1].
                    let mut shift_adj = 0.0f32;
                    for k in (sw_idx + 1)..i {
                        shift_adj += shift_ring[k % ring_len];
                    }

                    // Exact segment score over `[seg_start..=i]` excluding `bi[seg_start]`.
                    let mut seg_scores = [0.0f32; MAX_STATES];
                    let start_slot = seg_start % ring_len;
                    seg_scores[..num_states].copy_from_slice(&uni_ring[start_slot][..num_states]);
                    for k in (seg_start + 1)..=i {
                        let ks = k % ring_len;
                        for c in 0..num_states {
                            seg_scores[c] += uni_ring[ks][c] + bi_ring[ks][c];
                        }
                    }

                    let sw_dp = &dp_ring[sw_idx % ring_len];
                    let (b1c, b1v, b2c, b2v) = if from_short_prefix {
                        top2_matching(&sw_dp[..num_states], cal, first_script)
                    } else {
                        top2_slice(&sw_dp[..num_states])
                    };
                    if !b1v.is_finite() {
                        return;
                    }

                    let b_mult = match atoms[seg_start].boundary {
                        Boundary::Strong => strong_disc,
                        Boundary::Soft => soft_disc,
                        Boundary::None => 1.0,
                    };
                    let lam_same = switch_pen * cal.within_word_scale(cur_script) * b_mult;
                    let lam_cross = cross_pen * global_word_scale * b_mult.min(0.85);

                    for c in 0..num_states {
                        let matches_cur = cal.state_matches_script(c, cur_script);
                        if cross_only && !matches_cur {
                            continue;
                        }
                        let (other_c, other_v) = if c == b1c { (b2c, b2v) } else { (b1c, b1v) };
                        if !other_v.is_finite() {
                            continue;
                        }
                        let lam = if is_clean_edge && matches_cur {
                            lam_cross
                        } else {
                            lam_same
                        };
                        let cand = other_v - shift_adj - lam + seg_scores[c];
                        if cand > cur_dp[c] {
                            cur_dp[c] = cand;
                            bp_row[c] = pack_back(other_c, len);
                        }
                    }
                };

                eval_switch(min_same, false, &mut cur_dp, bp_row);
                if min_cross < min_same {
                    eval_switch(min_cross, true, &mut cur_dp, bp_row);
                }
            }

            // Per-step max normalization keeps DP scores <= 0 (zero f32 drift).
            let mut step_max = f32::NEG_INFINITY;
            for &v in &cur_dp[..num_states] {
                if v > step_max {
                    step_max = v;
                }
            }
            if step_max.is_finite() {
                for v in &mut cur_dp[..num_states] {
                    *v -= step_max;
                }
                shift_ring[slot] = step_max;
            } else {
                shift_ring[slot] = 0.0;
            }
            dp_ring[slot] = cur_dp;
        }

        // Recover segments from backpointers.
        let last_dp = &dp_ring[(m - 1) % ring_len];
        let mut c = argmax_slice(&last_dp[..num_states]);
        let mut segs = Vec::new();
        let mut seg_end = m;
        let mut i = m - 1;
        loop {
            let (prev_c, jump_len) = unpack_back(back[i * num_states + c]);
            if jump_len == 0 {
                if i == 0 {
                    segs.push(Segment {
                        atom_start: 0,
                        atom_end: seg_end,
                        state: c,
                        exact_acc: [0; TABLE_COLS],
                        exact_toks: 0,
                    });
                    break;
                }
                i -= 1;
            } else {
                let seg_start = i + 1 - jump_len;
                segs.push(Segment {
                    atom_start: seg_start,
                    atom_end: seg_end,
                    state: c,
                    exact_acc: [0; TABLE_COLS],
                    exact_toks: 0,
                });
                seg_end = seg_start;
                i = seg_start - 1;
                c = prev_c;
            }
        }
        segs.reverse();

        if config.verify_same_script && segs.len() > 1 {
            self.verify_same_script_segments(atoms, &raw_cache, &mut segs, cal);
        }

        // Populate exact unweighted sums from cached per-atom stats.
        for seg in &mut segs {
            if matches!(cal.states[seg.state], StateSpec::Trained { .. }) {
                let (acc, toks) =
                    self.accumulate_span_cached(&raw_cache[seg.atom_start..seg.atom_end]);
                seg.exact_acc = acc;
                seg.exact_toks = toks;
            }
        }

        segs
    }

    /// Stage-2 verification: reject candidate same-script spans that fail exact
    /// unweighted pairwise preference or word-level majority consensus.
    fn verify_same_script_segments(
        &self,
        atoms: &[Atom],
        raw_cache: &[AtomRaw],
        segs: &mut Vec<Segment>,
        cal: &MultiCalibration,
    ) {
        // Pairwise probability floor P(B | B vs A) = sigmoid(logit_B - logit_A).
        // Using pairwise odds rather than full-group softmax avoids rejecting
        // genuine English spans whose probability mass spreads slightly across
        // cognate Latin languages while still beating the host language decisively.
        const MIN_PAIR_LOGIT_MARGIN: f32 = 0.50; // ~62.2% pairwise odds

        loop {
            let mut merged_any = false;
            let len = segs.len();
            if len <= 1 {
                break;
            }

            for k in 0..len {
                let seg_b = segs[k];
                let StateSpec::Trained {
                    script: script_b,
                    col: col_b,
                    ..
                } = cal.states[seg_b.state]
                else {
                    continue;
                };
                let b_len = seg_b.atom_end - seg_b.atom_start;

                let left_same = if k > 0 {
                    cal.states[segs[k - 1].state]
                        .is_trained_script(script_b)
                        .map(|col| (k - 1, col, segs[k - 1].atom_end - segs[k - 1].atom_start))
                } else {
                    None
                };
                let right_same = if k + 1 < len {
                    cal.states[segs[k + 1].state]
                        .is_trained_script(script_b)
                        .map(|col| (k + 1, col, segs[k + 1].atom_end - segs[k + 1].atom_start))
                } else {
                    None
                };

                // Choose the neighbor to test against (only verify shorter
                // embedded or short-edge spans; never collapse long A -> B switches).
                let neighbor = match (left_same, right_same) {
                    (Some((li, lcol, llen)), Some((ri, rcol, rlen))) => {
                        if b_len <= llen && b_len <= rlen {
                            if llen >= rlen {
                                Some((li, lcol))
                            } else {
                                Some((ri, rcol))
                            }
                        } else {
                            None
                        }
                    }
                    (Some((li, lcol, llen)), None) if b_len < 12 && b_len < llen => {
                        Some((li, lcol))
                    }
                    (None, Some((ri, rcol, rlen))) if b_len < 12 && b_len < rlen => {
                        Some((ri, rcol))
                    }
                    _ => None,
                };
                let Some((nb_idx, col_a)) = neighbor else {
                    continue;
                };

                let col_b = col_b as usize;
                let col_a = col_a as usize;
                let span_atoms = &atoms[seg_b.atom_start..seg_b.atom_end];
                let span_raw = &raw_cache[seg_b.atom_start..seg_b.atom_end];

                let (exact_acc, exact_toks) = self.accumulate_span_cached(span_raw);
                if exact_toks == 0 {
                    segs[k].state = segs[nb_idx].state;
                    merged_any = true;
                    break;
                }
                let inv = 1.0 / exact_toks as f32;
                let logit_b = exact_acc[col_b] as f32 * self.scales[col_b] * inv + self.bias[col_b];
                let logit_a = exact_acc[col_a] as f32 * self.scales[col_a] * inv + self.bias[col_a];

                // Count individual atoms favoring B over A using cached stats.
                let mut trained_atoms = 0usize;
                let mut favor_b = 0usize;
                for (atom, raw) in span_atoms.iter().zip(span_raw) {
                    if let AtomKind::Trained(s) = atom.kind
                        && s == script_b
                    {
                        trained_atoms += 1;
                        if raw.n_uni == 0 {
                            continue;
                        }
                        let inv_w = 1.0 / raw.n_uni as f32;
                        let lb =
                            raw.acc[col_b] as f32 * self.scales[col_b] * inv_w + self.bias[col_b];
                        let la =
                            raw.acc[col_a] as f32 * self.scales[col_a] * inv_w + self.bias[col_a];
                        if lb > la {
                            favor_b += 1;
                        }
                    }
                }

                let fails_consensus =
                    trained_atoms >= 2 && (favor_b < 2 || favor_b * 2 < trained_atoms);
                let fails_exact = (logit_b - logit_a) < MIN_PAIR_LOGIT_MARGIN;
                if fails_consensus || fails_exact {
                    segs[k].state = segs[nb_idx].state;
                    merged_any = true;
                    break;
                }
            }

            if !merged_any {
                break;
            }
            // Coalesce adjacent segments with identical state.
            let mut coalesced: Vec<Segment> = Vec::with_capacity(segs.len());
            for seg in segs.drain(..) {
                if let Some(last) = coalesced.last_mut()
                    && last.state == seg.state
                {
                    last.atom_end = seg.atom_end;
                } else {
                    coalesced.push(seg);
                }
            }
            *segs = coalesced;
        }
    }

    /// Score one atom directly into `uni_out` / `bi_out` (and cache exact raw
    /// unigram counts + optional bigram key into `raw_out`) using concave
    /// length weighting `sqrt(n_uni * 25)`.
    #[allow(clippy::too_many_arguments)]
    fn score_atom_dp(
        &self,
        text: &str,
        atom: &Atom,
        prev_hash: Option<(Script, u64)>,
        cal: &MultiCalibration,
        scratch: &mut ScorerScratch,
        uni_out: &mut [f32; MAX_STATES],
        bi_out: &mut [f32; MAX_STATES],
        raw_out: &mut AtomRaw,
    ) -> Option<(Script, u64)> {
        let num_states = cal.num_states();
        uni_out[..num_states].fill(0.0);
        bi_out[..num_states].fill(0.0);
        raw_out.n_uni = 0;
        raw_out.bi_key = None;

        match atom.kind {
            AtomKind::Trained(script) => {
                let slice = &text[atom.byte_start..atom.byte_end];
                scratch.keys.clear();
                let h = push_word_unigram_keys(slice, &self.features, &mut scratch.keys);
                let n_uni = scratch.keys.len();
                let mut acc = [0i32; TABLE_COLS];
                self.accumulate_keys_into(&scratch.keys, &mut scratch.tok_buf, &mut acc);
                raw_out.acc = acc;
                raw_out.n_uni = n_uni as u32;

                let inv = if n_uni > 0 { 1.0 / n_uni as f32 } else { 0.0 };
                let w_eff = (n_uni as f32 * REF_WORD_KEYS).sqrt();
                let mut col_logits = [0.0f32; TABLE_COLS];
                for c in 0..self.num_cols {
                    col_logits[c] = (acc[c] as f32 * self.scales[c] * inv + self.bias[c]) * w_eff;
                }
                fill_trained_emissions(cal, script, &col_logits, &mut uni_out[..num_states]);

                // Word bigram with previous trained atom of the same script.
                if !atom.bigram_break
                    && let Some((prev_script, prev_h)) = prev_hash
                    && prev_script == script
                {
                    let bi_key = word_bigram_key(prev_h, h);
                    raw_out.bi_key = Some(bi_key);
                    let mut bi_acc = [0i32; TABLE_COLS];
                    self.accumulate_one_key_into(bi_key, &mut bi_acc);
                    let bi_w = (w_eff * inv).min(1.0);
                    let mut bi_logits = [0.0f32; TABLE_COLS];
                    for c in 0..self.num_cols {
                        bi_logits[c] = (bi_acc[c] as f32 * self.scales[c] + self.bias[c]) * bi_w;
                    }
                    fill_trained_emissions(cal, script, &bi_logits, &mut bi_out[..num_states]);
                }

                Some((script, h))
            }
            AtomKind::Cjk { n_han, n_kana } => {
                let char_w = 18.0 * cal.global_scale;
                let han_eps = 0.25 * char_w;
                if let Some(cmn) = cal.cmn_state {
                    uni_out[cmn] = n_han as f32 * char_w;
                }
                if let Some(jpn) = cal.jpn_state {
                    uni_out[jpn] = n_han as f32 * (char_w - han_eps) + n_kana as f32 * char_w;
                }
                None
            }
            AtomKind::DirectAlpha { script, n_chars } => {
                let mult = match script {
                    Script::Hangul => 14.0,
                    Script::Thai => 9.0,
                    _ => 7.0,
                };
                if let Some(st) = cal.direct_state_by_script[script_slot(script)] {
                    uni_out[st] = n_chars as f32 * mult * cal.global_scale;
                }
                None
            }
            AtomKind::Unsupported { n_chars } => {
                uni_out[cal.und_state] = n_chars as f32 * 7.0 * cal.global_scale;
                None
            }
        }
    }

    #[inline]
    fn accumulate_keys_into(&self, keys: &[u64], tok_buf: &mut [u32], acc: &mut [i32; TABLE_COLS]) {
        if self.hasher.id == HashId::Fmix32 {
            simd::fmix32_accumulate_into(
                self.level,
                &self.table,
                keys,
                self.hasher.seed,
                self.log2_d,
                tok_buf,
                acc,
            );
        } else {
            for chunk in keys.chunks(tok_buf.len()) {
                let n = chunk.len();
                self.hasher
                    .packed_tokens(chunk, self.log2_d, &mut tok_buf[..n], self.level);
                simd::accumulate_tokens_into(self.level, &self.table, &tok_buf[..n], acc);
            }
        }
    }

    #[inline]
    fn accumulate_one_key_into(&self, key: u64, acc: &mut [i32; TABLE_COLS]) {
        let (bucket, neg) = self.hasher.bucket(key, self.log2_d);
        let row = &self.table[bucket as usize].0;
        let sign = if neg { -1 } else { 1 };
        for (a, &v) in acc[..self.num_cols].iter_mut().zip(&row[..self.num_cols]) {
            *a += sign * i32::from(v);
        }
    }

    /// Exact unweighted token accumulation over cached per-atom stats (dropping
    /// any cross-boundary bigram at `span_raw[0]`).
    fn accumulate_span_cached(&self, span_raw: &[AtomRaw]) -> ([i32; TABLE_COLS], usize) {
        let mut acc = [0i32; TABLE_COLS];
        let mut total_toks = 0usize;
        for (idx, raw) in span_raw.iter().enumerate() {
            if raw.n_uni == 0 {
                continue;
            }
            for (a, &v) in acc[..self.num_cols]
                .iter_mut()
                .zip(&raw.acc[..self.num_cols])
            {
                *a += v;
            }
            total_toks += raw.n_uni as usize;
            if idx > 0
                && let Some(bi_key) = raw.bi_key
            {
                self.accumulate_one_key_into(bi_key, &mut acc);
                total_toks += 1;
            }
        }
        (acc, total_toks)
    }

    /// Exact per-span `Option<Detection>` from pre-accumulated unweighted sums.
    fn readout_segment(&self, seg: &Segment, cal: &MultiCalibration) -> Option<Detection> {
        match cal.states[seg.state] {
            StateSpec::Und => None,
            StateSpec::Direct { lang, script } => Some(Detection {
                lang,
                script,
                confidence: 1.0,
                is_uncertain: false,
            }),
            StateSpec::Trained { lang, script, col } => {
                if seg.exact_toks == 0 {
                    return Some(Detection {
                        lang,
                        script,
                        confidence: 0.0,
                        is_uncertain: true,
                    });
                }
                let confidence =
                    column_softmax_prob(self, &seg.exact_acc, seg.exact_toks, col as usize);
                Some(Detection {
                    lang,
                    script,
                    confidence,
                    is_uncertain: confidence < self.theta,
                })
            }
        }
    }
}

/// Fill `out` (`[0..num_states]`) from per-column trained emissions:
/// - states matching `atom_script` get their exact column score;
/// - opposite-script trained states get their exact column score (keeping
///   genuine cross-script negative weights);
/// - direct-script and `und` states get the **median** of the opposite trained
///   script's scores so a single extreme outlier column cannot distort margins.
fn fill_trained_emissions(
    cal: &MultiCalibration,
    atom_script: Script,
    col_scores: &[f32; TABLE_COLS],
    out: &mut [f32],
) {
    let mut opp_buf = [0.0f32; TABLE_COLS];
    let opp_cols = if atom_script == Script::Cyrillic {
        &cal.latn_cols
    } else {
        &cal.cyrl_cols
    };
    let mut opp_len = 0usize;
    for &c in opp_cols {
        opp_buf[opp_len] = col_scores[c];
        opp_len += 1;
    }
    let opp_floor = if opp_len > 0 {
        median_in_place(&mut opp_buf[..opp_len])
    } else {
        let mut all_buf = [0.0f32; TABLE_COLS];
        let mut n = 0usize;
        for &c in cal.cyrl_cols.iter().chain(cal.latn_cols.iter()) {
            all_buf[n] = col_scores[c];
            n += 1;
        }
        median_in_place(&mut all_buf[..n])
    };

    for (dst, &spec) in out.iter_mut().zip(&cal.states) {
        *dst = match spec {
            StateSpec::Trained { script, col, .. } if script == atom_script => {
                col_scores[col as usize]
            }
            StateSpec::Trained { .. } | StateSpec::Direct { .. } | StateSpec::Und => opp_floor,
        };
    }
}

fn column_softmax_prob(
    detector: &Detector,
    acc: &[i32; TABLE_COLS],
    count: usize,
    target_col: usize,
) -> f32 {
    let inv = 1.0 / count as f32;
    let mut logits = [0.0f32; TABLE_COLS];
    let mut max_l = f32::NEG_INFINITY;
    for (c, dst) in logits[..detector.num_cols].iter_mut().enumerate() {
        let v = acc[c] as f32 * detector.scales[c] * inv + detector.bias[c];
        *dst = v;
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum = 0.0f32;
    let mut target_e = 0.0f32;
    for (c, &l) in logits[..detector.num_cols].iter().enumerate() {
        let e = (l - max_l).exp();
        sum += e;
        if c == target_col {
            target_e = e;
        }
    }
    target_e / sum
}

#[inline]
fn argmax_slice(scores: &[f32]) -> usize {
    let mut best_c = 0usize;
    let mut best_v = scores[0];
    for (c, &v) in scores.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_c = c;
        }
    }
    best_c
}

#[inline]
fn top2_slice(scores: &[f32]) -> (usize, f32, usize, f32) {
    let (mut c1, mut v1, mut c2, mut v2) = if scores[0] >= scores[1] {
        (0, scores[0], 1, scores[1])
    } else {
        (1, scores[1], 0, scores[0])
    };
    for (c, &v) in scores.iter().enumerate().skip(2) {
        if v > v1 {
            c2 = c1;
            v2 = v1;
            c1 = c;
            v1 = v;
        } else if v > v2 {
            c2 = c;
            v2 = v;
        }
    }
    (c1, v1, c2, v2)
}

#[inline]
fn top2_matching(
    scores: &[f32],
    cal: &MultiCalibration,
    bucket: CharBucket,
) -> (usize, f32, usize, f32) {
    let mut c1 = 0usize;
    let mut v1 = f32::NEG_INFINITY;
    let mut c2 = 0usize;
    let mut v2 = f32::NEG_INFINITY;
    for (c, &v) in scores.iter().enumerate() {
        if !cal.state_matches_script(c, bucket) {
            continue;
        }
        if v > v1 {
            c2 = c1;
            v2 = v1;
            c1 = c;
            v1 = v;
        } else if v > v2 {
            c2 = c;
            v2 = v;
        }
    }
    (c1, v1, c2, v2)
}

/// Detect neutral code or filesystem paths so tokens like
/// `/usr/local/bin/python`, `crates/foo/src/lib.rs`, or `std::io::Error`
/// don't split into fake Latin words while preserving prose pairs like
/// `"yes/no"` or `"Привет/Hello"`.
fn is_neutral_code_path(s: &str) -> bool {
    if !s.is_ascii() {
        return false;
    }
    let trimmed = s.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ',' | ';' | '`'
        )
    });
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains("::") {
        return true;
    }
    let is_path_chars = trimmed.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'/' | b'\\' | b'.' | b'_' | b'-' | b'+' | b':')
    });
    if !is_path_chars {
        return false;
    }
    if trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with("~/")
    {
        return trimmed.len() >= 2;
    }
    if trimmed.contains('\\') {
        return true;
    }
    let slash_count = trimmed.bytes().filter(|&b| b == b'/').count();
    if slash_count >= 2 {
        return true;
    }
    if slash_count == 1
        && let Some((dir, file)) = trimmed.split_once('/')
        && !dir.is_empty()
        && let Some((_, ext)) = file.rsplit_once('.')
    {
        return !ext.is_empty() && ext.len() <= 8 && ext.bytes().all(|b| b.is_ascii_alphanumeric());
    }
    false
}

#[inline]
fn is_sentence_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？' | '؟' | '।')
}

#[inline]
fn is_hard_delimiter(c: char) -> bool {
    matches!(
        c,
        '"' | '«'
            | '»'
            | '“'
            | '”'
            | '„'
            | '‟'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '/'
            | '—'
            | '–'
            | ':'
            | ';'
            | '。'
            | '！'
            | '？'
            | '、'
            | '，'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '《'
            | '》'
    )
}

#[inline]
fn is_opener(c: char) -> bool {
    matches!(
        c,
        '«' | '“' | '„' | '(' | '[' | '{' | '「' | '『' | '（' | '《'
    )
}

#[inline]
fn is_closer(c: char) -> bool {
    matches!(
        c,
        '»' | '”' | '"' | '\'' | ')' | ']' | '}' | '」' | '』' | '）' | '》'
    )
}

fn boundary_of_non_alpha(s: &str) -> Boundary {
    let mut b = Boundary::None;
    for c in s.chars() {
        if c == '\n' || is_sentence_terminator(c) {
            return Boundary::Strong;
        }
        if is_hard_delimiter(c) {
            b = b.max(Boundary::Soft);
        }
    }
    b
}

/// Tokenize `text` into evidential word / CJK / Thai atoms carrying exact
/// UTF-8 byte offsets and preceding structural boundary strength.
fn tokenize_atoms(text: &str) -> Vec<Atom> {
    let mut atoms = Vec::with_capacity(text.len() / 6 + 4);
    let mut pending_boundary = Boundary::None;
    let mut pending_bigram_break = true;

    let mut pos = 0usize;
    while pos < text.len() {
        while pos < text.len() {
            let c = text[pos..].chars().next().unwrap();
            if !c.is_whitespace() {
                break;
            }
            if c == '\n' {
                pending_boundary = Boundary::Strong;
            }
            pos += c.len_utf8();
        }
        if pos >= text.len() {
            break;
        }

        let tok_start = pos;
        while pos < text.len() {
            let c = text[pos..].chars().next().unwrap();
            if c.is_whitespace() {
                break;
            }
            pos += c.len_utf8();
        }
        let raw = &text[tok_start..pos];

        let (inner_offset, inner) = match raw.strip_prefix('#') {
            Some(rest) => (tok_start + 1, rest),
            None => (tok_start, raw),
        };
        if inner.is_empty() {
            continue;
        }

        if is_neutral_code_path(inner) {
            pending_boundary = pending_boundary.max(boundary_of_non_alpha(inner));
            pending_bigram_break = true;
            continue;
        }

        match classify_word(inner) {
            WordClass::Url | WordClass::Email | WordClass::Mention => {
                pending_boundary = pending_boundary.max(boundary_of_non_alpha(inner));
                pending_bigram_break = true;
                continue;
            }
            WordClass::Num => {
                let core = inner.trim_end_matches(|c: char| !c.is_alphabetic());
                let trail = &inner[core.len()..];
                let is_footnote_word = !core.is_empty()
                    && !core.bytes().any(|b| b.is_ascii_digit())
                    && trail.chars().next().is_some_and(|c| !c.is_ascii_digit());
                if !is_footnote_word {
                    pending_boundary = pending_boundary.max(boundary_of_non_alpha(inner));
                    pending_bigram_break = true;
                    continue;
                }
            }
            WordClass::Word => {}
        }

        let mut sub_start = 0usize;
        for (rel, c) in inner.char_indices() {
            if is_hard_delimiter(c) {
                if rel > sub_start {
                    emit_subtoken(
                        inner_offset + sub_start,
                        &inner[sub_start..rel],
                        &mut atoms,
                        &mut pending_boundary,
                        &mut pending_bigram_break,
                    );
                }
                let delim_b = if is_sentence_terminator(c) {
                    Boundary::Strong
                } else {
                    Boundary::Soft
                };
                pending_boundary = pending_boundary.max(delim_b);
                pending_bigram_break = true;
                sub_start = rel + c.len_utf8();
            }
        }
        if sub_start < inner.len() {
            emit_subtoken(
                inner_offset + sub_start,
                &inner[sub_start..],
                &mut atoms,
                &mut pending_boundary,
                &mut pending_bigram_break,
            );
        }
    }
    atoms
}

fn emit_subtoken(
    base_offset: usize,
    sub: &str,
    atoms: &mut Vec<Atom>,
    pending_boundary: &mut Boundary,
    pending_bigram_break: &mut bool,
) {
    let Some((a_start, _)) = sub.char_indices().find(|&(_, c)| c.is_alphabetic()) else {
        *pending_boundary = (*pending_boundary).max(boundary_of_non_alpha(sub));
        return;
    };
    let (last_idx, last_c) = sub
        .char_indices()
        .rev()
        .find(|&(_, c)| c.is_alphabetic())
        .unwrap();
    let a_end = last_idx + last_c.len_utf8();

    if a_start > 0 {
        *pending_boundary = (*pending_boundary).max(boundary_of_non_alpha(&sub[..a_start]));
    }

    let core = &sub[a_start..a_end];
    let mut runs: Vec<(usize, usize, CharBucket, usize)> = Vec::new();
    let mut run_start = 0usize;
    let mut run_end = 0usize;
    let mut run_chars = 0usize;
    let mut cur_bucket: Option<CharBucket> = None;

    for (rel, c) in core.char_indices() {
        let Some(b) = char_bucket(c) else {
            continue;
        };
        match cur_bucket {
            None => {
                cur_bucket = Some(b);
                run_start = rel;
                run_end = rel + c.len_utf8();
                run_chars = 1;
            }
            Some(prev_b) if prev_b == b => {
                run_end = rel + c.len_utf8();
                run_chars += 1;
            }
            Some(prev_b) => {
                runs.push((run_start, run_end, prev_b, run_chars));
                cur_bucket = Some(b);
                run_start = rel;
                run_end = rel + c.len_utf8();
                run_chars = 1;
            }
        }
    }
    if let Some(b) = cur_bucket {
        runs.push((run_start, run_end, b, run_chars));
    }

    // Keep Cyrillic words containing embedded Latin-range letters/homoglyphs
    // intact (e.g. Chuvash `ă`/`ĕ`/`ç`/`ÿ`, Ossetian `æ`, Belarusian `i`):
    // if a word has only Cyrillic + short (<=2 char) Latin runs, collapse when
    // either Cyrillic outnumbers Latin or all Latin letters are classic
    // Cyrillic-orthography diacritics/homoglyphs.
    let collapse_cyr_homoglyph = runs.len() > 1
        && runs
            .iter()
            .all(|&(_, _, b, n)| b == CharBucket::Cyrillic || (b == CharBucket::Latin && n <= 2))
        && {
            let cyr: usize = runs
                .iter()
                .filter(|&&(_, _, b, _)| b == CharBucket::Cyrillic)
                .map(|&(_, _, _, n)| n)
                .sum();
            let lat: usize = runs
                .iter()
                .filter(|&&(_, _, b, _)| b == CharBucket::Latin)
                .map(|&(_, _, _, n)| n)
                .sum();
            let all_cyr_compat_lat = runs
                .iter()
                .filter(|&&(_, _, b, _)| b == CharBucket::Latin)
                .all(|&(rs, re, _, _)| {
                    core[rs..re].chars().all(|c| {
                        matches!(
                            c,
                            'ă' | 'Ă'
                                | 'ĕ'
                                | 'Ĕ'
                                | 'ç'
                                | 'Ç'
                                | 'ÿ'
                                | 'Ÿ'
                                | 'æ'
                                | 'Æ'
                                | 'i'
                                | 'I'
                                | 'a'
                                | 'A'
                                | 'e'
                                | 'E'
                                | 'o'
                                | 'O'
                                | 'c'
                                | 'C'
                                | 'p'
                                | 'P'
                                | 'x'
                                | 'X'
                                | 'y'
                                | 'Y'
                        )
                    })
                });
            let all_non_ascii_cyr_diacritic = runs
                .iter()
                .filter(|&&(_, _, b, _)| b == CharBucket::Latin)
                .all(|&(rs, re, _, _)| {
                    core[rs..re].chars().all(|c| {
                        matches!(c, 'ă' | 'Ă' | 'ĕ' | 'Ĕ' | 'ç' | 'Ç' | 'ÿ' | 'Ÿ' | 'æ' | 'Æ')
                    })
                });
            cyr > lat
                || (cyr >= 2 && all_cyr_compat_lat)
                || (cyr >= 1 && all_non_ascii_cyr_diacritic)
        };

    if collapse_cyr_homoglyph {
        push_script_run(
            base_offset + a_start,
            core,
            CharBucket::Cyrillic,
            atoms,
            pending_boundary,
            pending_bigram_break,
        );
    } else {
        for (idx, &(rs, re, b, _)) in runs.iter().enumerate() {
            if idx > 0 {
                *pending_boundary = (*pending_boundary).max(Boundary::Soft);
                *pending_bigram_break = true;
            }
            push_script_run(
                base_offset + a_start + rs,
                &core[rs..re],
                b,
                atoms,
                pending_boundary,
                pending_bigram_break,
            );
        }
    }

    if a_end < sub.len() {
        let tb = boundary_of_non_alpha(&sub[a_end..]);
        if tb > Boundary::None {
            *pending_boundary = (*pending_boundary).max(tb);
            if tb == Boundary::Strong {
                *pending_bigram_break = true;
            }
        }
    }
}

struct AtomEmitter<'a> {
    atoms: &'a mut Vec<Atom>,
    pending_boundary: &'a mut Boundary,
    pending_bigram_break: &'a mut bool,
}

fn push_chunked_alpha(
    byte_offset: usize,
    run: &str,
    bucket: CharBucket,
    script: Script,
    chunk_size: usize,
    emitter: &mut AtomEmitter<'_>,
) {
    let char_offsets: Vec<(usize, char)> = run.char_indices().collect();
    let n = char_offsets.len();
    let mut idx = 0usize;
    while idx < n {
        let remaining = n - idx;
        let step = if remaining <= chunk_size + chunk_size / 2 {
            remaining
        } else {
            chunk_size
        };
        let s = char_offsets[idx].0;
        let e = if idx + step < n {
            char_offsets[idx + step].0
        } else {
            run.len()
        };
        let n_chars = char_offsets[idx..idx + step]
            .iter()
            .filter(|&&(_, c)| c.is_alphabetic())
            .count()
            .min(u16::MAX as usize) as u16;
        emitter.atoms.push(Atom {
            byte_start: byte_offset + s,
            byte_end: byte_offset + e,
            kind: AtomKind::DirectAlpha { script, n_chars },
            script_class: bucket,
            boundary: *emitter.pending_boundary,
            bigram_break: true,
        });
        *emitter.pending_boundary = Boundary::None;
        *emitter.pending_bigram_break = true;
        idx += step;
    }
}

fn push_script_run(
    byte_offset: usize,
    run: &str,
    bucket: CharBucket,
    atoms: &mut Vec<Atom>,
    pending_boundary: &mut Boundary,
    pending_bigram_break: &mut bool,
) {
    match bucket {
        CharBucket::Latin => {
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::Trained(Script::Latin),
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: *pending_bigram_break,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = false;
        }
        CharBucket::Cyrillic => {
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::Trained(Script::Cyrillic),
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: *pending_bigram_break,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = false;
        }
        CharBucket::Cjk => {
            let char_offsets: Vec<(usize, char)> = run.char_indices().collect();
            let n = char_offsets.len();
            let mut idx = 0usize;
            while idx < n {
                let remaining = n - idx;
                let step = if remaining == 3 { 3 } else { remaining.min(2) };
                let s = char_offsets[idx].0;
                let e = if idx + step < n {
                    char_offsets[idx + step].0
                } else {
                    run.len()
                };
                let mut n_han = 0u16;
                let mut n_kana = 0u16;
                for &(_, c) in &char_offsets[idx..idx + step] {
                    match char_script(c) {
                        Some(Script::Kana) => n_kana += 1,
                        Some(Script::Han) => n_han += 1,
                        _ => {}
                    }
                }
                atoms.push(Atom {
                    byte_start: byte_offset + s,
                    byte_end: byte_offset + e,
                    kind: AtomKind::Cjk { n_han, n_kana },
                    script_class: CharBucket::Cjk,
                    boundary: *pending_boundary,
                    bigram_break: true,
                });
                *pending_boundary = Boundary::None;
                *pending_bigram_break = true;
                idx += step;
            }
        }
        CharBucket::Thai => {
            let mut emitter = AtomEmitter {
                atoms,
                pending_boundary,
                pending_bigram_break,
            };
            push_chunked_alpha(byte_offset, run, bucket, Script::Thai, 4, &mut emitter);
        }
        CharBucket::Hangul => {
            if run.chars().count() > 10 {
                let mut emitter = AtomEmitter {
                    atoms,
                    pending_boundary,
                    pending_bigram_break,
                };
                push_chunked_alpha(byte_offset, run, bucket, Script::Hangul, 4, &mut emitter);
            } else {
                let n_chars = run
                    .chars()
                    .filter(|c| c.is_alphabetic())
                    .count()
                    .min(u16::MAX as usize) as u16;
                atoms.push(Atom {
                    byte_start: byte_offset,
                    byte_end: byte_offset + run.len(),
                    kind: AtomKind::DirectAlpha {
                        script: Script::Hangul,
                        n_chars,
                    },
                    script_class: bucket,
                    boundary: *pending_boundary,
                    bigram_break: true,
                });
                *pending_boundary = Boundary::None;
                *pending_bigram_break = true;
            }
        }
        CharBucket::Devanagari
        | CharBucket::Arabic
        | CharBucket::Armenian
        | CharBucket::Georgian
        | CharBucket::Greek
        | CharBucket::Hebrew => {
            let script = match bucket {
                CharBucket::Devanagari => Script::Devanagari,
                CharBucket::Arabic => Script::Arabic,
                CharBucket::Armenian => Script::Armenian,
                CharBucket::Georgian => Script::Georgian,
                CharBucket::Greek => Script::Greek,
                CharBucket::Hebrew => Script::Hebrew,
                _ => unreachable!(),
            };
            let n_chars = run
                .chars()
                .filter(|c| c.is_alphabetic())
                .count()
                .min(u16::MAX as usize) as u16;
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::DirectAlpha { script, n_chars },
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: true,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = true;
        }
        CharBucket::OtherAlpha => {
            let n_chars = run
                .chars()
                .filter(|c| c.is_alphabetic())
                .count()
                .min(u16::MAX as usize) as u16;
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::Unsupported { n_chars },
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: true,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = true;
        }
    }
}

fn choose_byte_cut(text: &str, prev_end: usize, next_start: usize) -> usize {
    if prev_end >= next_start {
        return prev_end;
    }
    let gap = &text[prev_end..next_start];

    if let Some(nl) = gap.rfind('\n') {
        return prev_end + nl + 1;
    }

    let mut opener_cut = None;
    for (rel, c) in gap.char_indices().rev() {
        if is_opener(c)
            || (c == '"'
                && (rel == 0 || gap[..rel].ends_with(|p: char| p.is_whitespace() || p == ':')))
        {
            opener_cut = Some(prev_end + rel);
        } else {
            break;
        }
    }
    if let Some(cut) = opener_cut {
        return cut;
    }

    let mut cut = prev_end;
    let mut saw_punct = false;
    for (rel, c) in gap.char_indices() {
        if is_sentence_terminator(c) || is_closer(c) || (c == ',' && !saw_punct) {
            cut = prev_end + rel + c.len_utf8();
            saw_punct = true;
        } else if saw_punct && c.is_ascii_digit() {
            cut = prev_end + rel + c.len_utf8();
        } else if c.is_whitespace() {
            if cut == prev_end {
                cut = prev_end + rel + c.len_utf8();
            } else {
                break;
            }
        } else {
            break;
        }
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::test_support;

    fn load_test_detector() -> Detector {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        Detector::load(tmp.path()).unwrap()
    }

    struct SyntheticDp<'a> {
        uni: &'a [[f32; MAX_STATES]],
        bi: &'a [[f32; MAX_STATES]],
        scripts: &'a [CharBucket],
        cal: &'a MultiCalibration,
        min_same: usize,
        min_cross: usize,
        lam_same_at: &'a [f32],
        lam_cross_at: &'a [f32],
    }

    /// Exact `f64` brute-force `O(M^2 * S)` solver matching the two-duration
    /// DP contract (`min_cross <= min_same`) with clean-edge script checks.
    fn brute_force_two_duration(input: &SyntheticDp<'_>) -> (f64, Vec<(usize, usize, usize)>) {
        let SyntheticDp {
            uni,
            bi,
            scripts,
            cal,
            min_same,
            min_cross,
            lam_same_at,
            lam_cross_at,
        } = *input;
        let m = uni.len();
        let ns = cal.num_states();

        let span_score = |s: usize, e: usize, c: usize| -> f64 {
            let mut sum = f64::from(uni[s][c]);
            for k in (s + 1)..e {
                sum += f64::from(uni[k][c]) + f64::from(bi[k][c]);
            }
            sum
        };

        let is_window_homo = |s: usize, e: usize| -> bool {
            let b = scripts[s];
            scripts[s..e].iter().all(|&x| x == b)
        };

        let mut dp = vec![[f64::NEG_INFINITY; MAX_STATES]; m + 1];
        let mut back = vec![[(0usize, 0usize); MAX_STATES]; m + 1];
        let first_script = scripts[0];

        // Single-segment initializations: length >= min_same always valid;
        // length in min_cross..min_same valid only as homogeneous cross-exit source.
        for e in min_cross..=m {
            for c in 0..ns {
                if e >= min_same
                    || (is_window_homo(0, e) && cal.state_matches_script(c, first_script))
                {
                    dp[e][c] = span_score(0, e, c);
                    back[e][c] = (0, usize::MAX);
                }
            }
        }

        // Transitions for s -> e.
        for e in (2 * min_cross)..=m {
            for s in min_cross..=(e - min_cross) {
                let len = e - s;
                let prev_script = scripts[s - 1];
                let cur_script = scripts[s];
                let is_clean_min_cross =
                    prev_script != cur_script && is_window_homo(s, s + min_cross);
                let is_clean_min_same =
                    len >= min_same && prev_script != cur_script && is_window_homo(s, s + min_same);
                let from_short_prefix = s < min_same;
                if from_short_prefix && !(is_window_homo(0, s) && prev_script != cur_script) {
                    continue;
                }
                for c in 0..ns {
                    let matches_cur = cal.state_matches_script(c, cur_script);
                    let valid_cross = matches_cur && is_clean_min_cross;
                    let valid_same = len >= min_same && !from_short_prefix;
                    if !valid_same && !valid_cross {
                        continue;
                    }
                    let lam = if (len >= min_same && is_clean_min_same && matches_cur)
                        || (len < min_same && valid_cross)
                        || (valid_cross && !valid_same)
                    {
                        f64::from(lam_cross_at[s])
                    } else {
                        f64::from(lam_same_at[s])
                    };
                    let sc = span_score(s, e, c) - lam;
                    for prev_c in 0..ns {
                        if prev_c == c {
                            continue;
                        }
                        if from_short_prefix && !cal.state_matches_script(prev_c, first_script) {
                            continue;
                        }
                        if s < min_same && !is_window_homo(0, s) {
                            continue;
                        }
                        let cand = dp[s][prev_c] + sc;
                        if cand > dp[e][c] {
                            dp[e][c] = cand;
                            back[e][c] = (s, prev_c);
                        }
                    }
                }
            }
        }

        let mut best_c = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (c, &val) in dp[m].iter().enumerate().take(ns) {
            if val > best_v {
                best_v = val;
                best_c = c;
            }
        }
        let mut segs = Vec::new();
        let mut e = m;
        let mut c = best_c;
        while e > 0 {
            let (s, prev_c) = back[e][c];
            segs.push((s, e, c));
            e = s;
            c = prev_c;
        }
        segs.reverse();
        (best_v, segs)
    }

    fn fast_rolling_dp(input: &SyntheticDp<'_>) -> (f64, Vec<(usize, usize, usize)>) {
        let SyntheticDp {
            uni,
            bi,
            scripts,
            cal,
            min_same,
            min_cross,
            lam_same_at,
            lam_cross_at,
        } = *input;
        let m = uni.len();
        let ns = cal.num_states();
        let ring_len = min_same + 1;
        let mut dp_ring = vec![[f32::NEG_INFINITY; MAX_STATES]; ring_len];
        let mut shift_ring = vec![0.0f32; ring_len];
        let mut back = vec![0u16; m * ns];
        let first_script = scripts[0];
        let first_script_run_len = scripts.iter().take_while(|&&s| s == first_script).count();
        let mut script_run_len = 0usize;
        let mut total_shift = 0.0f64;

        for i in 0..m {
            if i > 0 && scripts[i - 1] == scripts[i] {
                script_run_len += 1;
            } else {
                script_run_len = 1;
            }

            let slot = i % ring_len;
            let mut cur_dp = [f32::NEG_INFINITY; MAX_STATES];
            let bp_row = &mut back[i * ns..(i + 1) * ns];

            if i == 0 {
                cur_dp[..ns].copy_from_slice(&uni[0][..ns]);
            } else {
                let prev_dp = &dp_ring[(i - 1) % ring_len];
                for c in 0..ns {
                    cur_dp[c] = prev_dp[c] + uni[i][c] + bi[i][c];
                }

                let eval = |len: usize,
                            cross_only: bool,
                            cur_dp: &mut [f32; MAX_STATES],
                            bp_row: &mut [u16]| {
                    if i + 1 < len {
                        return;
                    }
                    let seg_start = i + 1 - len;
                    if seg_start < min_cross {
                        return;
                    }
                    let sw_idx = seg_start - 1;
                    let prev_script = scripts[sw_idx];
                    let cur_script = scripts[seg_start];
                    let is_clean_edge = prev_script != cur_script && script_run_len >= len;
                    if cross_only && !is_clean_edge {
                        return;
                    }
                    let from_short_prefix = seg_start < min_same;
                    if from_short_prefix && (!is_clean_edge || seg_start > first_script_run_len) {
                        return;
                    }
                    let mut shift_adj = 0.0f32;
                    for k in (sw_idx + 1)..i {
                        shift_adj += shift_ring[k % ring_len];
                    }
                    let mut seg_scores = [0.0f32; MAX_STATES];
                    seg_scores[..ns].copy_from_slice(&uni[seg_start][..ns]);
                    for k in (seg_start + 1)..=i {
                        for c in 0..ns {
                            seg_scores[c] += uni[k][c] + bi[k][c];
                        }
                    }
                    let sw_dp = &dp_ring[sw_idx % ring_len];
                    let (b1c, b1v, b2c, b2v) = if from_short_prefix {
                        top2_matching(&sw_dp[..ns], cal, first_script)
                    } else {
                        top2_slice(&sw_dp[..ns])
                    };
                    if !b1v.is_finite() {
                        return;
                    }
                    for c in 0..ns {
                        let matches_cur = cal.state_matches_script(c, cur_script);
                        if cross_only && !matches_cur {
                            continue;
                        }
                        let (oc, ov) = if c == b1c { (b2c, b2v) } else { (b1c, b1v) };
                        if !ov.is_finite() {
                            continue;
                        }
                        let lam = if is_clean_edge && matches_cur {
                            lam_cross_at[seg_start]
                        } else {
                            lam_same_at[seg_start]
                        };
                        let cand = ov - shift_adj - lam + seg_scores[c];
                        if cand > cur_dp[c] {
                            cur_dp[c] = cand;
                            bp_row[c] = pack_back(oc, len);
                        }
                    }
                };

                eval(min_same, false, &mut cur_dp, bp_row);
                if min_cross < min_same {
                    eval(min_cross, true, &mut cur_dp, bp_row);
                }
            }

            let mut step_max = f32::NEG_INFINITY;
            for &v in &cur_dp[..ns] {
                if v > step_max {
                    step_max = v;
                }
            }
            if step_max.is_finite() {
                for v in &mut cur_dp[..ns] {
                    *v -= step_max;
                }
                shift_ring[slot] = step_max;
                total_shift += f64::from(step_max);
            } else {
                shift_ring[slot] = 0.0;
            }
            dp_ring[slot] = cur_dp;
        }

        let last = &dp_ring[(m - 1) % ring_len];
        let mut c = argmax_slice(&last[..ns]);
        let best_v = f64::from(last[c]) + total_shift;
        let mut segs = Vec::new();
        let mut seg_end = m;
        let mut i = m - 1;
        loop {
            let (prev_c, jump_len) = unpack_back(back[i * ns + c]);
            if jump_len == 0 {
                if i == 0 {
                    segs.push((0, seg_end, c));
                    break;
                }
                i -= 1;
            } else {
                let seg_start = i + 1 - jump_len;
                segs.push((seg_start, seg_end, c));
                seg_end = seg_start;
                i = seg_start - 1;
                c = prev_c;
            }
        }
        segs.reverse();
        (best_v, segs)
    }

    #[test]
    fn rolling_dp_matches_brute_force_same_and_two_duration() {
        let det = load_test_detector();
        let cal = det.multi_cal();
        let ns = cal.num_states();

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 33) as i32) % 160 - 80) as f32 / 10.0
        };

        let latn_states: Vec<usize> = cal
            .states
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                matches!(
                    s,
                    StateSpec::Trained {
                        script: Script::Latin,
                        ..
                    }
                )
                .then_some(i)
            })
            .collect();
        let cyrl_states: Vec<usize> = cal
            .states
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                matches!(
                    s,
                    StateSpec::Trained {
                        script: Script::Cyrillic,
                        ..
                    }
                )
                .then_some(i)
            })
            .collect();

        // Test equal duration (min_cross == min_same).
        for min_len in [1usize, 2, 3, 4] {
            for m in [min_len * 2, min_len * 2 + 1, 14] {
                let mut uni = vec![[0.0f32; MAX_STATES]; m];
                let mut bi = vec![[0.0f32; MAX_STATES]; m];
                let scripts = vec![CharBucket::Latin; m];
                let mut lam_same = vec![0.0f32; m];
                let lam_cross = vec![0.0f32; m];
                for i in 0..m {
                    let hot = if (i / 4) % 2 == 0 {
                        latn_states[0]
                    } else {
                        latn_states[1]
                    };
                    for c in 0..ns {
                        uni[i][c] = next_f() + if c == hot { 14.0 } else { 0.0 };
                        bi[i][c] = if i == 0 { 0.0 } else { next_f() * 0.2 };
                    }
                    lam_same[i] = 10.0 + (i % 3) as f32 * 3.0;
                }
                let input = SyntheticDp {
                    uni: &uni,
                    bi: &bi,
                    scripts: &scripts,
                    cal,
                    min_same: min_len,
                    min_cross: min_len,
                    lam_same_at: &lam_same,
                    lam_cross_at: &lam_cross,
                };
                let (bf_v, bf_s) = brute_force_two_duration(&input);
                let (fast_v, fast_s) = fast_rolling_dp(&input);
                assert!(
                    (bf_v - fast_v).abs() < 1e-3,
                    "score mismatch L={min_len} M={m}: bf={bf_v} fast={fast_v}"
                );
                assert_eq!(bf_s, fast_s, "segments mismatch L={min_len} M={m}");
            }
        }

        // Test two-duration cross-script cases (min_cross=2, min_same=3).
        let patterns: &[&[CharBucket]] = &[
            &[
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Latin,
                CharBucket::Latin,
            ],
            &[
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Latin,
                CharBucket::Latin,
                CharBucket::Latin,
            ],
            &[
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Latin,
                CharBucket::Latin,
            ],
            &[
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Latin,
                CharBucket::Latin,
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
            ],
            &[
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Latin,
                CharBucket::Latin,
                CharBucket::Latin,
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
                CharBucket::Cyrillic,
            ],
        ];
        for scripts in patterns {
            let m = scripts.len();
            let mut uni = vec![[0.0f32; MAX_STATES]; m];
            let mut bi = vec![[0.0f32; MAX_STATES]; m];
            let lam_same = vec![16.0f32; m];
            let lam_cross = vec![6.0f32; m];
            for i in 0..m {
                let hot = match scripts[i] {
                    CharBucket::Cyrillic => cyrl_states[0],
                    CharBucket::Latin => latn_states[0],
                    _ => cal.und_state,
                };
                for c in 0..ns {
                    uni[i][c] = next_f() * 0.25 + if c == hot { 15.0 } else { -5.0 };
                    bi[i][c] = if i == 0 || scripts[i] != scripts[i - 1] {
                        0.0
                    } else {
                        next_f() * 0.1
                    };
                }
            }
            let input = SyntheticDp {
                uni: &uni,
                bi: &bi,
                scripts,
                cal,
                min_same: 3,
                min_cross: 2,
                lam_same_at: &lam_same,
                lam_cross_at: &lam_cross,
            };
            let (bf_v, bf_s) = brute_force_two_duration(&input);
            let (fast_v, fast_s) = fast_rolling_dp(&input);
            assert!(
                (bf_v - fast_v).abs() < 1e-3,
                "two-dur score mismatch M={m}: bf={bf_v} fast={fast_v}"
            );
            assert_eq!(bf_s, fast_s, "two-dur segs mismatch M={m}");
        }
    }

    #[test]
    fn state_space_covers_digraphic_and_all_direct_scripts() {
        let det = load_test_detector();
        let cal = det.multi_cal();
        // 32 trained languages on v17 * 2 scripts + 10 direct + 1 und = 75.
        assert_eq!(cal.num_states(), 75);
        assert!(cal.states.iter().any(|s| matches!(
            s,
            StateSpec::Trained {
                lang: Lang::Kaz,
                script: Script::Cyrillic,
                ..
            }
        )));
        assert!(cal.states.iter().any(|s| matches!(
            s,
            StateSpec::Trained {
                lang: Lang::Kaz,
                script: Script::Latin,
                ..
            }
        )));
        assert!(cal.states.iter().any(|s| matches!(
            s,
            StateSpec::Trained {
                lang: Lang::Srp,
                script: Script::Latin,
                ..
            }
        )));
        assert!(cal.states.iter().any(|s| matches!(
            s,
            StateSpec::Trained {
                lang: Lang::Tat,
                script: Script::Latin,
                ..
            }
        )));
        assert!(cal.direct_state_by_script[script_slot(Script::Thai)].is_some());
        assert!(cal.direct_state_by_script[script_slot(Script::Hangul)].is_some());
    }

    #[test]
    fn atomizer_coalesces_cyrillic_homoglyphs_and_splits_real_cross_script() {
        let s =
            "Шухăшлатăп Пурăнан пурнăç пăрăнăçсăр мæн æмæ iдзе ПриветHello слово北京是中国的首都";
        let atoms = tokenize_atoms(s);
        let got: Vec<(&str, CharBucket)> = atoms
            .iter()
            .map(|a| (&s[a.byte_start..a.byte_end], a.script_class))
            .collect();
        assert_eq!(
            got[..6],
            [
                ("Шухăшлатăп", CharBucket::Cyrillic),
                ("Пурăнан", CharBucket::Cyrillic),
                ("пурнăç", CharBucket::Cyrillic),
                ("пăрăнăçсăр", CharBucket::Cyrillic),
                ("мæн", CharBucket::Cyrillic),
                ("æмæ", CharBucket::Cyrillic),
            ]
        );
        assert_eq!(got[6], ("iдзе", CharBucket::Cyrillic));
        assert_eq!(got[7], ("Привет", CharBucket::Cyrillic));
        assert_eq!(got[8], ("Hello", CharBucket::Latin));
        assert_eq!(got[9], ("слово", CharBucket::Cyrillic));
        assert_eq!(got[10].1, CharBucket::Cjk);
    }

    #[test]
    fn atomizer_handles_paths_footnotes_thai_and_cjk() {
        let s = "Запусти /usr/local/bin/python и std::io::Error из crates/foo/src/lib.rs, dites.1! 서울에서 สวัสดีชาวโลกครับ 北京是中国的首都";
        let atoms = tokenize_atoms(s);
        let texts: Vec<&str> = atoms.iter().map(|a| &s[a.byte_start..a.byte_end]).collect();
        assert!(
            !texts
                .iter()
                .any(|&t| t == "usr" || t == "local" || t == "bin")
        );
        assert!(!texts.iter().any(|&t| t == "std" || t == "Error"));
        assert!(!texts.iter().any(|&t| t == "crates" || t == "lib"));
        assert!(texts.contains(&"dites"));
        assert!(texts.contains(&"Запусти"));
        // Space-less Thai chunked into multiple atoms.
        let thai_count = atoms
            .iter()
            .filter(|a| a.script_class == CharBucket::Thai)
            .count();
        assert!(
            thai_count >= 3,
            "expected chunked Thai atoms, got {thai_count}"
        );
        // Prose slash pair still splits cleanly.
        let prose = "yes/no Привет/Hello";
        let p_atoms = tokenize_atoms(prose);
        let p_texts: Vec<&str> = p_atoms
            .iter()
            .map(|a| &prose[a.byte_start..a.byte_end])
            .collect();
        assert_eq!(p_texts, vec!["yes", "no", "Привет", "Hello"]);
    }

    #[test]
    fn direct_scripts_thai_and_unsupported_partition_contiguously() {
        let det = load_test_detector();
        assert!(det.detect_spans("").is_empty());

        let punct = "12345 !!!";
        let spans = det.detect_spans(punct);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].range(), 0..punct.len());
        assert_eq!(spans[0].detection, None);

        let mixed = "北京是中国的首都非常美丽。\n東京駅へ行くのが好きですか。\nสวัสดีชาวโลกวันนี้อากาศดีมากครับ。\n안녕하세요 오늘 날씨가 정말 좋습니다.\nΓεια σου κόσμε πώς είσαι σήμερα;";
        let spans = det.detect_spans(mixed);
        assert_eq!(spans.first().unwrap().start, 0);
        assert_eq!(spans.last().unwrap().end, mixed.len());
        for w in spans.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        let langs: Vec<Option<(Lang, Script)>> = spans
            .iter()
            .map(|s| s.detection.map(|d| (d.lang, d.script)))
            .collect();
        assert_eq!(
            langs,
            vec![
                Some((Lang::Cmn, Script::Han)),
                Some((Lang::Jpn, Script::Kana)),
                Some((Lang::Tha, Script::Thai)),
                Some((Lang::Kor, Script::Hangul)),
                Some((Lang::Ell, Script::Greek)),
            ]
        );

        let summary = summarize_spans(mixed, &spans);
        assert_eq!(summary.len(), 5);
        let total: f32 = summary.iter().map(|s| s.share).sum();
        assert!((total - 1.0).abs() < 1e-5);
    }

    #[test]
    fn summarize_spans_groups_by_lang_and_script() {
        let text = "Қазақ тілі Qazaq tili";
        let spans = vec![
            LanguageSpan {
                start: 0,
                end: "Қазақ тілі ".len(),
                detection: Some(Detection {
                    lang: Lang::Kaz,
                    script: Script::Cyrillic,
                    confidence: 0.99,
                    is_uncertain: false,
                }),
            },
            LanguageSpan {
                start: "Қазақ тілі ".len(),
                end: text.len(),
                detection: Some(Detection {
                    lang: Lang::Kaz,
                    script: Script::Latin,
                    confidence: 0.95,
                    is_uncertain: false,
                }),
            },
        ];
        let summary = summarize_spans(text, &spans);
        assert_eq!(summary.len(), 2);
        let keys: Vec<(Option<Lang>, Option<Script>)> =
            summary.iter().map(|s| (s.lang, s.script)).collect();
        assert!(keys.contains(&(Some(Lang::Kaz), Some(Script::Cyrillic))));
        assert!(keys.contains(&(Some(Lang::Kaz), Some(Script::Latin))));
    }

    #[test]
    fn cached_atom_raw_matches_direct_span_accumulation() {
        let det = load_test_detector();
        let cal = det.multi_cal();
        let text = "Привет мир, как дела сегодня";
        let atoms = tokenize_atoms(text);
        let mut scratch = ScorerScratch::default();
        let mut raw_cache = vec![AtomRaw::default(); atoms.len()];
        let mut uni_buf = [0.0f32; MAX_STATES];
        let mut bi_buf = [0.0f32; MAX_STATES];
        let mut prev_hash = None;
        for (i, atom) in atoms.iter().enumerate() {
            prev_hash = det.score_atom_dp(
                text,
                atom,
                prev_hash,
                cal,
                &mut scratch,
                &mut uni_buf,
                &mut bi_buf,
                &mut raw_cache[i],
            );
        }

        // Check both full span [0..len] and interior slice [1..len] (drops bigram at 1).
        for start in [0usize, 1usize] {
            let (got_acc, got_toks) = det.accumulate_span_cached(&raw_cache[start..]);

            let mut exp_acc = [0i32; TABLE_COLS];
            let mut exp_toks = 0usize;
            let mut prev: Option<(Script, u64)> = None;
            for (idx, atom) in atoms[start..].iter().enumerate() {
                let AtomKind::Trained(script) = atom.kind else {
                    prev = None;
                    continue;
                };
                let slice = &text[atom.byte_start..atom.byte_end];
                scratch.keys.clear();
                let h = push_word_unigram_keys(slice, &det.features, &mut scratch.keys);
                if idx > 0
                    && !atom.bigram_break
                    && let Some((ps, ph)) = prev
                    && ps == script
                {
                    scratch.keys.push(word_bigram_key(ph, h));
                }
                exp_toks += scratch.keys.len();
                det.accumulate_keys_into(&scratch.keys, &mut scratch.tok_buf, &mut exp_acc);
                prev = Some((script, h));
            }
            assert_eq!(got_toks, exp_toks, "token count mismatch at start={start}");
            assert_eq!(got_acc, exp_acc, "acc mismatch at start={start}");
        }
    }

    #[test]
    fn punctuated_short_opening_prefix_splits_cleanly() {
        let det = load_test_detector();
        // Dummy fixture table zeros almost all trained buckets, so exercise the
        // short-prefix DP rule with direct-script tokens whose emissions are
        // model-independent (2 Hangul words + `: ` + chunked Thai quote).
        let text = "서울 에서: สวัสดีชาวโลกวันนี้อากาศดีมากครับ!";
        let spans = det.detect_spans(text);
        let parts: Vec<(&str, Option<(Lang, Script)>)> = spans
            .iter()
            .map(|s| (&text[s.range()], s.detection.map(|d| (d.lang, d.script))))
            .collect();
        assert_eq!(parts.len(), 2, "expected 2 spans, got {parts:?}");
        assert_eq!(parts[0], ("서울 에서", Some((Lang::Kor, Script::Hangul))));
        assert_eq!(parts[1].1, Some((Lang::Tha, Script::Thai)));
        assert!(parts[1].0.contains("สวัสดี"));
    }

    #[test]
    fn presets_order_and_builders() {
        let c = MultiLangPreset::Conservative.config();
        let b = MultiLangPreset::Balanced.config();
        let s = MultiLangPreset::Sensitive.config();
        assert_eq!(MultiLangConfig::default(), b);
        assert!(c.switch_penalty > b.switch_penalty);
        assert!(b.switch_penalty > s.switch_penalty);
        assert!(c.cross_script_penalty > b.cross_script_penalty);
        assert!(b.cross_script_penalty > s.cross_script_penalty);
        assert_eq!(s.min_words_cross_script, 2);
        let custom = b
            .with_min_words(4)
            .with_min_words_cross_script(2)
            .with_switch_penalty(3.5)
            .with_cross_script_penalty(1.2)
            .with_soft_boundary_discount(0.55)
            .with_strong_boundary_discount(0.45)
            .with_verify_same_script(false);
        assert_eq!(custom.min_words, 4);
        assert_eq!(custom.min_words_cross_script, 2);
        assert!(!custom.verify_same_script);
    }
}
