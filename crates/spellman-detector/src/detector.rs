//! Unified, immutable, SIMD-accelerated CPU language detector.
//!
//! [`Detector`] is `Send + Sync` and every inference method takes `&self` and
//! is infallible: share one instance across threads (via `&Detector` or
//! `Arc<Detector>`) with no replicas, no fixed batch sizes, and no token budget
//! limits.
//!
//! Inference runs directly on the un-doubled int8 folded table (`[D, 32]`,
//! ~8 MiB at `D = 2^18`), padded to 32-byte aligned rows so no row straddles
//! a cache line. Signed hashing, `i8 → i16 → i32` accumulation, and fused
//! logit/softmax readout run through runtime-dispatched `fearless_simd` kernels
//! in [`crate::simd`].

use std::fmt;
use std::path::Path;

use fearless_simd::Level;
use spellman_language::{Lang, NUM_LANGS, Script};

use crate::Detection;
use crate::features::FeatureConfig;
use crate::hash::FeatureHasher;
use crate::model::{Model, ModelError, ModelMetadata};
use crate::route::Route;
use crate::simd::{self, TABLE_COLS, TableRow};

/// Token count threshold for chunking inside `i32` accumulation.
/// Even if every lane were `-128i8`, `8_000_000 * 128 = 1.024e9 < i32::MAX`.
const I32_CHUNK_LEN: usize = 8_000_000;

#[derive(Debug)]
pub enum DetectorError {
    Model {
        source: Box<ModelError>,
    },
    #[cfg(feature = "hub")]
    Hub {
        source: Box<crate::hub::HubError>,
    },
}

impl fmt::Display for DetectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DetectorError::Model { source } => write!(f, "model: {source}"),
            #[cfg(feature = "hub")]
            DetectorError::Hub { source } => write!(f, "hub: {source}"),
        }
    }
}

impl std::error::Error for DetectorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DetectorError::Model { source } => Some(source.as_ref()),
            #[cfg(feature = "hub")]
            DetectorError::Hub { source } => Some(source.as_ref()),
        }
    }
}

impl From<ModelError> for DetectorError {
    fn from(source: ModelError) -> Self {
        DetectorError::Model {
            source: Box::new(source),
        }
    }
}

#[cfg(feature = "hub")]
impl From<crate::hub::HubError> for DetectorError {
    fn from(source: crate::hub::HubError) -> Self {
        DetectorError::Hub {
            source: Box::new(source),
        }
    }
}

/// Immutable, thread-safe (`Send + Sync`), SIMD-accelerated language detector.
pub struct Detector {
    /// `[D]` 32-byte aligned rows (`D = 2^log2_d`), trailing columns zeroed.
    /// Padding row `D` is dropped because CPU inference gathers no padding.
    table: Vec<TableRow>,
    /// Per-column scales, padded with `0.0` in `[NUM_LANGS..TABLE_COLS]`.
    scales: [f32; TABLE_COLS],
    /// Per-column bias, padded with `f32::NEG_INFINITY` in
    /// `[NUM_LANGS..TABLE_COLS]` so padding lanes never win argmax and
    /// contribute `0.0` to the softmax denominator.
    bias: [f32; TABLE_COLS],
    theta: f32,
    log2_d: u32,
    features: FeatureConfig,
    hasher: FeatureHasher,
    level: Level,
    metadata: ModelMetadata,
}

impl Detector {
    /// Load a model from a local directory containing `model.json` and
    /// `model.safetensors` (or sharded safetensors + index).
    pub fn load(dir: &Path) -> Result<Self, DetectorError> {
        let model = Model::load(dir)?;
        Ok(Self::from_model(model))
    }

    /// Build a detector from an already-loaded [`Model`].
    pub fn from_model(model: Model) -> Self {
        let d = 1usize << model.log2_d;
        let mut table = vec![TableRow::default(); d];
        for (dst, src) in table
            .iter_mut()
            .zip(model.table.q.as_chunks::<NUM_LANGS>().0.iter().take(d))
        {
            dst.0[..NUM_LANGS].copy_from_slice(src);
        }

        let mut scales = [0.0f32; TABLE_COLS];
        scales[..NUM_LANGS].copy_from_slice(&model.table.scales);
        let mut bias = [f32::NEG_INFINITY; TABLE_COLS];
        bias[..NUM_LANGS].copy_from_slice(&model.bias);
        let theta = model.metadata.theta;

        Detector {
            table,
            scales,
            bias,
            theta,
            log2_d: model.log2_d,
            features: model.features,
            hasher: model.hasher,
            level: Level::new(),
            metadata: model.metadata,
        }
    }

    /// Load the default model from the Hugging Face Hub
    /// ([`crate::hub::DEFAULT_HUB_REPO`]).
    #[cfg(feature = "hub")]
    pub fn from_hub() -> Result<Self, DetectorError> {
        let dir = crate::hub::download_model(crate::hub::DEFAULT_HUB_REPO, None)?;
        Self::load(&dir)
    }

    /// Load a model from any Hugging Face Hub repository (optionally under a
    /// `variant` subdirectory).
    #[cfg(feature = "hub")]
    pub fn from_hub_repo(repo_id: &str, variant: Option<&str>) -> Result<Self, DetectorError> {
        let dir = crate::hub::download_model(repo_id, variant)?;
        Self::load(&dir)
    }

    /// Model metadata loaded from `model.json`.
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Calibrated uncertainty threshold θ.
    pub fn theta(&self) -> f32 {
        self.theta
    }

    /// Detect the language of one document of arbitrary length.
    ///
    /// Returns `None` when the text contains no letters from a supported script.
    pub fn detect(&self, text: &str) -> Option<Detection> {
        if self.features.n_min == 1 && self.features.n_max == 5 {
            return self.detect_fused_1_5(text);
        }
        crate::features::with_routed_tokens(
            text,
            &self.features,
            &self.hasher,
            self.log2_d,
            self.level,
            |route, tokens| match route {
                Route::Direct(lang) => Some(Detection {
                    lang,
                    script: lang.scripts()[0],
                    confidence: 1.0,
                    is_uncertain: false,
                }),
                Route::Unknown => None,
                Route::Group(group) => self.score_tokens(tokens, group.script()?),
            },
        )
    }

    #[inline(always)]
    fn detect_fused_1_5(&self, text: &str) -> Option<Detection> {
        let mut state = FusedAccum::default();

        let route = crate::features::with_fused_1_5(text, |keys, tok_buf| {
            state.flush(self, keys, tok_buf);
        });

        match route {
            Route::Direct(lang) => Some(Detection {
                lang,
                script: lang.scripts()[0],
                confidence: 1.0,
                is_uncertain: false,
            }),
            Route::Unknown => None,
            Route::Group(group) => {
                let script = group.script()?;
                match state.overflow_sums {
                    None => {
                        let (best_id, confidence) = simd::readout_softmax(
                            self.level,
                            &state.acc,
                            state.total_tokens,
                            &self.scales,
                            &self.bias,
                        );
                        let lang = Lang::ALL.get(best_id).copied()?;
                        Some(Detection {
                            lang,
                            script,
                            confidence,
                            is_uncertain: confidence < self.theta,
                        })
                    }
                    Some(mut sums) => {
                        for ((dst, &raw), &scale) in sums
                            .iter_mut()
                            .zip(&state.acc)
                            .zip(&self.scales[..NUM_LANGS])
                        {
                            *dst += raw as f32 * scale;
                        }
                        pooled_to_detection(
                            &sums,
                            state.total_tokens,
                            &self.bias[..NUM_LANGS],
                            self.theta,
                            script,
                        )
                    }
                }
            }
        }
    }

    /// Detect a batch of documents sequentially on the calling thread.
    pub fn detect_batch(&self, texts: &[&str]) -> Vec<Option<Detection>> {
        texts.iter().map(|t| self.detect(t)).collect()
    }

    #[inline]
    fn score_tokens(&self, tokens: &[u32], script: Script) -> Option<Detection> {
        if tokens.len() <= I32_CHUNK_LEN * 2 {
            let acc: [i32; TABLE_COLS] = simd::accumulate_tokens(self.level, &self.table, tokens);
            let (best_id, confidence) =
                simd::readout_softmax(self.level, &acc, tokens.len(), &self.scales, &self.bias);
            let lang = Lang::ALL.get(best_id).copied()?;
            return Some(Detection {
                lang,
                script,
                confidence,
                is_uncertain: confidence < self.theta,
            });
        }

        let mut sums = [0.0f32; NUM_LANGS];
        for chunk in tokens.chunks(I32_CHUNK_LEN) {
            let acc: [i32; TABLE_COLS] = simd::accumulate_tokens(self.level, &self.table, chunk);
            for ((dst, &raw), &scale) in sums.iter_mut().zip(&acc).zip(&self.scales[..NUM_LANGS]) {
                *dst += raw as f32 * scale;
            }
        }
        pooled_to_detection(
            &sums,
            tokens.len(),
            &self.bias[..NUM_LANGS],
            self.theta,
            script,
        )
    }
}

/// Accumulator state for the fused L1 chunked `1..=5` detection pipeline.
struct FusedAccum {
    acc: [i32; TABLE_COLS],
    total_tokens: usize,
    chunk_tokens: usize,
    overflow_sums: Option<[f32; NUM_LANGS]>,
}

impl Default for FusedAccum {
    fn default() -> Self {
        Self {
            acc: [0i32; TABLE_COLS],
            total_tokens: 0,
            chunk_tokens: 0,
            overflow_sums: None,
        }
    }
}

impl FusedAccum {
    #[inline(never)]
    fn flush(&mut self, detector: &Detector, keys: &[u64], tok_buf: &mut [u32]) {
        if self.chunk_tokens + keys.len() > I32_CHUNK_LEN {
            let sums = self.overflow_sums.get_or_insert([0.0f32; NUM_LANGS]);
            for ((dst, &raw), &scale) in sums
                .iter_mut()
                .zip(&self.acc)
                .zip(&detector.scales[..NUM_LANGS])
            {
                *dst += raw as f32 * scale;
            }
            self.acc = [0i32; TABLE_COLS];
            self.chunk_tokens = 0;
        }
        if detector.hasher.id == crate::hash::HashId::Fmix32 {
            simd::fmix32_accumulate_into(
                detector.level,
                &detector.table,
                keys,
                detector.hasher.seed,
                detector.log2_d,
                tok_buf,
                &mut self.acc,
            );
        } else {
            for chunk in keys.chunks(tok_buf.len()) {
                let n = chunk.len();
                detector.hasher.packed_tokens(
                    chunk,
                    detector.log2_d,
                    &mut tok_buf[..n],
                    detector.level,
                );
                simd::accumulate_tokens_into(
                    detector.level,
                    &detector.table,
                    &tok_buf[..n],
                    &mut self.acc,
                );
            }
        }
        self.total_tokens += keys.len();
        self.chunk_tokens += keys.len();
    }
}

/// Stack-only scalar readout for the >16M-token chunked edge case.
/// Tracks `best_id` alongside `max` so no `exps` array or argmax pass is needed.
#[inline]
fn pooled_to_detection(
    sums: &[f32; NUM_LANGS],
    count: usize,
    bias: &[f32],
    theta: f32,
    script: Script,
) -> Option<Detection> {
    let inv = if count > 0 { 1.0 / count as f32 } else { 0.0 };
    let mut logits = [0.0f32; NUM_LANGS];
    let mut best_id = 0usize;
    let mut max = f32::NEG_INFINITY;
    for (i, ((l, &s), &b)) in logits.iter_mut().zip(sums).zip(bias).enumerate() {
        let v = s * inv + b;
        *l = v;
        if v.total_cmp(&max).is_ge() {
            best_id = i;
            max = v;
        }
    }

    let mut sum = 0.0f32;
    for &l in &logits {
        sum += (l - max).exp();
    }
    let confidence = 1.0 / sum;
    let lang = Lang::ALL.get(best_id).copied()?;
    Some(Detection {
        lang,
        script,
        confidence,
        is_uncertain: confidence < theta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::bucket_tokens;
    use crate::model::test_support;

    fn assert_send_sync<T: Send + Sync>() {}

    /// Independent scalar reference implementation using `bucket_tokens`.
    fn reference_detect(model: &Model, text: &str) -> Option<Detection> {
        let route = crate::route::route(text);
        match route {
            Route::Direct(lang) => Some(Detection {
                lang,
                script: lang.scripts()[0],
                confidence: 1.0,
                is_uncertain: false,
            }),
            Route::Unknown => None,
            Route::Group(group) => {
                let script = group.script()?;
                let toks = bucket_tokens(text, &model.features, &model.hasher, model.log2_d);
                let mut sums = [0.0f32; NUM_LANGS];
                for t in &toks {
                    let row = &model.table.q[t.bucket as usize * NUM_LANGS..][..NUM_LANGS];
                    let sign = if t.neg { -1.0f32 } else { 1.0f32 };
                    for ((acc, &q), &scale) in sums.iter_mut().zip(row).zip(&model.table.scales) {
                        *acc += sign * (q as f32) * scale;
                    }
                }
                pooled_to_detection(&sums, toks.len(), &model.bias, model.metadata.theta, script)
            }
        }
    }

    #[test]
    fn detector_is_send_sync() {
        assert_send_sync::<Detector>();
    }

    #[test]
    fn smoke_and_routing() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let det = Detector::load(tmp.path()).unwrap();

        let cyr = det.detect("Привет, как дела?").unwrap();
        let lat = det.detect("Hello world").unwrap();
        let jpn = det.detect("こんにちは").unwrap();
        let cmn = det.detect("北京是中国的首都").unwrap();
        let hin = det.detect("नमस्ते दुनिया").unwrap();
        let ara = det.detect("مرحبا بالعالم").unwrap();
        let unk = det.detect("12345");

        assert_eq!(cyr.script, Script::Cyrillic);
        assert_eq!(lat.script, Script::Latin);

        assert_eq!(jpn.lang, Lang::Jpn);
        assert_eq!(jpn.script, Script::Kana);
        assert_eq!(jpn.confidence, 1.0);
        assert!(!jpn.is_uncertain);

        assert_eq!(cmn.lang, Lang::Cmn);
        assert_eq!(cmn.script, Script::Han);

        assert_eq!(hin.lang, Lang::Hin);
        assert_eq!(hin.script, Script::Devanagari);

        assert_eq!(ara.lang, Lang::Ara);
        assert_eq!(ara.script, Script::Arabic);

        assert_eq!(unk, None);

        for d in [cyr, lat] {
            assert!(d.confidence.is_finite() && (0.0..=1.0).contains(&d.confidence));
            assert!(Lang::ALL.contains(&d.lang));
        }
    }

    #[test]
    fn matches_scalar_reference() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let model = Model::load(tmp.path()).unwrap();
        let det = Detector::from_model(model.clone());

        let long = "Привет, как дела? Это длинный документ для проверки накопления. ".repeat(120);
        let texts = [
            "Привет, как дела?",
            "Hello world",
            "https://t.co/xyz @nick 2020 #красноярск",
            "こんにちは世界",
            "北京是中国的首都",
            "नमस्ते दुनिया",
            "مرحبا بالعالم",
            "12345 !!!",
            "",
            long.as_str(),
        ];

        for text in texts {
            let got = det.detect(text);
            let exp = reference_detect(&model, text);
            match (got, exp) {
                (Some(got), Some(exp)) => {
                    assert_eq!(got.lang, exp.lang, "lang for {text:?}");
                    assert_eq!(got.script, exp.script, "script for {text:?}");
                    assert!(
                        (got.confidence - exp.confidence).abs() < 1e-6,
                        "conf for {text:?}: {} vs {}",
                        got.confidence,
                        exp.confidence
                    );
                    assert_eq!(got.is_uncertain, exp.is_uncertain, "uncertain for {text:?}");
                }
                (None, None) => {}
                (g, e) => panic!("mismatch for {text:?}: {g:?} vs {e:?}"),
            }
        }
    }

    #[test]
    fn batch_and_threads_match_single() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let det = Detector::load(tmp.path()).unwrap();

        let long = "Привет, как дела? Это длинный документ. ".repeat(40);
        let texts: Vec<&str> = [
            "Привет, как дела?",
            long.as_str(),
            "Hello world",
            "こんにちは",
            "12345",
        ]
        .into_iter()
        .cycle()
        .take(200)
        .collect();

        let seq = det.detect_batch(&texts);
        for (t, d) in texts.iter().zip(&seq) {
            assert_eq!(*d, det.detect(t));
        }

        // Sharing `&Detector` concurrently across OS threads matches `detect_batch`.
        let (left, right) = texts.split_at(texts.len() / 2);
        let (l_res, r_res) = std::thread::scope(|s| {
            let h1 = s.spawn(|| det.detect_batch(left));
            let h2 = s.spawn(|| det.detect_batch(right));
            (h1.join().unwrap(), h2.join().unwrap())
        });
        assert_eq!(&seq[..left.len()], l_res.as_slice());
        assert_eq!(&seq[left.len()..], r_res.as_slice());
    }

    #[test]
    fn fused_1_5_matches_scalar_reference() {
        let log2_d = 12u32;
        let d = 1usize << log2_d;
        let mut state = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut q = vec![0i8; (d + 1) * NUM_LANGS];
        for v in &mut q[..d * NUM_LANGS] {
            *v = (next() & 0xff) as i8;
        }
        let model = Model {
            metadata: ModelMetadata {
                format: "spellman-model".into(),
                version: 3,
                languages: Lang::ALL.iter().map(|l| l.code().to_string()).collect(),
                log2_d,
                hash: "fmix32".into(),
                seed: 0x9E37_79B9,
                n_min: 1,
                n_max: 5,
                canonicalize: true,
                lexical: true,
                theta: 0.67,
                quant: crate::model::QuantSpec {
                    dtype: "int8".into(),
                    scheme: "column".into(),
                },
            },
            table: crate::model::ColumnInt8 {
                q,
                scales: vec![0.01f32; NUM_LANGS],
            },
            bias: vec![0.0f32; NUM_LANGS],
            log2_d,
            features: FeatureConfig { n_min: 1, n_max: 5 },
            hasher: FeatureHasher::default(),
        };
        let det = Detector::from_model(model.clone());
        let long = "Привет, как дела? Это длинный документ для проверки накопления. ".repeat(120);
        for text in [
            "Привет @nick, как дела?",
            "Hello world",
            "https://t.co/xyz @nick 2020 #красноярск",
            "こんにちは世界",
            "北京是中国的首都",
            "12345 !!!",
            "",
            long.as_str(),
        ] {
            let got = det.detect(text);
            let exp = reference_detect(&model, text);
            match (got, exp) {
                (Some(got), Some(exp)) => {
                    assert_eq!(got.lang, exp.lang, "lang for {text:?}");
                    assert_eq!(got.script, exp.script, "script for {text:?}");
                    assert!(
                        (got.confidence - exp.confidence).abs() < 1e-6,
                        "conf for {text:?}: {} vs {}",
                        got.confidence,
                        exp.confidence
                    );
                    assert_eq!(got.is_uncertain, exp.is_uncertain, "uncertain for {text:?}");
                }
                (None, None) => {}
                (g, e) => panic!("mismatch for {text:?}: {g:?} vs {e:?}"),
            }
        }
    }
}
