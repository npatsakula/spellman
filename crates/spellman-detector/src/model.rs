//! Model artifacts: safetensors weights + JSON metadata.
//!
//! A model directory contains:
//! - `model.json` — the runtime contract: language inventory (column order),
//!   bucket count, hash id/seed, n-gram config, confidence threshold, and
//!   the storage-quantization spec;
//! - `model.safetensors` — `P` (folded score table, `[D+1, C]` with
//!   `1 <= C <= TABLE_COLS`) as int8 with one f32 scale per column (`scales`,
//!   `[C]`), and `bias` (`[C]`). The runtime scores the int8 table directly:
//!   column scales factor out of the token sum (`Σ s_c·q = s_c·Σ q`), so it
//!   is applied once per document at read-out.
//!
//! int8 with per-column scales is the only supported storage: it matched
//! f16 accuracy on every eval (within ±0.02pp) at half the size and runs
//! fast in SIMD i8→i16→i32 accumulation. Other storage formats are rejected
//! at load.
//!
//! `P` is the algebraic fold of the trained model: scores are
//! `mean(E[token]) · W`, and because the head is linear this equals
//! `(1/n) Σ P[token]` — so inference never touches an embedding table.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;

use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::features::FeatureConfig;
use crate::hash::{FeatureHasher, HashId};
use crate::simd::TABLE_COLS;
use spellman_language::Lang;

/// Storage quantization of `P` as recorded in `model.json`. The runtime
/// accepts only `int8` + `column`; the defaults describe the unquantized
/// artifacts older exports wrote without a `quant` block, so those load as
/// a clear rejection rather than a parse error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantSpec {
    /// Element type of the stored `P`; must be `int8`.
    #[serde(default = "default_dtype")]
    pub dtype: String,
    /// Scale granularity; must be `column` (one scale per language).
    #[serde(default = "default_scheme")]
    pub scheme: String,
}

fn default_dtype() -> String {
    "float16".into()
}

fn default_scheme() -> String {
    "none".into()
}

impl Default for QuantSpec {
    fn default() -> Self {
        QuantSpec {
            dtype: default_dtype(),
            scheme: default_scheme(),
        }
    }
}

/// Metadata JSON (model.json).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Format tag; must be `spellman-model`.
    pub format: String,
    /// Metadata schema version.
    pub version: u32,
    /// Language codes in model-column order (`1..=TABLE_COLS` unique known
    /// ISO 639-3 codes from [`Lang`]).
    pub languages: Vec<String>,
    /// log2 of the bucket count.
    pub log2_d: u32,
    /// Feature hash id.
    pub hash: String,
    /// Feature hash seed.
    pub seed: u32,
    /// N-gram window.
    pub n_min: u8,
    pub n_max: u8,
    /// Token-class canonicalization flag (version 2 feature space): URLs,
    /// emails, @mentions and digit-bearing ASCII words pack as class
    /// sentinels instead of their characters. Models trained with and
    /// without this are incompatible.
    #[serde(default)]
    pub canonicalize: bool,
    /// Lexical channel flag (version 3 feature space): word-unigram and
    /// word-bigram keys hashed into the same bucket space as the char
    /// n-grams. Models with and without this are incompatible.
    #[serde(default)]
    pub lexical: bool,
    /// Calibrated confidence threshold: below this, treat detection as
    /// uncertain (GlotLID-style θ).
    #[serde(default)]
    pub theta: f32,
    /// Storage quantization of `P`; absent in older artifacts = f16, none.
    #[serde(default)]
    pub quant: QuantSpec,
}

/// A loaded, inference-ready model.
#[derive(Clone, Debug)]
pub struct Model {
    pub metadata: ModelMetadata,
    /// Parsed model column inventory (matches `metadata.languages`).
    pub languages: Vec<Lang>,
    /// The folded table as stored: int8 values and per-column scales.
    pub table: ColumnInt8,
    /// Per-language bias.
    pub bias: Vec<f32>,
    /// Derived: number of buckets `D = 2^log2_d`; the padding row sits at
    /// index `D`.
    pub log2_d: u32,
    pub features: FeatureConfig,
    pub hasher: FeatureHasher,
}

/// An int8 folded table with per-language-column scales.
#[derive(Clone, Debug)]
pub struct ColumnInt8 {
    /// `[D+1][C]`, row-major (`C = model.languages.len()`); the padding row `D`
    /// is all-zero.
    pub q: Vec<i8>,
    /// Per-column scale: `P[r][c] = q[r][c] · scales[c]`.
    pub scales: Vec<f32>,
}

#[derive(Debug)]
pub enum ModelError {
    Io {
        source: std::io::Error,
    },
    Safetensors {
        source: safetensors::SafeTensorError,
    },
    Metadata {
        message: String,
    },
    MissingTensor {
        name: String,
    },
    DtypeMismatch {
        name: String,
        expected: &'static str,
        actual: String,
    },
    ShapeMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io { source } => write!(f, "io: {source}"),
            ModelError::Safetensors { source } => write!(f, "safetensors: {source}"),
            ModelError::Metadata { message } => write!(f, "bad metadata: {message}"),
            ModelError::MissingTensor { name } => write!(f, "missing tensor: {name}"),
            ModelError::DtypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "dtype mismatch for {name}: expected {expected}, got {actual}"
            ),
            ModelError::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor shape mismatch for {name}: expected {expected} elements, got {actual}"
            ),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Io { source } => Some(source),
            ModelError::Safetensors { source } => Some(source),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ModelError {
    fn from(source: std::io::Error) -> Self {
        ModelError::Io { source }
    }
}

impl From<safetensors::SafeTensorError> for ModelError {
    fn from(source: safetensors::SafeTensorError) -> Self {
        ModelError::Safetensors { source }
    }
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

impl Model {
    /// Number of buckets `D`.
    pub fn num_buckets(&self) -> u32 {
        1u32 << self.log2_d
    }

    /// Padding index: the all-zero row at `D`.
    pub fn pad_index(&self) -> u32 {
        self.num_buckets()
    }

    /// Load from a directory containing `model.json` + safetensors weights
    /// (single `model.safetensors` or sharded
    /// `model.safetensors.index.json` + shards).
    pub fn load(dir: &Path) -> Result<Model, ModelError> {
        let metadata = read_metadata(dir)?;
        let languages = Self::validate(&metadata)?;
        let single_path = dir.join("model.safetensors");
        if single_path.exists() {
            let bytes = fs::read(&single_path)?;
            return Self::from_safetensors_bytes(metadata, &bytes);
        }
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let index: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&index_path)?)
                .map_err(|e| ModelError::Metadata {
                message: format!("{index_path:?}: {e}"),
            })?;
            let mut shard_bytes: HashMap<String, Vec<u8>> = HashMap::new();
            for tensor_name in ["P", "scales", "bias"] {
                let shard =
                    index
                        .weight_map
                        .get(tensor_name)
                        .ok_or_else(|| ModelError::MissingTensor {
                            name: tensor_name.to_owned(),
                        })?;
                if !shard_bytes.contains_key(shard) {
                    let bytes = fs::read(dir.join(shard))?;
                    shard_bytes.insert(shard.clone(), bytes);
                }
            }
            // Deserialize each unique shard once while borrowing from `shard_bytes`.
            let mut shards: HashMap<&str, SafeTensors<'_>> = HashMap::new();
            for (name, bytes) in &shard_bytes {
                let st = SafeTensors::deserialize(bytes)?;
                shards.insert(name.as_str(), st);
            }
            let lookup = |name: &str| -> Result<safetensors::tensor::TensorView<'_>, ModelError> {
                let shard =
                    index
                        .weight_map
                        .get(name)
                        .ok_or_else(|| ModelError::MissingTensor {
                            name: name.to_owned(),
                        })?;
                shards[shard.as_str()]
                    .tensor(name)
                    .map_err(|_| ModelError::MissingTensor {
                        name: name.to_owned(),
                    })
            };
            let p_view = lookup("P")?;
            let scales_view = lookup("scales")?;
            let bias_view = lookup("bias")?;
            return Self::from_views(metadata, languages, p_view, scales_view, bias_view);
        }
        let bytes = fs::read(&single_path)?;
        Self::from_safetensors_bytes(metadata, &bytes)
    }

    /// Load a model from `model.json` metadata and raw `model.safetensors`
    /// bytes (useful for embedded or in-memory models).
    pub fn from_safetensors_bytes(
        metadata: ModelMetadata,
        bytes: &[u8],
    ) -> Result<Model, ModelError> {
        let languages = Self::validate(&metadata)?;
        let st = SafeTensors::deserialize(bytes)?;
        let p_view = st.tensor("P").map_err(|_| ModelError::MissingTensor {
            name: "P".to_owned(),
        })?;
        let scales_view = st.tensor("scales").map_err(|_| ModelError::MissingTensor {
            name: "scales".to_owned(),
        })?;
        let bias_view = st.tensor("bias").map_err(|_| ModelError::MissingTensor {
            name: "bias".to_owned(),
        })?;
        Self::from_views(metadata, languages, p_view, scales_view, bias_view)
    }

    fn from_views(
        metadata: ModelMetadata,
        languages: Vec<Lang>,
        p_view: safetensors::tensor::TensorView<'_>,
        scales_view: safetensors::tensor::TensorView<'_>,
        bias_view: safetensors::tensor::TensorView<'_>,
    ) -> Result<Model, ModelError> {
        let num_cols = languages.len();
        let table = read_table(p_view, scales_view, metadata.log2_d, num_cols)?;
        let bias = read_cast_f32("bias", bias_view)?;
        if bias.len() != num_cols {
            return Err(ModelError::ShapeMismatch {
                name: "bias".into(),
                expected: num_cols,
                actual: bias.len(),
            });
        }

        let hasher = FeatureHasher {
            id: HashId::from_id(&metadata.hash).ok_or_else(|| ModelError::Metadata {
                message: format!("unknown hash id: {}", metadata.hash),
            })?,
            seed: metadata.seed,
        };
        let features = FeatureConfig {
            n_min: metadata.n_min,
            n_max: metadata.n_max,
        };

        let log2_d = metadata.log2_d;
        Ok(Model {
            metadata,
            languages,
            table,
            bias,
            log2_d,
            features,
            hasher,
        })
    }

    fn validate(metadata: &ModelMetadata) -> Result<Vec<Lang>, ModelError> {
        if metadata.format != "spellman-model" {
            return Err(ModelError::Metadata {
                message: format!("unexpected format: {}", metadata.format),
            });
        }
        if metadata.version != 3 {
            return Err(ModelError::Metadata {
                message: format!(
                    "unsupported version: {} (this runtime requires version 3: \
                     canonicalizing + lexical feature space)",
                    metadata.version
                ),
            });
        }
        if !metadata.canonicalize {
            return Err(ModelError::Metadata {
                message: "model predates token-class canonicalization (version 3 required)".into(),
            });
        }
        if !metadata.lexical {
            return Err(ModelError::Metadata {
                message: "model predates the lexical word-ngram channel (version 3 required)"
                    .into(),
            });
        }
        if metadata.languages.is_empty() || metadata.languages.len() > TABLE_COLS {
            return Err(ModelError::Metadata {
                message: format!(
                    "invalid language count {}: expected 1..={TABLE_COLS}",
                    metadata.languages.len()
                ),
            });
        }
        let mut languages = Vec::with_capacity(metadata.languages.len());
        let mut seen = HashSet::with_capacity(metadata.languages.len());
        for code in &metadata.languages {
            let lang = code.parse::<Lang>().map_err(|_| ModelError::Metadata {
                message: format!("unknown language code in model inventory: {code:?}"),
            })?;
            if !seen.insert(lang) {
                return Err(ModelError::Metadata {
                    message: format!("duplicate language code in model inventory: {code:?}"),
                });
            }
            languages.push(lang);
        }
        if !(1..31).contains(&metadata.log2_d) {
            return Err(ModelError::Metadata {
                message: format!("log2_d out of range: {}", metadata.log2_d),
            });
        }
        if (
            metadata.quant.dtype.as_str(),
            metadata.quant.scheme.as_str(),
        ) != ("int8", "column")
        {
            return Err(ModelError::Metadata {
                message: format!(
                    "unsupported weight storage {}/{}: this runtime requires int8 \
                     with per-column scales (int8/column)",
                    metadata.quant.dtype, metadata.quant.scheme
                ),
            });
        }
        Ok(languages)
    }
}

/// Convert an IEEE-754 binary16 bit pattern to f32 (handles normals,
/// subnormals, signed zeros, infinities, and NaNs).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize so leading 1 shifts to bit 10.
            let mut m = mant;
            let mut e = 1i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = (e + (127 - 15)) as u32;
            sign | (f32_exp << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf or NaN.
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        // Normal.
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Read the stored int8 table and its per-column scales, checking both
/// dtypes and shapes. The padding row `D` is part of the contract
/// (all-zero) and is enforced here whatever the export wrote.
fn read_table(
    p_view: safetensors::tensor::TensorView<'_>,
    scales_view: safetensors::tensor::TensorView<'_>,
    log2_d: u32,
    num_cols: usize,
) -> Result<ColumnInt8, ModelError> {
    let d = 1usize << log2_d;
    let mut q = read_i8("P", p_view)?;
    if q.len() != (d + 1) * num_cols {
        return Err(ModelError::ShapeMismatch {
            name: "P".into(),
            expected: (d + 1) * num_cols,
            actual: q.len(),
        });
    }
    q[d * num_cols..].fill(0);
    let scales = read_cast_f32("scales", scales_view)?;
    if scales.len() != num_cols {
        return Err(ModelError::ShapeMismatch {
            name: "scales".into(),
            expected: num_cols,
            actual: scales.len(),
        });
    }
    Ok(ColumnInt8 { q, scales })
}

/// Read a tensor as host f32 values (`bias` and `scales`; f16 and f32
/// storage are both supported).
fn read_cast_f32(
    name: &str,
    view: safetensors::tensor::TensorView<'_>,
) -> Result<Vec<f32>, ModelError> {
    match view.dtype() {
        Dtype::F32 => {
            let (chunks, rem) = view.data().as_chunks::<4>();
            if !rem.is_empty() {
                return Err(ModelError::Metadata {
                    message: format!("tensor {name} byte length not a multiple of 4"),
                });
            }
            Ok(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
        }
        Dtype::F16 => {
            let (chunks, rem) = view.data().as_chunks::<2>();
            if !rem.is_empty() {
                return Err(ModelError::Metadata {
                    message: format!("tensor {name} byte length not a multiple of 2"),
                });
            }
            Ok(chunks
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(ModelError::DtypeMismatch {
            name: name.to_owned(),
            expected: "F32 or F16",
            actual: format!("{other:?}"),
        }),
    }
}

fn read_i8(name: &str, view: safetensors::tensor::TensorView<'_>) -> Result<Vec<i8>, ModelError> {
    if view.dtype() != Dtype::I8 {
        return Err(ModelError::DtypeMismatch {
            name: name.to_owned(),
            expected: "I8",
            actual: format!("{:?}", view.dtype()),
        });
    }
    Ok(view.data().iter().map(|&b| b as i8).collect())
}

/// Read and validate `model.json` from a model directory.
pub fn read_metadata(dir: &Path) -> Result<ModelMetadata, ModelError> {
    let meta_path = dir.join("model.json");
    let metadata: ModelMetadata =
        serde_json::from_str(&fs::read_to_string(&meta_path)?).map_err(|e| {
            ModelError::Metadata {
                message: format!("{meta_path:?}: {e}"),
            }
        })?;
    if metadata.format != "spellman-model" {
        return Err(ModelError::Metadata {
            message: format!("unexpected format: {}", metadata.format),
        });
    }
    Ok(metadata)
}

/// Shared test fixture writer: a tiny synthetic model (D = 2^12) with two
/// nonzero weights so loading/validation paths have something real to chew on.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::route::{MODEL_LANGS, NUM_MODEL_LANGS};

    /// The fixture's folded table before quantization: Russian (column 0)
    /// and English (column 21) told apart by bucket 0.
    fn fixture_table(num_cols: usize) -> Vec<f32> {
        let d = 1usize << 12;
        let mut table = vec![0.0f32; (d + 1) * num_cols];
        table[0] = 5.0; // rus
        table[21] = -5.0; // eng
        table
    }

    /// The metadata half of the 32-column fixture.
    pub fn fixture_metadata() -> ModelMetadata {
        ModelMetadata {
            format: "spellman-model".into(),
            version: 3,
            canonicalize: true,
            lexical: true,
            languages: MODEL_LANGS.iter().map(|l| l.code().to_string()).collect(),
            log2_d: 12,
            hash: "fmix32".into(),
            seed: 0x9E37_79B9,
            n_min: 1,
            n_max: 3,
            theta: 0.3,
            quant: QuantSpec {
                dtype: "int8".into(),
                scheme: "column".into(),
            },
        }
    }

    /// Write a fixture with arbitrary `languages` (`1..=32`) in int8/column format.
    pub fn write_model_with_languages(dir: &std::path::Path, languages: &[Lang]) {
        let num_cols = languages.len();
        let table = fixture_table(num_cols);
        let mut scales = vec![0.0f32; num_cols];
        for (i, v) in table.iter().enumerate() {
            let s = &mut scales[i % num_cols];
            *s = s.max(v.abs());
        }
        for s in &mut scales {
            *s = if *s == 0.0 { 1.0 } else { *s / 127.0 };
        }
        let q: Vec<i8> = table
            .iter()
            .enumerate()
            .map(|(i, v)| (v / scales[i % num_cols]).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let bias = vec![0.0f32; num_cols];
        let mut meta = fixture_metadata();
        meta.languages = languages.iter().map(|l| l.code().to_string()).collect();
        std::fs::write(
            dir.join("model.json"),
            serde_json::to_string(&meta).unwrap(),
        )
        .unwrap();
        fn view<'a>(
            name: &'a str,
            dtype: safetensors::Dtype,
            shape: Vec<usize>,
            bytes: &'a [u8],
        ) -> (&'a str, safetensors::tensor::TensorView<'a>) {
            (
                name,
                safetensors::tensor::TensorView::new(dtype, shape, bytes).unwrap(),
            )
        }
        let q_bytes: Vec<u8> = q.iter().map(|&v| v as u8).collect();
        let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        safetensors::serialize_to_file(
            vec![
                view(
                    "P",
                    safetensors::Dtype::I8,
                    vec![table.len() / num_cols, num_cols],
                    &q_bytes,
                ),
                view("bias", safetensors::Dtype::F32, vec![num_cols], &bias_bytes),
                view(
                    "scales",
                    safetensors::Dtype::F32,
                    vec![num_cols],
                    &scales_bytes,
                ),
            ],
            None,
            &dir.join("model.safetensors"),
        )
        .unwrap();
    }

    /// Write the default 32-column fixture as int8/column.
    pub fn write_test_model(dir: &std::path::Path) {
        debug_assert_eq!(MODEL_LANGS.len(), NUM_MODEL_LANGS);
        write_model_with_languages(dir, MODEL_LANGS);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::route::NUM_MODEL_LANGS;

    fn rewrite_metadata(dir: &std::path::Path, edit: impl FnOnce(&mut ModelMetadata)) {
        let meta_path = dir.join("model.json");
        let mut meta: ModelMetadata =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        edit(&mut meta);
        std::fs::write(&meta_path, serde_json::to_string(&meta).unwrap()).unwrap();
    }

    #[test]
    fn loads_and_validates() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let model = Model::load(tmp.path()).unwrap();
        assert_eq!(model.num_buckets(), 4096);
        assert_eq!(model.pad_index(), 4096);
        assert_eq!(model.hasher.id, HashId::Fmix32);
        assert_eq!(model.features.n_max, 3);
        assert_eq!(model.languages.len(), NUM_MODEL_LANGS);
        assert_eq!(model.table.q.len(), 4097 * NUM_MODEL_LANGS);
        // The two nonzero cells are their own column maxima: ±127 × 5/127.
        assert_eq!((model.table.q[0], model.table.q[21]), (127, -127));
        assert!((f32::from(model.table.q[0]) * model.table.scales[0] - 5.0).abs() < 1e-5);
        assert!((f32::from(model.table.q[21]) * model.table.scales[21] + 5.0).abs() < 1e-5);
        // The padding row is all-zero.
        assert!(
            model.table.q[4096 * NUM_MODEL_LANGS..]
                .iter()
                .all(|&v| v == 0)
        );
    }

    #[test]
    fn loads_legacy_30_column_model() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy: Vec<Lang> = Lang::ALL[..26]
            .iter()
            .copied()
            .chain([Lang::Cmn, Lang::Jpn, Lang::Hin, Lang::Ara])
            .collect();
        assert_eq!(legacy.len(), 30);
        test_support::write_model_with_languages(tmp.path(), &legacy);
        let model = Model::load(tmp.path()).unwrap();
        assert_eq!(model.languages, legacy);
        assert_eq!(model.table.q.len(), 4097 * 30);
        assert_eq!(model.table.scales.len(), 30);
        assert_eq!(model.bias.len(), 30);
    }

    #[test]
    fn rejects_invalid_inventory() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        rewrite_metadata(tmp.path(), |meta| meta.languages[0] = "zzz".into());
        assert!(Model::load(tmp.path()).is_err());

        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        rewrite_metadata(tmp.path(), |meta| meta.languages[1] = "rus".into());
        assert!(Model::load(tmp.path()).is_err());

        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        rewrite_metadata(tmp.path(), |meta| meta.languages.clear());
        assert!(Model::load(tmp.path()).is_err());

        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        rewrite_metadata(tmp.path(), |meta| meta.languages.push("hye".into()));
        assert!(Model::load(tmp.path()).is_err());
    }

    #[test]
    fn rejects_every_storage_but_int8_column() {
        // f16, row-scaled int8 and fp8 artifacts — and older exports with no
        // `quant` block at all — fail with the re-export hint, before any
        // tensor is read.
        for (dtype, scheme) in [
            ("float16", "none"),
            ("int8", "row"),
            ("fp8e4m3", "row"),
            ("fp8e4m3", "column"),
            ("int8", "banana"),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            test_support::write_test_model(tmp.path());
            rewrite_metadata(tmp.path(), |meta| {
                meta.quant = QuantSpec {
                    dtype: dtype.into(),
                    scheme: scheme.into(),
                };
            });
            let err = Model::load(tmp.path()).unwrap_err().to_string();
            assert!(err.contains("int8/column"), "{dtype}/{scheme}: {err}");
        }
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let meta_path = tmp.path().join("model.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        json.as_object_mut().unwrap().remove("quant");
        std::fs::write(&meta_path, json.to_string()).unwrap();
        let err = Model::load(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("float16/none"), "no quant block: {err}");
    }

    #[test]
    fn loads_from_safetensors_bytes_and_f16_params() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        let meta = read_metadata(tmp.path()).unwrap();
        let bytes = std::fs::read(tmp.path().join("model.safetensors")).unwrap();
        let model = Model::from_safetensors_bytes(meta.clone(), &bytes).unwrap();
        assert_eq!(model.table.q[0], 127);
        assert_eq!(model.table.q[21], -127);

        // Also verify F16 scales/bias decoding: 1.0_f16 = 0x3C00, -0.5_f16 = 0xB800.
        let d = 1usize << meta.log2_d;
        let q = vec![0i8; (d + 1) * NUM_MODEL_LANGS];
        let scales_f16 = [0x3C00u16; NUM_MODEL_LANGS];
        let bias_f16 = [0xB800u16; NUM_MODEL_LANGS];
        let q_bytes: Vec<u8> = q.iter().map(|&v| v as u8).collect();
        let scales_bytes: Vec<u8> = scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bias_bytes: Vec<u8> = bias_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let st_bytes = safetensors::serialize(
            vec![
                (
                    "P",
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::I8,
                        vec![d + 1, NUM_MODEL_LANGS],
                        &q_bytes,
                    )
                    .unwrap(),
                ),
                (
                    "scales",
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F16,
                        vec![NUM_MODEL_LANGS],
                        &scales_bytes,
                    )
                    .unwrap(),
                ),
                (
                    "bias",
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F16,
                        vec![NUM_MODEL_LANGS],
                        &bias_bytes,
                    )
                    .unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        let model = Model::from_safetensors_bytes(meta, &st_bytes).unwrap();
        assert_eq!(model.table.scales[0], 1.0);
        assert_eq!(model.bias[0], -0.5);
    }

    #[test]
    fn f16_to_f32_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        // Smallest positive subnormal: 2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        // Largest subnormal: (1023/1024) * 2^-14
        assert_eq!(f16_to_f32(0x03FF), (1023.0 / 1024.0) * 2.0f32.powi(-14));
        // Smallest normal: 2^-14
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
    }

    #[test]
    fn rejects_version_2_model() {
        let tmp = tempfile::tempdir().unwrap();
        test_support::write_test_model(tmp.path());
        rewrite_metadata(tmp.path(), |meta| {
            meta.version = 2;
            meta.lexical = false;
        });
        let err = Model::load(tmp.path()).unwrap_err();
        assert!(err.to_string().contains("version 3"), "got: {err}");
        // A v3 artifact without the lexical flag is equally rejected.
        rewrite_metadata(tmp.path(), |meta| meta.version = 3);
        assert!(Model::load(tmp.path()).is_err());
    }
}
