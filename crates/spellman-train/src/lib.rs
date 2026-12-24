//! Pure-Rust SIMD-accelerated CPU trainer for spellman language detectors.
//!
//! Reads sharded Parquet (zstd/snappy/gzip, `Utf8`/`LargeUtf8`/`Utf8View`),
//! JSONL, or TSV datasets without retaining raw strings in memory, trains a
//! folded linear embedding model using `fearless_simd` + `rayon` with exact
//! `LazyAdamW` (or dense AdamW), calibrates `theta`, runs the int8/column
//! quantization validation gate, and writes `model.json` +
//! `model.safetensors` ready for `spellman-detector`.

pub mod data;
pub mod quantize;
pub mod rng;
pub mod simd_ops;
pub mod trainer;

pub use data::{DataError, LoadOptions, Ragged};
pub use quantize::{ExportError, export_model};
pub use trainer::{EpochMetrics, SpellmanTrainer, TrainConfig};
