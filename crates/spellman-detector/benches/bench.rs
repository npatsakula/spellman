//! Benchmarks: feature extraction, SIMD kernels, and CPU detection throughput.
//!
//! Model-dependent benchmarks run only when `SPELLMAN_MODEL` points at an
//! exported model directory; the feature pipeline, SIMD gather-accumulate
//! kernel, and synthetic end-to-end detector are benchmarked standalone.

use std::path::PathBuf;

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use fearless_simd::Level;
use rayon::prelude::*;
use spellman_detector::features::{
    FeatureConfig, WordClass, bucket_tokens, classify_word, push_packed_tokens_routed, token_keys,
};
use spellman_detector::hash::FeatureHasher;
use spellman_detector::model::{ColumnInt8, Model, ModelMetadata, QuantSpec};
use spellman_detector::simd::{TableRow, accumulate_tokens, accumulate_tokens_scalar};
use spellman_detector::{Detector, MODEL_LANGS, NUM_MODEL_LANGS};

const RUS_TEXT: &str = "Съешь ещё этих мягких французских булок да выпей же чаю. \
    Съешь ещё этих мягких французских булок да выпей же чаю. \
    Быстрая бурая лиса прыгает через ленивую собаку.";

const ENG_TEXT: &str = "The quick brown fox jumps over the lazy dog. \
    Pack my box with five dozen liquor jugs. \
    How vexingly quick daft zebras jump when the sun rises.";

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn bench_token_keys(c: &mut Criterion) {
    let cfg = FeatureConfig::default();
    let mut group = c.benchmark_group("token_keys");
    for (name, text) in [("rus", RUS_TEXT), ("eng", ENG_TEXT)] {
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_with_input(BenchmarkId::new("pangrams", name), &text, |b, text| {
            b.iter(|| black_box(token_keys(black_box(text), black_box(&cfg)).len()))
        });
    }
    group.finish();
}

fn bench_bucket_tokens(c: &mut Criterion) {
    let cfg = FeatureConfig::default();
    let hasher = FeatureHasher::default();
    let mut group = c.benchmark_group("bucket_tokens");
    group.throughput(Throughput::Bytes(RUS_TEXT.len() as u64));
    group.bench_function("rus fmix32 d17", |b| {
        b.iter(|| {
            black_box(bucket_tokens(
                black_box(RUS_TEXT),
                black_box(&cfg),
                black_box(&hasher),
                17,
            ))
            .len()
        })
    });
    group.finish();
}

fn bench_classify(c: &mut Criterion) {
    let mut group = c.benchmark_group("classify");
    group.throughput(Throughput::Bytes(RUS_TEXT.len() as u64));
    group.bench_function("rus words", |b| {
        b.iter(|| {
            let mut real = 0usize;
            for w in black_box(RUS_TEXT).split_whitespace() {
                let w = w.strip_prefix('#').unwrap_or(w);
                if !w.is_empty() && classify_word(w) == WordClass::Word {
                    real += 1;
                }
            }
            real
        })
    });
    group.finish();
}

fn bench_routed_indices(c: &mut Criterion) {
    let cfg = FeatureConfig::default();
    let hasher = FeatureHasher::default();
    let level = Level::new();
    let mut out = Vec::with_capacity(1024);
    let mut group = c.benchmark_group("routed_indices");
    group.throughput(Throughput::Bytes(RUS_TEXT.len() as u64));
    group.bench_function("rus fmix32 d18", |b| {
        b.iter(|| {
            out.clear();
            black_box(push_packed_tokens_routed(
                black_box(RUS_TEXT),
                black_box(&cfg),
                black_box(&hasher),
                18,
                level,
                &mut out,
            ))
        })
    });
    group.finish();
}

fn bench_hash_stage(c: &mut Criterion) {
    let hasher = FeatureHasher::default();
    let level = Level::new();
    let keys: Vec<u64> = token_keys(RUS_TEXT, &FeatureConfig::default())
        .into_iter()
        .cycle()
        .take(1024)
        .collect();
    let mut dst = vec![0u32; 1024];
    let mut group = c.benchmark_group("hash_stage");
    group.throughput(Throughput::Elements(keys.len() as u64));
    group.bench_function("scalar per-key", |b| {
        b.iter(|| {
            for (d, &k) in dst.iter_mut().zip(&keys) {
                *d = black_box(hasher.packed_token(black_box(k), 18));
            }
        })
    });
    group.bench_function("fearless_simd slice", |b| {
        b.iter(|| hasher.packed_tokens(black_box(&keys), 18, &mut dst, level))
    });
    group.finish();
}

fn bench_accumulate(c: &mut Criterion) {
    let log2_d = 18u32;
    let d = 1usize << log2_d;
    let mask = (d - 1) as u32;
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut table = vec![TableRow::default(); d];
    for row in &mut table {
        for v in &mut row.0[..NUM_MODEL_LANGS] {
            *v = (xorshift64(&mut state) & 0xff) as i8;
        }
    }
    let uniform_tokens: Vec<u32> = (0..1024)
        .map(|_| {
            let r = xorshift64(&mut state) as u32;
            (r & mask) | (r & (1u32 << 31))
        })
        .collect();
    // Zipfian-like hot-cache distribution: 80% in 256 rows (8 KiB L1),
    // 20% scattered across the full 8 MiB table.
    let zipf_tokens: Vec<u32> = (0..1024)
        .map(|_| {
            let r = xorshift64(&mut state) as u32;
            let bucket = if (r & 0xf) < 13 { r & 0xff } else { r & mask };
            bucket | (r & (1u32 << 31))
        })
        .collect();

    let level = Level::new();
    let mut group = c.benchmark_group("accumulate");
    for n in [64usize, 256, 1024] {
        let tokens = &uniform_tokens[..n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("fearless_simd", n), &tokens, |b, toks| {
            b.iter(|| black_box(accumulate_tokens(level, black_box(&table), black_box(toks))))
        });
        group.bench_with_input(BenchmarkId::new("scalar", n), &tokens, |b, toks| {
            b.iter(|| black_box(accumulate_tokens_scalar(black_box(&table), black_box(toks))))
        });
    }
    let hot = &zipf_tokens[..1024];
    group.throughput(Throughput::Elements(1024));
    group.bench_with_input(
        BenchmarkId::new("fearless_simd_hot", 1024),
        &hot,
        |b, toks| {
            b.iter(|| black_box(accumulate_tokens(level, black_box(&table), black_box(toks))))
        },
    );
    group.finish();
}

fn synthetic_detector(log2_d: u32) -> Detector {
    let d = 1usize << log2_d;
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut q = vec![0i8; (d + 1) * NUM_MODEL_LANGS];
    for v in &mut q[..d * NUM_MODEL_LANGS] {
        *v = (xorshift64(&mut state) & 0xff) as i8;
    }
    let scales = vec![0.01f32; NUM_MODEL_LANGS];
    let bias = vec![0.0f32; NUM_MODEL_LANGS];
    let model = Model {
        metadata: ModelMetadata {
            format: "spellman-model".into(),
            version: 3,
            languages: MODEL_LANGS.iter().map(|l| l.code().to_string()).collect(),
            log2_d,
            hash: "fmix32".into(),
            seed: 0x9E37_79B9,
            n_min: 1,
            n_max: 5,
            canonicalize: true,
            lexical: true,
            theta: 0.67,
            quant: QuantSpec {
                dtype: "int8".into(),
                scheme: "column".into(),
            },
        },
        languages: MODEL_LANGS.to_vec(),
        table: ColumnInt8 { q, scales },
        bias,
        log2_d,
        features: FeatureConfig::default(),
        hasher: FeatureHasher::default(),
    };
    Detector::from_model(model)
}

fn bench_detect_synthetic(c: &mut Criterion) {
    let detector = synthetic_detector(18);
    let batch_size = 512usize;
    let texts: Vec<&str> = std::iter::repeat_n(RUS_TEXT, batch_size / 2)
        .chain(std::iter::repeat_n(ENG_TEXT, batch_size / 2))
        .collect();
    let bytes: u64 = texts.iter().map(|t| t.len() as u64).sum();
    let short_text = "Привет @nick, как дела?";
    let long_text = RUS_TEXT.repeat(20);

    let mut group = c.benchmark_group("detect_synthetic");
    group.throughput(Throughput::Bytes(short_text.len() as u64));
    group.bench_function("single_short", |b| {
        b.iter(|| black_box(detector.detect(black_box(short_text))))
    });
    group.throughput(Throughput::Bytes(RUS_TEXT.len() as u64));
    group.bench_function("single_rus", |b| {
        b.iter(|| black_box(detector.detect(black_box(RUS_TEXT))))
    });
    group.throughput(Throughput::Bytes(long_text.len() as u64));
    group.bench_function("single_long", |b| {
        b.iter(|| black_box(detector.detect(black_box(long_text.as_str()))))
    });
    group.throughput(Throughput::Bytes(bytes));
    group.bench_function("batch_seq_512", |b| {
        b.iter(|| black_box(detector.detect_batch(black_box(&texts))))
    });
    group.bench_function("batch_par_512", |b| {
        b.iter(|| {
            black_box(
                black_box(&texts)
                    .par_iter()
                    .with_min_len(64)
                    .map(|t| detector.detect(t))
                    .collect::<Vec<_>>(),
            )
        })
    });
    group.finish();
}

fn bench_detect(c: &mut Criterion) {
    let Ok(model_dir) = std::env::var("SPELLMAN_MODEL") else {
        return;
    };
    let detector = Detector::load(&PathBuf::from(&model_dir)).expect("load spellman model");

    let batch_size = 512usize;
    let texts: Vec<&str> = std::iter::repeat_n(RUS_TEXT, batch_size / 2)
        .chain(std::iter::repeat_n(ENG_TEXT, batch_size / 2))
        .collect();
    let bytes: u64 = texts.iter().map(|t| t.len() as u64).sum();

    let mut group = c.benchmark_group("detect");
    group.throughput(Throughput::Bytes(bytes));
    group.bench_function("batch_seq_512", |b| {
        b.iter(|| black_box(detector.detect_batch(black_box(&texts))))
    });
    group.bench_function("batch_par_512", |b| {
        b.iter(|| {
            black_box(
                black_box(&texts)
                    .par_iter()
                    .with_min_len(64)
                    .map(|t| detector.detect(t))
                    .collect::<Vec<_>>(),
            )
        })
    });
    group.throughput(Throughput::Bytes(RUS_TEXT.len() as u64));
    group.bench_function("single_rus", |b| {
        b.iter(|| black_box(detector.detect(black_box(RUS_TEXT))))
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_token_keys,
    bench_bucket_tokens,
    bench_classify,
    bench_routed_indices,
    bench_hash_stage,
    bench_accumulate,
    bench_detect_synthetic,
    bench_detect
);
criterion_main!(benches);
