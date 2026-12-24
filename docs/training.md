# spellman — training guide

Training runs in pure safe Rust via [`crates/spellman-train`](../crates/spellman-train)
(`fearless_simd` + `rayon`, zero Python/GPU dependencies). It reuses
`spellman-detector`'s exact tokenizer, canonicalizer, and SIMD hasher, and
exports `v3` `int8/column` models directly loadable by `Detector::load` and
`spellman`.

Architecture and feature-space rationale live in [design.md](design.md);
shipped accuracy and historical dataset-curation experiments live in
[benchmarks.md](benchmarks.md) and [experiments.md](experiments.md).

## Quick start

```bash
# Train from a Parquet dataset directory (data/{train,val,test}-*.parquet)
cargo run --release -p spellman-train -- --data /path/to/dataset --out model

# Quick run from a single TSV/JSONL/Parquet file with a stratified 10% val split
cargo run --release -p spellman-train -- \
  --train eval/tatoeba_eval.tsv \
  --val-fraction 0.1 \
  --per-lang-cap 0 \
  --epochs 3 \
  --out /tmp/spellman-smoke
```

## Input formats

Supported formats (auto-detected by extension):

- **Parquet** (`.parquet`): multi-shard or single file; `zstd`, `snap`, and
  `flate2` compressions; `Utf8`, `LargeUtf8`, and `Utf8View` string columns
  named `lang` and `text`.
- **JSONL** (`.jsonl`, `.ndjson`): `{"lang":"rus","text":"..."}` per line.
- **TSV** (`.tsv`): `lang<TAB>text` per line.

When using `--data DIR`, splits are discovered in order:
`data/{split}-*.parquet`, `{split}-*.parquet`, `data/{split}.parquet`,
`{split}.parquet`, `{split}.jsonl`, `{split}.ndjson`, `{split}.tsv`. Explicit
paths can also be passed via `--train`, `--val`, and `--test` (directories
expand to sorted supported files inside).

### Streaming & 2-pass capping

- Raw strings are never retained in memory.
- Pass 1 projects only the `lang` column to count per-language rows and build
  compact keep-bitsets for `--per-lang-cap`, `--cap-override LANG=N`, and
  `--val-fraction`.
- Pass 2 streams `("lang", "text")` in 65,536-row chunks, featurizes kept rows
  in parallel via `rayon`, and packs them into a flat `Ragged` buffer
  (`tokens: Vec<u32>`, `offsets: Vec<u64>`, `y: Vec<u8>`).

## Key CLI options

Defaults match the shipped v16 recipe:

| flag | default | meaning |
|---|---|---|
| `--log2-d` | `18` | bucket count `D = 2^log2_d` |
| `--hash-id` | `fmix32` | `fmix32`, `murmur2`, or `multiply_shift` |
| `--seed` | `2654435769` | hash seed baked into model metadata (`0x9E3779B9`) |
| `--train-seed` | `--seed` | PRNG seed for balancing, shuffling, and head init |
| `--dim` | `128` | embedding dimension |
| `--epochs` | `6` | training epochs |
| `--batch-size` | `256` | mini-batch size |
| `--k` | `512` | max tokens per document during training (`0` = uncapped) |
| `--lr` | `0.05` | initial AdamW LR (linear decay to `1e-5`) |
| `--weight-decay` | `0.01` | decoupled AdamW weight decay |
| `--per-lang-cap` | `120000` | max train rows per language (`0` = uncapped) |
| `--cap-override` | none | repeatable `LANG=N` override |
| `--lexical-dropout` | `0.0` | per-row/epoch probability of dropping word unigram/bigram keys |
| `--dense` | off | dense AdamW over previously-touched rows instead of sparse `LazyAdamW` |
| `--quant-max-drop` | `0.2` | max allowed val-accuracy drop (pp) after int8/column quantization |
| `--hash-stats` | off | print distinct-key chi-square bucket spread on first 20k train rows |
| `--threads` | `0` | rayon worker threads (`0` = auto) |

## Training & export pipeline

1. **Model**: zero-initialized embedding table `E [D, dim]` (so untrained
   buckets fold to exactly zero), signed mean-pool, linear head `W [32, dim] + b [32]`,
   softmax cross-entropy.
2. **Parallel SIMD optimizer**: `fearless_simd` `f32x8` kernels with lock-free
   bucket-sharded stripes (`<= 32` disjoint stripes). Default mode uses exact
   `LazyAdamW` (precomputed `log_keep` prefix sum for exact decoupled weight
   decay); `--dense` applies dense AdamW to all previously-touched rows.
3. **Calibration**: `theta` is set to the 5th percentile of final validation
   prediction confidences (linear interpolation).
4. **Export & gate**: folds `P = E · W^T` in parallel, rounds to IEEE-754 f16,
   quantizes symmetrically per column to `int8` with `f32` `scales` and `bias`,
   verifies validation drop `<= --quant-max-drop`, and writes `model.json` +
   `model.safetensors`.

## Dataset prep (`crates/spellman-data`)

Fetching, script/orthographic filtering, Kazakh Cyrillic→Latin multi-orthography
transliteration, `algo=6` diverse selection, twin-aware hygiene, eval holdout
exclusion, wild/short augmentation, and script-balanced Parquet mixing all run
in pure Rust via [`crates/spellman-data`](../crates/spellman-data) (no Python
or Polars — reuses the workspace's `arrow`/`parquet`/`ureq`/`rayon` stack with
HTTP `Range` streaming for remote Hugging Face Parquet shards).

```bash
# Validate schema, languages, scripts, and commercial-clean licenses
cargo run --release -p spellman-data -- validate recipes/v17.json

# Fetch & cache shards, optionally judge/clean, then mix into data/{train,val,test}-*.parquet
cargo run --release -p spellman-data -- fetch recipes/v17.json --cache data-cache
cargo run --release -p spellman-data -- clean recipes/v17.json --cache data-cache --model model
cargo run --release -p spellman-data -- mix   recipes/v17.json --cache data-cache --out data/v17

# Train the 32-column v17 model (symmetric short-augment Exp D config)
cargo run --release -p spellman-train -- \
  --data data/v17 \
  --per-lang-cap 0 \
  --epochs 10 \
  --lexical-dropout 0.2 \
  --out model-v17
```

See [v17-datasets.md](v17-datasets.md) for the audited dataset inventory,
rejected non-commercial traps, and per-script hygiene rules.

## Evaluating an exported model

```bash
# Multi-file eval + throughput
cargo run --release -p spellman-cli -- --model model eval eval/tatoeba_eval.tsv

# Granularity ladder (word/pair/triple/text), length buckets, F1, confusions
cargo run --release -p spellman-detector --bin assess -- --model model eval/tatoeba_eval.tsv
```

The published training dataset (4.2M rows, 26 languages) lives at
[vpermilp/spellman](https://huggingface.co/datasets/vpermilp/spellman).
Historical corpus-fetching and hygiene experiment notes remain in
[experiments.md](experiments.md).
