# spellman

**Fast, tiny language detection with first-class Cyrillic coverage.**

spellman tells you what language a text is written in. It covers 42
languages — twenty-one Cyrillic-script languages, eleven Latin-script
languages, and ten direct-script languages — and it is built for the
text that actually breaks language detectors: tweets, chat messages,
comments, two-word utterances, and closely-related language pairs like
Russian/Ukrainian or Bulgarian/Macedonian.

- **~99% accuracy** on out-of-domain sentences, **~95%** on real
  ≤19-character utterances — the regime where general detectors drop to
  70–85% ([full benchmarks](docs/benchmarks.md))
- **~0.34 µs per document on one core** (~2.9M docs/s on Tatoeba),
  **~0.02–0.04 µs across all cores** (27–40M docs/s) — two orders of magnitude
  faster than fastText-class models
- **7.9 MB model**, pure Rust, no runtime dependencies beyond the crate
- MIT licensed, and the training data is commercially clean: no
  non-commercial upstream survives the license audit

## Quick start

```bash
cargo install spellman-cli   # installs the `spellman` binary
```

The model comes from the Hugging Face Hub through the standard HF cache
(first call downloads ~9 MB, later calls replay it):

```bash
echo "Съешь ещё этих мягких французских булок" | spellman detect --model hf:vpermilp/spellman
printf 'Қазақша\nHello\n' | spellman detect --model hf:vpermilp/spellman --lines   # kaz / eng
```

From Rust (`cargo add spellman-detector`):

```rust
use spellman_detector::Detector;

// Immutable, Send + Sync — share one instance across threads.
let detector = Detector::from_hub()?;

// One document of any length (`None` if no supported-script letters).
if let Some(d) = detector.detect("Съешь ещё этих мягких французских булок") {
    println!("{d} ({:.2})", d.confidence); // rus_Cyrl (0.99)
}

// Sequential batch (share `&Detector` across threads or `rayon` for parallel batches).
let seq = detector.detect_batch(&["Привет", "Hello"]);

// Multi-language documents: quotes and language switches, ignoring lone loanwords.
let text = "Он сказал: \"This is not going to work at all\", и вышел.";
let spans = detector.detect_spans(text);
let shares = spellman_detector::summarize_spans(text, &spans);
```

A local model directory works too (`Detector::load`), and the language
inventory is re-exported as `spellman_detector::Lang`. Inference is pure
Rust, CPU-only SIMD with no external runtime dependencies or C toolchain
requirements.

## Languages

| group | languages |
|---|---|
| East Slavic | Russian, Ukrainian, Belarusian |
| South Slavic | Bulgarian, Macedonian, Serbian (Cyrillic / Latin) |
| Turkic | Kazakh (Cyrillic / Latin), Kyrgyz, Uzbek (Cyrillic / Latin), Tatar, Bashkir, Chuvash, Yakut (Sakha), Tuvan, Azerbaijani (Latin / Cyrillic), Turkish, Turkmen (Latin / Cyrillic) |
| Other Cyrillic | Tajik, Mongolian, Ossetic, Chechen, Udmurt, Meadow Mari, Komi-Zyrian |
| Other Latin | English, Spanish, French, Portuguese, German, Italian, Polish, Romanian |
| Script-routed | Mandarin, Japanese, Hindi, Arabic, Armenian, Georgian, Korean, Greek, Hebrew, Thai (detected by script alone) |

The Cyrillic minority languages (Yakut, Tuvan, Udmurt, Komi, Mari,
Ossetic, Chechen…) are a deliberate focus: spellman was trained on
~900k rows of real news, library, Telegram and VK text collected for
them (published as the open [`vpermilp/lid-*`
datasets](https://huggingface.co/datasets/vpermilp/lid-sah)), so they
score F1 0.99–1.00 rather than being absent or noise.

## Accuracy

Highlights against the strongest available baselines, on identical eval
rows (v16 model; every number and the methodology in
[docs/benchmarks.md](docs/benchmarks.md)):

| eval | spellman | GlotLID v3 | fastText lid.176 | lingua (high) |
|---|---|---|---|---|
| Tatoeba, clean out-of-domain sentences | 99.1% | **99.3%** | 94.9% | 97.7%¹ |
| wild Russian tweets | **96.6%** | 82.7% | 90.4% | — |
| real short utterances (≤19 chars) | **95.8%** | 71.3% | 84.3% | — |
| single words (the hardest rung) | **72.0%** | 43.9% | 59.0% | — |
| held-out mix, 719k rows of all registers | **98.7%** | 92.9% | 82.0% | 90.3%¹² |

¹ on the subset of our languages lingua supports (17/30).
² lingua was last measured on the v14 test split (719,255 rows).

The pattern: on clean long text every good detector works, and GlotLID's
enormous training set keeps a 0.2pp lead on Tatoeba. Everywhere else —
short text, wild register, close Cyrillic pairs, minority languages —
spellman leads by 5–30 points while running ~100× faster than the
fastText-class models and ~60× faster than lingua (one thread each).

## Speed

Detection time on Tatoeba (37,051 sentences, `spellman eval`):

| CPU | one thread | all cores | throughput (all cores) |
|---|---|---|---|
| Apple M4 Max (14 cores) | **0.34 µs/doc** | 0.04 µs/doc | ~26.7M docs/s |
| AMD Ryzen 9 7950X3D (16C/32T) | **0.34 µs/doc** | **0.02 µs/doc** | **~40.5M docs/s** |

Model load takes 1.7–3.8 ms. Single-document latency is 0.3–0.4 µs for short
sentences (`spellman bench`) and 0.94–1.05 µs for a ~300-byte paragraph, with
steady-state parallel batches reaching 0.03–0.04 µs/doc.
For multi-core workloads, share one `&Detector` (or `Arc<Detector>`) across
threads — e.g. with `rayon`: `texts.par_iter().with_min_len(64).map(|t| detector.detect(t))`.

See [docs/benchmarks.md](docs/benchmarks.md) for accuracy and baseline
comparisons against other detectors, and [docs/design.md](docs/design.md) for
implementation details.

## How it works

A fastText-style linear model, engineered for the close-pair problem:
canonicalizing tokenizer (URLs, @mentions and numbers become sentinels
so they stop outvoting real words), char 1–5-grams plus whole-word and
word-bigram features, signed feature hashing into 2^18 buckets, and a
confidence threshold θ calibrated so the `is_uncertain` flag actually
predicts errors. Details, measurements and the design rationale:
[docs/design.md](docs/design.md).

## Training data & pure-Rust trainer

The published training mix (4.2M rows, 26 languages) and model weights live at
[vpermilp/spellman](https://huggingface.co/datasets/vpermilp/spellman).
Frozen evaluation TSVs live in [`eval/`](eval).

Training is available in pure Rust via [`crates/spellman-train`](crates/spellman-train)
(CPU-only, zero Python or GPU dependencies):

```bash
# Train from a Parquet dataset directory (data/{train,val,test}-*.parquet)
cargo run --release -p spellman-train -- --data /path/to/dataset --out model

# Quick run from a single TSV/JSONL/Parquet file with stratified val split
cargo run --release -p spellman-train -- --train eval/tatoeba_eval.tsv --val-fraction 0.1 --out model
```

## FAQ

**Why not just extend whichlang with more languages?**
whichlang can be retrained — its repo ships the notebook that fits its
logistic regression and regenerates `weights.rs` — but its featurizer is
structurally Latin-only: character n-grams are emitted solely for ASCII
bytes (packed one byte per char into a u32), while every non-ASCII
character contributes just two coarse features — its 128-codepoint
Unicode block and a class from a hardcoded Latin-1/Japanese list. Its
one Cyrillic language, Russian, is effectively recognized as "the
Cyrillic block", which works only because it has no Cyrillic neighbors;
ru/be/uk or kk/ky/tt/ba would collapse onto the same features no matter
how you retrain. Fixing that means redesigning tokenization, hashing and
capacity — which is this project. The other hard part is the data:
close pairs need curated corpora and hygiene (a `җ` in a Bashkir row is
Tatar contamination; a `ҡ` is genuine Bashkir), and whichlang's notebook
consumes a single prepared Tatoeba dump. It covers 10 of our 30 classes
and scores 27% on this workload counting its missing languages as
errors.

**Do I need a GPU?** No — inference is pure-Rust CPU-only SIMD.

**What about languages outside the 30?** Out of scope by design;
GlotLID (2,102 labels) is the right tool for broad coverage, at ~100×
the latency.

## License

MIT. Training data licenses are tabulated per-upstream in the
[dataset card](https://huggingface.co/datasets/vpermilp/spellman); no
non-commercial source remains.

## References

Weinberger et al. 2009 (feature hashing); the fastText "Bag of Tricks"
line (Joulin et al. 2016; GlotLID / OpenLID are the current open-LID
SOTA); rurban/SMHasher hash-quality tables; the FineWeb-2 report
(arXiv:2506.20920); DSL shared-task results on bg/mk-class pairs.

[whichlang]: https://github.com/quickwit-oss/whichlang
[lingua]: https://github.com/pemistahl/lingua-rs
