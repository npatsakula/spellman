# spellman — design document

How the detector works, why each piece is the way it is, and which
optimizations were measured. The companion [training guide](training.md)
covers the data pipeline that produces the shipped model.

## Scope and goals

42 languages: 21 Cyrillic-script and 11 Latin-script languages occupying
the exact 32-byte folded SIMD row (`MODEL_LANGS`), plus 10 direct-script
languages resolved by the script router with zero model columns
(exact inventory: `crates/spellman-language/src/lib.rs`, one macro row
per language). The design target is the regime where general-purpose
detectors fail:

- **Closely-related Cyrillic pairs** — ru/be/uk, bg/mk/sr, kk/ky/tt/ba,
  udm/mhr/kpv: languages sharing most of their lexicon core, separated by
  affixes, signature letters and function words.
- **Wild short text** — tweets, comments, search queries: URLs, @mentions,
  emails, digit runs, casing chaos, mixed scripts; not clean Wikipedia
  paragraphs.
- **CPU speed** — scoring must be table lookups, not matrix multiplies, so
  bulk classification is I/O-bound rather than compute-bound.

Successor to [whichlang]'s design (hashed char n-grams → linear model),
rebuilt on every layer: features, hashing, model capacity, and inference.

## Inventory and script routing

`spellman-language` is a dependency-free crate: one `languages!` macro table
defines every language — variant name (its ISO 639-3 code, also the
model-column order), ISO 639-1 and NLLB-200 codes where they exist, English
name, localized names, primary script, flag emoji (Whisper codes are
deliberately not stored: for every covered language Whisper's code IS the
ISO 639-1 code). Everything else is
generated; adding a language is adding a row.

Routing happens before any model runs (`crates/spellman-detector/src/route.rs`):

- kana anywhere → **jpn** (Japanese mixes kanji with kana; kana is the
  unique marker even when kanji dominates the letter count);
- otherwise, when only Latin/Cyrillic characters appear (fast path), the
  majority wins (ties go to Cyrillic); when any direct-script character
  appears, majority count across all non-Kana scripts decides (ties favor
  rarer scripts in declaration order: Han < Devanagari < Arabic < Armenian <
  Georgian < Hangul < Greek < Hebrew < Thai);
- no supported-script letters → `None` (`und` in the CLI).

Script-unique languages never reach a model and do not occupy columns in
new 32-column models (`MODEL_LANGS`: Cyrillic 0..21, Latin 21..32). The
loader accepts any `1..=32` unique `Lang` codes from `model.json`, so both
legacy 30-column v3 models and new 32-column models load with zero SIMD
overhead inside the fixed 32-byte `TableRow`.

`Detector::detect` returns `Option<Detection>` (`None` when no
supported-script letters are present), where both `Detection::lang: Lang`
and `Detection::script: Script` are non-optional — no dual `Option`s or
impossible `(Some, None)` states. `Lang` lists all supported writing
systems via `Lang::scripts()` (primary first, e.g. `&[Cyrillic, Latin]`
for Serbian, Kazakh, and Uzbek) with parallel NLLB-200 / FLORES-style
codes via `nllb_codes()` / `nllb_for(script)` / `Lang::from_nllb`.
`Script` exposes ISO 15924 four-letter codes (`code()` / `iso_15924()`,
`Display`, `FromStr`, with `Script::Kana` mapping to `"Jpan"`), and
`Detection` provides `nllb()`, `Display` (formatted as the NLLB code),
and `bcp47()` (e.g. `"ru-Cyrl"`, `"kk-Latn"`, `"sah-Cyrl"`).

## Feature pipeline

Implemented in `crates/spellman-detector/src/features.rs`, frozen by
`crates/spellman-detector/fixtures/hash_vectors.json`, and reused directly by
`crates/spellman-train`. Pipeline per document:

```
text ─▶ whitespace split ─▶ per-word: strip leading '#', classify, lowercase
    ─▶ wrap in BOW/EOW boundary markers
    ─▶ char n-grams, n = 1..=5, over the wrapped sequence
    ─▶ packed u64 keys ─▶ (bucket, sign) via feature hashing
```

### Word classification (canonicalization)

Wild text is full of tokens whose *content* is arbitrary but whose *class*
is meaningful: URLs, emails, @mentions, digit-bearing ASCII tokens. A
25-char URL generates ~125 n-grams — one link would outweigh four real
words in the mean-pool. Each whitespace-delimited word is classified
(pure ASCII byte checks, no regex) and canonical classes pack as a single
private-use sentinel codepoint:

| class | example | sentinel |
|---|---|---|
| mention | `@user_2020` | `U+E003` |
| URL prefix | `https://t.co/x3f…`, `www.…` | `U+E001` |
| email | `user@mail.ru` | `U+E002` |
| digit-bearing ASCII | `2020`, `3.5.2`, `100px` | `U+E004` |
| bare ASCII domain | `example.com` (alphabetic TLD ≥ 2) | `U+E001` |
| everything else | real word, packed as-is | — |

A canonicalized word packs as `[BOW, sentinel, EOW]` — ~30 neutral anchor
n-grams regardless of the random tail. Evaluation order is part of the
contract: mention → URL prefix → email → digit-bearing ASCII → bare domain
→ word.

Guards, each deliberate:

- **ASCII-only rules.** Cyrillic dotted abbreviations (`т.е.`) and
  digit-bearing Cyrillic words (`миллион2020`) are real language evidence
  and always pass through as words.
- **`#` stripped from hashtags** — `#красноярск` keeps its word.
- **Domain rule requires an alphabetic TLD of length ≥ 2** — `t.co` is a
  URL, `U.S.A.` is a word (its final label is a single letter).
- **Mention/URL/email tails never reach the n-gram pool**, so the
  augmentor only needs to target what canonicalization cannot: register
  (casing, elongation, slang loans) and emoji/hashtag noise.

Measured against regex alternatives for the classifier: 29 ns/word
hand-rolled vs 67 ns/word for a 5-alternative DFA `is_match` and 83 ns with
captures (PikeVM) — and the hand classifier keeps feature extraction
deterministic and free of regex-engine semantics.

### Casing, boundaries, packing

- Lowercasing has a fast path for exactly the scripts this detector routes
  (ASCII and Cyrillic А-Я: `+0x20`; Cyrillic supplement U+0400-U+040F:
  `+0x50`), falling back to full Unicode mapping otherwise.
- Each word is wrapped in `U+0002` (begin) / `U+0003` (end) markers —
  codepoints lowercasing never produces. Boundaries make affix n-grams
  explicit: the trigram `(BOW, с, о)` means "word starts with со" — the
  verb-ending signal that separates Russian/Belarusian/Ukrainian.
- An n-gram packs into a u64 key, 21 bits per codepoint
  (`k = ((c0 << 21 | c1) << 21 | …)`, wrapping). n ≥ 4 overflows 64 bits,
  which is fine — the encoding stays injective for n ≤ 3 (whole short
  words captured exactly) and the mixer spreads wrapped values.
- **Order tagging:** every key is XORed with `n * 0x9E3779B97F4A7C15`.
  Without it, u64 wrapping makes each 5-gram key bit-identical to its
  suffix 4-gram — the model would see amplified 4-grams instead of real
  5-grams. The XOR is bijective per order, so within an order nothing
  changes; across orders, windows no longer alias.

### Lexical channel (word n-grams)

Char n-grams blur exactly where close pairs need discrimination: function
words and long shared stems. On top of the char keys, every word emits two
**whole-word keys** into the same u64 space (fastText's word / wordNgram
features, the channel GlotLID inherits from it):

- **word-unigram:** FNV-1a-64 over the same lowercased (or
  canonicalized-sentinel) codepoints that feed the packer — `привет`,
  `что`, `және` each become one key regardless of their internal n-grams.
  Canonicalized words hash their sentinel, so every URL shares one
  unigram key.
- **word-bigram:** adjacent retained words combined as
  `fmix64(h_prev ^ rotl32(h_cur))` — "в городе", "ағаш пен" are stronger
  evidence than either word alone.
- Domain separation extends the order tags: `TAG_WORD = 6·ODD`,
  `TAG_BIGRAM = 7·ODD` (the `n·ODD` sequence continued at n = 6, 7), so
  lexical keys never alias char n-gram keys.

Keys are emitted **interleaved** — after each word's char n-grams, its
unigram key, then its bigram with the previous word. Interleaving (rather
than appending the lexical keys after the char stream) keeps extraction
streaming with no word-hash buffer, and makes K-truncation keep a
proportional mix of both channels in long documents. Words dropped by the
`#`-strip neither join nor break the bigram chain.

Measured effect (same data, same training config): held-out 98.15 → 98.28,
Tatoeba 98.32 → 98.66, Tatoeba single-word rung 66.9 → 68.5, wild tweets
92.35 → 93.73. Token count grows ~10% (~2 keys per word); bulk latency is
unchanged.

## Feature hashing

`crates/spellman-detector/src/hash.rs`. A packed key maps to a bucket in
`D = 2^log2_d` (17 in the shipped model) plus a sign bit:

- **Buckets from the high bits** (`h >> (32 - log2_d)`), not `h % D`.
  Every documented mixer weakness lives in the low bits (murmur2's 1.7%
  bias, xxh3low's Moment-Chi2 blowup); under `% D` those defects land
  directly in the bucket index, under high-bit extraction they don't.
- **Signed hashing** (extra hash bit → ±1): bucket collisions between
  opposing signs cancel in expectation (Weinberger et al. 2009), halving
  the effective collision damage in a mean-pooled sum.
- Mixers are u32 multiply/xor/shift only, so they vectorize cleanly
  across SIMD lanes.

Three mixers selectable per model (`hash` field in model metadata):

| id | function | role |
|---|---|---|
| `fmix32` | MurmurHash3-32 finalizer over the mixed key halves | **primary** |
| `murmur2` | whichlang's exact murmurhash2-on-u32, both halves | A/B parity baseline |
| `multiply_shift` | top 32 bits of `key * 0x9E3779B97F4A7C15` | pairwise-independent reference |

fmix32's key mixing: `h = lo ^ (seed · 0x85EBCA6B)`, then
`h ^= hi · 0xC2B2AE35`, then the finalizer.

**XXH3 was evaluated and rejected** on evidence: documented low-bit bias
on short keys, and secret tables are hostile to GPU/on-device replay.
Hash quality is checked empirically: a chi-square of *distinct* n-gram
keys over buckets (occurrences are Zipfian by nature — a chi-square on
them measures language, not hashing). fmix32 at D = 2^17: chi²/dof ≈ 1.006
(uniform ≈ 1.0).

## Model

fastText-style, one shared embedding table over hash buckets:

```
tokens → signed bucket ids → E [D+1, dim] → mean-pool → Linear(dim, C) → softmax
```

- dim 128, trained with softmax cross-entropy; shared embeddings give the
  model capacity to learn what close pairs share and where they differ.
- **Zero-initialized embeddings** (fastText convention). With random init,
  n-grams landing in never-updated buckets fold to arbitrary nonzero
  scores — verified failure: `"sweatshirt"` alone scored bul 1.0. With
  zero-init, untrained buckets fold to exactly-zero logits.
- Trained in f32 (`crates/spellman-train`, AdamW / `LazyAdamW`, linear LR decay
  to `1e-5` across epochs); the fold is rounded to f16 once and stored as int8
  with per-column scales.

### The algebraic fold

The head is linear, so at export `scores = mean(sign · E[bucket]) · W + b`
collapses to `(1/n) Σ P[bucket] · ±1 + b` with **`P = E·W`**, one
`[D+1, C]` table. Inference never touches an embedding table or a matrix
multiply: per token it's one table lookup, one conditional negate, C
additions. Row `D` is the padding row, exactly zero. The exported
artifact carries only `P` and `bias` — everything the runtime loads
(8 MB instead of 41 MB at D = 2^17); the unfused `E`/`W` are
training-side state.

- Signed hashing packs the sign into bit 31 of the `u32` token, and the
  un-doubled `[D, 32]` table applies it via a branchless XOR mask +
  `neg_count` correction in `i32` (see [Runtime](#runtime)).

### Export contract

`model.json` + `model.safetensors` in a model directory:

```json
{
  "format": "spellman-model",
  "version": 3,
  "canonicalize": true,
  "lexical": true,
  "languages": ["rus", "…", "ara"],
  "log2_d": 17,
  "hash": "fmix32",
  "seed": 2654435769,
  "n_min": 1, "n_max": 5,
  "theta": 0.8369,
  "quant": {"dtype": "int8", "scheme": "column"}
}
```

`languages` is the column order (must equal `Lang::ALL`); `version: 3` +
`canonicalize` + `lexical` is the canonicalizing feature space with the
word-ngram channel — the loader rejects anything else at load time, so a
stale model can't be silently scored with the wrong tokenizer. `theta` is
the calibrated confidence threshold (5th percentile of validation
confidence): below it, `Detection::is_uncertain` is set.

**One storage format: int8 with per-column scales.** `quant` must be
`{"dtype": "int8", "scheme": "column"}`: `P` is int8 and a `scales`
tensor holds one f32 scale per language column. Column scales factor out
of the token sum (`Σ s_c·q = s_c·Σ q`), so the runtime gathers and sums
the int8 table directly (exact in i32) and applies the scales once per
document at read-out. Export quantizes the f16-rounded fold and gates the
result against validation accuracy (`--quant-max-drop`, default 0.2pp).

History: f16, row-scaled int8 and fp8 stores were supported too. int8 and
fp8 landed within ±0.02pp of f16 on both referees at half the size; with
nothing left in favor of the other formats they were dropped and the loader
rejects them.

## Runtime

All inference runs on CPU through the unified, immutable [`Detector`](../crates/spellman-detector/src/detector.rs)
using safe, runtime-dispatched `fearless_simd` kernels
(`crates/spellman-detector/src/simd.rs`). There is no JIT compiler, no C
toolchain dependency at build or run time, no fixed batch size, and no fixed
token budget `K`.

### Aligned un-doubled int8 table

The folded table `P` is stored as `[D]` 32-byte-aligned rows (`TableRow([i8; 32])`,
trailing columns 30..32 zeroed so no row straddles a 64-byte cache line).
Keeping `P` un-doubled (~8 MiB at `D = 2^18` instead of 16 MiB) improves L2/L3
cache residency.

Signed hashing packs each token into a single `u32`:

```text
packed = (h >> (32 - log2_d)) | (h << 31)
```

- `bucket = (packed as usize) & ((1 << log2_d) - 1)`
- `mask = ((packed as i32) >> 31) as i8` (`0x00` for `+`, `0xFF` for `-`)
- `neg_bit = (packed >> 31) as i32` (`0` for `+`, `1` for `-`)

### Branchless, overflow-proof `i8 → i16 → i32` accumulation

For every `x: i8` in `-128..=127`:

- If `neg == 0`: `(x ^ 0x00) as i16 ==  x`, `neg_count += 0`
- If `neg == 1`: `(x ^ 0xFF) as i16 == -x - 1`, `neg_count += 1`

Summing `x ^ mask` into `i16` accumulators in chunks of **255** tokens stays
strictly inside `[-32640, 32385] ⊂ [i16::MIN, i16::MAX]` even if every lane is
`-128i8`. Each chunk widens `i16 → i32` into the outer accumulators, and adding
`neg_count` once per lane in `i32` at the end produces the exact `Σ (±x)`.
Documents exceeding 16M tokens are chunked in 8M-token slices to keep `i32`
accumulation overflow-proof for arbitrarily large inputs.

### Feature hashing, featurization, and readout

- For the default `n_min = 1, n_max = 5` window, `Detector::detect` runs a
  fused L1-resident chunked pipeline (`features::with_fused_1_5` →
  `simd::fmix32_accumulate_into`): a fixed per-thread 1024-key buffer (8 KB keys
  + 4 KB tokens = 12 KB total, zero per-call `_bzero`, zero unbounded heap
  growth) with the flush check hoisted to once per word and early Kana
  (`Lang::Jpn`) short-circuiting. Unbroken non-sentinel words > 126 UTF-8 bytes
  fall back to a `#[cold]` streaming helper.
- `fmix32` runs at native SIMD width via `fearless_simd` directly into packed
  `u32` tokens (`fmix32_pack_tokens`), with a scalar tail.
- Other n-gram windows use `features::with_routed_tokens` (single-pass fused
  routing and key extraction reusing thread-local scratch buffers).
- Readout (`simd::readout_softmax`) fuses `i32 → f32` scale/bias FMA, branchless
  SIMD tree argmax (highest index wins ties; padding lanes carry
  `bias = f32::NEG_INFINITY`), and a degree-6 Cody-Waite `fast_exp_neg_f32x8`
  softmax (`< 1e-6` error on `[-100, 0]`, exact `0.0` for `x <= -87`).
- `Detector` is `Send + Sync` with `&self` methods (`detect`, `detect_batch`)
  so callers can share one instance directly across threads or any parallel
  pool (e.g. `rayon` with `with_min_len(64)`) with zero penalty.

## Pure-Rust CPU trainer

`crates/spellman-train` trains the exact same folded linear model in pure safe
Rust (`fearless_simd` + `rayon`, zero Python/GPU):

- Streaming multi-shard Parquet (`Utf8`, `LargeUtf8`, `Utf8View`; zstd, snappy,
  gzip), JSONL, and TSV loading with 2-pass per-language capping and zero
  raw-string retention.
- Zero-initialized embeddings (`[D, dim]`), signed mean-pool, linear head
  (`dim × 30`), softmax cross-entropy, and bucket-sharded parallel SIMD
  `LazyAdamW` (exact decoupled weight decay via precomputed `log_keep` prefix
  sum, plus `--dense` mode).
- Optional `--lexical-dropout` using bit 30 (`LEXICAL_FLAG`) on packed `u32`
  training tokens.
- Exports `model.json` + `model.safetensors` (`int8/column` quantized from the
  f16-rounded fold `P = E·W^T`, gated by `--quant-max-drop`, with 5th-percentile
  `theta` calibration).

## Compatibility fixture

`crates/spellman-detector/fixtures/hash_vectors.json` freezes the v3 feature
and hash contract (canonicalizing tokenizer, lexical word-ngram channel,
`fmix32` / `murmur2` / `multiply_shift`). `cargo test` verifies `token_keys`
and `bucket_tokens` against it so shipped v3 models remain compatible.

## Optimization inventory

Measured decisions, in the order they pay off:

| decision | measurement |
|---|---|
| algebraic fold P = E·W | scoring = lookup + add, no matmul (whichlang-class throughput) |
| zero-init embeddings | untrained buckets → exactly-zero logits (fixed `"sweatshirt"` → bul 1.0) |
| sentinel canonicalization | wild referee 72.49% → 92.35%; ~30 neutral n-grams vs ~125 per URL |
| int8 `P` with per-column scales, scored in int8 | −50% artifact vs f16 at ±0.02pp; un-doubled `[D, 32]` aligned table (~8 MiB at `D = 2^18`) |
| hand word classifier | 29 ns/word vs 67 ns (DFA) / 83 ns (PikeVM) |
| high-bit buckets + fmix32 | chi²/dof 1.006 at D = 2^17; XXH3 rejected |
| `fearless_simd` runtime dispatch | safe portable NEON / AVX-512 / AVX2 / SSE2 / scalar fallback, zero C toolchain |
| branchless XOR-mask + chunked `i16 → i32` sum | overflow-proof even for `-128i8`; halves table memory vs `[P; -P]` |
| fused routing + thread-local buffers | single pass over text, zero heap allocation on warm threads |

[whichlang]: https://github.com/quickwit-oss/whichlang
