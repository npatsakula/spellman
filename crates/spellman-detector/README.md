# spellman-detector

Cyrillic-optimized language detection: 42 languages (21 Cyrillic and
11 Latin in a 32-column folded table, plus 10 direct-script languages),
built to beat existing detectors on closely-related Cyrillic pairs
(ru/be/uk, bg/mk/sr, kk/ky/tt/ba) in wild, short, real internet text —
at whichlang-class CPU speed.

Hashed char n-grams feed a folded fastText-style linear model whose scoring
runs purely on CPU via safe, runtime-dispatched `fearless_simd` kernels
(pure table lookups after the algebraic fold `P = E·W` — no embedding
gathers, no matmul, no JIT compiler or runtime C toolchain).

```rust
use spellman_detector::Detector;

// Immutable, Send + Sync — share one instance across threads.
let detector = Detector::from_hub()?;

// One document of any length (`None` if no supported-script letters).
if let Some(d) = detector.detect("Съешь ещё этих мягких французских булок") {
    // d.lang == Lang::Rus, d.script == Script::Cyrillic
    // d.nllb() == "rus_Cyrl", d.bcp47() == "ru-Cyrl"
    println!("{d} ({:.2})", d.confidence);
}

// Sequential batch (`&Detector` is `Send + Sync` — share it across threads
// or `rayon::par_iter` for parallel scoring with zero penalty).
let seq = detector.detect_batch(&["Привет", "Hello"]);

// Multi-language span segmentation (zero retraining, shares the same model).
let text = "Он сказал: \"This is not going to work at all\", и вышел.";
let spans = detector.detect_spans(text); // Balanced preset
let shares = spellman_detector::summarize_spans(text, &spans);
```

The language inventory is re-exported — always use `spellman_detector::Lang`
rather than a separate `spellman-language` dependency.

### Optional features

The `hub` feature (Hugging Face Hub downloads via `hf-hub`/`ureq`) is enabled
by default. For a minimal, zero-network build, disable defaults:

```toml
spellman-detector = { version = "0.2", default-features = false }
```

Full design and benchmarks: the
[spellman repository](https://github.com/npatsakula/spellman).

Add it with `cargo add spellman-detector`.
