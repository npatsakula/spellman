# spellman-detector

Cyrillic-optimized language detection: 30 classes covering the G10 world
languages plus ~20 Cyrillic-script languages, built to beat existing
detectors on closely-related Cyrillic pairs (ru/be/uk, bg/mk/sr, kk/ky/tt/ba)
in wild, short, real internet text — at whichlang-class CPU speed.

Hashed char n-grams feed a folded fastText-style linear model whose scoring
runs purely on CPU via safe, runtime-dispatched `fearless_simd` kernels
(pure table lookups after the algebraic fold `P = E·W` — no embedding
gathers, no matmul, no JIT compiler or runtime C toolchain).

```rust
use spellman_detector::Detector;

// Immutable, Send + Sync — share one instance across threads.
let detector = Detector::from_hub()?;

// One document of any length.
let d = detector.detect("Съешь ещё этих мягких французских булок");

// Sequential or parallel batches.
let seq = detector.detect_batch(&["Привет", "Hello"]);
let par = detector.detect_batch_par(&["Привет", "Hello"]);
```

The language inventory is re-exported — always use `spellman_detector::Lang`
rather than a separate `spellman-language` dependency.

Full design and benchmarks: the
[spellman repository](https://github.com/npatsakula/spellman).

Add it with `cargo add spellman-detector`.
