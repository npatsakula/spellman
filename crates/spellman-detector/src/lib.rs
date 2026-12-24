//! spellman — Cyrillic-optimized language detection.
//!
//! General detector for the G10 world languages plus ~20 Cyrillic-script
//! languages, built to beat existing detectors exactly where they are weakest
//! (closely-related Cyrillic pairs: ru/be/uk, bg/mk/sr, kk/ky/tt/ba).
//!
//! The language inventory itself lives in the `spellman-language` crate:
//! one macro table holds the ISO 639-1/639-3 and NLLB-200 codes,
//! names and scripts, and this crate re-exports [`Lang`] from it.
//!
//! Architecture:
//! - lowercase char n-grams (1..=5, order-tagged so 4- and 5-gram windows
//!   stay distinct despite the u64 wrap) hashed with signed feature hashing
//!   (fmix32 primary) into `2^log2_d` buckets;
//! - a fastText-style model (averaged n-gram embeddings + linear head) whose
//!   algebraic fold `P = E·W` turns scoring into table lookups — see
//!   [`model`];
//! - script routing (see [`route`]): unique-script languages (jpn/cmn/hin/ara)
//!   never touch a model; Latin and Cyrillic text goes to the merged
//!   30-class table;
//! - all inference runs on CPU through safe, runtime-dispatched
//!   `fearless_simd` kernels over the un-doubled int8 table (`[D, 32]`,
//!   ~8 MiB at `D = 2^18`): [`Detector`] is immutable, `Send + Sync`, and
//!   exposes infallible `detect`, `detect_batch`, and zero-retrain
//!   multi-language span detection (`detect_spans*`) with no fixed batch or
//!   token limits (share `&Detector` across threads or `rayon`).

pub mod detector;
pub mod features;
pub mod hash;
#[cfg(feature = "hub")]
pub mod hub;
pub mod model;
pub mod multi;
pub mod route;
pub mod simd;

pub use detector::{Detector, DetectorError};
pub use multi::{LanguageShare, LanguageSpan, MultiLangConfig, MultiLangPreset, summarize_spans};
pub use route::{MODEL_LANGS, NUM_MODEL_LANGS, Route, ScriptGroup};

// The language inventory is re-exported wholesale so callers never need a
// direct `spellman-language` dependency: two versions of that crate in one
// dependency graph would make `Lang` distinct, incompatible types across
// the boundary. Every language type the detector's API leaks —
// `Detection.lang`, `Lang::script`, `FromStr::Err`, … — resolves through
// these aliases, and `spellman_detector::Lang` is the one type to use.
/// The table macro, re-exported so inventory definitions also stay
/// single-sourced (see the `spellman-language` crate).
pub use spellman_language::languages;
pub use spellman_language::{Lang, NUM_LANGS, Script, UnknownLang, UnknownScript, char_script};

/// A single detection result (returned inside `Option<Detection>` — `None`
/// when the router found no letters from a supported script).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Detection {
    /// Winning language.
    pub lang: Lang,
    /// Dominant supported writing system observed in the input text.
    pub script: Script,
    /// Softmax confidence of the winning class (`1.0` for script-routed
    /// languages).
    pub confidence: f32,
    /// True when `confidence` is below the model's calibrated threshold θ —
    /// the caller should treat the detection as uncertain.
    pub is_uncertain: bool,
}

impl Detection {
    /// RFC 5646 / BCP 47 language-script tag (e.g. `"ru-Cyrl"`, `"kk-Latn"`,
    /// `"sah-Cyrl"`, `"ja-Jpan"`).
    pub fn bcp47(&self) -> String {
        let base = self.lang.iso_639_1().unwrap_or(self.lang.code());
        format!("{base}-{}", self.script.code())
    }

    /// NLLB-200 / FLORES-style code for the detected `(lang, script)` pair
    /// (e.g. `"rus_Cyrl"`, `"kaz_Latn"`, `"khk_Cyrl"`, `"cmn_Hans"`), falling
    /// back to `<iso3>_<ISO15924>` if the combination isn't in the table.
    pub fn nllb(&self) -> String {
        self.lang
            .nllb_for(self.script)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{}_{}", self.lang.code(), self.script.code()))
    }
}

impl std::fmt::Display for Detection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(code) = self.lang.nllb_for(self.script) {
            f.pad(code)
        } else {
            f.pad(&format!("{}_{}", self.lang.code(), self.script.code()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The re-export surface must cover everything the public API leaks;
    /// this test resolves each item through `spellman_detector::` paths
    /// only, so removing one fails here before it fails downstream.
    #[test]
    fn language_inventory_reexports_are_complete() {
        let lang: Lang = "kaz".parse().unwrap();
        assert_eq!(lang.name_in(Lang::Rus), "Казахский");
        assert_eq!(lang.scripts(), &[Script::Cyrillic, Script::Latin]);
        assert_eq!(
            Lang::from_nllb("kaz_Latn"),
            Some((Lang::Kaz, Script::Latin))
        );
        assert_eq!(lang.flag(), "🇰🇿");
        assert_eq!(char_script('қ'), Some(Script::Cyrillic));
        assert_eq!(Lang::ALL.len(), NUM_LANGS);
        assert_eq!(MODEL_LANGS.len(), NUM_MODEL_LANGS);
        assert_eq!(NUM_MODEL_LANGS, 32);
        assert_eq!(Script::ALL.len(), 12);
        assert_eq!(Script::Cyrillic.code(), "Cyrl");
        assert_eq!(Script::Cyrillic.iso_15924(), "Cyrl");
        assert_eq!(Script::Cyrillic.name(), "Cyrillic");
        let Err(err) = "nope".parse::<Lang>() else {
            panic!("unknown code parsed")
        };
        assert!(matches!(err, UnknownLang(_)));
        let Err(err) = "Zzzz".parse::<Script>() else {
            panic!("unknown script parsed")
        };
        assert!(matches!(err, UnknownScript(_)));
    }

    #[test]
    fn detection_size_tags_and_display() {
        assert_eq!(std::mem::size_of::<Detection>(), 8);
        assert_eq!(std::mem::size_of::<Option<Detection>>(), 8);

        let det = |lang, script| Detection {
            lang,
            script,
            confidence: 0.99,
            is_uncertain: false,
        };
        assert_eq!(det(Lang::Rus, Script::Cyrillic).bcp47(), "ru-Cyrl");
        assert_eq!(det(Lang::Sah, Script::Cyrillic).bcp47(), "sah-Cyrl");
        assert_eq!(det(Lang::Kaz, Script::Latin).bcp47(), "kk-Latn");
        assert_eq!(det(Lang::Jpn, Script::Kana).bcp47(), "ja-Jpan");

        assert_eq!(det(Lang::Rus, Script::Cyrillic).nllb(), "rus_Cyrl");
        assert_eq!(det(Lang::Kaz, Script::Latin).nllb(), "kaz_Latn");
        assert_eq!(det(Lang::Mon, Script::Cyrillic).nllb(), "khk_Cyrl");
        assert_eq!(det(Lang::Cmn, Script::Han).nllb(), "cmn_Hans");
        assert_eq!(det(Lang::Eng, Script::Cyrillic).nllb(), "eng_Cyrl");

        assert_eq!(det(Lang::Rus, Script::Cyrillic).to_string(), "rus_Cyrl");
        assert_eq!(
            format!("{:<10}", det(Lang::Kaz, Script::Latin)),
            "kaz_Latn  "
        );
        assert_eq!(
            format!("{:<10}", det(Lang::Eng, Script::Cyrillic)),
            "eng_Cyrl  "
        );
    }
}
