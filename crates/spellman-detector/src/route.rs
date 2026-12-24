//! Script routing: which model (if any) scores a document.
//!
//! Script classification itself lives in `spellman-language`
//! (`char_script`); this module maps scripts onto the detector's model
//! layout. Scripts with exactly one supported language (kana→jpn, Han→cmn,
//! Devanagari→hin, Arabic→ara, Armenian→hye, Georgian→kat, Hangul→kor,
//! Greek→ell, Hebrew→heb, Thai→tha) resolve directly and never touch a model;
//! Latin and Cyrillic text goes to the 32-column folded score table.

use spellman_language::{Lang, NUM_LANGS, Script};

/// Number of trained model columns (`Cyrillic 0..21` + `Latin 21..32`).
/// Fits an exact 32-byte SIMD row with zero wasted lanes.
pub const NUM_MODEL_LANGS: usize = 32;

/// Languages that have trained columns in the folded score table, in model
/// column order. Direct-script languages are resolved before the model runs
/// and do not occupy columns.
pub const MODEL_LANGS: &[Lang] = Lang::ALL.split_at(NUM_MODEL_LANGS).0;

/// Which model columns score a script's text.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum ScriptGroup {
    Cyrillic,
    Latin,
    /// Scripts with exactly one supported language; never reaches a model.
    Direct,
}

impl ScriptGroup {
    /// Languages whose columns the group model owns, in column order.
    pub fn languages(self) -> &'static [Lang] {
        match self {
            ScriptGroup::Cyrillic => &Lang::ALL[..21],
            ScriptGroup::Latin => &Lang::ALL[21..NUM_MODEL_LANGS],
            ScriptGroup::Direct => &Lang::ALL[NUM_MODEL_LANGS..NUM_LANGS],
        }
    }

    /// Contiguous model-column range owned by this group. The folded table's
    /// group rows are `row[column_range()]` — the scoring loop touches only
    /// these columns.
    pub const fn column_range(self) -> std::ops::Range<usize> {
        match self {
            ScriptGroup::Cyrillic => 0..21,
            ScriptGroup::Latin => 21..NUM_MODEL_LANGS,
            ScriptGroup::Direct => NUM_MODEL_LANGS..NUM_LANGS,
        }
    }

    /// Observed dominant script for this group (`None` for
    /// [`ScriptGroup::Direct`], which spans multiple unique-script languages).
    pub const fn script(self) -> Option<Script> {
        match self {
            ScriptGroup::Cyrillic => Some(Script::Cyrillic),
            ScriptGroup::Latin => Some(Script::Latin),
            ScriptGroup::Direct => None,
        }
    }
}

/// Group owning a language's model columns, derived from its primary script.
pub const fn group_of(lang: Lang) -> ScriptGroup {
    match lang.scripts()[0] {
        Script::Cyrillic => ScriptGroup::Cyrillic,
        Script::Latin => ScriptGroup::Latin,
        _ => ScriptGroup::Direct,
    }
}

/// Where the router sends a piece of text.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Route {
    /// Run the script-group model.
    Group(ScriptGroup),
    /// Script uniquely identifies the language.
    Direct(Lang),
    /// No letters from a supported script were found.
    Unknown,
}

impl Route {
    /// Dominant supported script observed in the routed text, or `None` for
    /// [`Route::Unknown`].
    pub const fn script(self) -> Option<Script> {
        match self {
            Route::Group(group) => group.script(),
            Route::Direct(lang) => Some(lang.scripts()[0]),
            Route::Unknown => None,
        }
    }
}

/// Letters per supported script, accumulated one character at a time —
/// by [`route`] over a whole text, or by featurization during its own
/// character walk (`features::push_packed_tokens_routed` / `with_fused_1_5`),
/// which then needs no second pass over the text.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ScriptCounts {
    pub(crate) latin: usize,
    pub(crate) cyrillic: usize,
    pub(crate) han: usize,
    pub(crate) devanagari: usize,
    pub(crate) arabic: usize,
    pub(crate) armenian: usize,
    pub(crate) georgian: usize,
    pub(crate) hangul: usize,
    pub(crate) greek: usize,
    pub(crate) hebrew: usize,
    pub(crate) thai: usize,
    pub(crate) kana: usize,
}

impl ScriptCounts {
    /// Count one character (no-op for characters outside every supported
    /// script: digits, punctuation, whitespace, …).
    #[inline(always)]
    pub fn add(&mut self, c: char) {
        if let Some(script) = spellman_language::char_script(c) {
            match script {
                Script::Latin => self.latin += 1,
                Script::Cyrillic => self.cyrillic += 1,
                Script::Han => self.han += 1,
                Script::Devanagari => self.devanagari += 1,
                Script::Arabic => self.arabic += 1,
                Script::Armenian => self.armenian += 1,
                Script::Georgian => self.georgian += 1,
                Script::Hangul => self.hangul += 1,
                Script::Greek => self.greek += 1,
                Script::Hebrew => self.hebrew += 1,
                Script::Thai => self.thai += 1,
                Script::Kana => self.kana += 1,
            }
        }
    }

    /// Where these counts send the text. Kana is decisive for Japanese
    /// even when kanji dominates the letter count; otherwise the script
    /// with the most letters wins. Mixed-script ties go to the later
    /// candidate in declaration order (Latin < Cyrillic < Han < Devanagari <
    /// Arabic < Armenian < Georgian < Hangul < Greek < Hebrew < Thai): a
    /// document split between scripts more often carries the rarer script's
    /// unique words.
    pub fn route(&self) -> Route {
        if self.kana > 0 {
            return Route::Direct(Lang::Jpn);
        }
        let rare_any = self.han
            | self.devanagari
            | self.arabic
            | self.armenian
            | self.georgian
            | self.hangul
            | self.greek
            | self.hebrew
            | self.thai;
        if rare_any == 0 {
            return if self.cyrillic >= self.latin && self.cyrillic > 0 {
                Route::Group(ScriptGroup::Cyrillic)
            } else if self.latin > 0 {
                Route::Group(ScriptGroup::Latin)
            } else {
                Route::Unknown
            };
        }
        let candidates = [
            (Script::Latin, self.latin),
            (Script::Cyrillic, self.cyrillic),
            (Script::Han, self.han),
            (Script::Devanagari, self.devanagari),
            (Script::Arabic, self.arabic),
            (Script::Armenian, self.armenian),
            (Script::Georgian, self.georgian),
            (Script::Hangul, self.hangul),
            (Script::Greek, self.greek),
            (Script::Hebrew, self.hebrew),
            (Script::Thai, self.thai),
        ];
        if let Some((best, _)) = candidates
            .iter()
            .copied()
            .max_by_key(|(_, n)| *n)
            .filter(|(_, n)| *n > 0)
        {
            return match best {
                Script::Latin => Route::Group(ScriptGroup::Latin),
                Script::Cyrillic => Route::Group(ScriptGroup::Cyrillic),
                Script::Han => Route::Direct(Lang::Cmn),
                Script::Devanagari => Route::Direct(Lang::Hin),
                Script::Arabic => Route::Direct(Lang::Ara),
                Script::Armenian => Route::Direct(Lang::Hye),
                Script::Georgian => Route::Direct(Lang::Kat),
                Script::Hangul => Route::Direct(Lang::Kor),
                Script::Greek => Route::Direct(Lang::Ell),
                Script::Hebrew => Route::Direct(Lang::Heb),
                Script::Thai => Route::Direct(Lang::Tha),
                Script::Kana => unreachable!("kana handled above"),
            };
        }
        Route::Unknown
    }
}

/// Route text by dominant script (see [`ScriptCounts::route`]).
pub fn route(text: &str) -> Route {
    let mut counts = ScriptCounts::default();
    for c in text.chars() {
        counts.add(c);
    }
    counts.route()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_by_script() {
        assert_eq!(
            route("Привет, как дела?"),
            Route::Group(ScriptGroup::Cyrillic)
        );
        assert_eq!(route("Hello world"), Route::Group(ScriptGroup::Latin));
        assert_eq!(
            route("¿Dónde está el baño?"),
            Route::Group(ScriptGroup::Latin)
        );
        assert_eq!(
            route("Привіт hello мир"),
            Route::Group(ScriptGroup::Cyrillic)
        );
        assert_eq!(route("こんにちは世界"), Route::Direct(Lang::Jpn));
        assert_eq!(route("北京是中国的首都"), Route::Direct(Lang::Cmn));
        assert_eq!(route("नमस्ते दुनिया"), Route::Direct(Lang::Hin));
        assert_eq!(route("مرحبا بالعالم"), Route::Direct(Lang::Ara));
        assert_eq!(route("Բարև աշխարհ"), Route::Direct(Lang::Hye));
        assert_eq!(route("გამარჯობა მსოფლიო"), Route::Direct(Lang::Kat));
        assert_eq!(route("안녕하세요 세계"), Route::Direct(Lang::Kor));
        assert_eq!(route("Γεια σου κόσμε"), Route::Direct(Lang::Ell));
        assert_eq!(route("שלום עולם"), Route::Direct(Lang::Heb));
        assert_eq!(route("สวัสดีชาวโลก"), Route::Direct(Lang::Tha));
        assert_eq!(route("12345 !!!"), Route::Unknown);
    }

    #[test]
    fn mixed_rare_scripts_follow_majority_and_ties() {
        assert_eq!(route("안녕하세요 Apple"), Route::Direct(Lang::Kor));
        assert_eq!(
            route("Число π равно примерно трём"),
            Route::Group(ScriptGroup::Cyrillic)
        );
        assert_eq!(route("aб"), Route::Group(ScriptGroup::Cyrillic));
        assert_eq!(route("abc я"), Route::Group(ScriptGroup::Latin));
    }

    #[test]
    fn route_reports_observed_script() {
        assert_eq!(route("Привет, как дела?").script(), Some(Script::Cyrillic));
        assert_eq!(route("Hello world").script(), Some(Script::Latin));
        assert_eq!(route("Привіт hello мир").script(), Some(Script::Cyrillic));
        assert_eq!(route("こんにちは世界").script(), Some(Script::Kana));
        assert_eq!(
            route("東京駅へ行くのが好きですか").script(),
            Some(Script::Kana)
        );
        assert_eq!(route("北京是中国的首都").script(), Some(Script::Han));
        assert_eq!(route("नमस्ते दुनिया").script(), Some(Script::Devanagari));
        assert_eq!(route("مرحبا بالعالم").script(), Some(Script::Arabic));
        assert_eq!(route("Բարև աշխարհ").script(), Some(Script::Armenian));
        assert_eq!(route("გამარჯობა მსოფლიო").script(), Some(Script::Georgian));
        assert_eq!(route("안녕하세요 세계").script(), Some(Script::Hangul));
        assert_eq!(route("Γεια σου κόσμε").script(), Some(Script::Greek));
        assert_eq!(route("שלום עולם").script(), Some(Script::Hebrew));
        assert_eq!(route("สวัสดีชาวโลก").script(), Some(Script::Thai));
        assert_eq!(route("12345 !!!").script(), None);
        assert_eq!(ScriptGroup::Direct.script(), None);
    }

    #[test]
    fn kana_beats_kanji_count() {
        // Mostly kanji with a single kana char: still Japanese.
        assert_eq!(
            route("東京駅へ行くのが好きですか"),
            Route::Direct(Lang::Jpn)
        );
    }

    #[test]
    fn groups_are_contiguous_and_script_derived() {
        assert_eq!(ScriptGroup::Cyrillic.languages().len(), 21);
        assert_eq!(ScriptGroup::Latin.languages().len(), 11);
        assert_eq!(ScriptGroup::Direct.languages().len(), 10);
        assert_eq!(MODEL_LANGS.len(), NUM_MODEL_LANGS);
        assert_eq!(Lang::ALL.len(), NUM_LANGS);
        // Every language sits in the group its script implies, and each
        // group's languages are contiguous in Lang::ALL.
        for (i, lang) in Lang::ALL.iter().enumerate() {
            let group = group_of(*lang);
            assert!(
                group.languages().contains(lang),
                "{} misplaced",
                lang.code()
            );
            assert!(
                group.column_range().contains(&i),
                "{} column {}",
                lang.code(),
                i
            );
        }
    }
}
