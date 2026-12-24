//! Script routing: which model (if any) scores a document.
//!
//! Script classification itself lives in `spellman-language`
//! (`char_script`); this module maps scripts onto the detector's model
//! layout. Scripts with exactly one supported language (kana→jpn, Han→cmn,
//! Devanagari→hin, Arabic→ara) resolve directly and never touch a model;
//! Latin and Cyrillic text goes to the corresponding script-group columns
//! of the folded score table.

use spellman_language::{Lang, NUM_LANGS, Script};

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
            ScriptGroup::Latin => &Lang::ALL[21..26],
            ScriptGroup::Direct => &Lang::ALL[26..NUM_LANGS],
        }
    }

    /// Contiguous model-column range owned by this group. The folded table's
    /// group rows are `row[column_range()]` — the scoring loop touches only
    /// these columns.
    pub const fn column_range(self) -> std::ops::Range<usize> {
        match self {
            ScriptGroup::Cyrillic => 0..21,
            ScriptGroup::Latin => 21..26,
            ScriptGroup::Direct => 26..NUM_LANGS,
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
    pub(crate) devanagari: usize,
    pub(crate) arabic: usize,
    pub(crate) kana: usize,
    pub(crate) han: usize,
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
                Script::Devanagari => self.devanagari += 1,
                Script::Arabic => self.arabic += 1,
                Script::Kana => self.kana += 1,
                Script::Han => self.han += 1,
            }
        }
    }

    /// Where these counts send the text. Kana is decisive for Japanese
    /// even when kanji dominates the letter count; otherwise the script
    /// with the most letters wins. Mixed-script ties go to the later
    /// candidate in declaration order (Han > Cyrillic > Latin): a document
    /// split between scripts more often carries the rarer script's unique
    /// words.
    pub fn route(&self) -> Route {
        if self.kana > 0 {
            return Route::Direct(Lang::Jpn);
        }
        let candidates = [
            (Script::Latin, self.latin),
            (Script::Cyrillic, self.cyrillic),
            (Script::Han, self.han),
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
                _ => unreachable!("only Latin/Cyrillic/Han are candidates"),
            };
        }
        if self.devanagari > 0 {
            return Route::Direct(Lang::Hin);
        }
        if self.arabic > 0 {
            return Route::Direct(Lang::Ara);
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
        assert_eq!(route("12345 !!!"), Route::Unknown);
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
        assert_eq!(ScriptGroup::Latin.languages().len(), 5);
        assert_eq!(ScriptGroup::Direct.languages().len(), 4);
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
