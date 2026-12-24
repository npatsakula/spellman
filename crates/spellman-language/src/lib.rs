//! spellman-language — the language inventory shared by the spellman stack.
//!
//! One macro table ([`languages!`]) defines every language: the variant
//! (named by its ISO 639-3 code), ISO 639-1 / NLLB-200 codes where they
//! exist, the English name, the primary script, localized names, and a
//! flag emoji.
//! `Lang`, [`Lang::ALL`] and every accessor are generated from that table;
//! adding a language is adding one row. Variant order is load-bearing: it is
//! the model-column order of the detector's folded score table.
//!
//! The crate is dependency-free (std only), so the detector, training-side
//! tooling and labeling utilities can all share one inventory.

use std::fmt;
use std::str::FromStr;

/// Writing system of a language (or of a single character via
/// [`char_script`]). `Kana` marks Japanese text (hiragana/katakana alone or
/// mixed with kanji) — the script unique to Japanese among the supported
/// languages — so its ISO 15924 code is `"Jpan"`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(missing_docs)]
pub enum Script {
    Latin,
    Cyrillic,
    Devanagari,
    Arabic,
    Armenian,
    Georgian,
    Hangul,
    Greek,
    Hebrew,
    Thai,
    Han,
    Kana,
}

impl Script {
    /// All supported scripts.
    pub const ALL: [Script; 12] = [
        Script::Latin,
        Script::Cyrillic,
        Script::Devanagari,
        Script::Arabic,
        Script::Armenian,
        Script::Georgian,
        Script::Hangul,
        Script::Greek,
        Script::Hebrew,
        Script::Thai,
        Script::Han,
        Script::Kana,
    ];

    /// ISO 15924 four-letter script code.
    ///
    /// [`Script::Kana`] marks Japanese text (kana alone or mixed with kanji),
    /// so it maps to `"Jpan"`.
    pub const fn code(self) -> &'static str {
        match self {
            Script::Latin => "Latn",
            Script::Cyrillic => "Cyrl",
            Script::Devanagari => "Deva",
            Script::Arabic => "Arab",
            Script::Armenian => "Armn",
            Script::Georgian => "Geor",
            Script::Hangul => "Hang",
            Script::Greek => "Grek",
            Script::Hebrew => "Hebr",
            Script::Thai => "Thai",
            Script::Han => "Hani",
            Script::Kana => "Jpan",
        }
    }

    /// ISO 15924 four-letter script code (alias of [`Script::code`]).
    pub const fn iso_15924(self) -> &'static str {
        self.code()
    }

    /// English name of the script variant.
    pub const fn name(self) -> &'static str {
        match self {
            Script::Latin => "Latin",
            Script::Cyrillic => "Cyrillic",
            Script::Devanagari => "Devanagari",
            Script::Arabic => "Arabic",
            Script::Armenian => "Armenian",
            Script::Georgian => "Georgian",
            Script::Hangul => "Hangul",
            Script::Greek => "Greek",
            Script::Hebrew => "Hebrew",
            Script::Thai => "Thai",
            Script::Han => "Han",
            Script::Kana => "Kana",
        }
    }
}

/// Failed to parse a [`Script`] from an ISO 15924 code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownScript(pub String);

impl fmt::Display for UnknownScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown script code: {}", self.0)
    }
}

impl std::error::Error for UnknownScript {}

impl FromStr for Script {
    type Err = UnknownScript;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Script::ALL
            .iter()
            .find(|script| script.code().eq_ignore_ascii_case(s))
            .copied()
            .ok_or_else(|| UnknownScript(s.to_owned()))
    }
}

impl fmt::Display for Script {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Script of a single codepoint, restricted to the scripts this inventory
/// cares about; `None` for anything else (digits, punctuation, other
/// scripts).
pub const fn char_script(c: char) -> Option<Script> {
    let script = match c as u32 {
        0x41..=0x5A | 0x61..=0x7A | 0xC0..=0x24F | 0x1E00..=0x1EFF => Script::Latin,
        0x0370..=0x03FF | 0x1F00..=0x1FFF => Script::Greek,
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Script::Cyrillic,
        0x0530..=0x058F | 0xFB13..=0xFB17 => Script::Armenian,
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => Script::Hebrew,
        0x0600..=0x06FF | 0x0750..=0x077F | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => Script::Arabic,
        0x0900..=0x097F => Script::Devanagari,
        0x0E00..=0x0E7F => Script::Thai,
        0x10A0..=0x10FF | 0x1C90..=0x1CBF | 0x2D00..=0x2D2F => Script::Georgian,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF => Script::Hangul,
        0x3040..=0x309F | 0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9D => Script::Kana,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF => Script::Han,
        _ => return None,
    };
    Some(script)
}

/// Define a language inventory from one row per language:
///
/// ```ignore
/// languages! {
///     Rus {
///         iso1:    Some("ru"),
///         iso3:    "rus",
///         nllb:    &["rus_Cyrl"],
///         name:    "Russian",
///         scripts: &[Script::Cyrillic],
///         flag:    "🇷🇺",
///         names:   { Rus: "Русский" },
///     },
/// }
/// ```
///
/// `iso1` is `Option<&'static str>` — languages the standard doesn't cover
/// carry `None`. `scripts` lists the supported writing systems (primary first)
/// and `nllb` holds the parallel NLLB-200 / FLORES-style codes (1-to-1 with
/// `scripts`). (Whisper codes are deliberately not a column: for every
/// language of this inventory that Whisper supports, its code IS the ISO
/// 639-1 code — use [`Lang::iso_639_1`].)
/// `names` maps a display language to a
/// localized name (empty `{}` when none); unknown display languages fall
/// back to the English `name`. `flag` is the flag emoji of the primary
/// speaker country; languages that exist only as republic languages within
/// Russia conventionally take 🇷🇺.
///
/// Generates the `Lang` enum (variants in table order = model-column
/// order), `Lang::ALL`, `NUM_LANGS`, and the accessors. `code()` is the
/// ISO 639-3 code — also the variant name lowercased.
#[macro_export]
macro_rules! languages {
    (
        $(
            $(#[$doc:meta])*
            $variant:ident {
                iso1:    $iso1:expr,
                iso3:    $iso3:expr,
                nllb:    $nllb:expr,
                name:    $name:expr,
                scripts: $scripts:expr,
                flag:    $flag:expr,
                names:   { $( $display:ident : $local:literal ),* $(,)? },
            }
        ),* $(,)?
    ) => {
        /// Supported language. Variant order is the detector's model-column
        /// order; the variant name is the ISO 639-3 code.
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[allow(missing_docs)]
        pub enum Lang {
            $(
                $(#[$doc])*
                $variant,
            )*
        }

        /// Number of languages in the inventory.
        pub const NUM_LANGS: usize = 0 $( + { let _ = stringify!($variant); 1 })*;

        #[allow(missing_docs)]
        impl Lang {
            /// All languages, in model-column order.
            pub const ALL: [Lang; NUM_LANGS] = [$(Lang::$variant),*];

            /// ISO 639-3 code.
            pub const fn code(self) -> &'static str {
                match self { $(Lang::$variant => $iso3,)* }
            }

            /// ISO 639-3 code (alias of [`Lang::code`]).
            pub const fn iso_639_3(self) -> &'static str {
                self.code()
            }

            /// ISO 639-1 code, when the language has one.
            pub const fn iso_639_1(self) -> Option<&'static str> {
                match self { $(Lang::$variant => $iso1,)* }
            }

            /// NLLB-200 / FLORES-200 codes parallel to [`Lang::scripts`]
            /// (FLORES-style script-qualified codes where NLLB doesn't cover
            /// the variety; see the table rows).
            pub const fn nllb_codes(self) -> &'static [&'static str] {
                match self { $(Lang::$variant => $nllb,)* }
            }

            /// English name.
            pub const fn name(self) -> &'static str {
                match self { $(Lang::$variant => $name,)* }
            }

            /// Writing systems supported for this language (primary first).
            pub const fn scripts(self) -> &'static [Script] {
                match self { $(Lang::$variant => $scripts,)* }
            }

            /// NLLB-200 / FLORES-style code for a specific writing system,
            /// when that script is listed in [`Lang::scripts`].
            pub fn nllb_for(self, script: Script) -> Option<&'static str> {
                let idx = self.scripts().iter().position(|&s| s == script)?;
                self.nllb_codes().get(idx).copied()
            }

            /// Flag emoji of the primary speaker country; republic
            /// languages within Russia conventionally take 🇷🇺.
            pub const fn flag(self) -> &'static str {
                match self { $(Lang::$variant => $flag,)* }
            }

            /// Position in [`Lang::ALL`] (the model-column index).
            pub const fn index(self) -> usize {
                self as usize
            }

            /// Localized name for a display language, falling back to the
            /// English name when no localization is recorded.
            pub const fn name_in(self, display: Lang) -> &'static str {
                match (self, display) {
                    $(
                        $((Lang::$variant, Lang::$display) => $local,)*
                    )*
                    _ => self.name(),
                }
            }
        }
    };
}

crate::languages! {
    // Cyrillic script group (model columns 0..21)
    Rus {
        iso1:    Some("ru"),
        iso3:    "rus",
        nllb:    &["rus_Cyrl"],
        name:    "Russian",
        scripts: &[Script::Cyrillic],
        flag:    "🇷🇺",
        names:   {
            Cmn: "俄语",
            Deu: "Russisch",
            Hin: "रूसी",
            Spa: "ruso",
            Rus: "Русский",
        },
    },
    Ukr {
        iso1:    Some("uk"),
        iso3:    "ukr",
        nllb:    &["ukr_Cyrl"],
        name:    "Ukrainian",
        scripts: &[Script::Cyrillic],
        flag:    "🇺🇦",
        names:   {
            Cmn: "乌克兰语",
            Deu: "Ukrainisch",
            Hin: "यूक्रेनी",
            Spa: "ucraniano",
            Rus: "Украинский",
        },
    },
    Bel {
        iso1:    Some("be"),
        iso3:    "bel",
        nllb:    &["bel_Cyrl"],
        name:    "Belarusian",
        scripts: &[Script::Cyrillic],
        flag:    "🇧🇾",
        names:   {
            Cmn: "白俄罗斯语",
            Deu: "Belarussisch",
            Hin: "बेलारूसी",
            Spa: "bielorruso",
            Rus: "Белорусский",
        },
    },
    Bul {
        iso1:    Some("bg"),
        iso3:    "bul",
        nllb:    &["bul_Cyrl"],
        name:    "Bulgarian",
        scripts: &[Script::Cyrillic],
        flag:    "🇧🇬",
        names:   {
            Cmn: "保加利亚语",
            Deu: "Bulgarisch",
            Hin: "बुल्गारियाई",
            Spa: "búlgaro",
            Rus: "Болгарский",
        },
    },
    Mkd {
        iso1:    Some("mk"),
        iso3:    "mkd",
        nllb:    &["mkd_Cyrl"],
        name:    "Macedonian",
        scripts: &[Script::Cyrillic],
        flag:    "🇲🇰",
        names:   {
            Cmn: "马其顿语",
            Deu: "Mazedonisch",
            Hin: "मेसिडोनियन",
            Spa: "macedonio",
            Rus: "Македонский",
        },
    },
    Srp {
        iso1:    Some("sr"),
        iso3:    "srp",
        nllb:    &["srp_Cyrl", "srp_Latn"],
        name:    "Serbian",
        scripts: &[Script::Cyrillic, Script::Latin],
        flag:    "🇷🇸",
        names:   {
            Cmn: "塞尔维亚语",
            Deu: "Serbisch",
            Hin: "सर्बियाई",
            Spa: "serbio",
            Rus: "Сербский",
        },
    },
    Kaz {
        iso1:    Some("kk"),
        iso3:    "kaz",
        nllb:    &["kaz_Cyrl", "kaz_Latn"],
        name:    "Kazakh",
        scripts: &[Script::Cyrillic, Script::Latin],
        flag:    "🇰🇿",
        names:   {
            Cmn: "哈萨克语",
            Deu: "Kasachisch",
            Hin: "कज़ाख़",
            Spa: "kazajo",
            Rus: "Казахский",
        },
    },
    Kir {
        iso1:    Some("ky"),
        iso3:    "kir",
        nllb:    &["kir_Cyrl"],
        name:    "Kyrgyz",
        scripts: &[Script::Cyrillic],
        flag:    "🇰🇬",
        names:   {
            Cmn: "柯尔克孜语",
            Deu: "Kirgisisch",
            Hin: "किर्गिज़",
            Spa: "kirguís",
            Rus: "Киргизский",
        },
    },
    Tgk {
        iso1:    Some("tg"),
        iso3:    "tgk",
        nllb:    &["tgk_Cyrl"],
        name:    "Tajik",
        scripts: &[Script::Cyrillic],
        flag:    "🇹🇯",
        names:   {
            Cmn: "塔吉克语",
            Deu: "Tadschikisch",
            Hin: "ताजिकी",
            Spa: "tayiko",
            Rus: "Таджикский",
        },
    },
    Uzn {
        iso1:    Some("uz"),
        iso3:    "uzn",
        // FLORES-200 ships Uzbek as uzn_Latn; Cyrillic is also supported
        // via its script-qualified code.
        nllb:    &["uzn_Cyrl", "uzn_Latn"],
        name:    "Uzbek",
        scripts: &[Script::Cyrillic, Script::Latin],
        flag:    "🇺🇿",
        names:   {
            Cmn: "乌孜别克语",
            Deu: "Usbekisch",
            Hin: "उज़्बेक",
            Spa: "uzbeko",
            Rus: "Узбекский",
        },
    },
    Tat {
        iso1:    Some("tt"),
        iso3:    "tat",
        nllb:    &["tat_Cyrl"],
        name:    "Tatar",
        scripts: &[Script::Cyrillic],
        // Tatarstan — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "鞑靼语",
            Deu: "Tatarisch",
            Hin: "तातार",
            Spa: "tártaro",
            Rus: "Татарский",
        },
    },
    Bak {
        iso1:    Some("ba"),
        iso3:    "bak",
        nllb:    &["bak_Cyrl"],
        name:    "Bashkir",
        scripts: &[Script::Cyrillic],
        // Bashkortostan — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "巴什基尔语",
            Deu: "Baschkirisch",
            Hin: "बाश्किर",
            Spa: "baskir",
            Rus: "Башкирский",
        },
    },
    Chv {
        iso1:    Some("cv"),
        iso3:    "chv",
        nllb:    &["chv_Cyrl"],
        name:    "Chuvash",
        scripts: &[Script::Cyrillic],
        // Chuvashia — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "楚瓦什语",
            Deu: "Tschuwaschisch",
            Hin: "चुवाश",
            Spa: "chuvasio",
            Rus: "Чувашский",
        },
    },
    Sah {
        iso1:    None, // no ISO 639-1 code; "sah" is the 639-3 subtag
        iso3:    "sah",
        nllb:    &["sah_Cyrl"],
        name:    "Sakha",
        scripts: &[Script::Cyrillic],
        // Sakha (Yakutia) — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "萨哈语",
            Deu: "Jakutisch",
            Hin: "साख़ा",
            Spa: "yakuto",
            Rus: "Якутский",
        },
    },
    Tyv {
        iso1:    None, // no ISO 639-1 code
        iso3:    "tyv",
        nllb:    &["tyv_Cyrl"],
        name:    "Tuvan",
        scripts: &[Script::Cyrillic],
        // Tuva — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "图瓦语",
            Deu: "Tuwinisch",
            Hin: "तूवी",
            Spa: "tuvano",
            Rus: "Тувинский",
        },
    },
    Mon {
        // NLLB follows GlotLID: Halh Mongolian `khk_Cyrl`.
        iso1:    Some("mn"),
        iso3:    "mon",
        nllb:    &["khk_Cyrl"],
        name:    "Mongolian",
        scripts: &[Script::Cyrillic],
        flag:    "🇲🇳",
        names:   {
            Cmn: "蒙古语",
            Deu: "Mongolisch",
            Hin: "मंगोल",
            Spa: "mongol",
            Rus: "Монгольский",
        },
    },
    Oss {
        iso1:    Some("os"),
        iso3:    "oss",
        nllb:    &["oss_Cyrl"],
        name:    "Ossetian",
        scripts: &[Script::Cyrillic],
        // Most speakers live in North Ossetia–Alania (Russia), not Georgia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "奥塞梯语",
            Deu: "Ossetisch",
            Hin: "आसी",
            Spa: "osetio",
            Rus: "Осетинский",
        },
    },
    Che {
        iso1:    Some("ce"),
        iso3:    "che",
        nllb:    &["che_Cyrl"],
        name:    "Chechen",
        scripts: &[Script::Cyrillic],
        // Chechnya — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "车臣语",
            Deu: "Tschetschenisch",
            Hin: "चेचन",
            Spa: "checheno",
            Rus: "Чеченский",
        },
    },
    Udm {
        iso1:    None, // no ISO 639-1 code
        iso3:    "udm",
        nllb:    &["udm_Cyrl"],
        name:    "Udmurt",
        scripts: &[Script::Cyrillic],
        // Udmurtia — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "乌德穆尔特语",
            Deu: "Udmurtisch",
            Hin: "उदमूर्त",
            Spa: "udmurto",
            Rus: "Удмуртский",
        },
    },
    Mhr {
        iso1:    None, // no ISO 639-1 code
        iso3:    "mhr",
        // Not covered by NLLB-200/FLORES-200; mari_Cyrl is the FLORES-style
        // code for Mari, not mhr_Cyrl.
        nllb:    &["mari_Cyrl"],
        name:    "Mari",
        scripts: &[Script::Cyrillic],
        // Mari El — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "马里语",
            Deu: "Mari",
            Hin: "मरी",
            Spa: "mari",
            Rus: "Марийский",
        },
    },
    Kpv {
        iso1:    None, // Komi-Zyrian proper; "kv" is the Komi macrolanguage
        iso3:    "kpv",
        nllb:    &["kpv_Cyrl"],
        name:    "Komi",
        scripts: &[Script::Cyrillic],
        // Komi Republic — republic within Russia.
        flag:    "🇷🇺",
        names:   {
            Cmn: "科米语",
            Deu: "Komi",
            Hin: "कोमी",
            Spa: "komi",
            Rus: "Коми",
        },
    },
    // Latin script group (model columns 21..26)
    Eng {
        iso1:    Some("en"),
        iso3:    "eng",
        nllb:    &["eng_Latn"],
        name:    "English",
        scripts: &[Script::Latin],
        flag:    "🇬🇧",
        names:   {
            Cmn: "英语",
            Deu: "Englisch",
            Hin: "अंग्रेज़ी",
            Spa: "inglés",
            Rus: "Английский",
        },
    },
    Spa {
        iso1:    Some("es"),
        iso3:    "spa",
        nllb:    &["spa_Latn"],
        name:    "Spanish",
        scripts: &[Script::Latin],
        flag:    "🇪🇸",
        names:   {
            Cmn: "西班牙语",
            Deu: "Spanisch",
            Hin: "स्पेनी",
            Spa: "español",
            Rus: "Испанский",
        },
    },
    Fra {
        iso1:    Some("fr"),
        iso3:    "fra",
        nllb:    &["fra_Latn"],
        name:    "French",
        scripts: &[Script::Latin],
        flag:    "🇫🇷",
        names:   {
            Cmn: "法语",
            Deu: "Französisch",
            Hin: "फ़्रान्सीसी",
            Spa: "francés",
            Rus: "Французский",
        },
    },
    Por {
        iso1:    Some("pt"),
        iso3:    "por",
        nllb:    &["por_Latn"],
        name:    "Portuguese",
        scripts: &[Script::Latin],
        flag:    "🇵🇹",
        names:   {
            Cmn: "葡萄牙语",
            Deu: "Portugiesisch",
            Hin: "पुर्तगाली",
            Spa: "portugués",
            Rus: "Португальский",
        },
    },
    Deu {
        iso1:    Some("de"),
        iso3:    "deu",
        nllb:    &["deu_Latn"],
        name:    "German",
        scripts: &[Script::Latin],
        flag:    "🇩🇪",
        names:   {
            Cmn: "德语",
            Deu: "Deutsch",
            Hin: "जर्मन",
            Spa: "alemán",
            Rus: "Немецкий",
        },
    },
    Aze {
        iso1:    Some("az"),
        iso3:    "aze",
        nllb:    &["azj_Latn", "azj_Cyrl"],
        name:    "Azerbaijani",
        scripts: &[Script::Latin, Script::Cyrillic],
        flag:    "🇦🇿",
        names:   {
            Cmn: "阿塞拜疆语",
            Deu: "Aserbaidschanisch",
            Hin: "अज़रबैजानी",
            Spa: "azerbaiyano",
            Rus: "Азербайджанский",
        },
    },
    Tur {
        iso1:    Some("tr"),
        iso3:    "tur",
        nllb:    &["tur_Latn"],
        name:    "Turkish",
        scripts: &[Script::Latin],
        flag:    "🇹🇷",
        names:   {
            Cmn: "土耳其语",
            Deu: "Türkisch",
            Hin: "तुर्की",
            Spa: "turco",
            Rus: "Турецкий",
        },
    },
    Ita {
        iso1:    Some("it"),
        iso3:    "ita",
        nllb:    &["ita_Latn"],
        name:    "Italian",
        scripts: &[Script::Latin],
        flag:    "🇮🇹",
        names:   {
            Cmn: "意大利语",
            Deu: "Italienisch",
            Hin: "इतालवी",
            Spa: "italiano",
            Rus: "Итальянский",
        },
    },
    Pol {
        iso1:    Some("pl"),
        iso3:    "pol",
        nllb:    &["pol_Latn"],
        name:    "Polish",
        scripts: &[Script::Latin],
        flag:    "🇵🇱",
        names:   {
            Cmn: "波兰语",
            Deu: "Polnisch",
            Hin: "पोलिश",
            Spa: "polaco",
            Rus: "Польский",
        },
    },
    Tuk {
        iso1:    Some("tk"),
        iso3:    "tuk",
        nllb:    &["tuk_Latn", "tuk_Cyrl"],
        name:    "Turkmen",
        scripts: &[Script::Latin, Script::Cyrillic],
        flag:    "🇹🇲",
        names:   {
            Cmn: "土库曼语",
            Deu: "Turkmenisch",
            Hin: "तुर्कमेन",
            Spa: "turcomano",
            Rus: "Туркменский",
        },
    },
    Ron {
        iso1:    Some("ro"),
        iso3:    "ron",
        nllb:    &["ron_Latn"],
        name:    "Romanian",
        scripts: &[Script::Latin],
        flag:    "🇷🇴",
        names:   {
            Cmn: "罗马尼亚语",
            Deu: "Rumänisch",
            Hin: "रोमानियाई",
            Spa: "rumano",
            Rus: "Румынский",
        },
    },
    // Direct-script languages (indices 32..42; resolved by the router and
    // excluded from the 32-column folded score table)
    Cmn {
        iso1:    Some("zh"),
        iso3:    "cmn",
        // FLORES-200 uses zho_Hans; cmn_Hans is the individual-language
        // (Mandarin) equivalent.
        nllb:    &["cmn_Hans"],
        name:    "Mandarin",
        scripts: &[Script::Han],
        flag:    "🇨🇳",
        names:   {
            Cmn: "普通话",
            Deu: "Mandarin",
            Hin: "मन्दारिन",
            Spa: "chino mandarín",
            Rus: "Китайский",
        },
    },
    Jpn {
        iso1:    Some("ja"),
        iso3:    "jpn",
        nllb:    &["jpn_Jpan"],
        name:    "Japanese",
        scripts: &[Script::Kana], // kana presence is the Japanese differentiator
        flag:    "🇯🇵",
        names:   {
            Cmn: "日语",
            Deu: "Japanisch",
            Hin: "जापानी",
            Spa: "japonés",
            Rus: "Японский",
        },
    },
    Hin {
        iso1:    Some("hi"),
        iso3:    "hin",
        nllb:    &["hin_Deva"],
        name:    "Hindi",
        scripts: &[Script::Devanagari],
        flag:    "🇮🇳",
        names:   {
            Cmn: "印地语",
            Deu: "Hindi",
            Hin: "हिन्दी",
            Spa: "hindi",
            Rus: "Хинди",
        },
    },
    Ara {
        iso1:    Some("ar"),
        iso3:    "ara",
        // FLORES-200 uses arb_Arab (Standard Arabic); ara_Arab is the
        // macrolanguage-code equivalent.
        nllb:    &["ara_Arab"],
        name:    "Arabic",
        scripts: &[Script::Arabic],
        flag:    "🇦🇪",
        names:   {
            Cmn: "阿拉伯语",
            Deu: "Arabisch",
            Hin: "अरबी",
            Spa: "árabe",
            Rus: "Арабский",
        },
    },
    Hye {
        iso1:    Some("hy"),
        iso3:    "hye",
        nllb:    &["hye_Armn"],
        name:    "Armenian",
        scripts: &[Script::Armenian],
        flag:    "🇦🇲",
        names:   {
            Cmn: "亚美尼亚语",
            Deu: "Armenisch",
            Hin: "अर्मेनियाई",
            Spa: "armenio",
            Rus: "Армянский",
        },
    },
    Kat {
        iso1:    Some("ka"),
        iso3:    "kat",
        nllb:    &["kat_Geor"],
        name:    "Georgian",
        scripts: &[Script::Georgian],
        flag:    "🇬🇪",
        names:   {
            Cmn: "格鲁吉亚语",
            Deu: "Georgisch",
            Hin: "जॉर्जियाई",
            Spa: "georgiano",
            Rus: "Грузинский",
        },
    },
    Kor {
        iso1:    Some("ko"),
        iso3:    "kor",
        nllb:    &["kor_Hang"],
        name:    "Korean",
        scripts: &[Script::Hangul],
        flag:    "🇰🇷",
        names:   {
            Cmn: "韩语",
            Deu: "Koreanisch",
            Hin: "कोरियाई",
            Spa: "coreano",
            Rus: "Корейский",
        },
    },
    Ell {
        iso1:    Some("el"),
        iso3:    "ell",
        nllb:    &["ell_Grek"],
        name:    "Greek",
        scripts: &[Script::Greek],
        flag:    "🇬🇷",
        names:   {
            Cmn: "希腊语",
            Deu: "Griechisch",
            Hin: "यूनानी",
            Spa: "griego",
            Rus: "Греческий",
        },
    },
    Heb {
        iso1:    Some("he"),
        iso3:    "heb",
        nllb:    &["heb_Hebr"],
        name:    "Hebrew",
        scripts: &[Script::Hebrew],
        flag:    "🇮🇱",
        names:   {
            Cmn: "希伯来语",
            Deu: "Hebräisch",
            Hin: "हिब्रू",
            Spa: "hebreo",
            Rus: "Иврит",
        },
    },
    Tha {
        iso1:    Some("th"),
        iso3:    "tha",
        nllb:    &["tha_Thai"],
        name:    "Thai",
        scripts: &[Script::Thai],
        flag:    "🇹🇭",
        names:   {
            Cmn: "泰语",
            Deu: "Thailändisch",
            Hin: "थाई",
            Spa: "tailandés",
            Rus: "Тайский",
        },
    },
}

/// Failed to parse a [`Lang`] from a string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownLang(pub String);

impl fmt::Display for UnknownLang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown language code: {}", self.0)
    }
}

impl std::error::Error for UnknownLang {}

impl Lang {
    /// Parse from an ISO 639-1 code (`"ru"`), case-insensitively.
    ///
    /// Languages without a 639-1 code (sah, tyv, udm, mhr, kpv) never
    /// match — use [`Lang::from_str`] (ISO 639-3) for those.
    pub fn from_iso_639_1(code: &str) -> Option<Lang> {
        Lang::ALL.iter().copied().find(|lang| {
            lang.iso_639_1()
                .is_some_and(|c| c.eq_ignore_ascii_case(code))
        })
    }

    /// Parse from an NLLB-200 / FLORES-style code (`"rus_Cyrl"`),
    /// case-insensitively, returning the matched `(Lang, Script)` pair.
    /// Script-qualified: `"rus"` does not match.
    pub fn from_nllb(code: &str) -> Option<(Lang, Script)> {
        Lang::ALL.iter().copied().find_map(|lang| {
            lang.scripts()
                .iter()
                .copied()
                .zip(lang.nllb_codes().iter().copied())
                .find(|(_, c)| c.eq_ignore_ascii_case(code))
                .map(|(script, _)| (lang, script))
        })
    }
}

impl FromStr for Lang {
    type Err = UnknownLang;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Lang::ALL
            .iter()
            .find(|lang| lang.code().eq_ignore_ascii_case(s))
            .copied()
            .ok_or_else(|| UnknownLang(s.to_owned()))
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip() {
        for lang in Lang::ALL {
            let parsed: Lang = lang.code().parse().unwrap();
            assert_eq!(parsed, lang);
            assert_eq!(lang.to_string(), lang.code());
        }
        assert_eq!(NUM_LANGS, Lang::ALL.len());
        assert_eq!(NUM_LANGS, 42);
        assert_eq!(Lang::Rus.index(), 0);
        assert_eq!(Lang::Eng.index(), 21);
        assert_eq!(Lang::Ron.index(), 31);
        assert_eq!(Lang::Cmn.index(), 32);
        assert_eq!(Lang::Tha.index(), 41);
    }

    #[test]
    fn code_tables() {
        assert_eq!(Lang::Rus.iso_639_1(), Some("ru"));
        assert_eq!(Lang::Kaz.iso_639_1(), Some("kk"));
        // Languages without an ISO 639-1 code carry None, not a 639-3 echo.
        for lang in [Lang::Sah, Lang::Tyv, Lang::Udm, Lang::Mhr, Lang::Kpv] {
            assert_eq!(lang.iso_639_1(), None, "{}", lang.code());
        }
        assert_eq!(Lang::Rus.nllb_for(Script::Cyrillic), Some("rus_Cyrl"));
        assert_eq!(Lang::Rus.nllb_for(Script::Latin), None);
        assert_eq!(Lang::Kaz.nllb_for(Script::Cyrillic), Some("kaz_Cyrl"));
        assert_eq!(Lang::Kaz.nllb_for(Script::Latin), Some("kaz_Latn"));
        assert_eq!(Lang::Mon.nllb_for(Script::Cyrillic), Some("khk_Cyrl"));
        assert_eq!(Lang::Mhr.nllb_for(Script::Cyrillic), Some("mari_Cyrl"));
        assert_eq!(Lang::Cmn.nllb_for(Script::Han), Some("cmn_Hans"));
    }

    #[test]
    fn from_code_round_trips() {
        // Every recorded ISO 639-1 / NLLB code parses back to its language
        // (and script for NLLB), case-insensitively; nothing extra matches.
        for lang in Lang::ALL {
            assert!(!lang.scripts().is_empty(), "{}", lang.code());
            assert_eq!(
                lang.scripts().len(),
                lang.nllb_codes().len(),
                "{}",
                lang.code()
            );
            if let Some(iso1) = lang.iso_639_1() {
                assert_eq!(Lang::from_iso_639_1(iso1), Some(lang), "{}", lang.code());
                assert_eq!(Lang::from_iso_639_1(&iso1.to_uppercase()), Some(lang));
            }
            for (&script, &nllb) in lang.scripts().iter().zip(lang.nllb_codes()) {
                assert_eq!(lang.nllb_for(script), Some(nllb), "{}", lang.code());
                assert_eq!(Lang::from_nllb(nllb), Some((lang, script)), "{nllb}");
                assert_eq!(
                    Lang::from_nllb(&nllb.to_uppercase()),
                    Some((lang, script)),
                    "{nllb}"
                );
            }
        }
        assert_eq!(Lang::from_iso_639_1("ru"), Some(Lang::Rus));
        assert_eq!(Lang::from_iso_639_1("kk"), Some(Lang::Kaz));
        assert_eq!(
            Lang::from_nllb("rus_Cyrl"),
            Some((Lang::Rus, Script::Cyrillic))
        );
        assert_eq!(
            Lang::from_nllb("kaz_Latn"),
            Some((Lang::Kaz, Script::Latin))
        );
        assert_eq!(
            Lang::from_nllb("uzn_Latn"),
            Some((Lang::Uzn, Script::Latin))
        );
        assert_eq!(
            Lang::from_nllb("srp_Latn"),
            Some((Lang::Srp, Script::Latin))
        );
        assert_eq!(
            Lang::from_nllb("khk_Cyrl"),
            Some((Lang::Mon, Script::Cyrillic))
        );
        // Wrong system or unqualified code does not match.
        assert_eq!(Lang::from_iso_639_1("rus"), None);
        assert_eq!(Lang::from_iso_639_1("sah"), None); // 639-3, not 639-1
        assert_eq!(Lang::from_nllb("ru"), None);
        assert_eq!(Lang::from_nllb("rus"), None);
    }

    #[test]
    fn flags_follow_the_primary_country() {
        assert_eq!(Lang::Rus.flag(), "🇷🇺");
        assert_eq!(Lang::Ukr.flag(), "🇺🇦");
        assert_eq!(Lang::Uzn.flag(), "🇺🇿");
        assert_eq!(Lang::Cmn.flag(), "🇨🇳");
        // Republic languages within Russia take the Russian flag.
        assert_eq!(Lang::Tat.flag(), "🇷🇺");
        assert_eq!(Lang::Oss.flag(), "🇷🇺");
        // Every flag is exactly one regional-indicator pair.
        for lang in Lang::ALL {
            assert_eq!(lang.flag().chars().count(), 2, "{}", lang.code());
        }
    }

    #[test]
    fn localized_names_fall_back_to_english() {
        assert_eq!(Lang::Kaz.name_in(Lang::Rus), "Казахский");
        assert_eq!(Lang::Kaz.name_in(Lang::Eng), "Kazakh");
        // No Russian localization recorded for a hypothetical display lang:
        // any unrecorded display language falls back to the English name.
        assert_eq!(Lang::Rus.name_in(Lang::Srp), "Russian");
        assert_eq!(Lang::Rus.name_in(Lang::Rus), "Русский");
    }

    #[test]
    fn localized_names_cover_the_top_internet_languages() {
        // Every language carries localized names for the top-internet
        // display set (Cmn/Deu/Hin/Spa + the established Rus); English
        // display falls back to the English name by design.
        for lang in Lang::ALL {
            for display in [Lang::Cmn, Lang::Deu, Lang::Hin, Lang::Spa, Lang::Rus] {
                assert!(
                    !lang.name_in(display).is_empty(),
                    "{} in {}",
                    lang.code(),
                    display
                );
            }
            assert_eq!(lang.name_in(Lang::Eng), lang.name(), "{}", lang.code());
        }
        assert_eq!(Lang::Rus.name_in(Lang::Spa), "ruso");
        assert_eq!(Lang::Eng.name_in(Lang::Cmn), "英语");
        assert_eq!(Lang::Fra.name_in(Lang::Deu), "Französisch");
        assert_eq!(Lang::Hin.name_in(Lang::Hin), "हिन्दी");
    }

    #[test]
    fn scripts_partition_the_inventory() {
        for lang in Lang::ALL[..21].iter() {
            assert_eq!(lang.scripts()[0], Script::Cyrillic, "{}", lang.code());
        }
        for lang in Lang::ALL[21..32].iter() {
            assert_eq!(lang.scripts()[0], Script::Latin, "{}", lang.code());
        }
        for lang in [Lang::Srp, Lang::Kaz, Lang::Uzn] {
            assert_eq!(lang.scripts(), &[Script::Cyrillic, Script::Latin]);
        }
        for lang in [Lang::Aze, Lang::Tuk] {
            assert_eq!(lang.scripts(), &[Script::Latin, Script::Cyrillic]);
        }
        assert_eq!(Lang::Cmn.scripts(), &[Script::Han]);
        assert_eq!(Lang::Jpn.scripts(), &[Script::Kana]);
        assert_eq!(Lang::Hin.scripts(), &[Script::Devanagari]);
        assert_eq!(Lang::Ara.scripts(), &[Script::Arabic]);
        assert_eq!(Lang::Hye.scripts(), &[Script::Armenian]);
        assert_eq!(Lang::Kat.scripts(), &[Script::Georgian]);
        assert_eq!(Lang::Kor.scripts(), &[Script::Hangul]);
        assert_eq!(Lang::Ell.scripts(), &[Script::Greek]);
        assert_eq!(Lang::Heb.scripts(), &[Script::Hebrew]);
        assert_eq!(Lang::Tha.scripts(), &[Script::Thai]);
    }

    #[test]
    fn char_script_ranges() {
        assert_eq!(char_script('а'), Some(Script::Cyrillic));
        assert_eq!(char_script('ѣ'), Some(Script::Cyrillic)); // 0x0463
        assert_eq!(char_script('z'), Some(Script::Latin));
        assert_eq!(char_script('ö'), Some(Script::Latin));
        assert_eq!(char_script('ひ'), Some(Script::Kana));
        assert_eq!(char_script('ア'), Some(Script::Kana));
        assert_eq!(char_script('北'), Some(Script::Han));
        assert_eq!(char_script('क'), Some(Script::Devanagari));
        assert_eq!(char_script('م'), Some(Script::Arabic));
        assert_eq!(char_script('Ա'), Some(Script::Armenian));
        assert_eq!(char_script('ა'), Some(Script::Georgian));
        assert_eq!(char_script('한'), Some(Script::Hangul));
        assert_eq!(char_script('Ω'), Some(Script::Greek));
        assert_eq!(char_script('א'), Some(Script::Hebrew));
        assert_eq!(char_script('ก'), Some(Script::Thai));
        assert_eq!(char_script('7'), None);
        assert_eq!(char_script('!'), None);
    }

    #[test]
    fn script_codes_round_trip() {
        assert_eq!(Script::ALL.len(), 12);
        assert_eq!(Script::Latin.code(), "Latn");
        assert_eq!(Script::Cyrillic.code(), "Cyrl");
        assert_eq!(Script::Devanagari.code(), "Deva");
        assert_eq!(Script::Arabic.code(), "Arab");
        assert_eq!(Script::Armenian.code(), "Armn");
        assert_eq!(Script::Georgian.code(), "Geor");
        assert_eq!(Script::Hangul.code(), "Hang");
        assert_eq!(Script::Greek.code(), "Grek");
        assert_eq!(Script::Hebrew.code(), "Hebr");
        assert_eq!(Script::Thai.code(), "Thai");
        assert_eq!(Script::Han.code(), "Hani");
        assert_eq!(Script::Kana.code(), "Jpan");

        assert_eq!(Script::Latin.name(), "Latin");
        assert_eq!(Script::Cyrillic.name(), "Cyrillic");
        assert_eq!(Script::Devanagari.name(), "Devanagari");
        assert_eq!(Script::Arabic.name(), "Arabic");
        assert_eq!(Script::Armenian.name(), "Armenian");
        assert_eq!(Script::Georgian.name(), "Georgian");
        assert_eq!(Script::Hangul.name(), "Hangul");
        assert_eq!(Script::Greek.name(), "Greek");
        assert_eq!(Script::Hebrew.name(), "Hebrew");
        assert_eq!(Script::Thai.name(), "Thai");
        assert_eq!(Script::Han.name(), "Han");
        assert_eq!(Script::Kana.name(), "Kana");

        for script in Script::ALL {
            assert_eq!(script.iso_15924(), script.code());
            assert_eq!(script.to_string(), script.code());
            let parsed: Script = script.code().parse().unwrap();
            assert_eq!(parsed, script);
            assert_eq!(
                script.code().to_ascii_lowercase().parse::<Script>(),
                Ok(script)
            );
            assert_eq!(
                script.code().to_ascii_uppercase().parse::<Script>(),
                Ok(script)
            );
        }

        let err = "Zzzz".parse::<Script>().unwrap_err();
        assert_eq!(err, UnknownScript("Zzzz".to_owned()));
        assert_eq!(err.to_string(), "unknown script code: Zzzz");
    }
}
