//! Deterministic Kazakh Cyrillic → Latin multi-orthography transliteration.
//!
//! Because no large, commercially clean native `kaz_Latn` corpus exists,
//! `spellman` derives `kaz_Latn` deterministically from vetted `kaz_Cyrl`
//! sources across the three orthographies encountered in the wild:
//! - 50% Apr-2021 official diacritic standard (35% `ŋ`, 15% `ñ`)
//! - 25% Feb-2018 acute-accent decree
//! - 25% informal ASCII / SMS transliteration

use spellman_detector::features::{WordClass, classify_word};

/// Kazakh Latin orthography target.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KazOrthography {
    /// Apr-2021 official diacritic standard (`ä, ğ, ŋ/ñ, ö, ş, ū, ü, q, y, i, u`).
    Official2021,
    /// Feb-2018 acute-accent decree (`á, ǵ, ń, ó, ú, ý, sh, ch, q`).
    Acute2018,
    /// Informal ASCII / SMS typing (`a, g, n/ng, o, u, sh, ch, zh/j, q/k`).
    AsciiUgc,
}

/// Deterministically choose `(orthography, variant_bit)` from a stable
/// document/sentence key: 50% `Official2021` (`variant_bit=false` 35% `ŋ`,
/// `true` 15% `ñ`), 25% `Acute2018`, 25% `AsciiUgc`.
pub fn select_kaz_orthography(doc_key: &str) -> (KazOrthography, bool) {
    let bucket = crc32fast::hash(doc_key.as_bytes()) % 100;
    if bucket < 35 {
        (KazOrthography::Official2021, false)
    } else if bucket < 50 {
        (KazOrthography::Official2021, true)
    } else if bucket < 75 {
        (KazOrthography::Acute2018, false)
    } else {
        (KazOrthography::AsciiUgc, bucket & 1 == 1)
    }
}

/// Transliterate Kazakh Cyrillic text into Latin while leaving URLs, emails,
/// `@mentions`, numbers, and punctuation untouched.
pub fn transliterate_kaz_cyrl(text: &str, ortho: KazOrthography, variant_bit: bool) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 8);
    let mut chars = text.char_indices().peekable();
    while let Some((start, ch)) = chars.peek().copied() {
        if ch.is_whitespace() {
            out.push(ch);
            chars.next();
            continue;
        }
        let mut end = start;
        while let Some((idx, c)) = chars.peek().copied() {
            if c.is_whitespace() {
                break;
            }
            end = idx + c.len_utf8();
            chars.next();
        }
        let token = &text[start..end];
        let bare = token.strip_prefix('#').unwrap_or(token);
        if classify_word(bare) != WordClass::Word {
            out.push_str(token);
            continue;
        }
        let tok_chars: Vec<char> = token.chars().collect();
        for (i, &c) in tok_chars.iter().enumerate() {
            let next_upper = tok_chars.get(i + 1).is_some_and(|n| n.is_uppercase());
            let mapped = map_kaz_char(c, ortho, variant_bit);
            if let Some(m) = mapped {
                if c.is_uppercase() {
                    if next_upper {
                        out.push_str(&m.to_uppercase());
                    } else {
                        let mut it = m.chars();
                        if let Some(first) = it.next() {
                            for uc in first.to_uppercase() {
                                out.push(uc);
                            }
                            out.push_str(it.as_str());
                        }
                    }
                } else {
                    out.push_str(m);
                }
            } else {
                out.push(c);
            }
        }
    }
    out
}

fn map_kaz_char(c: char, ortho: KazOrthography, variant_bit: bool) -> Option<&'static str> {
    let lower = match c {
        'А' | 'а' => 'а',
        'Ә' | 'ә' => 'ә',
        'Б' | 'б' => 'б',
        'В' | 'в' => 'в',
        'Г' | 'г' => 'г',
        'Ғ' | 'ғ' => 'ғ',
        'Д' | 'д' => 'д',
        'Е' | 'е' => 'е',
        'Ё' | 'ё' => 'ё',
        'Ж' | 'ж' => 'ж',
        'З' | 'з' => 'з',
        'И' | 'и' => 'и',
        'Й' | 'й' => 'й',
        'К' | 'к' => 'к',
        'Қ' | 'қ' => 'қ',
        'Л' | 'л' => 'л',
        'М' | 'м' => 'м',
        'Н' | 'н' => 'н',
        'Ң' | 'ң' => 'ң',
        'О' | 'о' => 'о',
        'Ө' | 'ө' => 'ө',
        'П' | 'п' => 'п',
        'Р' | 'р' => 'р',
        'С' | 'с' => 'с',
        'Т' | 'т' => 'т',
        'У' | 'у' => 'у',
        'Ұ' | 'ұ' => 'ұ',
        'Ү' | 'ү' => 'ү',
        'Ф' | 'ф' => 'ф',
        'Х' | 'х' => 'х',
        'Һ' | 'һ' => 'һ',
        'Ц' | 'ц' => 'ц',
        'Ч' | 'ч' => 'ч',
        'Ш' | 'ш' => 'ш',
        'Щ' | 'щ' => 'щ',
        'Ъ' | 'ъ' => 'ъ',
        'Ы' | 'ы' => 'ы',
        'І' | 'і' => 'і',
        'Ь' | 'ь' => 'ь',
        'Э' | 'э' => 'э',
        'Ю' | 'ю' => 'ю',
        'Я' | 'я' => 'я',
        _ => return None,
    };

    let s = match (ortho, lower) {
        // Common base mappings shared across all three orthographies.
        (_, 'а') => "a",
        (_, 'б') => "b",
        (_, 'в') => "v",
        (_, 'г') => "g",
        (_, 'д') => "d",
        (_, 'е') => "e",
        (_, 'з') => "z",
        (_, 'к') => "k",
        (_, 'л') => "l",
        (_, 'м') => "m",
        (_, 'н') => "n",
        (_, 'о') => "o",
        (_, 'п') => "p",
        (_, 'р') => "r",
        (_, 'с') => "s",
        (_, 'т') => "t",
        (_, 'ф') => "f",
        (_, 'х') | (_, 'һ') => "h",
        (_, 'ц') => "ts",
        (_, 'ъ') | (_, 'ь') => "",
        (_, 'э') => "e",
        (_, 'ю') => "iu",
        (_, 'я') => "ia",
        (_, 'ё') => "io",
        (_, 'щ') => "shch",

        // Apr-2021 official diacritic standard (ŋ vs ñ via variant_bit).
        (KazOrthography::Official2021, 'ә') => "ä",
        (KazOrthography::Official2021, 'ғ') => "ğ",
        (KazOrthography::Official2021, 'ж') => "j",
        (KazOrthography::Official2021, 'и') | (KazOrthography::Official2021, 'й') => "i",
        (KazOrthography::Official2021, 'қ') => "q",
        (KazOrthography::Official2021, 'ң') => {
            if variant_bit {
                "ñ"
            } else {
                "ŋ"
            }
        }
        (KazOrthography::Official2021, 'ө') => "ö",
        (KazOrthography::Official2021, 'у') => "u",
        (KazOrthography::Official2021, 'ұ') => "ū",
        (KazOrthography::Official2021, 'ү') => "ü",
        (KazOrthography::Official2021, 'ч') => "ch",
        (KazOrthography::Official2021, 'ш') => "ş",
        (KazOrthography::Official2021, 'ы') => "y",
        (KazOrthography::Official2021, 'і') => "ı",

        // Feb-2018 acute-accent decree.
        (KazOrthography::Acute2018, 'ә') => "á",
        (KazOrthography::Acute2018, 'ғ') => "ǵ",
        (KazOrthography::Acute2018, 'ж') => "j",
        (KazOrthography::Acute2018, 'и') | (KazOrthography::Acute2018, 'й') => "ı",
        (KazOrthography::Acute2018, 'қ') => "q",
        (KazOrthography::Acute2018, 'ң') => "ń",
        (KazOrthography::Acute2018, 'ө') => "ó",
        (KazOrthography::Acute2018, 'у') => "ý",
        (KazOrthography::Acute2018, 'ұ') => "u",
        (KazOrthography::Acute2018, 'ү') => "ú",
        (KazOrthography::Acute2018, 'ч') => "ch",
        (KazOrthography::Acute2018, 'ш') => "sh",
        (KazOrthography::Acute2018, 'ы') => "y",
        (KazOrthography::Acute2018, 'і') => "i",

        // Informal ASCII / SMS transliteration.
        (KazOrthography::AsciiUgc, 'ә') => "a",
        (KazOrthography::AsciiUgc, 'ғ') => "g",
        (KazOrthography::AsciiUgc, 'ж') => {
            if variant_bit {
                "zh"
            } else {
                "j"
            }
        }
        (KazOrthography::AsciiUgc, 'и') | (KazOrthography::AsciiUgc, 'й') => "i",
        (KazOrthography::AsciiUgc, 'қ') => {
            if variant_bit {
                "k"
            } else {
                "q"
            }
        }
        (KazOrthography::AsciiUgc, 'ң') => {
            if variant_bit {
                "ng"
            } else {
                "n"
            }
        }
        (KazOrthography::AsciiUgc, 'ө') => "o",
        (KazOrthography::AsciiUgc, 'у')
        | (KazOrthography::AsciiUgc, 'ұ')
        | (KazOrthography::AsciiUgc, 'ү') => "u",
        (KazOrthography::AsciiUgc, 'ч') => "ch",
        (KazOrthography::AsciiUgc, 'ш') => "sh",
        (KazOrthography::AsciiUgc, 'ы') => "y",
        (KazOrthography::AsciiUgc, 'і') => "i",
        _ => return None,
    };
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transliterates_all_three_orthographies_and_preserves_tokens() {
        let sample = "Қазақ тілі — өте әдемі! @user https://t.co/abc 2026 Шымкент";
        let o21_ng = transliterate_kaz_cyrl(sample, KazOrthography::Official2021, false);
        assert!(o21_ng.contains("Qazaq"));
        assert!(o21_ng.contains("öte"));
        assert!(o21_ng.contains("ädemı"));
        assert!(o21_ng.contains("Şymkent"));
        assert!(o21_ng.contains("@user https://t.co/abc 2026"));

        let o21_enye = transliterate_kaz_cyrl("әңгіме", KazOrthography::Official2021, true);
        assert_eq!(o21_enye, "äñgıme");
        let o21_eng = transliterate_kaz_cyrl("әңгіме", KazOrthography::Official2021, false);
        assert_eq!(o21_eng, "äŋgıme");

        let o18 = transliterate_kaz_cyrl("Қазақша ғажайып", KazOrthography::Acute2018, false);
        assert_eq!(o18, "Qazaqsha ǵajaıyp");

        let ascii = transliterate_kaz_cyrl("Қалайсың жақсы", KazOrthography::AsciiUgc, false);
        assert_eq!(ascii, "Qalaisyn jaqsy");
        let ascii_v = transliterate_kaz_cyrl("Қалайсың жақсы", KazOrthography::AsciiUgc, true);
        assert_eq!(ascii_v, "Kalaisyng zhaksy");
    }

    #[test]
    fn uppercase_and_distribution() {
        assert_eq!(
            transliterate_kaz_cyrl("ШЫМКЕНТ", KazOrthography::Acute2018, false),
            "SHYMKENT"
        );
        assert_eq!(
            transliterate_kaz_cyrl("Шымкент", KazOrthography::Acute2018, false),
            "Shymkent"
        );
        let (mut c21, mut c18, mut ca) = (0usize, 0usize, 0usize);
        for i in 0..10_000 {
            match select_kaz_orthography(&format!("doc-{i}")).0 {
                KazOrthography::Official2021 => c21 += 1,
                KazOrthography::Acute2018 => c18 += 1,
                KazOrthography::AsciiUgc => ca += 1,
            }
        }
        assert!((4700..=5300).contains(&c21), "c21={c21}");
        assert!((2200..=2800).contains(&c18), "c18={c18}");
        assert!((2200..=2800).contains(&ca), "ca={ca}");
    }
}
