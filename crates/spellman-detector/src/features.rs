//! Character n-gram feature extraction.
//!
//! Text is split on whitespace and each word is **classified** before
//! packing: URLs, emails, @mentions and digit-bearing ASCII tokens are
//! canonicalized to fixed sentinel codepoints ([`SENTINEL_URL`] etc.) so
//! their arbitrary random tails never pollute the n-gram pool, while real
//! words are lowercased and wrapped in boundary markers
//! (`\u{2}` begin-of-word, `\u{3}` end-of-word — never produced by
//! lowercasing real text). Every n-gram with `n_min <= n <= n_max` over the
//! wrapped sequence is emitted as a packed `u64` key:
//! `k = ((...((c0 << 21) | c1) << 21 | ...) << 21 | c_{n-1}`
//! (wrapping; n >= 4 overflows 64 bits, which is fine — the mixer spreads the
//! wrapped value and the encoding stays injective for n <= 3, capturing whole
//! short words exactly).
//!
//! Boundaries make prefix/suffix n-grams explicit: the trigram
//! `(\u{2}, с, о)` is "word starts with со" — the affix signal that separates
//! Russian/Belarusian/Ukrainian verb endings.
//!
//! Canonicalization guards: a leading `#` is stripped (hashtags keep their
//! word — `#красноярск` is language evidence), and every class rule is
//! ASCII-only so Cyrillic dotted abbreviations (`т.е.`, `т.д.`) and
//! digit-bearing Cyrillic words (`миллион2020`) always pass through as real
//! words.
//!
//! # Lexical channel (version 3)
//!
//! On top of the char n-grams, every word emits two whole-word keys into the
//! same `u64` key space (fastText's word/wordNgram features; the signal char
//! n-grams cannot see — function words and long shared stems):
//! - a **word-unigram** key: FNV-1a-64 over the same lowercased (or
//!   canonicalized-sentinel) codepoints that feed the packer;
//! - a **word-bigram** key over adjacent retained words.
//!
//! Both are XORed with domain-separation salts ([`TAG_WORD`], [`TAG_BIGRAM`])
//! extending the `N_TAG` scheme, then flow through the feature hasher like
//! any other key. They are emitted interleaved — after each word's char
//! n-grams, its unigram key, then its bigram with the previous word — so the
//! extraction stays streaming and K-truncation keeps a proportional mix of
//! both channels in long documents.
//!
//! The output of [`token_keys`] is stable across versions (verified against
//! the frozen v3 compatibility fixture `fixtures/hash_vectors.json`).

/// Word-begin boundary marker.
pub const BOW: char = '\u{2}';
/// Word-end boundary marker.
pub const EOW: char = '\u{3}';

/// Token-class canonicalization sentinels: private-use codepoints that never
/// occur in real text. A canonicalized word packs as `[BOW, sentinel, EOW]`,
/// so every URL/email/mention/number contributes the same handful of neutral
/// anchor n-grams regardless of its random tail — and weighs ~30 n-grams in
/// the mean-pool instead of the ~125 a 25-char URL would generate.
pub const SENTINEL_URL: char = '\u{E001}';
/// `user@domain.tld` → this sentinel.
pub const SENTINEL_EMAIL: char = '\u{E002}';
/// `@nickname` → this sentinel (nicknames are arbitrary Latin, not language
/// evidence).
pub const SENTINEL_MENTION: char = '\u{E003}';
/// Digit-bearing ASCII token (`2020`, `3.5.2`, `COVID19`, `100px`) → this
/// sentinel.
pub const SENTINEL_NUM: char = '\u{E004}';

/// Bits per codepoint in the packed key. Unicode codepoints fit in 21 bits.
pub const CP_BITS: u32 = 21;
const CP_MASK: u64 = (1 << CP_BITS) - 1;

/// N-gram window configuration. Serialized in model metadata.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FeatureConfig {
    pub n_min: u8,
    pub n_max: u8,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        FeatureConfig { n_min: 1, n_max: 5 }
    }
}

/// Pack a character slice into a `u64` key (wrapping shift-or chain).
///
/// Kept for reference/tests; the rolling packer in [`token_keys`] produces
/// the identical multiset of keys incrementally.
#[inline]
pub fn pack_ngram(chars: &[char]) -> u64 {
    let mut key: u64 = 0;
    for &c in chars {
        key = (key << CP_BITS) | ((c as u64) & CP_MASK);
    }
    key
}

const M1: u64 = (1 << CP_BITS) - 1;
const M2: u64 = (1 << (2 * CP_BITS)) - 1;
const M3: u64 = (1 << (3 * CP_BITS)) - 1;

/// Per-n domain-separation salt, XORed into every key: `key ^ (n * ODD)`.
/// Without it, u64 wrapping makes every 5-gram key bit-identical to its
/// suffix 4-gram key (and 4-grams collide across first chars sharing low
/// bits) — the model then sees amplified 4-grams instead of real 5-grams.
/// The XOR is bijective for fixed n, so within an order keys are unchanged;
/// across orders, windows no longer alias.
pub const N_TAG: [u64; 6] = {
    let odd = 0x9E37_79B9_7F4A_7C15u64;
    let mut tags = [0u64; 6];
    let mut n = 0;
    while n < 6 {
        tags[n] = (n as u64).wrapping_mul(odd);
        n += 1;
    }
    tags
};

/// Domain-separation salt for word-unigram keys — `N_TAG` continued at n = 6.
pub const TAG_WORD: u64 = 6u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);
/// Domain-separation salt for word-bigram keys — `N_TAG` continued at n = 7.
pub const TAG_BIGRAM: u64 = 7u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);

/// FNV-1a 64-bit offset basis and prime: the word-hash channel's mixer.
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// One FNV-1a-64 step over a codepoint.
#[inline(always)]
pub fn fnv_step(h: u64, cp: u64) -> u64 {
    (h ^ cp).wrapping_mul(FNV_PRIME)
}

/// MurmurHash3-64 finalizer: the bigram combiner. Mixes the two word hashes
/// into one well-spread u64 before the domain salt.
#[inline(always)]
pub fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

/// Word-unigram key from a word's FNV-1a-64 hash.
#[inline(always)]
pub fn word_unigram_key(word_hash: u64) -> u64 {
    word_hash ^ TAG_WORD
}

/// Word-bigram key from the hashes of two adjacent retained words.
#[inline(always)]
pub fn word_bigram_key(prev: u64, cur: u64) -> u64 {
    fmix64(prev ^ cur.rotate_left(32)) ^ TAG_BIGRAM
}

/// Lowercase fast path for the scripts this detector routes: ASCII and the
/// main Cyrillic block А-Я are simple +0x20 offsets; the Cyrillic supplement
/// block U+0400-U+040F (Ё І Ї Є …) is a uniform +0x50. Both match
/// `char::to_lowercase` exactly for these ranges. Returns `None` for
/// everything else (caller falls back to the full Unicode mapping, which
/// may expand to multiple codepoints).
#[inline]
fn fast_lower(c: char) -> Option<char> {
    match c {
        'A'..='Z' | '\u{0410}'..='\u{042F}' => char::from_u32(c as u32 + 0x20),
        '\u{0400}'..='\u{040F}' => char::from_u32(c as u32 + 0x50),
        'a'..='z' | '\u{0430}'..='\u{044F}' | '\u{0450}'..='\u{045F}' => Some(c),
        _ => None,
    }
}

/// Structural class of a whitespace-delimited word (after a leading `#` has
/// been stripped). Pure ASCII byte checks — no Unicode tables or regex.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WordClass {
    /// Ordinary word: packed as-is.
    Word,
    /// `http(s)://…`, `www.…` or a bare ASCII domain → [`SENTINEL_URL`].
    Url,
    /// `user@domain.tld` → [`SENTINEL_EMAIL`].
    Email,
    /// `@nickname` → [`SENTINEL_MENTION`].
    Mention,
    /// Digit-bearing ASCII token → [`SENTINEL_NUM`].
    Num,
}

fn starts_with_ignore_case(word: &str, prefix: &str) -> bool {
    word.len() >= prefix.len()
        && word.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// `letters/digits/hyphens/dots`, non-empty labels, alphabetic TLD of
/// length ≥ 2 (`t.co` yes, `a.b` no — protects `U.S.A.`-style abbreviations,
/// whose final label is a single letter). Zero-allocation single pass.
fn is_ascii_domain(s: &str) -> bool {
    if !s.is_ascii() || !s.contains('.') {
        return false;
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    {
        return false;
    }
    let mut last = "";
    for label in s.split('.') {
        if label.is_empty() {
            return false;
        }
        last = label;
    }
    last.len() >= 2 && last.bytes().all(|b| b.is_ascii_alphabetic())
}

/// Classify one word. Evaluation order matters and is part of the contract:
/// mention → URL prefix → email → digit-bearing ASCII → bare domain → word.
#[inline]
pub fn classify_word(word: &str) -> WordClass {
    let bytes = word.as_bytes();
    // Fast negative: a leading non-ASCII byte rules out every class — the
    // mention marker and the URL prefixes are leading ASCII, and email
    // locals, digit tokens and bare domains must be all-ASCII — so
    // Cyrillic-initial words (the common case) classify without scanning.
    let Some(&first) = bytes.first() else {
        return WordClass::Word;
    };
    if first >= 0x80 {
        return WordClass::Word;
    }
    if first == b'@' {
        return if bytes.len() > 1 {
            WordClass::Mention
        } else {
            WordClass::Word
        };
    }
    // Single-pass guard: every remaining class (URL, email, digit, domain)
    // contains at least one of '.', ':', '@', or an ASCII digit.
    if !bytes
        .iter()
        .any(|&b| b == b'.' || b == b':' || b == b'@' || b.is_ascii_digit())
    {
        return WordClass::Word;
    }
    classify_word_slow(word)
}

#[cold]
#[inline(never)]
fn classify_word_slow(word: &str) -> WordClass {
    if starts_with_ignore_case(word, "http://")
        || starts_with_ignore_case(word, "https://")
        || starts_with_ignore_case(word, "www.")
    {
        return WordClass::Url;
    }
    if let Some((local, domain)) = word.split_once('@')
        && !domain.contains('@')
        && !local.is_empty()
        && local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-'))
        && is_ascii_domain(domain)
    {
        return WordClass::Email;
    }
    if word.is_ascii() && word.bytes().any(|b| b.is_ascii_digit()) {
        return WordClass::Num;
    }
    if is_ascii_domain(word) {
        return WordClass::Url;
    }
    WordClass::Word
}

/// Emit char n-grams (`cfg.n_min..=cfg.n_max`) over `[BOW, lower(word)..., EOW]`
/// and the word-unigram key for a single pre-classified word (after `#`-stripping,
/// raw characters — not a sentinel), returning its FNV-1a-64 hash for optional
/// bigram chaining.
///
/// Shares the exact rolling packer and case-folding logic with
/// [`for_each_key_observed`], so word-level multi-language scoring stays
/// bit-identical to the document-level feature pipeline.
#[inline]
pub(crate) fn push_word_unigram_keys(word: &str, cfg: &FeatureConfig, out: &mut Vec<u64>) -> u64 {
    let n_max = (cfg.n_max as usize).min(N_TAG.len() - 1);
    let n_min = cfg.n_min as usize;
    let mut r: u64 = 0;
    let mut len: usize = 0;
    let mut h: u64 = FNV_OFFSET;

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn feed_vec(
        r: &mut u64,
        len: &mut usize,
        c: u64,
        n_min: usize,
        n_max: usize,
        out: &mut Vec<u64>,
    ) {
        let nr = (*r << CP_BITS) | (c & CP_MASK);
        *r = nr;
        let nl = *len + 1;
        *len = nl;
        if n_min == 1 && n_max == 5 {
            out.push((nr & M1) ^ N_TAG[1]);
            if nl >= 2 {
                out.push((nr & M2) ^ N_TAG[2]);
                if nl >= 3 {
                    out.push((nr & M3) ^ N_TAG[3]);
                    if nl >= 4 {
                        out.push(nr ^ N_TAG[4]);
                        if nl >= 5 {
                            out.push(nr ^ N_TAG[5]);
                        }
                    }
                }
            }
            return;
        }
        for n in n_min..n_max.min(nl) + 1 {
            let window = match n {
                1 => nr & M1,
                2 => nr & M2,
                3 => nr & M3,
                _ => nr,
            };
            out.push(window ^ N_TAG[n]);
        }
    }

    feed_vec(&mut r, &mut len, BOW as u64, n_min, n_max, out);
    for c in word.chars() {
        match fast_lower(c) {
            Some(lc) => {
                feed_vec(&mut r, &mut len, lc as u64, n_min, n_max, out);
                h = fnv_step(h, lc as u64);
            }
            None => {
                for lc in c.to_lowercase() {
                    feed_vec(&mut r, &mut len, lc as u64, n_min, n_max, out);
                    h = fnv_step(h, lc as u64);
                }
            }
        }
    }
    feed_vec(&mut r, &mut len, EOW as u64, n_min, n_max, out);
    out.push(word_unigram_key(h));
    h
}

/// Inline ASCII-fast-path whitespace splitter bit-identical to
/// `str::split_whitespace()`.
///
/// Only lead bytes `0xC2`, `0xE1`, `0xE2`, `0xE3` can start a non-ASCII Unicode
/// `White_Space` codepoint (Cyrillic `0xD0..=0xD3` never does).
#[inline(always)]
fn for_each_word<'a>(text: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        // Skip leading whitespace.
        while i < len {
            let b = bytes[i];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                i += 1;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if i >= len {
            break;
        }
        let start = i;
        // Scan until next whitespace.
        while i < len {
            let b = bytes[i];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                break;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() {
                    break;
                }
                i += c.len_utf8();
            } else {
                i += 1;
            }
        }
        f(&text[start..i]);
    }
}

/// Upper bound on keys emitted by `n_min == 1 && n_max == 5` for any valid UTF-8
/// string of `byte_len` bytes (worst case: 2-byte UTF-8 chars expanding to 3
/// lowercase chars + BOW/EOW/unigram/bigram).
#[inline(always)]
fn max_keys_1_5(byte_len: usize) -> usize {
    byte_len.saturating_mul(8).saturating_add(16)
}

#[inline(always)]
fn write_one_slice(rem: &mut &mut [u64], key: u64) {
    if let Some((slot, rest)) = std::mem::take(rem).split_first_mut() {
        *slot = key;
        *rem = rest;
    }
}

#[inline(always)]
fn feed_1_5_slice(rem: &mut &mut [u64], r: &mut u64, len: &mut usize, c: u64) {
    let nr = (*r << CP_BITS) | (c & CP_MASK);
    *r = nr;
    let nl = *len + 1;
    *len = nl;
    if nl >= 5 {
        if let Some((dst, rest)) = std::mem::take(rem).split_first_chunk_mut::<5>() {
            dst[0] = (nr & M1) ^ N_TAG[1];
            dst[1] = (nr & M2) ^ N_TAG[2];
            dst[2] = (nr & M3) ^ N_TAG[3];
            dst[3] = nr ^ N_TAG[4];
            dst[4] = nr ^ N_TAG[5];
            *rem = rest;
        }
        return;
    }
    match nl {
        1 => write_one_slice(rem, (nr & M1) ^ N_TAG[1]),
        2 => {
            if let Some((dst, rest)) = std::mem::take(rem).split_first_chunk_mut::<2>() {
                dst[0] = (nr & M1) ^ N_TAG[1];
                dst[1] = (nr & M2) ^ N_TAG[2];
                *rem = rest;
            }
        }
        3 => {
            if let Some((dst, rest)) = std::mem::take(rem).split_first_chunk_mut::<3>() {
                dst[0] = (nr & M1) ^ N_TAG[1];
                dst[1] = (nr & M2) ^ N_TAG[2];
                dst[2] = (nr & M3) ^ N_TAG[3];
                *rem = rest;
            }
        }
        _ => {
            if let Some((dst, rest)) = std::mem::take(rem).split_first_chunk_mut::<4>() {
                dst[0] = (nr & M1) ^ N_TAG[1];
                dst[1] = (nr & M2) ^ N_TAG[2];
                dst[2] = (nr & M3) ^ N_TAG[3];
                dst[3] = nr ^ N_TAG[4];
                *rem = rest;
            }
        }
    }
}

#[cold]
#[inline(never)]
fn non_ascii_ws_len(s: &str) -> Option<usize> {
    let c = s.chars().next()?;
    if c.is_whitespace() {
        Some(c.len_utf8())
    } else {
        None
    }
}

#[cold]
#[inline(never)]
fn handle_sentinel<const COUNT_SCRIPTS: bool>(
    word: &str,
    sentinel: char,
    rem: &mut &mut [u64],
    r: &mut u64,
    wlen: &mut usize,
    h: &mut u64,
    scripts: &mut crate::route::ScriptCounts,
) {
    if COUNT_SCRIPTS {
        for c in word.chars() {
            scripts.add(c);
        }
    }
    feed_1_5_slice(rem, r, wlen, sentinel as u64);
    *h = fnv_step(*h, sentinel as u64);
}

#[cold]
#[inline(never)]
fn handle_rare_char<const COUNT_SCRIPTS: bool>(
    tail: &str,
    rem: &mut &mut [u64],
    r: &mut u64,
    wlen: &mut usize,
    h: &mut u64,
    scripts: &mut crate::route::ScriptCounts,
) -> usize {
    let c = tail.chars().next().unwrap();
    if COUNT_SCRIPTS {
        scripts.add(c);
    }
    match fast_lower(c) {
        Some(lc) => {
            feed_1_5_slice(rem, r, wlen, lc as u64);
            *h = fnv_step(*h, lc as u64);
        }
        None => {
            for lc in c.to_lowercase() {
                feed_1_5_slice(rem, r, wlen, lc as u64);
                *h = fnv_step(*h, lc as u64);
            }
        }
    }
    c.len_utf8()
}

/// Specialized flat-slice key extractor for the default `n_min == 1 && n_max == 5`
/// window.
///
/// The word loop is inlined directly (no closure boundary), rare paths
/// (sentinels, non-ASCII whitespace, extended Unicode) are outlined `#[cold]`,
/// and the hot ASCII/Cyrillic character loop has a single `feed_1_5_slice` call
/// site with zero function calls so LLVM keeps tag/mask NEON vectors and all
/// loop state in registers.
#[inline(always)]
fn extract_keys_1_5_impl<const COUNT_SCRIPTS: bool>(
    text: &str,
    buf: &mut [u64],
) -> (usize, crate::route::ScriptCounts) {
    let total_len = buf.len();
    let mut rem: &mut [u64] = buf;
    let mut prev_word: u64 = 0;
    let mut has_prev = false;
    let mut scripts = crate::route::ScriptCounts::default();
    let mut lat_count: usize = 0;
    let mut cyr_count: usize = 0;

    let bytes = text.as_bytes();
    let text_len = bytes.len();
    let mut wi = 0usize;

    while wi < text_len {
        // Skip leading whitespace.
        while wi < text_len {
            let b = bytes[wi];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                wi += 1;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                if let Some(step) = non_ascii_ws_len(&text[wi..]) {
                    wi += step;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if wi >= text_len {
            break;
        }
        let start = wi;
        // Scan until next whitespace.
        while wi < text_len {
            let b = bytes[wi];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                break;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                if non_ascii_ws_len(&text[wi..]).is_some() {
                    break;
                }
                wi += text[wi..].chars().next().unwrap().len_utf8();
            } else {
                wi += 1;
            }
        }

        let word = &text[start..wi];
        let word = word.strip_prefix('#').unwrap_or(word);
        if word.is_empty() {
            continue;
        }
        let sentinel = match classify_word(word) {
            WordClass::Word => None,
            WordClass::Url => Some(SENTINEL_URL),
            WordClass::Email => Some(SENTINEL_EMAIL),
            WordClass::Mention => Some(SENTINEL_MENTION),
            WordClass::Num => Some(SENTINEL_NUM),
        };
        let mut h: u64 = FNV_OFFSET;

        // Emit BOW as position 1 (always nl == 1).
        let mut r: u64 = BOW as u64;
        let mut wlen: usize = 1;
        write_one_slice(&mut rem, (BOW as u64) ^ N_TAG[1]);

        if let Some(s) = sentinel {
            handle_sentinel::<COUNT_SCRIPTS>(
                word,
                s,
                &mut rem,
                &mut r,
                &mut wlen,
                &mut h,
                &mut scripts,
            );
        } else {
            let wbytes = word.as_bytes();
            let mut i = 0usize;
            while i < wbytes.len() {
                let b = wbytes[i];
                let lc: u64;
                if b < 0x80 {
                    let lower = b | 0x20;
                    if lower.wrapping_sub(b'a') < 26 {
                        if COUNT_SCRIPTS {
                            lat_count += 1;
                        }
                        lc = lower as u64;
                    } else {
                        lc = b as u64;
                    }
                    i += 1;
                } else if (b == 0xD0 || b == 0xD1) && i + 1 < wbytes.len() {
                    let cp = (((b & 0x1F) as u32) << 6) | ((wbytes[i + 1] & 0x3F) as u32);
                    if cp <= 0x045F {
                        if COUNT_SCRIPTS {
                            cyr_count += 1;
                        }
                        lc = if cp >= 0x0430 {
                            cp as u64
                        } else if cp >= 0x0410 {
                            (cp + 0x20) as u64
                        } else {
                            (cp + 0x50) as u64
                        };
                        i += 2;
                    } else {
                        i += handle_rare_char::<COUNT_SCRIPTS>(
                            &word[i..],
                            &mut rem,
                            &mut r,
                            &mut wlen,
                            &mut h,
                            &mut scripts,
                        );
                        continue;
                    }
                } else {
                    i += handle_rare_char::<COUNT_SCRIPTS>(
                        &word[i..],
                        &mut rem,
                        &mut r,
                        &mut wlen,
                        &mut h,
                        &mut scripts,
                    );
                    continue;
                }
                feed_1_5_slice(&mut rem, &mut r, &mut wlen, lc);
                h = fnv_step(h, lc);
            }
        }
        feed_1_5_slice(&mut rem, &mut r, &mut wlen, EOW as u64);
        write_one_slice(&mut rem, word_unigram_key(h));
        if has_prev {
            write_one_slice(&mut rem, word_bigram_key(prev_word, h));
        }
        prev_word = h;
        has_prev = true;
    }

    if COUNT_SCRIPTS {
        scripts.latin += lat_count;
        scripts.cyrillic += cyr_count;
    }
    (total_len - rem.len(), scripts)
}

/// Fixed L1-resident chunk buffer length for the fused 1..=5 pipeline.
/// Fits comfortably in L1d (8 KB keys + 4 KB tokens = 12 KB) and lets the
/// word loop hoist the flush check outside the per-character hot loop.
/// `accumulate_tokens` handles arbitrary slice lengths via its own internal
/// `i16`-safe chunking (`<= 504` / `508` tokens per sub-chunk).
pub(crate) const FUSED_BUF_LEN: usize = 1024;
const FUSED_HEADROOM: usize = 32;

#[cold]
#[inline(never)]
fn flush_buf(
    key_buf: &mut [u64; FUSED_BUF_LEN],
    written: usize,
    on_chunk: &mut impl FnMut(&[u64]),
) {
    on_chunk(&key_buf[..written]);
}

/// Cold streaming fallback for unbroken non-sentinel words whose upper-bound
/// key count exceeds [`FUSED_BUF_LEN`] (> 126 UTF-8 bytes).
#[cold]
#[inline(never)]
fn extract_huge_word_chunked(
    word: &str,
    key_buf: &mut [u64; FUSED_BUF_LEN],
    r: &mut u64,
    wlen: &mut usize,
    h: &mut u64,
    scripts: &mut crate::route::ScriptCounts,
    on_chunk: &mut impl FnMut(&[u64]),
) -> Option<usize> {
    let mut rem: &mut [u64] = &mut key_buf[..];
    write_one_slice(&mut rem, (BOW as u64) ^ N_TAG[1]);
    for c in word.chars() {
        scripts.add(c);
        if scripts.kana > 0 {
            return None;
        }
        match fast_lower(c) {
            Some(lc) => {
                feed_1_5_slice(&mut rem, r, wlen, lc as u64);
                *h = fnv_step(*h, lc as u64);
            }
            None => {
                for lc in c.to_lowercase() {
                    feed_1_5_slice(&mut rem, r, wlen, lc as u64);
                    *h = fnv_step(*h, lc as u64);
                }
            }
        }
        if rem.len() <= FUSED_HEADROOM {
            let written = FUSED_BUF_LEN - rem.len();
            flush_buf(key_buf, written, on_chunk);
            rem = &mut key_buf[..];
        }
    }
    Some(FUSED_BUF_LEN - rem.len())
}

/// Streaming L1-buffer key extractor for the default `n_min == 1 && n_max == 5`
/// window using caller-provided `key_buf` (zero stack `_bzero`, zero heap
/// allocation).
///
/// The flush check is hoisted to once per word so the per-character hot loop
/// has zero buffer-capacity checks. Short-circuits immediately on Kana
/// (`Lang::Jpn`). For texts that finish within a single chunk, `on_chunk` is
/// invoked only when `route` is `Route::Group(_)`.
fn extract_keys_1_5_chunked(
    text: &str,
    key_buf: &mut [u64; FUSED_BUF_LEN],
    mut on_chunk: impl FnMut(&[u64]),
) -> crate::route::Route {
    let mut rem: &mut [u64] = &mut key_buf[..];
    let mut prev_word: u64 = 0;
    let mut has_prev = false;
    let mut scripts = crate::route::ScriptCounts::default();
    let mut lat_count: usize = 0;
    let mut cyr_count: usize = 0;

    let bytes = text.as_bytes();
    let text_len = bytes.len();
    let mut wi = 0usize;

    while wi < text_len {
        while wi < text_len {
            let b = bytes[wi];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                wi += 1;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                if let Some(step) = non_ascii_ws_len(&text[wi..]) {
                    wi += step;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if wi >= text_len {
            break;
        }
        let start = wi;
        while wi < text_len {
            let b = bytes[wi];
            if b == b' ' || b.wrapping_sub(0x09) <= 4 {
                break;
            } else if matches!(b, 0xC2 | 0xE1 | 0xE2 | 0xE3) {
                if non_ascii_ws_len(&text[wi..]).is_some() {
                    break;
                }
                wi += text[wi..].chars().next().unwrap().len_utf8();
            } else {
                wi += 1;
            }
        }

        let word = &text[start..wi];
        let word = word.strip_prefix('#').unwrap_or(word);
        if word.is_empty() {
            continue;
        }
        let sentinel = match classify_word(word) {
            WordClass::Word => None,
            WordClass::Url => Some(SENTINEL_URL),
            WordClass::Email => Some(SENTINEL_EMAIL),
            WordClass::Mention => Some(SENTINEL_MENTION),
            WordClass::Num => Some(SENTINEL_NUM),
        };
        let mut h: u64 = FNV_OFFSET;
        let mut r: u64 = BOW as u64;
        let mut wlen: usize = 1;

        if let Some(s) = sentinel {
            if rem.len() < 16 {
                let written = FUSED_BUF_LEN - rem.len();
                flush_buf(key_buf, written, &mut on_chunk);
                rem = &mut key_buf[..];
            }
            write_one_slice(&mut rem, (BOW as u64) ^ N_TAG[1]);
            handle_sentinel::<true>(word, s, &mut rem, &mut r, &mut wlen, &mut h, &mut scripts);
            if scripts.kana > 0 {
                return crate::route::Route::Direct(spellman_language::Lang::Jpn);
            }
        } else {
            let need = max_keys_1_5(word.len());
            if need <= FUSED_BUF_LEN {
                if rem.len() < need {
                    let written = FUSED_BUF_LEN - rem.len();
                    flush_buf(key_buf, written, &mut on_chunk);
                    rem = &mut key_buf[..];
                }
                write_one_slice(&mut rem, (BOW as u64) ^ N_TAG[1]);
                let wbytes = word.as_bytes();
                let mut i = 0usize;
                while i < wbytes.len() {
                    let b = wbytes[i];
                    let lc: u64;
                    if b < 0x80 {
                        let lower = b | 0x20;
                        if lower.wrapping_sub(b'a') < 26 {
                            lat_count += 1;
                            lc = lower as u64;
                        } else {
                            lc = b as u64;
                        }
                        i += 1;
                    } else if (b == 0xD0 || b == 0xD1) && i + 1 < wbytes.len() {
                        let cp = (((b & 0x1F) as u32) << 6) | ((wbytes[i + 1] & 0x3F) as u32);
                        if cp <= 0x045F {
                            cyr_count += 1;
                            lc = if cp >= 0x0430 {
                                cp as u64
                            } else if cp >= 0x0410 {
                                (cp + 0x20) as u64
                            } else {
                                (cp + 0x50) as u64
                            };
                            i += 2;
                        } else {
                            i += handle_rare_char::<true>(
                                &word[i..],
                                &mut rem,
                                &mut r,
                                &mut wlen,
                                &mut h,
                                &mut scripts,
                            );
                            if scripts.kana > 0 {
                                return crate::route::Route::Direct(spellman_language::Lang::Jpn);
                            }
                            continue;
                        }
                    } else {
                        i += handle_rare_char::<true>(
                            &word[i..],
                            &mut rem,
                            &mut r,
                            &mut wlen,
                            &mut h,
                            &mut scripts,
                        );
                        if scripts.kana > 0 {
                            return crate::route::Route::Direct(spellman_language::Lang::Jpn);
                        }
                        continue;
                    }
                    feed_1_5_slice(&mut rem, &mut r, &mut wlen, lc);
                    h = fnv_step(h, lc);
                }
            } else {
                let written = FUSED_BUF_LEN - rem.len();
                if written > 0 {
                    flush_buf(key_buf, written, &mut on_chunk);
                }
                let Some(new_written) = extract_huge_word_chunked(
                    word,
                    key_buf,
                    &mut r,
                    &mut wlen,
                    &mut h,
                    &mut scripts,
                    &mut on_chunk,
                ) else {
                    return crate::route::Route::Direct(spellman_language::Lang::Jpn);
                };
                rem = &mut key_buf[new_written..];
            }
        }
        feed_1_5_slice(&mut rem, &mut r, &mut wlen, EOW as u64);
        write_one_slice(&mut rem, word_unigram_key(h));
        if has_prev {
            write_one_slice(&mut rem, word_bigram_key(prev_word, h));
        }
        prev_word = h;
        has_prev = true;
    }

    scripts.latin += lat_count;
    scripts.cyrillic += cyr_count;
    let route = scripts.route();
    let written = FUSED_BUF_LEN - rem.len();
    if written > 0 && matches!(route, crate::route::Route::Group(_)) {
        on_chunk(&key_buf[..written]);
    }
    route
}

/// Extract packed n-gram keys from `text`, in encounter order.
pub fn token_keys(text: &str, cfg: &FeatureConfig) -> Vec<u64> {
    if cfg.n_min == 1 && cfg.n_max == 5 {
        return SCRATCH.with_borrow_mut(|scratch| {
            let need = max_keys_1_5(text.len());
            if scratch.keys.len() < need {
                scratch.keys.resize(need, 0);
            }
            let (n, _) = extract_keys_1_5_impl::<false>(text, &mut scratch.keys[..need]);
            scratch.keys[..n].to_vec()
        });
    }
    let mut keys: Vec<u64> = Vec::with_capacity(text.len() * 3);
    for_each_key(text, cfg, |key| keys.push(key));
    keys
}

/// Streaming n-gram extraction: invokes `f` with every packed n-gram key in
/// encounter order. Zero-allocation core of the feature pipeline — the
/// rolling packer produces keys one char at a time, so consumers can score
/// or pack without materializing a token vector.
///
/// Rolling packer: one `u64` register per word, shifted by 21 bits per
/// character. The n-gram keys ending at each character are masks of the
/// register — n ≤ 3 windows fit under 64 bits exactly; n ≥ 4 windows wrap,
/// so the key is the full register (the wrap is what makes 5-gram keys
/// equal their suffix 4-gram keys; the multiset matches the reference
/// `pack_ngram` implementation bit-for-bit, only the emission order differs:
/// position-major here, n-major in `pack_ngram`).
///
/// Emission order affects nothing observable — the model consumes the token
/// multiset (float summation order shifts within rounding noise).
pub fn for_each_key<F: FnMut(u64)>(text: &str, cfg: &FeatureConfig, f: F) {
    for_each_key_observed(text, cfg, f, |_| {});
}

/// [`for_each_key`] that also hands every character of `text` that can
/// carry a script — each word's original (pre-lowercasing) characters,
/// sentinel words included — to `observe`, so a caller can count scripts in
/// the same walk instead of decoding the text twice. Whitespace and a
/// stripped leading `#` are not observed; neither belongs to a script.
#[inline]
fn for_each_key_observed<F: FnMut(u64), O: FnMut(char)>(
    text: &str,
    cfg: &FeatureConfig,
    mut f: F,
    observe: O,
) {
    for_each_key_with_kind(text, cfg, |key, _| f(key), observe);
}

#[inline]
fn for_each_key_with_kind<F: FnMut(u64, bool), O: FnMut(char)>(
    text: &str,
    cfg: &FeatureConfig,
    mut f: F,
    mut observe: O,
) {
    // Clamped to the tag table so the per-key `N_TAG[n]` needs no check.
    let n_max = (cfg.n_max as usize).min(N_TAG.len() - 1);
    let n_min = cfg.n_min as usize;
    let mut r: u64 = 0;
    let mut len: usize = 0;
    // Hash of the previous retained word (None before the first): the
    // bigram channel's carry. Words dropped by the `#`-strip do not
    // participate and do not break the chain — bigrams form over the
    // sequence of retained words.
    let mut prev_word: Option<u64> = None;

    // Runs once per character: always inlined, with a specialized unrolled
    // fast path for the default 1..=5 n-gram window.
    #[inline(always)]
    // The indexed loop is the point: the `enumerate().take().skip()` form
    // clippy suggests is the one that compiled to an outlined `nth` call.
    #[allow(clippy::needless_range_loop)]
    fn feed<F: FnMut(u64, bool)>(
        r: &mut u64,
        len: &mut usize,
        c: u64,
        n_min: usize,
        n_max: usize,
        f: &mut F,
    ) {
        let nr = (*r << CP_BITS) | (c & CP_MASK);
        *r = nr;
        let nl = *len + 1;
        *len = nl;
        if n_min == 1 && n_max == 5 {
            f((nr & M1) ^ N_TAG[1], false);
            if nl >= 2 {
                f((nr & M2) ^ N_TAG[2], false);
                if nl >= 3 {
                    f((nr & M3) ^ N_TAG[3], false);
                    if nl >= 4 {
                        f(nr ^ N_TAG[4], false);
                        if nl >= 5 {
                            f(nr ^ N_TAG[5], false);
                        }
                    }
                }
            }
            return;
        }
        // Half-open on purpose: `RangeInclusive` carries an exhausted flag
        // that compiled to ~86 instructions of loop control here.
        for n in n_min..n_max.min(nl) + 1 {
            let window = match n {
                1 => nr & M1,
                2 => nr & M2,
                3 => nr & M3,
                _ => nr, // 4- and 5-gram windows wrap; window is the full register
            };
            f(window ^ N_TAG[n], false);
        }
    }

    // Word-wise state machine: split_whitespace yields word slices with no
    // buffering, each word is classified whole (URL/email/mention/number
    // detection needs the full word), then either its lowercased chars or
    // one class sentinel feed the rolling packer between BOW/EOW markers.
    // Pass-through words emit exactly the same key sequence as the previous
    // char-streaming implementation. The word's codepoints also feed an
    // FNV-1a-64 register in lockstep — the packer and the word hash must
    // see identical codepoints, including case-folding expansions.
    for_each_word(text, |word| {
        // Hashtag: strip one '#' and classify the inner word (#красноярск is
        // real Cyrillic evidence; #COVID2020 becomes a Num sentinel).
        let word = word.strip_prefix('#').unwrap_or(word);
        if word.is_empty() {
            return;
        }
        let sentinel = match classify_word(word) {
            WordClass::Word => None,
            WordClass::Url => Some(SENTINEL_URL),
            WordClass::Email => Some(SENTINEL_EMAIL),
            WordClass::Mention => Some(SENTINEL_MENTION),
            WordClass::Num => Some(SENTINEL_NUM),
        };
        let mut h: u64 = FNV_OFFSET;
        feed(&mut r, &mut len, BOW as u64, n_min, n_max, &mut f);
        match sentinel {
            Some(s) => {
                // The word packs as one sentinel, but its letters still
                // count toward the text's script (an `@ник` mention is
                // Cyrillic evidence for routing).
                word.chars().for_each(&mut observe);
                feed(&mut r, &mut len, s as u64, n_min, n_max, &mut f);
                h = fnv_step(h, s as u64);
            }
            None => {
                for c in word.chars() {
                    observe(c);
                    match fast_lower(c) {
                        Some(lc) => {
                            feed(&mut r, &mut len, lc as u64, n_min, n_max, &mut f);
                            h = fnv_step(h, lc as u64);
                        }
                        None => {
                            for lc in c.to_lowercase() {
                                feed(&mut r, &mut len, lc as u64, n_min, n_max, &mut f);
                                h = fnv_step(h, lc as u64);
                            }
                        }
                    }
                }
            }
        }
        feed(&mut r, &mut len, EOW as u64, n_min, n_max, &mut f);
        // Lexical channel, interleaved after the word's char n-grams: the
        // whole-word key, then the adjacent-word bigram key (none before the
        // first word). Interleaving keeps this streaming — no word-hash
        // buffer — and makes K-truncation keep a proportional mix of the
        // char and lexical channels in long documents.
        f(word_unigram_key(h), true);
        if let Some(prev) = prev_word {
            f(word_bigram_key(prev, h), true);
        }
        prev_word = Some(h);
        r = 0;
        len = 0;
    });
}

/// A token reduced to its signed bucket: `bucket` indexes the folded score
/// table, `neg` flips the row's contribution (signed hashing).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BucketToken {
    pub bucket: u32,
    pub neg: bool,
}

/// Extract signed bucket tokens from `text` for the given `(cfg, hasher, log2_d)`.
pub fn bucket_tokens(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
) -> Vec<BucketToken> {
    let mut tokens = Vec::new();
    bucket_tokens_into(text, cfg, hasher, log2_d, &mut tokens);
    tokens
}

/// Scratch-buffer variant of [`bucket_tokens`]: clears `out`, then fills it
/// with the signed bucket tokens of `text`. Reusing one `Vec` across calls
/// removes the per-call allocation from batch paths.
pub fn bucket_tokens_into(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    out: &mut Vec<BucketToken>,
) {
    out.clear();
    for_each_bucket(text, cfg, hasher, log2_d, |bucket, neg| {
        out.push(BucketToken { bucket, neg });
    });
}

/// Streaming signed-bucket extraction: invokes `f(bucket, neg)` for every
/// n-gram token in encounter order — zero-allocation, single pass.
pub fn for_each_bucket<F: FnMut(u32, bool)>(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    mut f: F,
) {
    for_each_key(text, cfg, |key| {
        let (bucket, neg) = hasher.bucket(key, log2_d);
        f(bucket, neg);
    });
}

struct Scratch {
    keys: Vec<u64>,
    tokens: Vec<u32>,
    chunk_keys: [u64; FUSED_BUF_LEN],
    chunk_tokens: [u32; FUSED_BUF_LEN],
}

thread_local! {
    /// Combined per-thread scratch buffers for single-TLS routed featurization.
    static SCRATCH: std::cell::RefCell<Scratch> = const {
        std::cell::RefCell::new(Scratch {
            keys: Vec::new(),
            tokens: Vec::new(),
            chunk_keys: [0u64; FUSED_BUF_LEN],
            chunk_tokens: [0u32; FUSED_BUF_LEN],
        })
    };
}

/// Fused L1-resident chunk pipeline using thread-local fixed buffers
/// (initialized once per thread, zero per-call `_bzero`, zero heap growth).
pub(crate) fn with_fused_1_5(
    text: &str,
    mut on_chunk: impl FnMut(&[u64], &mut [u32]),
) -> crate::route::Route {
    SCRATCH.with_borrow_mut(|scratch| {
        let tok_buf = &mut scratch.chunk_tokens;
        extract_keys_1_5_chunked(text, &mut scratch.chunk_keys, |keys| {
            on_chunk(keys, tok_buf);
        })
    })
}

/// Bit flag set on packed `u32` tokens produced by [`push_packed_tokens_capped`]
/// when `tag_lexical` is enabled to identify word-unigram and word-bigram keys.
///
/// Bit 31 holds the hash sign (`neg`), bit 30 holds `LEXICAL_FLAG`, and bits
/// `0..log2_d` hold the bucket index (valid for `log2_d <= 30`).
pub const LEXICAL_FLAG: u32 = 1 << 30;

/// Append packed tokens (`bucket | (neg << 31)`) of `text` to `out`, truncated
/// to the first `max_tokens` tokens when `max_tokens > 0`.
///
/// When `tag_lexical` is `true`, lexical-channel tokens (word unigrams and word
/// bigrams) additionally have [`LEXICAL_FLAG`] set in bit 30.
#[allow(clippy::too_many_arguments)]
pub fn push_packed_tokens_capped(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    level: fearless_simd::Level,
    max_tokens: usize,
    tag_lexical: bool,
    out: &mut Vec<u32>,
) {
    assert!(
        !tag_lexical || log2_d <= 30,
        "LEXICAL_FLAG requires log2_d <= 30 (got {log2_d})"
    );
    if !tag_lexical {
        SCRATCH.with_borrow_mut(|scratch| {
            let n = fill_keys(text, cfg, &mut scratch.keys);
            let n = if max_tokens > 0 { n.min(max_tokens) } else { n };
            let start = out.len();
            out.resize(start + n, 0);
            hasher.packed_tokens(&scratch.keys[..n], log2_d, &mut out[start..], level);
        });
        return;
    }

    SCRATCH.with_borrow_mut(|scratch| {
        let keys = &mut scratch.keys;
        keys.clear();
        let cap = if max_tokens > 0 {
            max_tokens
        } else {
            text.len() * 3
        };
        keys.reserve(cap);
        let start = out.len();
        for_each_key_with_kind(
            text,
            cfg,
            |key, is_lex| {
                if max_tokens > 0 && keys.len() >= max_tokens {
                    return;
                }
                keys.push(key);
                out.push(if is_lex { LEXICAL_FLAG } else { 0 });
            },
            |_| {},
        );
        let n = keys.len();
        // Temporarily stash flags inside `scratch.tokens`, hash into `out[start..]`,
        // then OR the flags back.
        if scratch.tokens.len() < n {
            scratch.tokens.resize(n, 0);
        }
        scratch.tokens[..n].copy_from_slice(&out[start..start + n]);
        hasher.packed_tokens(&keys[..n], log2_d, &mut out[start..start + n], level);
        for (tok, &flag) in out[start..start + n].iter_mut().zip(&scratch.tokens[..n]) {
            *tok |= flag;
        }
    });
}

/// Append every packed token (`bucket | (neg << 31)`) of `text` to `out`.
pub fn push_packed_tokens(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    level: fearless_simd::Level,
    out: &mut Vec<u32>,
) {
    SCRATCH.with_borrow_mut(|scratch| {
        let n = fill_keys(text, cfg, &mut scratch.keys);
        let start = out.len();
        out.resize(start + n, 0);
        hasher.packed_tokens(&scratch.keys[..n], log2_d, &mut out[start..], level);
    });
}

#[inline(always)]
fn fill_keys(text: &str, cfg: &FeatureConfig, keys: &mut Vec<u64>) -> usize {
    if cfg.n_min == 1 && cfg.n_max == 5 {
        let need = max_keys_1_5(text.len());
        if keys.len() < need {
            keys.resize(need, 0);
        }
        let (n, _) = extract_keys_1_5_impl::<false>(text, &mut keys[..need]);
        n
    } else {
        keys.clear();
        keys.reserve(text.len() * 3);
        for_each_key(text, cfg, |key| keys.push(key));
        keys.len()
    }
}

#[inline(always)]
fn fill_keys_routed(
    text: &str,
    cfg: &FeatureConfig,
    keys: &mut Vec<u64>,
) -> (usize, crate::route::Route) {
    if cfg.n_min == 1 && cfg.n_max == 5 {
        let need = max_keys_1_5(text.len());
        if keys.len() < need {
            keys.resize(need, 0);
        }
        let (n, scripts) = extract_keys_1_5_impl::<true>(text, &mut keys[..need]);
        (n, scripts.route())
    } else {
        let mut scripts = crate::route::ScriptCounts::default();
        keys.clear();
        keys.reserve(text.len() * 3);
        for_each_key_observed(text, cfg, |key| keys.push(key), |c| scripts.add(c));
        (keys.len(), scripts.route())
    }
}

/// Single-TLS routed featurization: extracts keys and hashes packed tokens in
/// one thread-local borrow using high-water-mark buffers, then invokes `f`
/// with `(route, active_tokens)`.
pub(crate) fn with_routed_tokens<R>(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    level: fearless_simd::Level,
    f: impl FnOnce(crate::route::Route, &[u32]) -> R,
) -> R {
    SCRATCH.with_borrow_mut(|scratch| {
        let (n, route) = fill_keys_routed(text, cfg, &mut scratch.keys);
        if matches!(route, crate::route::Route::Group(_)) {
            if scratch.tokens.len() < n {
                scratch.tokens.resize(n, 0);
            }
            hasher.packed_tokens(&scratch.keys[..n], log2_d, &mut scratch.tokens[..n], level);
            f(route, &scratch.tokens[..n])
        } else {
            f(route, &[])
        }
    })
}

/// [`push_packed_tokens`] fused with routing: counts each character's script
/// during the featurization walk and returns the text's
/// [`Route`](crate::route::Route) — identical to
/// [`route`](crate::route::route) over the same text — appending tokens to
/// `out` only when the text goes to the model (`Route::Group`).
pub fn push_packed_tokens_routed(
    text: &str,
    cfg: &FeatureConfig,
    hasher: &crate::hash::FeatureHasher,
    log2_d: u32,
    level: fearless_simd::Level,
    out: &mut Vec<u32>,
) -> crate::route::Route {
    SCRATCH.with_borrow_mut(|scratch| {
        let (n, route) = fill_keys_routed(text, cfg, &mut scratch.keys);
        if matches!(route, crate::route::Route::Group(_)) {
            let start = out.len();
            out.resize(start + n, 0);
            hasher.packed_tokens(&scratch.keys[..n], log2_d, &mut out[start..], level);
        }
        route
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_is_injective_for_short_ngrams() {
        let a = pack_ngram(&['а', 'б']);
        let b = pack_ngram(&['б', 'а']);
        assert_ne!(a, b);
        // Codepoints below 2^21 pack without collision for n <= 3.
        let c = pack_ngram(&['x', 'y', 'z']);
        assert_eq!(c, (('x' as u64) << 42) | (('y' as u64) << 21) | 'z' as u64);
    }

    #[test]
    fn single_word_ngrams_position_major() {
        let cfg = FeatureConfig { n_min: 1, n_max: 3 };
        let keys = token_keys("ab", &cfg);
        // seq = [BOW, a, b, EOW]; rolling packer emits, per position, all
        // n-grams ENDING there: 1 + 2 + 3 + 3 = 9 char keys, then the
        // word-unigram key.
        assert_eq!(keys.len(), 10);
        // Position 1 (BOW): 1-gram.
        assert_eq!(keys[0], BOW as u64 ^ N_TAG[1]);
        // Position 2 (a): 1-, 2-gram.
        assert_eq!(keys[1], 'a' as u64 ^ N_TAG[1]);
        assert_eq!(keys[2], pack_ngram(&[BOW, 'a']) ^ N_TAG[2]);
        // Position 3 (b): 1-, 2-, 3-gram.
        assert_eq!(keys[3], 'b' as u64 ^ N_TAG[1]);
        assert_eq!(keys[4], pack_ngram(&['a', 'b']) ^ N_TAG[2]);
        assert_eq!(keys[5], pack_ngram(&[BOW, 'a', 'b']) ^ N_TAG[3]);
        // Position 4 (EOW): 1-, 2-, 3-gram.
        assert_eq!(keys[6], EOW as u64 ^ N_TAG[1]);
        assert_eq!(keys[7], pack_ngram(&['b', EOW]) ^ N_TAG[2]);
        assert_eq!(keys[8], pack_ngram(&['a', 'b', EOW]) ^ N_TAG[3]);
        // Lexical: unigram of the single word (no bigram — first word).
        assert_eq!(
            keys[9],
            word_unigram_key(fnv_ref(&['a' as u64, 'b' as u64]))
        );
    }

    fn fnv_ref(cps: &[u64]) -> u64 {
        let mut h = FNV_OFFSET;
        for &cp in cps {
            h = (h ^ cp).wrapping_mul(FNV_PRIME);
        }
        h
    }

    #[test]
    fn lexical_keys_interleaved_per_word() {
        let cfg = FeatureConfig { n_min: 1, n_max: 3 };
        let keys = token_keys("ab cd", &cfg);
        let ha = fnv_ref(&['a' as u64, 'b' as u64]);
        let hc = fnv_ref(&['c' as u64, 'd' as u64]);
        // Word 1: 9 char keys, then its unigram (first word: no bigram).
        assert_eq!(keys[9], word_unigram_key(ha));
        // Word 2: 9 char keys, its unigram, then the (ab, cd) bigram.
        assert_eq!(keys[19], word_unigram_key(hc));
        assert_eq!(keys[20], word_bigram_key(ha, hc));
        assert_eq!(keys.len(), 21);
    }

    #[test]
    fn fmix64_reference_chain() {
        // Spot-check against a hand-rolled computation.
        let h = fmix64(0x0123_4567_89ab_cdef);
        let mut x = 0x0123_4567_89ab_cdefu64;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^= x >> 33;
        assert_eq!(h, x);
        assert_ne!(fmix64(1), fmix64(2));
    }

    #[test]
    fn lexical_tags_are_disjoint_from_char_keys() {
        assert_ne!(TAG_WORD, TAG_BIGRAM);
        for &tag in &N_TAG {
            assert_ne!(TAG_WORD, tag);
            assert_ne!(TAG_BIGRAM, tag);
        }
    }

    #[test]
    fn lexical_channel_cases() {
        let cfg = FeatureConfig { n_min: 1, n_max: 1 };
        // Case folding: the word hash sees lowercased codepoints.
        assert_eq!(token_keys("Привет", &cfg), token_keys("привет", &cfg));
        // Canonicalized words hash their sentinel, not their characters:
        // every URL shares one unigram key.
        let url_a = token_keys("https://t.co/xyz", &cfg);
        let url_b = token_keys("https://example.com/long/tail", &cfg);
        assert_eq!(url_a, url_b);
        // Hashtag strips before hashing.
        assert_eq!(token_keys("#Да", &cfg), token_keys("да", &cfg));
        // Dropped words (# alone) neither join nor break the bigram chain:
        // bigrams form over retained words.
        let with_drop = token_keys("да # нет", &cfg);
        let without = token_keys("да нет", &cfg);
        let ha = fnv_ref(&['д' as u64, 'а' as u64]);
        let hn = fnv_ref(&['н' as u64, 'е' as u64, 'т' as u64]);
        assert_eq!(with_drop.last(), Some(&word_bigram_key(ha, hn)));
        assert_eq!(with_drop, without);
    }

    #[test]
    fn rolling_matches_reference_multiset() {
        // The rolling packer must produce exactly the multiset of the
        // reference per-window packing (order differs, values must not),
        // including the lexical channel.
        let cfg = FeatureConfig { n_min: 1, n_max: 5 };
        for text in [
            "ab",
            "abc",
            "привет мир",
            "Съешь ещё этих",
            "гнійеже ґава їжак",
        ] {
            let rolling = token_keys(text, &cfg);
            let mut reference = Vec::new();
            let mut prev: Option<u64> = None;
            for word in text.to_lowercase().split_whitespace() {
                let seq: Vec<char> = std::iter::once(BOW)
                    .chain(word.chars())
                    .chain(std::iter::once(EOW))
                    .collect();
                for (n, tag) in N_TAG.iter().enumerate().skip(cfg.n_min as usize) {
                    if n > cfg.n_max as usize || n > seq.len() {
                        break;
                    }
                    for start in 0..=seq.len() - n {
                        reference.push(pack_ngram(&seq[start..start + n]) ^ tag);
                    }
                }
                let h = fnv_ref(&word.chars().map(|c| c as u64).collect::<Vec<_>>());
                reference.push(word_unigram_key(h));
                if let Some(p) = prev {
                    reference.push(word_bigram_key(p, h));
                }
                prev = Some(h);
            }
            let mut a = rolling.clone();
            let mut b = reference;
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "multiset mismatch for {text:?}");
        }
    }

    #[test]
    fn words_are_isolated_by_whitespace() {
        let cfg = FeatureConfig { n_min: 2, n_max: 2 };
        let keys = token_keys("a b", &cfg);
        // Two words: [BOW,a,EOW] and [BOW,b,EOW], bigram at positions 2 and 3,
        // then unigram(a), then bigram-free; word 2 adds unigram(b) + bigram.
        let ha = fnv_ref(&['a' as u64]);
        let hb = fnv_ref(&['b' as u64]);
        assert_eq!(keys.len(), 7);
        assert_eq!(keys[0], pack_ngram(&[BOW, 'a']) ^ N_TAG[2]);
        assert_eq!(keys[1], pack_ngram(&['a', EOW]) ^ N_TAG[2]);
        assert_eq!(keys[2], word_unigram_key(ha));
        assert_eq!(keys[3], pack_ngram(&[BOW, 'b']) ^ N_TAG[2]);
        assert_eq!(keys[4], pack_ngram(&['b', EOW]) ^ N_TAG[2]);
        assert_eq!(keys[5], word_unigram_key(hb));
        assert_eq!(keys[6], word_bigram_key(ha, hb));
    }

    #[test]
    fn lowercases_before_packing() {
        let cfg = FeatureConfig { n_min: 1, n_max: 1 };
        let upper = token_keys("AБ", &cfg);
        let lower = token_keys("aб", &cfg);
        assert_eq!(upper, lower);
    }

    #[test]
    fn n_max_capped_by_word_length() {
        let cfg = FeatureConfig { n_min: 1, n_max: 5 };
        // Word "ab" wrapped is 4 chars: 4+3+2+1 = 10 n-grams, no 5-grams,
        // plus 1 word-unigram key.
        assert_eq!(token_keys("ab", &cfg).len(), 11);
        // Word "abc" wrapped is 5 chars: 5+4+3+2+1 = 15, plus unigram.
        assert_eq!(token_keys("abc", &cfg).len(), 16);
    }

    #[test]
    fn empty_text_yields_nothing() {
        assert!(token_keys("", &FeatureConfig::default()).is_empty());
        assert!(token_keys("   \n\t ", &FeatureConfig::default()).is_empty());
    }

    #[test]
    fn bucket_tokens_cover_full_range() {
        let cfg = FeatureConfig::default();
        let hasher = crate::hash::FeatureHasher::default();
        let toks = bucket_tokens("Привет, hello мир!", &cfg, &hasher, 17);
        assert!(!toks.is_empty());
        for t in &toks {
            assert!(t.bucket < (1 << 17));
        }
    }

    #[test]
    fn word_classification() {
        use WordClass::*;
        // URLs: schemes, www, bare ASCII domains.
        assert_eq!(classify_word("https://t.co/3Kr7yzeYLC"), Url);
        assert_eq!(classify_word("HTTP://EXAMPLE.COM/PATH"), Url);
        assert_eq!(classify_word("www.grozny-inform.ru"), Url);
        assert_eq!(classify_word("t.co"), Url);
        assert_eq!(classify_word("example.com"), Url);
        // Emails.
        assert_eq!(classify_word("test@mail.ru"), Email);
        assert_eq!(classify_word("a.b+c%tag@sub.domain.org"), Email);
        assert_eq!(classify_word("a@b"), Word); // no dot in domain
        // Mentions.
        assert_eq!(classify_word("@daria_karapet"), Mention);
        assert_eq!(classify_word("@"), Word); // bare @ is not a mention
        // Digit-bearing ASCII.
        assert_eq!(classify_word("2020"), Num);
        assert_eq!(classify_word("3.5.2"), Num);
        assert_eq!(classify_word("100px"), Num);
        assert_eq!(classify_word("COVID19"), Num);
        // Cyrillic immunity: dotted abbreviations and digit-bearing words
        // stay real words.
        assert_eq!(classify_word("т.е."), Word);
        assert_eq!(classify_word("т.д."), Word);
        assert_eq!(classify_word("миллион2020"), Word);
        assert_eq!(classify_word("U.S.A."), Word); // single-letter TLD
        assert_eq!(classify_word("Привет"), Word);
        // The non-ASCII fast path must agree with the full classifier on
        // words that trip its individual probes: '@' inside a Cyrillic word
        // cannot form an email (non-ASCII local part), dots cannot form a
        // domain, digits stay inert in non-ASCII tokens.
        assert_eq!(classify_word("тест@пример.ру"), Word);
        assert_eq!(classify_word("Ёлка"), Word); // U+0401: UTF-8 lead byte 0xD0
    }

    #[test]
    fn canonicalized_words_pack_as_sentinels() {
        let cfg = FeatureConfig::default();
        // A whole URL canonicalizes to [BOW, SENTINEL_URL, EOW] — 6 char
        // keys + 1 unigram over the sentinel, identical for every URL
        // regardless of tail.
        let a = token_keys("https://t.co/3Kr7yzeYLC", &cfg);
        let b = token_keys("https://example.com/other/tail", &cfg);
        assert_eq!(a, b);
        assert_eq!(a.len(), 7);

        // Distinct per class.
        let url = token_keys("https://x.io", &cfg);
        let email = token_keys("a@b.co", &cfg);
        let mention = token_keys("@nick", &cfg);
        let num = token_keys("2020", &cfg);
        assert_ne!(url, email);
        assert_ne!(url, mention);
        assert_ne!(url, num);

        // Hashtags keep their word (real language evidence).
        let cfg1 = FeatureConfig { n_min: 1, n_max: 1 };
        assert_eq!(
            token_keys("#красноярск", &cfg1),
            token_keys("красноярск", &cfg1)
        );
        // ...but a digit-bearing hashtag canonicalizes.
        assert_eq!(token_keys("#2020", &cfg1), token_keys("2020", &cfg1));

        // Mixed text: sentinels interleave with real words in encounter order.
        let mixed = token_keys("Привет @nick пока", &cfg1);
        let plain = token_keys("Привет @x пока", &cfg1);
        assert_eq!(mixed, plain);
    }

    #[test]
    fn routed_featurization_matches_route_and_plain_featurization() {
        // The fused walk must route exactly like `route(text)` — including
        // letters inside sentinel words and case-folding expansions — and,
        // when the text goes to a model, emit exactly push_packed_tokens.
        let cfg = FeatureConfig::default();
        let hasher = crate::hash::FeatureHasher::default();
        let level = fearless_simd::Level::new();
        for text in [
            "Привет, как дела?",
            "@привет hello",
            "@ник @nick @user",
            "İstanbul İZMİR",
            "#красноярск #COVID2020 #",
            "https://t.co/xyz test@mail.ru 2020 3.5.2",
            "Привіт hello мир",
            "12345 !!!",
            "",
            "   \t ",
            "東京駅へ行くのが好きですか",
            "北京是中国的首都 и немного русского",
            "नमस्ते दुनिया",
            "مرحبا بالعالم",
            "こんにちは　世界",
            "Hello, Мир! Hola, mundo.",
        ] {
            let mut packed_routed = Vec::new();
            let route =
                push_packed_tokens_routed(text, &cfg, &hasher, 17, level, &mut packed_routed);
            assert_eq!(route, crate::route::route(text), "route for {text:?}");
            if matches!(route, crate::route::Route::Group(_)) {
                let mut packed_plain = Vec::new();
                push_packed_tokens(text, &cfg, &hasher, 17, level, &mut packed_plain);
                assert_eq!(packed_routed, packed_plain, "packed tokens for {text:?}");
            } else {
                assert!(packed_routed.is_empty(), "no packed tokens for {text:?}");
            }
        }
    }

    #[test]
    fn bare_hashtag_marker_yields_nothing() {
        let cfg = FeatureConfig::default();
        assert!(token_keys("#", &cfg).is_empty());
        assert!(token_keys("# #", &cfg).is_empty());
    }

    #[test]
    fn for_each_word_matches_split_whitespace_all_unicode() {
        let mut buf = [0u8; 4];
        for cp in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            if c.is_whitespace() {
                let s = c.encode_utf8(&mut buf);
                let lead = s.as_bytes()[0];
                let handled = lead == b' '
                    || lead.wrapping_sub(0x09) <= 4
                    || matches!(lead, 0xC2 | 0xE1 | 0xE2 | 0xE3);
                assert!(
                    handled,
                    "whitespace U+{cp:04X} ({c:?}) lead byte {lead:#04x} not handled"
                );
            }
        }
        for text in [
            "",
            "   \t\n\x0B\x0C\r ",
            "\u{00A0}привет\u{2003}\u{3000}hello\u{1680}мир\u{202F}!",
            "a\u{0085}b\u{2000}c\u{200A}d\u{2028}e\u{2029}f\u{205F}g",
            "безпробелов",
            "  leading and trailing  ",
            "multiple   \t\n  separators",
        ] {
            let mut got = Vec::new();
            for_each_word(text, |w| got.push(w));
            let expected: Vec<&str> = text.split_whitespace().collect();
            assert_eq!(got, expected, "split mismatch for {text:?}");
        }
    }

    #[test]
    fn extract_keys_1_5_matches_generic_reference() {
        let cfg = FeatureConfig::default();
        for text in [
            "",
            "   \t\n ",
            "a",
            "a b c d",
            "Привет, как дела?",
            "Съешь ещё этих мягких французских булок, да выпей же чаю.",
            "The quick brown fox jumps over the lazy dog.",
            // Extended Cyrillic (Turkic / Permic / Caucasian)
            "ҚқҢңҮүҰұҺһӘәӨөӐӑӖӗҪҫӲӳӦӧӜӝ ҔҕҤҥҺһ",
            // Case-folding expansions (Greek ΐ/ΰ, ligature ﬃ, Turkish İ)
            "ΐ ΰ ﬃ İstanbul İZMİR ß",
            // Sentinels, hashtags, mixed scripts
            "https://t.co/xyz https://example.com/привет www.foo.bar test@mail.ru @nick @привет #красноярск #COVID2020 # 2020 3.5.2 т.е.",
            "東京駅へ行くのが好きですか",
            "北京是中国的首都 и немного русского",
            "नमस्ते दुनिया مرحبا بالعالم",
            "こんにちは\u{3000}世界\u{00A0}Привет",
        ] {
            let mut fast_buf = vec![0u64; max_keys_1_5(text.len())];
            let (n, scripts) = extract_keys_1_5_impl::<true>(text, &mut fast_buf);
            let mut fast_no_scripts = vec![0u64; max_keys_1_5(text.len())];
            let (n2, _) = extract_keys_1_5_impl::<false>(text, &mut fast_no_scripts);

            let mut ref_keys = Vec::new();
            let mut ref_scripts = crate::route::ScriptCounts::default();
            for_each_key_observed(text, &cfg, |k| ref_keys.push(k), |c| ref_scripts.add(c));

            assert_eq!(n, ref_keys.len(), "key len mismatch for {text:?}");
            assert_eq!(&fast_buf[..n], &ref_keys[..], "keys mismatch for {text:?}");
            assert_eq!(
                n2,
                ref_keys.len(),
                "no-scripts key len mismatch for {text:?}"
            );
            assert_eq!(
                &fast_no_scripts[..n2],
                &ref_keys[..],
                "no-scripts keys mismatch for {text:?}"
            );
            assert_eq!(scripts, ref_scripts, "scripts mismatch for {text:?}");
        }
    }

    #[test]
    fn extract_keys_1_5_chunked_matches_flat() {
        let long = "Привет, как дела? Это длинный документ для проверки чанков. ".repeat(20);
        let huge_word = "а".repeat(200);
        let huge_with_kana = format!("{}あ{}", "а".repeat(100), "б".repeat(100));
        for text in [
            "",
            "   \t\n ",
            "a",
            "a b c d",
            "Привет, как дела?",
            "Съешь ещё этих мягких французских булок, да выпей же чаю.",
            "The quick brown fox jumps over the lazy dog.",
            "ҚқҢңҮүҰұҺһӘәӨөӐӑӖӗҪҫӲӳӦӧӜӝ ҔҕҤҥҺһ",
            "ΐ ΰ ﬃ İstanbul İZMİR ß",
            "https://t.co/xyz https://example.com/привет www.foo.bar test@mail.ru @nick @привет #красноярск #COVID2020 # 2020 3.5.2 т.е.",
            long.as_str(),
            huge_word.as_str(),
            huge_with_kana.as_str(),
            "東京駅へ行くのが好きですか",
            "北京是中国的首都 и немного русского",
            "नमस्ते दुनिया مرحبا بالعالم",
            "12345 !!!",
        ] {
            let mut fast_buf = vec![0u64; max_keys_1_5(text.len())];
            let (n, scripts) = extract_keys_1_5_impl::<true>(text, &mut fast_buf);
            let expected_route = scripts.route();

            let mut chunked_keys = Vec::new();
            let mut key_buf = [0u64; FUSED_BUF_LEN];
            let got_route = extract_keys_1_5_chunked(text, &mut key_buf, |chunk| {
                chunked_keys.extend_from_slice(chunk);
            });
            assert_eq!(got_route, expected_route, "route mismatch for {text:?}");
            if matches!(expected_route, crate::route::Route::Group(_)) {
                assert_eq!(
                    chunked_keys.as_slice(),
                    &fast_buf[..n],
                    "chunked keys mismatch for {text:?}"
                );
            }
        }
    }

    #[test]
    fn push_packed_tokens_capped_matches_and_tags_lexical() {
        let cfg = FeatureConfig::default();
        let hasher = crate::hash::FeatureHasher::default();
        let level = fearless_simd::Level::new();
        let log2_d = 18u32;

        for text in [
            "",
            "ab cd",
            "Привет, как дела? https://t.co/xyz #красноярск",
            "Съешь ещё этих мягких французских булок, да выпей же чаю.",
        ] {
            let mut full = Vec::new();
            push_packed_tokens(text, &cfg, &hasher, log2_d, level, &mut full);

            let mut uncapped = Vec::new();
            push_packed_tokens_capped(text, &cfg, &hasher, log2_d, level, 0, false, &mut uncapped);
            assert_eq!(uncapped, full, "uncapped mismatch for {text:?}");

            let mut tagged = Vec::new();
            push_packed_tokens_capped(text, &cfg, &hasher, log2_d, level, 0, true, &mut tagged);
            assert_eq!(tagged.len(), full.len(), "tagged len mismatch for {text:?}");

            let mut expected_lex = Vec::new();
            for_each_key_with_kind(text, &cfg, |_, is_lex| expected_lex.push(is_lex), |_| {});
            for ((&tok, &base), &is_lex) in tagged.iter().zip(&full).zip(&expected_lex) {
                assert_eq!(tok & !LEXICAL_FLAG, base, "base bits mismatch for {text:?}");
                assert_eq!(
                    (tok & LEXICAL_FLAG) != 0,
                    is_lex,
                    "lexical flag mismatch for {text:?}"
                );
            }

            let cap = 25usize;
            let mut capped = Vec::new();
            push_packed_tokens_capped(text, &cfg, &hasher, log2_d, level, cap, false, &mut capped);
            assert_eq!(capped, &full[..full.len().min(cap)]);

            let mut capped_tagged = Vec::new();
            push_packed_tokens_capped(
                text,
                &cfg,
                &hasher,
                log2_d,
                level,
                cap,
                true,
                &mut capped_tagged,
            );
            assert_eq!(capped_tagged, &tagged[..tagged.len().min(cap)]);
        }
    }

    #[test]
    fn push_word_unigram_keys_matches_token_keys() {
        for cfg in [
            FeatureConfig::default(),
            FeatureConfig { n_min: 1, n_max: 3 },
            FeatureConfig { n_min: 2, n_max: 4 },
        ] {
            for word in [
                "Hello",
                "a",
                "don't",
                "Привет",
                "Қазақша",
                "İstanbul",
                "ß",
                "ﬃ",
                "l’homme",
            ] {
                let mut got = Vec::new();
                let h = push_word_unigram_keys(word, &cfg, &mut got);
                let expected = token_keys(word, &cfg);
                assert_eq!(got, expected, "keys mismatch for {word:?} {cfg:?}");
                assert_eq!(
                    Some(&word_unigram_key(h)),
                    expected.last(),
                    "hash mismatch for {word:?} {cfg:?}"
                );
            }
        }
    }
}
