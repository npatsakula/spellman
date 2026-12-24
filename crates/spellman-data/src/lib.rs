//! Pure-Rust dataset fetching, cleaning, diverse selection, and mixing
//! pipeline for `spellman`.
//!
//! Zero `unsafe` code, zero Python dependencies, and zero new external crates
//! beyond the workspace's existing `arrow` / `parquet` / `ureq` / `flate2` /
//! `zstd` / `crc32fast` / `rayon` stack.

pub mod clean;
pub mod diverse;
pub mod fetch;
pub mod formats;
pub mod http_parquet;
pub mod mix;
pub mod recipe;
pub mod translit;

use std::fmt;
use std::path::PathBuf;

use spellman_detector::{Lang, Script};

/// One normalized dataset row flowing through fetch → clean → mix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataRow {
    pub lang: Lang,
    pub text: String,
    pub source: String,
    pub script: Script,
    pub register: String,
    /// Optional stable split-assignment key (e.g. original Cyrillic text for
    /// transliterated `kaz_Latn` rows) so cross-script twins always land in
    /// the same train/val/test split.
    pub split_key: Option<String>,
}

/// Content-addressed dataset split.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Split {
    Train,
    Val,
    Test,
}

impl Split {
    pub const ALL: [Split; 3] = [Split::Train, Split::Val, Split::Test];

    pub const fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
            Split::Test => "test",
        }
    }
}

/// Errors returned by data fetching, validation, cleaning, and mixing.
#[derive(Debug)]
pub enum DataError {
    Io {
        path: Option<PathBuf>,
        source: std::io::Error,
    },
    Json {
        context: String,
        source: serde_json::Error,
    },
    Parquet {
        context: String,
        source: parquet::errors::ParquetError,
    },
    Arrow {
        context: String,
        source: arrow_schema::ArrowError,
    },
    Http {
        url: String,
        message: String,
    },
    Recipe {
        message: String,
    },
    Detector {
        message: String,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::Io {
                path: Some(p),
                source,
            } => write!(f, "io ({}): {source}", p.display()),
            DataError::Io { path: None, source } => write!(f, "io: {source}"),
            DataError::Json { context, source } => write!(f, "json ({context}): {source}"),
            DataError::Parquet { context, source } => write!(f, "parquet ({context}): {source}"),
            DataError::Arrow { context, source } => write!(f, "arrow ({context}): {source}"),
            DataError::Http { url, message } => write!(f, "http ({url}): {message}"),
            DataError::Recipe { message } => write!(f, "invalid recipe: {message}"),
            DataError::Detector { message } => write!(f, "detector: {message}"),
        }
    }
}

impl std::error::Error for DataError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DataError::Io { source, .. } => Some(source),
            DataError::Json { source, .. } => Some(source),
            DataError::Parquet { source, .. } => Some(source),
            DataError::Arrow { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl DataError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        DataError::Io {
            path: Some(path.into()),
            source,
        }
    }

    pub fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        DataError::Json {
            context: context.into(),
            source,
        }
    }

    pub fn parquet(context: impl Into<String>, source: parquet::errors::ParquetError) -> Self {
        DataError::Parquet {
            context: context.into(),
            source,
        }
    }

    pub fn arrow(context: impl Into<String>, source: arrow_schema::ArrowError) -> Self {
        DataError::Arrow {
            context: context.into(),
            source,
        }
    }

    pub fn http(url: impl Into<String>, message: impl Into<String>) -> Self {
        DataError::Http {
            url: url.into(),
            message: message.into(),
        }
    }

    pub fn recipe(message: impl Into<String>) -> Self {
        DataError::Recipe {
            message: message.into(),
        }
    }
}

/// Collapse arbitrary ASCII/Unicode whitespace runs into single spaces and trim.
pub fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Compact deduplication key `(lang_index, fnv1a_64, (crc32 << 32) | byte_len)`
/// to avoid cloning millions of strings into `HashSet`s during fetch/mix.
pub fn dedup_key(lang: Lang, text: &str) -> (u8, u64, u64) {
    let bytes = text.as_bytes();
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
    }
    let crc = crc32fast::hash(bytes) as u64;
    let len_lo = (bytes.len() as u64) & 0xffff_ffff;
    (lang.index() as u8, fnv, (crc << 32) | len_lo)
}

/// Content-addressed 80/10/10 split using CRC32 over `"{lang}\0{key}"`.
pub fn crc32_split(lang: Lang, key: &str) -> Split {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(lang.code().as_bytes());
    hasher.update(b"\0");
    hasher.update(key.as_bytes());
    match hasher.finalize() % 10 {
        0..=7 => Split::Train,
        8 => Split::Val,
        _ => Split::Test,
    }
}

/// Lightweight deterministic PRNG (splitmix64).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn seed_from_u64(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }

    /// Deterministically sample `k` distinct indices from `0..n`.
    pub fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k >= n {
            return (0..n).collect();
        }
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.gen_range(n - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external crates).
pub fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((input.len() + 9).next_multiple_of(64));
    msg.extend_from_slice(input);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn collapse_whitespace_and_split() {
        assert_eq!(
            collapse_whitespace("  hello\t\n  world \r\n"),
            "hello world"
        );
        assert_eq!(crc32_split(Lang::Kaz, "abc"), crc32_split(Lang::Kaz, "abc"));
        assert_eq!(dedup_key(Lang::Kaz, "abc"), dedup_key(Lang::Kaz, "abc"));
        assert_ne!(dedup_key(Lang::Kaz, "abc"), dedup_key(Lang::Rus, "abc"));
        assert_ne!(dedup_key(Lang::Kaz, "abc"), dedup_key(Lang::Kaz, "abd"));
    }
}
