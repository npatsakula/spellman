//! Bulk-detection sweep over a markdown book: end-to-end throughput and the
//! language histogram of every sentence.
//!
//! One immutable [`Detector`] is loaded up front and shared directly across
//! all rayon workers (`&Detector` is `Send + Sync` with no replicas or fixed
//! batch limits).
//!
//! Sentences are split from the markdown with our own rule-based splitter
//! (`sent` — terminator runs, «closers», initials, decimals, dialogue-dash
//! rules), with heading lines dropped first; see the module docs for why not
//! UAX #29.
//!
//! Usage:
//!   cargo run --release --example detect_md -- \
//!       --model ../../model --md ../../tests/voyna-i-mir.md --threads 8

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;

use spellman_detector::{Detection, Detector};

mod sent;

#[derive(Parser)]
struct Args {
    /// Model directory (model.json + model.safetensors); omitted = the
    /// default Hugging Face Hub repo (downloaded into the HF cache).
    #[arg(long)]
    model: Option<PathBuf>,
    /// Markdown file to sweep.
    #[arg(long, default_value = "../../tests/voyna-i-mir.md")]
    md: PathBuf,
    /// Rayon worker threads.
    #[arg(long, default_value_t = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))]
    threads: usize,
    /// Drop sentences shorter than this many chars.
    #[arg(long, default_value_t = 20)]
    min_chars: usize,
}

/// Split markdown text into sentences: heading lines are skipped, each
/// remaining paragraph line is segmented with `sent::split_line` and
/// sub-`min_chars` fragments are glued into a neighbor (`sent::glue_short`).
fn split_sentences(md: &str, min_chars: usize) -> Vec<String> {
    md.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .flat_map(|line| {
            sent::glue_short(
                sent::split_line(line)
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                min_chars,
            )
        })
        .collect()
}

/// Worker-local histogram: language -> sentence count, plus the uncertain
/// (below θ) tally.
#[derive(Default)]
struct Tally {
    langs: HashMap<&'static str, u64>,
    uncertain: u64,
}

impl Tally {
    fn record(&mut self, d: Option<Detection>) {
        match d {
            Some(d) => {
                *self.langs.entry(d.lang.code()).or_default() += 1;
                self.uncertain += u64::from(d.is_uncertain);
            }
            None => {
                *self.langs.entry("und").or_default() += 1;
                self.uncertain += 1;
            }
        }
    }

    fn merge(mut self, other: Tally) -> Tally {
        for (code, n) in other.langs {
            *self.langs.entry(code).or_default() += n;
        }
        self.uncertain += other.uncertain;
        self
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let model_dir: PathBuf = match &args.model {
        Some(p) => p.clone(),
        None => {
            spellman_detector::hub::download_model(spellman_detector::hub::DEFAULT_HUB_REPO, None)?
        }
    };

    let md = std::fs::read_to_string(&args.md)?;
    let sentences: Vec<String> = split_sentences(&md, args.min_chars)
        .into_iter()
        .filter(|s| s.chars().count() >= args.min_chars && s.chars().any(char::is_alphabetic))
        .collect();
    println!(
        "model={} md={} ({} KB)",
        model_dir.display(),
        args.md.display(),
        md.len() / 1024
    );
    println!("threads={}", args.threads);
    println!(
        "sentences: {} (min {} chars, letters required)",
        sentences.len(),
        args.min_chars
    );

    let t0 = Instant::now();
    let detector = Detector::load(&model_dir)?;
    println!("model loaded in {:.2?}", t0.elapsed());

    let rp = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()?;

    let t = Instant::now();
    let tally = rp.install(|| {
        sentences
            .par_iter()
            .with_min_len(64)
            .fold(Tally::default, |mut acc, sentence| {
                acc.record(detector.detect(sentence));
                acc
            })
            .reduce(Tally::default, Tally::merge)
    });
    let dt = t.elapsed();

    let total: u64 = tally.langs.values().sum();
    println!(
        "detected {total} sentences in {:.3?}: {:.0} sentences/s, {:.1} MB/s",
        dt,
        total as f64 / dt.as_secs_f64(),
        md.len() as f64 / 1024.0 / 1024.0 / dt.as_secs_f64()
    );
    println!();
    println!("language  count    share");
    let mut rows: Vec<_> = tally.langs.into_iter().collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (code, n) in rows {
        println!(
            "  {:>4}  {:>7}  {:>5.1}%",
            code,
            n,
            100.0 * n as f64 / total as f64
        );
    }
    println!(
        "uncertain (below θ): {} ({:.2}%)",
        tally.uncertain,
        100.0 * tally.uncertain as f64 / total as f64
    );
    Ok(())
}
