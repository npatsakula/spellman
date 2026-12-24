//! `spellman-data` CLI: validate, fetch, clean, mix, and run pure-Rust
//! dataset recipes for `spellman`.

use std::error::Error;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use spellman_data::clean::{LexiconGate, hygiene_judge_rows};
use spellman_data::fetch::{cache_shard_path, fetch_recipe};
use spellman_data::formats::{read_cached_parquet, write_rows_parquet};
use spellman_data::mix::mix_recipe;
use spellman_data::recipe::Recipe;
use spellman_detector::{Detector, Lang};

#[derive(Parser)]
#[command(
    name = "spellman-data",
    version,
    about = "Pure-Rust streaming fetch / clean / diverse / mix pipeline for spellman datasets"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate a JSON recipe (schema, languages, scripts, and commercial licenses).
    Validate { recipe: PathBuf },
    /// Fetch and cache recipe sources into Parquet shards.
    Fetch {
        recipe: PathBuf,
        #[arg(long, default_value = "data-cache")]
        cache: PathBuf,
        /// Only fetch named source(s) (repeatable).
        #[arg(long)]
        only: Vec<String>,
        /// Ignore existing cache fingerprints and re-fetch.
        #[arg(long)]
        force: bool,
        /// Number of sources to fetch concurrently.
        #[arg(long, default_value_t = 4)]
        jobs: usize,
    },
    /// Run twin-aware SIMD model-judge hygiene and/or lexical twin gate on cached shards.
    Clean {
        recipe: PathBuf,
        #[arg(long, default_value = "data-cache")]
        cache: PathBuf,
        /// Path to a local spellman model directory used as the hygiene judge.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Drop non-twin rows whose model-judge confidence meets or exceeds this threshold.
        #[arg(long, default_value_t = 0.995)]
        conf: f32,
        /// Optional pairwise lexicon gate TSV/TSV.gz (`pos:neg:path`).
        #[arg(long)]
        lex_gate: Vec<String>,
        /// Lexical gate threshold in nats.
        #[arg(long, default_value_t = 4.0)]
        lex_nats: f32,
        /// Only clean named source(s) (repeatable).
        #[arg(long)]
        only: Vec<String>,
    },
    /// Mix cached shards into Zstd-compressed `data/{train,val,test}-00000-of-00001.parquet`.
    Mix {
        recipe: PathBuf,
        #[arg(long, default_value = "data-cache")]
        cache: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Zstd compression level for exported Parquet splits.
        #[arg(long, default_value_t = 19)]
        zstd_level: i32,
    },
    /// Fetch (if uncached) and mix a recipe end-to-end.
    Run {
        recipe: PathBuf,
        #[arg(long, default_value = "data-cache")]
        cache: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
        /// Number of sources to fetch concurrently.
        #[arg(long, default_value_t = 4)]
        jobs: usize,
        /// Zstd compression level for exported Parquet splits.
        #[arg(long, default_value_t = 19)]
        zstd_level: i32,
    },
}

fn parse_lex_gate(spec: &str) -> Result<(LexiconGate, String), String> {
    let mut parts = spec.splitn(3, ':');
    let pos_s = parts
        .next()
        .ok_or_else(|| format!("bad --lex-gate {spec:?} (expected pos:neg:path)"))?;
    let neg_s = parts
        .next()
        .ok_or_else(|| format!("bad --lex-gate {spec:?} (expected pos:neg:path)"))?;
    let path_s = parts
        .next()
        .ok_or_else(|| format!("bad --lex-gate {spec:?} (expected pos:neg:path)"))?;
    let pos: Lang = pos_s
        .parse()
        .map_err(|_| format!("unknown pos lang `{pos_s}` in --lex-gate"))?;
    let neg: Lang = neg_s
        .parse()
        .map_err(|_| format!("unknown neg lang `{neg_s}` in --lex-gate"))?;
    let gate = LexiconGate::load(std::path::Path::new(path_s), pos, neg, 4.0)
        .map_err(|e| format!("failed to load lex gate {path_s}: {e}"))?;
    Ok((gate, format!("{pos_s}-{neg_s}")))
}

fn run() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Validate { recipe: path } => {
            let recipe = Recipe::load(&path)?;
            println!(
                "valid recipe v{}: {} source(s), cap_per_lang={}, short_floor={:.2}, script_caps={}",
                recipe.version,
                recipe.sources.len(),
                recipe.cap_per_lang,
                recipe.short_floor,
                recipe.script_caps.len(),
            );
            for s in &recipe.sources {
                println!("  {:<36}  {:<10}  {}", s.name, s.register, s.license);
            }
        }
        Command::Fetch {
            recipe: path,
            cache,
            only,
            force,
            jobs,
        } => {
            let recipe = Recipe::load(&path)?;
            fetch_recipe(&recipe, &cache, &only, force, jobs)?;
        }
        Command::Clean {
            recipe: path,
            cache,
            model,
            conf,
            lex_gate,
            lex_nats,
            only,
        } => {
            let recipe = Recipe::load(&path)?;
            let detector = match model {
                Some(dir) => Some(Detector::load(&dir)?),
                None => None,
            };
            let gates: Vec<(LexiconGate, String)> = lex_gate
                .iter()
                .map(|s| parse_lex_gate(s))
                .collect::<Result<_, _>>()?;
            if detector.is_none() && gates.is_empty() {
                return Err("pass --model and/or --lex-gate".into());
            }
            for spec in &recipe.sources {
                if !only.is_empty() && !only.iter().any(|n| n == &spec.name) {
                    continue;
                }
                if only.is_empty() && spec.register == "base_v16" {
                    println!(
                        "skipping base_v16 shard: {} (use --only to include)",
                        spec.name
                    );
                    continue;
                }
                let shard = cache_shard_path(&cache, &spec.name);
                if !shard.exists() {
                    continue;
                }
                let mut rows = read_cached_parquet(&shard)?;
                let before = rows.len();
                let mut judge_drops = 0usize;
                let mut lex_drops = 0usize;
                if let Some(det) = &detector {
                    let (kept, d) = hygiene_judge_rows(rows, det, conf, 8);
                    rows = kept;
                    judge_drops = d;
                }
                if !gates.is_empty() {
                    let prev = rows.len();
                    rows.retain(|r| gates.iter().all(|(g, _)| g.keeps(r, lex_nats)));
                    lex_drops = prev - rows.len();
                }
                if judge_drops > 0 || lex_drops > 0 {
                    write_rows_parquet(&shard, &rows, 6, true)?;
                }
                println!(
                    "cleaned {:<32}: {before} -> {} (judge -{judge_drops}, lex -{lex_drops})",
                    spec.name,
                    rows.len()
                );
            }
        }
        Command::Mix {
            recipe: path,
            cache,
            out,
            zstd_level,
        } => {
            let recipe = Recipe::load(&path)?;
            let manifest = mix_recipe(&recipe, &cache, &out, zstd_level)?;
            print_manifest_summary(&manifest, &out);
        }
        Command::Run {
            recipe: path,
            cache,
            out,
            force,
            jobs,
            zstd_level,
        } => {
            let recipe = Recipe::load(&path)?;
            fetch_recipe(&recipe, &cache, &[], force, jobs)?;
            let manifest = mix_recipe(&recipe, &cache, &out, zstd_level)?;
            print_manifest_summary(&manifest, &out);
        }
    }
    Ok(())
}

fn print_manifest_summary(manifest: &spellman_data::mix::MixManifest, out: &std::path::Path) {
    println!(
        "mixed -> {} (train={}, val={}, test={}, dedup_dropped={}, holdout_dropped={}, off_script_dropped={})",
        out.display(),
        manifest.split_counts.get("train").copied().unwrap_or(0),
        manifest.split_counts.get("val").copied().unwrap_or(0),
        manifest.split_counts.get("test").copied().unwrap_or(0),
        manifest.dedup_dropped,
        manifest.holdout_dropped,
        manifest.off_script_dropped,
    );
    for (bucket, stats) in &manifest.per_bucket_train {
        let pct = if stats.total == 0 {
            0.0
        } else {
            100.0 * stats.short_le19 as f64 / stats.total as f64
        };
        println!(
            "  {bucket:<10}  {:>7} rows  ({pct:>4.1}% <=19 chars)",
            stats.total
        );
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("spellman-data: {err}");
        std::process::exit(1);
    }
}
