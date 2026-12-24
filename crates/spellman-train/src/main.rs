//! `spellman-train` CLI: train a pure-Rust v3 spellman model on CPU.

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use fearless_simd::Level;
use spellman_detector::features::FeatureConfig;
use spellman_detector::hash::{FeatureHasher, HashId};
use spellman_detector::model::Model;
use spellman_train::data::{
    LoadOptions, Ragged, chi_square_stats, discover_split_files, expand_paths, lang_to_idx,
    load_split, load_train_with_val_split,
};
use spellman_train::quantize::{ExportConfig, export_model};
use spellman_train::trainer::{SpellmanTrainer, TrainConfig};

#[derive(Parser)]
#[command(
    name = "spellman-train",
    version,
    about = "Pure-Rust SIMD CPU trainer for spellman (Parquet / JSONL / TSV -> v3 int8/column)"
)]
struct Args {
    /// Dataset directory with `data/{train,val,test}-*.parquet` (or jsonl/tsv).
    #[arg(long)]
    data: Option<PathBuf>,

    /// Explicit train file(s) or directories (Parquet, JSONL, TSV).
    #[arg(long)]
    train: Vec<PathBuf>,

    /// Explicit validation file(s) or directories.
    #[arg(long)]
    val: Vec<PathBuf>,

    /// Explicit test file(s) or directories (optional, scored after export).
    #[arg(long)]
    test: Vec<PathBuf>,

    /// Stratified validation split fraction carved from `--train` when no
    /// `--val` split is provided.
    #[arg(long, default_value_t = 0.0)]
    val_fraction: f32,

    /// Output directory for `model.json` and `model.safetensors`.
    #[arg(long, default_value = "model")]
    out: PathBuf,

    /// log2 of hash table bucket count (`D = 2^log2_d`).
    #[arg(long, default_value_t = 18)]
    log2_d: u32,

    /// Feature hasher: `fmix32`, `murmur2`, or `multiply_shift`.
    #[arg(long, default_value = "fmix32")]
    hash_id: String,

    /// Hash seed baked into the exported model metadata.
    #[arg(long, default_value_t = 0x9E37_79B9)]
    seed: u32,

    /// Training RNG seed (row balancing, shuffling, head init). Defaults to `--seed`.
    #[arg(long)]
    train_seed: Option<u64>,

    /// Embedding dimension.
    #[arg(long, default_value_t = 128)]
    dim: usize,

    /// Number of training epochs.
    #[arg(long, default_value_t = 6)]
    epochs: usize,

    /// Mini-batch size.
    #[arg(long, default_value_t = 256)]
    batch_size: usize,

    /// Max tokens kept per document during training (`0` = uncapped).
    #[arg(long, default_value_t = 512)]
    k: usize,

    /// Initial AdamW learning rate (linearly decayed to `1e-5`).
    #[arg(long, default_value_t = 0.05)]
    lr: f32,

    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f32,

    /// Per-language cap on training rows (`0` = uncapped).
    #[arg(long, default_value_t = 120_000)]
    per_lang_cap: usize,

    /// Per-language train cap override (`LANG=N`, repeatable).
    #[arg(long = "cap-override", value_name = "LANG=N")]
    cap_override: Vec<String>,

    /// Per-row, per-epoch probability of dropping lexical-channel tokens.
    #[arg(long, default_value_t = 0.0)]
    lexical_dropout: f32,

    /// Use dense AdamW over previously-touched embedding rows instead of sparse LazyAdamW.
    #[arg(long)]
    dense: bool,

    /// Maximum tolerated validation-accuracy drop (percentage points) from int8 quantization.
    #[arg(long, default_value_t = 0.2)]
    quant_max_drop: f64,

    /// Print distinct-key chi-square hash uniformity statistics on the first 20,000 train rows.
    #[arg(long)]
    hash_stats: bool,

    /// Rayon worker thread count (`0` = automatic).
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

fn parse_cap_overrides(specs: &[String]) -> Result<HashMap<u8, usize>, String> {
    let mut out = HashMap::new();
    for spec in specs {
        let (code, val) = spec
            .split_once('=')
            .ok_or_else(|| format!("bad --cap-override {spec:?} (expected LANG=N)"))?;
        let idx = lang_to_idx(code)
            .ok_or_else(|| format!("unknown language code in --cap-override: {code:?}"))?;
        let n: usize = val
            .parse()
            .map_err(|_| format!("bad cap number in --cap-override {spec:?}"))?;
        out.insert(idx, n);
    }
    Ok(out)
}

fn validate_args(args: &Args) -> Result<(), String> {
    if !(1..31).contains(&args.log2_d) {
        return Err(format!("--log2-d must be in 1..31 (got {})", args.log2_d));
    }
    if args.dim == 0 {
        return Err("--dim must be > 0".into());
    }
    if args.epochs == 0 {
        return Err("--epochs must be > 0".into());
    }
    if args.batch_size == 0 {
        return Err("--batch-size must be > 0".into());
    }
    if !(0.0..1.0).contains(&args.val_fraction) {
        return Err(format!(
            "--val-fraction must be in [0, 1) (got {})",
            args.val_fraction
        ));
    }
    if !(0.0..=1.0).contains(&args.lexical_dropout) {
        return Err(format!(
            "--lexical-dropout must be in [0, 1] (got {})",
            args.lexical_dropout
        ));
    }
    if args.lr < 0.0 || args.weight_decay < 0.0 || args.lr * args.weight_decay >= 1.0 {
        return Err(format!(
            "invalid optimizer settings: require lr >= 0, weight_decay >= 0, and lr * weight_decay < 1 (got lr={}, weight_decay={})",
            args.lr, args.weight_decay
        ));
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    validate_args(&args)?;

    if args.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()?;
    }

    let hash_id = HashId::from_id(&args.hash_id).ok_or_else(|| {
        format!(
            "unknown --hash-id {:?} (fmix32|murmur2|multiply_shift)",
            args.hash_id
        )
    })?;
    let cap_overrides = parse_cap_overrides(&args.cap_override)?;

    let train_files = if !args.train.is_empty() {
        expand_paths(&args.train)?
    } else if let Some(ref dir) = args.data {
        discover_split_files(dir, "train")?
    } else {
        return Err("provide either --data DIR or --train PATH...".into());
    };

    let val_files = if !args.val.is_empty() {
        Some(expand_paths(&args.val)?)
    } else if let Some(ref dir) = args.data {
        discover_split_files(dir, "val").ok()
    } else {
        None
    };

    let test_files = if !args.test.is_empty() {
        Some(expand_paths(&args.test)?)
    } else if let Some(ref dir) = args.data {
        discover_split_files(dir, "test").ok()
    } else {
        None
    };

    let features = FeatureConfig::default();
    let hasher = FeatureHasher {
        id: hash_id,
        seed: args.seed,
    };
    let train_seed = args.train_seed.unwrap_or(args.seed as u64);
    let level = Level::new();

    if args.hash_stats {
        chi_square_stats(&train_files, &features, &hasher, args.log2_d)?;
    }

    let t_load = Instant::now();
    let tag_lexical = args.lexical_dropout > 0.0;
    let empty_overrides = HashMap::new();
    let (train, val): (Ragged, Ragged) = match val_files {
        Some(vf) => {
            let train_opts = LoadOptions {
                cfg: &features,
                hasher: &hasher,
                log2_d: args.log2_d,
                level,
                max_tokens: args.k,
                tag_lexical,
                per_lang_cap: args.per_lang_cap,
                cap_overrides: &cap_overrides,
                seed: train_seed,
            };
            let val_opts = LoadOptions {
                cfg: &features,
                hasher: &hasher,
                log2_d: args.log2_d,
                level,
                max_tokens: args.k,
                tag_lexical: false,
                per_lang_cap: 0,
                cap_overrides: &empty_overrides,
                seed: train_seed,
            };
            (
                load_split(&train_files, &train_opts)?,
                load_split(&vf, &val_opts)?,
            )
        }
        None if args.val_fraction > 0.0 => {
            let opts = LoadOptions {
                cfg: &features,
                hasher: &hasher,
                log2_d: args.log2_d,
                level,
                max_tokens: args.k,
                tag_lexical,
                per_lang_cap: args.per_lang_cap,
                cap_overrides: &cap_overrides,
                seed: train_seed,
            };
            load_train_with_val_split(&train_files, args.val_fraction, &opts)?
        }
        None => {
            let train_opts = LoadOptions {
                cfg: &features,
                hasher: &hasher,
                log2_d: args.log2_d,
                level,
                max_tokens: args.k,
                tag_lexical,
                per_lang_cap: args.per_lang_cap,
                cap_overrides: &cap_overrides,
                seed: train_seed,
            };
            (
                load_split(&train_files, &train_opts)?,
                Ragged::empty(args.log2_d),
            )
        }
    };
    let load_secs = t_load.elapsed().as_secs_f64();
    println!(
        "loaded {} train ({} tokens) / {} val ({} tokens) in {load_secs:.2}s",
        train.len(),
        train.total_tokens(),
        val.len(),
        val.total_tokens(),
    );
    if train.is_empty() {
        return Err("training split is empty".into());
    }

    let cfg = TrainConfig {
        log2_d: args.log2_d,
        hasher,
        features,
        dim: args.dim,
        epochs: args.epochs,
        batch_size: args.batch_size,
        k: args.k,
        lr: args.lr,
        weight_decay: args.weight_decay,
        per_lang_cap: args.per_lang_cap,
        lexical_dropout: args.lexical_dropout,
        dense: args.dense,
        train_seed,
        quant_max_drop: args.quant_max_drop,
    };

    let mut trainer = SpellmanTrainer::new(cfg.clone(), train.len());
    let (_, theta) = trainer.fit(&train, &val);

    let t_fold = Instant::now();
    let p_folded = trainer.fold();
    println!("folded P = E·W^T in {:.2}s", t_fold.elapsed().as_secs_f64());

    let export_cfg = ExportConfig {
        log2_d: cfg.log2_d,
        hash_id: cfg.hasher.id,
        seed: cfg.hasher.seed,
        features: cfg.features,
        theta,
        max_drop_pp: cfg.quant_max_drop,
    };
    export_model(&p_folded, &trainer.b, &export_cfg, &val, &args.out)?;

    if let Some(tf) = test_files {
        let test_opts = LoadOptions {
            cfg: &features,
            hasher: &cfg.hasher,
            log2_d: args.log2_d,
            level,
            max_tokens: 0,
            tag_lexical: false,
            per_lang_cap: 0,
            cap_overrides: &empty_overrides,
            seed: train_seed,
        };
        let test = load_split(&tf, &test_opts)?;
        let model = Model::load(&args.out)?;
        let p_f32 =
            spellman_train::quantize::dequantize_int8_col(&model.table.q, &model.table.scales);
        let test_acc = spellman_train::quantize::table_accuracy(&p_f32, &model.bias, &test);
        println!("test acc (uncapped): {test_acc:.4} ({} rows)", test.len());
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("spellman-train: {err}");
        std::process::exit(1);
    }
}
