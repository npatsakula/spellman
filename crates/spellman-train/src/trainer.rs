//! Pure-Rust CPU trainer: zero-init embedding table, signed mean-pool,
//! linear head, softmax cross-entropy, bucket-sharded parallel SIMD
//! `LazyAdamW` (or dense AdamW), `theta` calibration, and v3 export.

use std::time::Instant;

use fearless_simd::Level;
use rayon::prelude::*;
use spellman_detector::NUM_MODEL_LANGS;
use spellman_detector::features::{FeatureConfig, LEXICAL_FLAG};
use spellman_detector::hash::FeatureHasher;

use crate::data::Ragged;
use crate::rng::Rng;
use crate::simd_ops::{
    AdamWStep, HeadGrads, HeadView, SampleSpec, ScatterEntry, StripeScratch, StripeState,
    adamw_dense_slice, fold_matmul_par, head_forward_backward, head_forward_probs, pool_sample,
    stripe_finish_decay, stripe_scatter_and_update,
};

const ADAM_B1: f32 = 0.9;
const ADAM_B2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const LR_FLOOR: f32 = 1e-5;
const MAX_STRIPES: usize = 32;
const FWD_CHUNK: usize = 16;

/// Training hyperparameters (defaulting to the shipped v16 recipe).
#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub log2_d: u32,
    pub hasher: FeatureHasher,
    pub features: FeatureConfig,
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub k: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub per_lang_cap: usize,
    pub lexical_dropout: f32,
    pub dense: bool,
    pub train_seed: u64,
    pub quant_max_drop: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        let hasher = FeatureHasher::default();
        Self {
            log2_d: 18,
            train_seed: hasher.seed as u64,
            hasher,
            features: FeatureConfig::default(),
            dim: 128,
            epochs: 6,
            batch_size: 256,
            k: 512,
            lr: 0.05,
            weight_decay: 0.01,
            per_lang_cap: 120_000,
            lexical_dropout: 0.0,
            dense: false,
            quant_max_drop: 0.2,
        }
    }
}

/// Metrics logged at the end of each epoch.
#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub loss: f64,
    pub val_acc: f64,
    pub elapsed_secs: f64,
    pub samples_per_sec: f64,
    pub ms_per_step: f64,
}

/// Complete training state for the spellman folded linear model.
pub struct SpellmanTrainer {
    pub cfg: TrainConfig,
    pub emb: Vec<f32>,
    pub emb_m: Vec<f32>,
    pub emb_v: Vec<f32>,
    pub emb_last: Vec<u32>,
    pub w: Vec<f32>,
    pub w_m: Vec<f32>,
    pub w_v: Vec<f32>,
    pub b: Vec<f32>,
    pub b_m: Vec<f32>,
    pub b_v: Vec<f32>,
    pub step: u32,
    level: Level,
    d: usize,
    bucket_mask: usize,
    stripes: usize,
    stripe_rows: usize,
    stripe_mask: usize,
    stripe_shift: u32,
    stripe_scratches: Vec<StripeScratch>,
    lrs: Vec<f32>,
    log_keep: Vec<f32>,
    rng: Rng,
}

struct StepScratch {
    d_pooled_buf: Vec<f32>,
    drop_flags: Vec<bool>,
    stripe_entries: Vec<Vec<ScatterEntry>>,
    d_w: Vec<f32>,
    d_b: Vec<f32>,
}

impl StepScratch {
    fn new(batch_size: usize, dim: usize, stripes: usize, entry_cap: usize) -> Self {
        Self {
            d_pooled_buf: vec![0.0f32; batch_size * dim],
            drop_flags: vec![false; batch_size],
            stripe_entries: (0..stripes)
                .map(|_| Vec::with_capacity(entry_cap))
                .collect(),
            d_w: vec![0.0f32; NUM_MODEL_LANGS * dim],
            d_b: vec![0.0f32; NUM_MODEL_LANGS],
        }
    }
}

impl SpellmanTrainer {
    /// Initialize a fresh trainer for a dataset of `num_train_samples` rows.
    ///
    /// Embedding table is zero-initialized (fastText convention so untouched
    /// buckets fold to exactly zero); head weights/bias use standard
    /// `Uniform(-1/sqrt(dim), 1/sqrt(dim))` initialization.
    pub fn new(cfg: TrainConfig, num_train_samples: usize) -> Self {
        assert!((1..31).contains(&cfg.log2_d), "log2_d must be in 1..31");
        assert!(cfg.dim > 0, "dim must be > 0");
        assert!(cfg.batch_size > 0, "batch_size must be > 0");
        assert!(cfg.epochs > 0, "epochs must be > 0");
        assert!(
            cfg.lr >= 0.0 && cfg.weight_decay >= 0.0 && cfg.lr * cfg.weight_decay < 1.0,
            "require lr >= 0, weight_decay >= 0, and lr * weight_decay < 1"
        );

        let d = 1usize << cfg.log2_d;
        let bucket_mask = d - 1;
        let stripes = d.min(MAX_STRIPES);
        let stripe_rows = d / stripes;
        let stripe_mask = stripe_rows - 1;
        let stripe_shift = stripe_rows.trailing_zeros();

        let mut rng = Rng::seed_from_u64(cfg.train_seed);
        let bound = 1.0 / (cfg.dim as f32).sqrt();
        let w: Vec<f32> = (0..NUM_MODEL_LANGS * cfg.dim)
            .map(|_| rng.uniform_f32(-bound, bound))
            .collect();
        let b: Vec<f32> = (0..NUM_MODEL_LANGS)
            .map(|_| rng.uniform_f32(-bound, bound))
            .collect();

        let (lrs, log_keep) = build_lr_schedule(&cfg, num_train_samples);
        let stripe_scratches = (0..stripes)
            .map(|_| StripeScratch::new(stripe_rows, cfg.dim))
            .collect();

        Self {
            emb: vec![0.0; d * cfg.dim],
            emb_m: vec![0.0; d * cfg.dim],
            emb_v: vec![0.0; d * cfg.dim],
            emb_last: vec![0; d],
            w,
            w_m: vec![0.0; NUM_MODEL_LANGS * cfg.dim],
            w_v: vec![0.0; NUM_MODEL_LANGS * cfg.dim],
            b,
            b_m: vec![0.0; NUM_MODEL_LANGS],
            b_v: vec![0.0; NUM_MODEL_LANGS],
            step: 0,
            level: Level::new(),
            d,
            bucket_mask,
            stripes,
            stripe_rows,
            stripe_mask,
            stripe_shift,
            stripe_scratches,
            lrs,
            log_keep,
            rng,
            cfg,
        }
    }

    /// Run all epochs, logging progress, and return `(epoch_metrics, theta)`.
    /// `theta` is the 5th percentile of final validation confidences.
    pub fn fit(&mut self, train: &Ragged, val: &Ragged) -> (Vec<EpochMetrics>, f32) {
        let n = train.len();
        assert!(n > 0, "cannot train on an empty dataset");
        let mut order: Vec<usize> = (0..n).collect();
        let mut metrics = Vec::with_capacity(self.cfg.epochs);

        let mut scratch = StepScratch::new(self.cfg.batch_size, self.cfg.dim, self.stripes, 1024);

        for epoch in 0..self.cfg.epochs {
            let t0 = Instant::now();
            self.rng.shuffle(&mut order);
            let mut loss_sum = 0.0f64;
            let mut steps = 0usize;

            for batch_sel in order.chunks(self.cfg.batch_size) {
                let bs = batch_sel.len();
                let use_dropout = if self.cfg.lexical_dropout > 0.0 {
                    for d in &mut scratch.drop_flags[..bs] {
                        *d = self.rng.next_f32() < self.cfg.lexical_dropout;
                    }
                    true
                } else {
                    false
                };

                let step_loss =
                    self.train_step_with_scratch(train, batch_sel, use_dropout, &mut scratch);
                loss_sum += step_loss;
                steps += 1;
            }

            if !self.cfg.dense {
                self.finish_decay();
            }

            let elapsed = t0.elapsed().as_secs_f64();
            let (val_acc, _) = self.evaluate(val);
            let avg_loss = loss_sum / steps.max(1) as f64;
            let samples_per_sec = n as f64 / elapsed.max(1e-9);
            let ms_per_step = (elapsed * 1000.0) / steps.max(1) as f64;
            println!(
                "epoch {}/{}: loss {avg_loss:.4}, val acc {val_acc:.4}, train {elapsed:.2}s ({samples_per_sec:.0} samples/s, {ms_per_step:.2} ms/step)",
                epoch + 1,
                self.cfg.epochs
            );
            metrics.push(EpochMetrics {
                epoch: epoch + 1,
                loss: avg_loss,
                val_acc,
                elapsed_secs: elapsed,
                samples_per_sec,
                ms_per_step,
            });
        }

        let theta = if val.is_empty() {
            0.5
        } else {
            let (_, confs) = self.evaluate(val);
            percentile_linear(confs, 5.0)
        };
        (metrics, theta)
    }

    /// Execute one mini-batch optimizer step (public for tests/custom loops).
    pub fn train_step(
        &mut self,
        data: &Ragged,
        batch_sel: &[usize],
        drop_flags: Option<&[bool]>,
    ) -> f64 {
        let mut scratch = StepScratch::new(batch_sel.len(), self.cfg.dim, self.stripes, 256);
        let use_dropout = if let Some(flags) = drop_flags {
            scratch.drop_flags[..batch_sel.len()].copy_from_slice(flags);
            true
        } else {
            false
        };
        self.train_step_with_scratch(data, batch_sel, use_dropout, &mut scratch)
    }

    fn train_step_with_scratch(
        &mut self,
        data: &Ragged,
        batch_sel: &[usize],
        use_dropout: bool,
        scratch: &mut StepScratch,
    ) -> f64 {
        let bs = batch_sel.len();
        if bs == 0 {
            return 0.0;
        }
        let dim = self.cfg.dim;
        let inv_batch = 1.0 / bs as f32;
        let level = self.level;
        let emb = &self.emb;
        let head = HeadView {
            w: &self.w,
            b: &self.b,
        };
        let bucket_mask = self.bucket_mask;
        let drop_flags = if use_dropout {
            Some(&scratch.drop_flags[..bs])
        } else {
            None
        };
        let d_pooled_buf = &mut scratch.d_pooled_buf[..bs * dim];

        // 1. Parallel forward + head backward in deterministic chunks.
        // Each chunk reuses a single L1-resident `pooled` buffer.
        let partials: Vec<(f64, Vec<f32>, [f32; NUM_MODEL_LANGS])> = batch_sel
            .par_chunks(FWD_CHUNK)
            .zip(d_pooled_buf.par_chunks_mut(FWD_CHUNK * dim))
            .enumerate()
            .map(|(chunk_idx, (sel_c, dp_c))| {
                let base = chunk_idx * FWD_CHUNK;
                let mut pooled = vec![0.0f32; dim];
                let mut local_loss = 0.0f64;
                let mut local_dw = vec![0.0f32; NUM_MODEL_LANGS * dim];
                let mut local_db = [0.0f32; NUM_MODEL_LANGS];
                let mut grads = HeadGrads {
                    d_w: &mut local_dw,
                    d_b: &mut local_db,
                };
                for (j, &row_idx) in sel_c.iter().enumerate() {
                    let s = base + j;
                    let skip_lex = drop_flags.is_some_and(|df| df[s]);
                    let toks = data.row_tokens(row_idx);
                    let dp = &mut dp_c[j * dim..(j + 1) * dim];
                    let count =
                        pool_sample(level, emb, dim, bucket_mask, toks, skip_lex, &mut pooled);
                    let inv_len = if count > 0 { 1.0 / count as f32 } else { 0.0 };
                    local_loss += head_forward_backward(
                        level,
                        &pooled,
                        SampleSpec {
                            y: data.y[row_idx] as usize,
                            inv_batch,
                            inv_len,
                        },
                        head,
                        &mut grads,
                        dp,
                    );
                }
                (local_loss, local_dw, local_db)
            })
            .collect();

        // Deterministic head gradient reduction.
        let mut loss_sum = 0.0f64;
        scratch.d_w.fill(0.0);
        scratch.d_b.fill(0.0);
        for (l, ldw, ldb) in &partials {
            loss_sum += *l;
            for (dst, &src) in scratch.d_w.iter_mut().zip(ldw) {
                *dst += src;
            }
            for (dst, &src) in scratch.d_b.iter_mut().zip(ldb) {
                *dst += src;
            }
        }

        // 2. Partition scatter entries across disjoint embedding stripes.
        for list in scratch.stripe_entries.iter_mut() {
            list.clear();
        }
        let stripe_shift = self.stripe_shift;
        let stripe_mask = self.stripe_mask;
        for (s, &row_idx) in batch_sel.iter().enumerate() {
            let skip_lex = drop_flags.is_some_and(|df| df[s]);
            for &tok in data.row_tokens(row_idx) {
                if skip_lex && (tok & LEXICAL_FLAG) != 0 {
                    continue;
                }
                let bucket = (tok as usize) & bucket_mask;
                let stripe = bucket >> stripe_shift;
                let local_row = (bucket & stripe_mask) as u32;
                let neg = (tok >> 31) != 0;
                scratch.stripe_entries[stripe].push(ScatterEntry {
                    local_row,
                    sample_idx: s as u32,
                    neg,
                });
            }
        }

        // 3. Advance step and update embedding stripes in parallel (zero locks).
        self.step += 1;
        let t = self.step;
        let lr = self.lrs[(t as usize - 1).min(self.lrs.len() - 1)];
        let adam = AdamWStep {
            t,
            lr,
            wd: self.cfg.weight_decay,
            b1: ADAM_B1,
            b2: ADAM_B2,
            eps: ADAM_EPS,
        };
        let dense = self.cfg.dense;
        let log_keep = &self.log_keep;
        let stripe_elems = self.stripe_rows * dim;
        let stripe_rows = self.stripe_rows;
        let dp_ref: &[f32] = d_pooled_buf;

        self.emb
            .par_chunks_exact_mut(stripe_elems)
            .zip(self.emb_m.par_chunks_exact_mut(stripe_elems))
            .zip(self.emb_v.par_chunks_exact_mut(stripe_elems))
            .zip(self.emb_last.par_chunks_exact_mut(stripe_rows))
            .zip(self.stripe_scratches.par_iter_mut())
            .zip(scratch.stripe_entries.par_iter())
            .for_each(|(((((emb_s, m_s), v_s), last_s), s_scratch), entries)| {
                if entries.is_empty() && !dense {
                    return;
                }
                stripe_scatter_and_update(
                    level,
                    StripeState {
                        emb: emb_s,
                        m: m_s,
                        v: v_s,
                        last: last_s,
                    },
                    s_scratch,
                    entries,
                    dp_ref,
                    adam,
                    log_keep,
                    dense,
                );
            });

        // 4. Update linear head parameters.
        adamw_dense_slice(
            level,
            &mut self.w,
            &mut self.w_m,
            &mut self.w_v,
            &scratch.d_w,
            adam,
        );
        adamw_dense_slice(
            level,
            &mut self.b,
            &mut self.b_m,
            &mut self.b_v,
            &scratch.d_b,
            adam,
        );

        loss_sum * (inv_batch as f64)
    }

    /// Settle pending `LazyAdamW` weight decay across all embedding stripes.
    pub fn finish_decay(&mut self) {
        if self.step == 0 {
            return;
        }
        let level = self.level;
        let dim = self.cfg.dim;
        let stripe_elems = self.stripe_rows * dim;
        let stripe_rows = self.stripe_rows;
        let log_keep = &self.log_keep;
        let t = self.step;
        self.emb
            .par_chunks_exact_mut(stripe_elems)
            .zip(self.emb_last.par_chunks_exact_mut(stripe_rows))
            .for_each(|(emb_s, last_s)| {
                stripe_finish_decay(level, emb_s, last_s, dim, log_keep, t);
            });
    }

    /// Evaluate accuracy and per-sample max softmax confidence in parallel.
    pub fn evaluate(&self, data: &Ragged) -> (f64, Vec<f32>) {
        if data.is_empty() {
            return (f64::NAN, Vec::new());
        }
        let level = self.level;
        let emb = &self.emb;
        let w = &self.w;
        let b = &self.b;
        let dim = self.cfg.dim;
        let bucket_mask = self.bucket_mask;

        let results: Vec<(bool, f32)> = (0..data.len())
            .into_par_iter()
            .map_init(
                || vec![0.0f32; dim],
                |pooled, i| {
                    pool_sample(
                        level,
                        emb,
                        dim,
                        bucket_mask,
                        data.row_tokens(i),
                        false,
                        pooled,
                    );
                    let probs = head_forward_probs(level, pooled, w, b);
                    let mut best = 0usize;
                    let mut max_p = f32::NEG_INFINITY;
                    for (c, &p) in probs.iter().enumerate() {
                        if p > max_p {
                            best = c;
                            max_p = p;
                        }
                    }
                    (best == data.y[i] as usize, max_p)
                },
            )
            .collect();

        let correct = results.iter().filter(|(ok, _)| *ok).count();
        let confs: Vec<f32> = results.into_iter().map(|(_, p)| p).collect();
        (correct as f64 / data.len() as f64, confs)
    }

    /// Algebraic fold `P = E · W^T` (`[D + 1, NUM_MODEL_LANGS]`, padding row zero).
    pub fn fold(&self) -> Vec<f32> {
        debug_assert_eq!(self.emb.len(), self.d * self.cfg.dim);
        fold_matmul_par(self.level, &self.emb, &self.w, self.cfg.dim)
    }
}

/// Build the fastText-style linear LR schedule (floored at `1e-5`) and the
/// cumulative `log(1 - lr_t * wd)` prefix sum used for exact `LazyAdamW`
/// decoupled weight decay.
pub fn build_lr_schedule(cfg: &TrainConfig, n: usize) -> (Vec<f32>, Vec<f32>) {
    let steps_per_epoch = n.div_ceil(cfg.batch_size).max(1);
    let total_steps = cfg.epochs * steps_per_epoch;
    let total_n = (cfg.epochs * n).max(1) as f64;
    let mut lrs = Vec::with_capacity(total_steps);
    lrs.push(cfg.lr);
    for epoch in 0..cfg.epochs {
        for s in 0..steps_per_epoch {
            if lrs.len() == total_steps {
                break;
            }
            let seen = epoch * n + ((s + 1) * cfg.batch_size).min(n);
            let frac = 1.0 - seen as f64 / total_n;
            lrs.push((cfg.lr * frac as f32).max(LR_FLOOR));
        }
    }
    let mut log_keep = Vec::with_capacity(total_steps + 1);
    log_keep.push(0.0f32);
    let mut acc = 0.0f64;
    for &lr in &lrs {
        acc += (-(lr as f64) * (cfg.weight_decay as f64)).ln_1p();
        log_keep.push(acc as f32);
    }
    (lrs, log_keep)
}

/// Linear-interpolation percentile matching `numpy.percentile(values, pct)`.
fn percentile_linear(mut values: Vec<f32>, pct: f64) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    let idx = (pct / 100.0) * (values.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = (idx - lo as f64) as f32;
    values[lo] * (1.0 - frac) + values[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;
    use spellman_detector::features::LEXICAL_FLAG;

    fn make_synthetic_ragged(log2_d: u32) -> Ragged {
        let mask = (1u32 << log2_d) - 1;
        // 3 samples:
        // 0: positive + negative + duplicate bucket + lexical token
        // 1: empty sample
        // 2: all-lexical sample (becomes empty when dropped)
        let toks = vec![
            1 & mask,
            (3 & mask) | (1 << 31),
            1 & mask,
            (5 & mask) | LEXICAL_FLAG,
            (2 & mask) | LEXICAL_FLAG,
            (4 & mask) | LEXICAL_FLAG | (1 << 31),
        ];
        let offsets = vec![0, 4, 4, 6];
        let y = vec![0u8, 1u8, 2u8];
        Ragged {
            tokens: toks,
            offsets,
            y,
            log2_d,
        }
    }

    fn ref_loss(
        emb: &[f32],
        w: &[f32],
        b: &[f32],
        dim: usize,
        data: &Ragged,
        drop_flags: &[bool],
    ) -> f64 {
        let mask = (1usize << data.log2_d) - 1;
        let mut total = 0.0f64;
        for i in 0..data.len() {
            let mut pooled = vec![0.0f64; dim];
            let mut count = 0usize;
            for &tok in data.row_tokens(i) {
                if drop_flags[i] && (tok & LEXICAL_FLAG) != 0 {
                    continue;
                }
                count += 1;
                let bucket = (tok as usize) & mask;
                let sign = if (tok >> 31) != 0 { -1.0f64 } else { 1.0f64 };
                for d in 0..dim {
                    pooled[d] += sign * emb[bucket * dim + d] as f64;
                }
            }
            if count > 0 {
                for v in &mut pooled {
                    *v /= count as f64;
                }
            }
            let mut logits = [0.0f64; NUM_MODEL_LANGS];
            let mut max = f64::NEG_INFINITY;
            for c in 0..NUM_MODEL_LANGS {
                let mut v = b[c] as f64;
                for d in 0..dim {
                    v += w[c * dim + d] as f64 * pooled[d];
                }
                logits[c] = v;
                max = max.max(v);
            }
            let sum: f64 = logits.iter().map(|&l| (l - max).exp()).sum();
            total += sum.ln() + (max - logits[data.y[i] as usize]);
        }
        total / data.len() as f64
    }

    #[test]
    fn gradients_match_central_finite_differences() {
        let log2_d = 4; // 16 buckets
        let dim = 10; // exercises SIMD f32x8 + scalar remainder
        let data = make_synthetic_ragged(log2_d);
        let drop_flags = [false, false, true];
        let level = Level::new();
        let mask = (1usize << log2_d) - 1;

        let mut rng = Rng::seed_from_u64(777);
        let emb: Vec<f32> = (0..(1 << log2_d) * dim)
            .map(|_| rng.uniform_f32(-0.5, 0.5))
            .collect();
        let w: Vec<f32> = (0..NUM_MODEL_LANGS * dim)
            .map(|_| rng.uniform_f32(-0.5, 0.5))
            .collect();
        let b: Vec<f32> = (0..NUM_MODEL_LANGS)
            .map(|_| rng.uniform_f32(-0.5, 0.5))
            .collect();

        let mut d_emb = vec![0.0f32; emb.len()];
        let mut d_w = vec![0.0f32; w.len()];
        let mut d_b = vec![0.0f32; b.len()];
        let inv_batch = 1.0 / data.len() as f32;
        for (i, &drop_flag) in drop_flags.iter().enumerate().take(data.len()) {
            let mut pooled = vec![0.0f32; dim];
            let mut dp = vec![0.0f32; dim];
            let count = pool_sample(
                level,
                &emb,
                dim,
                mask,
                data.row_tokens(i),
                drop_flag,
                &mut pooled,
            );
            let inv_len = if count > 0 { 1.0 / count as f32 } else { 0.0 };
            head_forward_backward(
                level,
                &pooled,
                SampleSpec {
                    y: data.y[i] as usize,
                    inv_batch,
                    inv_len,
                },
                HeadView { w: &w, b: &b },
                &mut HeadGrads {
                    d_w: &mut d_w,
                    d_b: &mut d_b,
                },
                &mut dp,
            );
            for &tok in data.row_tokens(i) {
                if drop_flags[i] && (tok & LEXICAL_FLAG) != 0 {
                    continue;
                }
                let bucket = (tok as usize) & mask;
                let sign = if (tok >> 31) != 0 { -1.0f32 } else { 1.0f32 };
                for d in 0..dim {
                    d_emb[bucket * dim + d] += sign * dp[d];
                }
            }
        }

        let eps = 1e-3f32;
        let check = |name: &str, idx: usize, analytic: f32, plus: f64, minus: f64| {
            let numeric = ((plus - minus) / (2.0 * eps as f64)) as f32;
            let abs_err = (analytic - numeric).abs();
            let scale = analytic.abs().max(numeric.abs()).max(1e-3);
            assert!(
                abs_err / scale < 5e-3,
                "{name}[{idx}]: analytic={analytic} numeric={numeric} abs_err={abs_err}"
            );
        };

        for idx in [0, 3, dim + 2, dim + 9, 3 * dim, 5 * dim + 7, 2 * dim + 1] {
            let mut ep = emb.clone();
            let mut em = emb.clone();
            ep[idx] += eps;
            em[idx] -= eps;
            check(
                "emb",
                idx,
                d_emb[idx],
                ref_loss(&ep, &w, &b, dim, &data, &drop_flags),
                ref_loss(&em, &w, &b, dim, &data, &drop_flags),
            );
        }
        for idx in [0, 1, 9, dim + 4, 2 * dim + 8] {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[idx] += eps;
            wm[idx] -= eps;
            check(
                "w",
                idx,
                d_w[idx],
                ref_loss(&emb, &wp, &b, dim, &data, &drop_flags),
                ref_loss(&emb, &wm, &b, dim, &data, &drop_flags),
            );
        }
        for idx in 0..5 {
            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[idx] += eps;
            bm[idx] -= eps;
            check(
                "b",
                idx,
                d_b[idx],
                ref_loss(&emb, &w, &bp, dim, &data, &drop_flags),
                ref_loss(&emb, &w, &bm, dim, &data, &drop_flags),
            );
        }
    }

    #[test]
    fn lazy_and_dense_adamw_match_scalar_reference() {
        let log2_d = 4;
        let d = 1usize << log2_d;
        let dim = 8;
        let data = Ragged {
            tokens: vec![1, 2 | (1 << 31), 1, 3, 4],
            offsets: vec![0, 3, 5],
            y: vec![0, 1],
            log2_d,
        };
        let sel1 = [0usize];
        let sel2 = [1usize];
        let sel3 = [0usize];

        for dense in [false, true] {
            let cfg = TrainConfig {
                log2_d,
                dim,
                epochs: 3,
                batch_size: 1,
                lr: 0.05,
                weight_decay: 0.1,
                dense,
                train_seed: 123,
                ..TrainConfig::default()
            };
            let mut trainer = SpellmanTrainer::new(cfg.clone(), 2);

            // Mirror state for independent scalar reference.
            let mut emb = trainer.emb.clone();
            let mut emb_m = vec![0.0f32; emb.len()];
            let mut emb_v = vec![0.0f32; emb.len()];
            let mut emb_last = vec![0u32; d];
            let mut w = trainer.w.clone();
            let mut w_m = vec![0.0f32; w.len()];
            let mut w_v = vec![0.0f32; w.len()];
            let mut b = trainer.b.clone();
            let mut b_m = vec![0.0f32; b.len()];
            let mut b_v = vec![0.0f32; b.len()];
            let (lrs, log_keep) = build_lr_schedule(&cfg, 2);

            for (step_idx, sel) in [sel1.as_slice(), sel2.as_slice(), sel3.as_slice()]
                .iter()
                .enumerate()
            {
                let t = (step_idx + 1) as u32;
                let lr = lrs[step_idx];
                trainer.train_step(&data, sel, None);

                let row_idx = sel[0];
                let mut g_emb = vec![0.0f32; emb.len()];
                let mut g_w = vec![0.0f32; w.len()];
                let mut g_b = vec![0.0f32; b.len()];
                let mut pooled = vec![0.0f32; dim];
                let mut dp = vec![0.0f32; dim];
                let count = pool_sample(
                    Level::new(),
                    &emb,
                    dim,
                    d - 1,
                    data.row_tokens(row_idx),
                    false,
                    &mut pooled,
                );
                head_forward_backward(
                    Level::new(),
                    &pooled,
                    SampleSpec {
                        y: data.y[row_idx] as usize,
                        inv_batch: 1.0,
                        inv_len: 1.0 / count as f32,
                    },
                    HeadView { w: &w, b: &b },
                    &mut HeadGrads {
                        d_w: &mut g_w,
                        d_b: &mut g_b,
                    },
                    &mut dp,
                );
                let mut touched = vec![false; d];
                for &tok in data.row_tokens(row_idx) {
                    let bucket = (tok as usize) & (d - 1);
                    touched[bucket] = true;
                    let sign = if (tok >> 31) != 0 { -1.0f32 } else { 1.0f32 };
                    for j in 0..dim {
                        g_emb[bucket * dim + j] += sign * dp[j];
                    }
                }
                let bc1 = 1.0 - ADAM_B1.powi(t as i32);
                let bc2 = 1.0 - ADAM_B2.powi(t as i32);
                for r in 0..d {
                    if !dense && !touched[r] {
                        continue;
                    }
                    let decay = if !dense {
                        (log_keep[t as usize] - log_keep[emb_last[r] as usize]).exp()
                    } else {
                        1.0 - lr * cfg.weight_decay
                    };
                    for j in 0..dim {
                        let idx = r * dim + j;
                        emb_m[idx] = ADAM_B1 * emb_m[idx] + (1.0 - ADAM_B1) * g_emb[idx];
                        emb_v[idx] =
                            ADAM_B2 * emb_v[idx] + (1.0 - ADAM_B2) * g_emb[idx] * g_emb[idx];
                        let denom = (emb_v[idx] / bc2).sqrt() + ADAM_EPS;
                        emb[idx] = emb[idx] * decay - (lr / bc1) * (emb_m[idx] / denom);
                    }
                    emb_last[r] = t;
                }
                for (params, m, v, g) in [
                    (&mut w, &mut w_m, &mut w_v, &g_w),
                    (&mut b, &mut b_m, &mut b_v, &g_b),
                ] {
                    for i in 0..params.len() {
                        m[i] = ADAM_B1 * m[i] + (1.0 - ADAM_B1) * g[i];
                        v[i] = ADAM_B2 * v[i] + (1.0 - ADAM_B2) * g[i] * g[i];
                        let denom = (v[i] / bc2).sqrt() + ADAM_EPS;
                        params[i] =
                            params[i] * (1.0 - lr * cfg.weight_decay) - (lr / bc1) * (m[i] / denom);
                    }
                }
            }

            if !dense {
                trainer.finish_decay();
                for r in 0..d {
                    if emb_last[r] == 3 || emb_last[r] == 0 {
                        continue;
                    }
                    let decay = (log_keep[3] - log_keep[emb_last[r] as usize]).exp();
                    for j in 0..dim {
                        emb[r * dim + j] *= decay;
                    }
                }
            }

            for (i, (&got, &exp)) in trainer.emb.iter().zip(&emb).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-5,
                    "dense={dense} emb[{i}]: got={got} exp={exp}"
                );
            }
            for (i, (&got, &exp)) in trainer.w.iter().zip(&w).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-5,
                    "dense={dense} w[{i}]: got={got} exp={exp}"
                );
            }
            for (i, (&got, &exp)) in trainer.b.iter().zip(&b).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-5,
                    "dense={dense} b[{i}]: got={got} exp={exp}"
                );
            }
        }
    }
}
