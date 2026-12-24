//! Safe, portable, runtime-dispatched `fearless_simd` f32 training kernels.
//!
//! Zero `unsafe` code: every hot loop dispatches through `fearless_simd` in
//! `f32x8` chunks with a clean scalar tail for arbitrary embedding dimensions.

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, dispatch, f32x8};
use rayon::prelude::*;
use spellman_detector::NUM_MODEL_LANGS;
use spellman_detector::features::LEXICAL_FLAG;

/// One scatter entry routed to an embedding stripe.
#[derive(Copy, Clone, Debug)]
pub struct ScatterEntry {
    /// Local row index within the stripe (`0..stripe_rows`).
    pub local_row: u32,
    /// Sample index within the mini-batch (`0..batch_size`).
    pub sample_idx: u32,
    /// Hash sign (`false` = `+1`, `true` = `-1`).
    pub neg: bool,
}

/// Sentinel stored in `StripeScratch::row_to_slot` for untouched rows.
pub const EMPTY_SLOT: u32 = u32::MAX;

/// Reusable per-stripe scratch state for zero-allocation sparse/dense
/// scatter-and-update steps.
pub struct StripeScratch {
    pub row_to_slot: Vec<u32>,
    pub touched: Vec<u32>,
    pub grad_buf: Vec<f32>,
    dim: usize,
}

impl StripeScratch {
    pub fn new(stripe_rows: usize, dim: usize) -> Self {
        Self {
            row_to_slot: vec![EMPTY_SLOT; stripe_rows],
            touched: Vec::with_capacity(512),
            grad_buf: Vec::with_capacity(512 * dim),
            dim,
        }
    }

    #[inline]
    fn alloc_slot(&mut self, local_row: u32) -> usize {
        let slot = self.touched.len();
        self.touched.push(local_row);
        self.row_to_slot[local_row as usize] = slot as u32;
        let new_len = (slot + 1) * self.dim;
        if self.grad_buf.len() < new_len {
            self.grad_buf.resize(new_len, 0.0);
        } else {
            self.grad_buf[slot * self.dim..new_len].fill(0.0);
        }
        slot
    }
}

/// Signed mean-pool one sample's tokens from `emb` (`[D, dim]`) into `out`
/// (`[dim]`). Returns the number of tokens included (after optional lexical
/// dropout).
pub fn pool_sample(
    level: Level,
    emb: &[f32],
    dim: usize,
    bucket_mask: usize,
    tokens: &[u32],
    skip_lexical: bool,
    out: &mut [f32],
) -> usize {
    dispatch!(level, simd => pool_sample_impl(simd, emb, dim, bucket_mask, tokens, skip_lexical, out))
}

#[inline(always)]
fn pool_sample_impl<S: Simd>(
    simd: S,
    emb: &[f32],
    dim: usize,
    bucket_mask: usize,
    tokens: &[u32],
    skip_lexical: bool,
    out: &mut [f32],
) -> usize {
    out.fill(0.0);
    let mut count = 0usize;
    let out_len = out.len();
    debug_assert_eq!(out_len, dim);

    for &tok in tokens {
        if skip_lexical && (tok & LEXICAL_FLAG) != 0 {
            continue;
        }
        count += 1;
        let bucket = (tok as usize) & bucket_mask;
        let row = &emb[bucket * dim..(bucket + 1) * dim];
        let sign = if (tok >> 31) != 0 { -1.0f32 } else { 1.0f32 };
        let v_sign = f32x8::splat(simd, sign);

        let (o_chunks, o_rem) = out.as_chunks_mut::<8>();
        let (r_chunks, r_rem) = row.as_chunks::<8>();
        for (oc, rc) in o_chunks.iter_mut().zip(r_chunks) {
            let acc = f32x8::load_array_ref(simd, oc);
            let rv = f32x8::load_array_ref(simd, rc);
            rv.mul_add(v_sign, acc).store_slice(oc);
        }
        for (o, &r) in o_rem.iter_mut().zip(r_rem) {
            *o += sign * r;
        }
    }

    if count > 0 {
        let inv = 1.0 / count as f32;
        let v_inv = f32x8::splat(simd, inv);
        let (o_chunks, o_rem) = out.as_chunks_mut::<8>();
        for oc in o_chunks {
            (f32x8::load_array_ref(simd, oc) * v_inv).store_slice(oc);
        }
        for o in o_rem {
            *o *= inv;
        }
    }
    count
}

/// Vectorized dot product of two equal-length `f32` slices.
#[inline(always)]
fn dot_impl<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let mut acc = f32x8::splat(simd, 0.0);
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        acc = f32x8::load_array_ref(simd, ac).mul_add(f32x8::load_array_ref(simd, bc), acc);
    }
    let mut sum = 0.0f32;
    for lane in acc.as_array() {
        sum += lane;
    }
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum += x * y;
    }
    sum
}

/// Compute logits and softmax probabilities for one pooled embedding vector.
pub fn head_forward_probs(
    level: Level,
    pooled: &[f32],
    w: &[f32],
    b: &[f32],
) -> [f32; NUM_MODEL_LANGS] {
    dispatch!(level, simd => head_forward_probs_impl(simd, pooled, w, b))
}

#[inline(always)]
fn head_forward_probs_impl<S: Simd>(
    simd: S,
    pooled: &[f32],
    w: &[f32],
    b: &[f32],
) -> [f32; NUM_MODEL_LANGS] {
    let dim = pooled.len();
    let mut logits = [0.0f32; NUM_MODEL_LANGS];
    let mut max = f32::NEG_INFINITY;
    for c in 0..NUM_MODEL_LANGS {
        let row = &w[c * dim..(c + 1) * dim];
        let v = dot_impl(simd, row, pooled) + b[c];
        logits[c] = v;
        if v > max {
            max = v;
        }
    }
    let mut probs = [0.0f32; NUM_MODEL_LANGS];
    let mut sum = 0.0f32;
    for c in 0..NUM_MODEL_LANGS {
        let e = (logits[c] - max).exp();
        probs[c] = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }
    probs
}

/// Read-only view of linear head parameters (`W: [NUM_MODEL_LANGS, dim]`, `b: [NUM_MODEL_LANGS]`).
#[derive(Copy, Clone, Debug)]
pub struct HeadView<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
}

/// Mutable gradient accumulators for the linear head.
pub struct HeadGrads<'a> {
    pub d_w: &'a mut [f32],
    pub d_b: &'a mut [f32],
}

/// Hyperparameters and step index for one AdamW / `LazyAdamW` update.
#[derive(Copy, Clone, Debug)]
pub struct AdamWStep {
    pub t: u32,
    pub lr: f32,
    pub wd: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
}

#[derive(Copy, Clone, Debug)]
struct AdamWCoeffs {
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_bc2: f32,
    eps: f32,
}

impl AdamWStep {
    #[inline]
    fn coeffs(self) -> AdamWCoeffs {
        let t_i = self.t as i32;
        let bc1 = 1.0 - self.b1.powi(t_i);
        let bc2 = 1.0 - self.b2.powi(t_i);
        AdamWCoeffs {
            b1: self.b1,
            one_minus_b1: 1.0 - self.b1,
            b2: self.b2,
            one_minus_b2: 1.0 - self.b2,
            step_size: self.lr / bc1,
            inv_bc2: 1.0 / bc2,
            eps: self.eps,
        }
    }
}

/// Disjoint mutable slices backing one embedding stripe and its optimizer state.
pub struct StripeState<'a> {
    pub emb: &'a mut [f32],
    pub m: &'a mut [f32],
    pub v: &'a mut [f32],
    pub last: &'a mut [u32],
}

/// Per-sample loss weighting for [`head_forward_backward`].
#[derive(Copy, Clone, Debug)]
pub struct SampleSpec {
    pub y: usize,
    pub inv_batch: f32,
    pub inv_len: f32,
}

/// Combined linear-head forward + softmax cross-entropy + backward for one
/// sample. Accumulates `grads.d_w` and `grads.d_b`, writes
/// `d_pooled_scaled = spec.inv_len * (W^T · d_logits)`, and returns this
/// sample's unscaled cross-entropy loss.
pub fn head_forward_backward(
    level: Level,
    pooled: &[f32],
    spec: SampleSpec,
    head: HeadView<'_>,
    grads: &mut HeadGrads<'_>,
    d_pooled_scaled: &mut [f32],
) -> f64 {
    dispatch!(
        level,
        simd => head_forward_backward_impl(simd, pooled, spec, head, grads, d_pooled_scaled)
    )
}

#[inline(always)]
fn head_forward_backward_impl<S: Simd>(
    simd: S,
    pooled: &[f32],
    spec: SampleSpec,
    head: HeadView<'_>,
    grads: &mut HeadGrads<'_>,
    d_pooled_scaled: &mut [f32],
) -> f64 {
    let dim = pooled.len();
    let mut logits = [0.0f32; NUM_MODEL_LANGS];
    let mut max = f32::NEG_INFINITY;
    for (c, logit) in logits.iter_mut().enumerate() {
        let row = &head.w[c * dim..(c + 1) * dim];
        let v = dot_impl(simd, row, pooled) + head.b[c];
        *logit = v;
        if v > max {
            max = v;
        }
    }
    let mut exps = [0.0f32; NUM_MODEL_LANGS];
    let mut sum = 0.0f32;
    for (e_out, &logit) in exps.iter_mut().zip(&logits) {
        let e = (logit - max).exp();
        *e_out = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum;
    let loss = (sum.ln() + (max - logits[spec.y])) as f64;

    d_pooled_scaled.fill(0.0);
    for (c, &exp) in exps.iter().enumerate() {
        let p = exp * inv_sum;
        let dl = (p - if c == spec.y { 1.0 } else { 0.0 }) * spec.inv_batch;
        grads.d_b[c] += dl;
        let v_dl = f32x8::splat(simd, dl);

        let w_row = &head.w[c * dim..(c + 1) * dim];
        let dw_row = &mut grads.d_w[c * dim..(c + 1) * dim];

        let (dw_chunks, dw_rem) = dw_row.as_chunks_mut::<8>();
        let (p_chunks, p_rem) = pooled.as_chunks::<8>();
        let (dp_chunks, dp_rem) = d_pooled_scaled.as_chunks_mut::<8>();
        let (w_chunks, w_rem) = w_row.as_chunks::<8>();
        for (((dwc, pc), dpc), wc) in dw_chunks
            .iter_mut()
            .zip(p_chunks)
            .zip(dp_chunks)
            .zip(w_chunks)
        {
            let pv = f32x8::load_array_ref(simd, pc);
            let dwv = f32x8::load_array_ref(simd, dwc);
            pv.mul_add(v_dl, dwv).store_slice(dwc);

            let wv = f32x8::load_array_ref(simd, wc);
            let dpv = f32x8::load_array_ref(simd, dpc);
            wv.mul_add(v_dl, dpv).store_slice(dpc);
        }
        for (((dw, &pv), dp), &wv) in dw_rem.iter_mut().zip(p_rem).zip(dp_rem).zip(w_rem) {
            *dw += dl * pv;
            *dp += dl * wv;
        }
    }

    if spec.inv_len != 1.0 {
        let v_inv = f32x8::splat(simd, spec.inv_len);
        let (dp_chunks, dp_rem) = d_pooled_scaled.as_chunks_mut::<8>();
        for dpc in dp_chunks {
            (f32x8::load_array_ref(simd, dpc) * v_inv).store_slice(dpc);
        }
        for dp in dp_rem {
            *dp *= spec.inv_len;
        }
    }
    loss
}

/// Scatter sample gradients into one embedding stripe and apply either exact
/// sparse `LazyAdamW` or dense AdamW (skipping never-touched zero rows).
#[allow(clippy::too_many_arguments)]
pub fn stripe_scatter_and_update(
    level: Level,
    state: StripeState<'_>,
    scratch: &mut StripeScratch,
    entries: &[ScatterEntry],
    d_pooled_scaled: &[f32],
    adam: AdamWStep,
    log_keep: &[f32],
    dense: bool,
) {
    dispatch!(
        level,
        simd => stripe_scatter_and_update_impl(
            simd,
            state,
            scratch,
            entries,
            d_pooled_scaled,
            adam,
            log_keep,
            dense,
        )
    );
}

#[inline(always)]
fn adamw_row_impl<S: Simd>(
    simd: S,
    p_row: &mut [f32],
    m_row: &mut [f32],
    v_row: &mut [f32],
    g_row: &[f32],
    decay: f32,
    c: AdamWCoeffs,
) {
    let v_decay = f32x8::splat(simd, decay);
    let v_b1 = f32x8::splat(simd, c.b1);
    let v_1mb1 = f32x8::splat(simd, c.one_minus_b1);
    let v_b2 = f32x8::splat(simd, c.b2);
    let v_1mb2 = f32x8::splat(simd, c.one_minus_b2);
    let v_step = f32x8::splat(simd, -c.step_size);
    let v_inv_bc2 = f32x8::splat(simd, c.inv_bc2);
    let v_eps = f32x8::splat(simd, c.eps);

    let (pc, pr) = p_row.as_chunks_mut::<8>();
    let (mc, mr) = m_row.as_chunks_mut::<8>();
    let (vc, vr) = v_row.as_chunks_mut::<8>();
    let (gc, gr) = g_row.as_chunks::<8>();
    for (((p, m), v), g) in pc.iter_mut().zip(mc).zip(vc).zip(gc) {
        let gv = f32x8::load_array_ref(simd, g);
        let mv = gv.mul_add(v_1mb1, f32x8::load_array_ref(simd, m) * v_b1);
        let vv = (gv * gv).mul_add(v_1mb2, f32x8::load_array_ref(simd, v) * v_b2);
        let denom = (vv * v_inv_bc2).sqrt() + v_eps;
        let pv = f32x8::load_array_ref(simd, p) * v_decay;
        let pv = (mv / denom).mul_add(v_step, pv);
        pv.store_slice(p);
        mv.store_slice(m);
        vv.store_slice(v);
    }
    for (((p, m), v), &g) in pr.iter_mut().zip(mr).zip(vr).zip(gr) {
        *m = c.b1 * *m + c.one_minus_b1 * g;
        *v = c.b2 * *v + c.one_minus_b2 * g * g;
        let denom = (*v * c.inv_bc2).sqrt() + c.eps;
        *p = *p * decay - c.step_size * (*m / denom);
    }
}

#[inline(always)]
fn adamw_row_zero_grad_impl<S: Simd>(
    simd: S,
    p_row: &mut [f32],
    m_row: &mut [f32],
    v_row: &mut [f32],
    decay: f32,
    c: AdamWCoeffs,
) {
    let v_decay = f32x8::splat(simd, decay);
    let v_b1 = f32x8::splat(simd, c.b1);
    let v_b2 = f32x8::splat(simd, c.b2);
    let v_step = f32x8::splat(simd, -c.step_size);
    let v_inv_bc2 = f32x8::splat(simd, c.inv_bc2);
    let v_eps = f32x8::splat(simd, c.eps);

    let (pc, pr) = p_row.as_chunks_mut::<8>();
    let (mc, mr) = m_row.as_chunks_mut::<8>();
    let (vc, vr) = v_row.as_chunks_mut::<8>();
    for ((p, m), v) in pc.iter_mut().zip(mc).zip(vc) {
        let mv = f32x8::load_array_ref(simd, m) * v_b1;
        let vv = f32x8::load_array_ref(simd, v) * v_b2;
        let denom = (vv * v_inv_bc2).sqrt() + v_eps;
        let pv = f32x8::load_array_ref(simd, p) * v_decay;
        let pv = (mv / denom).mul_add(v_step, pv);
        pv.store_slice(p);
        mv.store_slice(m);
        vv.store_slice(v);
    }
    for ((p, m), v) in pr.iter_mut().zip(mr).zip(vr) {
        *m *= c.b1;
        *v *= c.b2;
        let denom = (*v * c.inv_bc2).sqrt() + c.eps;
        *p = *p * decay - c.step_size * (*m / denom);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stripe_scatter_and_update_impl<S: Simd>(
    simd: S,
    state: StripeState<'_>,
    scratch: &mut StripeScratch,
    entries: &[ScatterEntry],
    d_pooled_scaled: &[f32],
    adam: AdamWStep,
    log_keep: &[f32],
    dense: bool,
) {
    let dim = scratch.dim;
    // 1. Scatter gradients into dense slot buffer for touched rows.
    for entry in entries {
        let lr_idx = entry.local_row as usize;
        let slot = match scratch.row_to_slot[lr_idx] {
            EMPTY_SLOT => scratch.alloc_slot(entry.local_row),
            existing => existing as usize,
        };
        let src = &d_pooled_scaled[entry.sample_idx as usize * dim..][..dim];
        let dst = &mut scratch.grad_buf[slot * dim..][..dim];
        let sign = if entry.neg { -1.0f32 } else { 1.0f32 };
        let v_sign = f32x8::splat(simd, sign);

        let (dc, dr) = dst.as_chunks_mut::<8>();
        let (sc, sr) = src.as_chunks::<8>();
        for (d, s) in dc.iter_mut().zip(sc) {
            let dv = f32x8::load_array_ref(simd, d);
            let sv = f32x8::load_array_ref(simd, s);
            sv.mul_add(v_sign, dv).store_slice(d);
        }
        for (d, &s) in dr.iter_mut().zip(sr) {
            *d += sign * s;
        }
    }

    let c = adam.coeffs();
    if !dense {
        let lk_t = log_keep[adam.t as usize];
        for (slot, &local_row) in scratch.touched.iter().enumerate() {
            let r = local_row as usize;
            let decay = (lk_t - log_keep[state.last[r] as usize]).exp();
            let off = r * dim;
            let g_off = slot * dim;
            adamw_row_impl(
                simd,
                &mut state.emb[off..off + dim],
                &mut state.m[off..off + dim],
                &mut state.v[off..off + dim],
                &scratch.grad_buf[g_off..g_off + dim],
                decay,
                c,
            );
            state.last[r] = adam.t;
            scratch.row_to_slot[r] = EMPTY_SLOT;
        }
        scratch.touched.clear();
    } else {
        let decay = 1.0 - adam.lr * adam.wd;
        let stripe_rows = state.last.len();
        for r in 0..stripe_rows {
            let slot = scratch.row_to_slot[r];
            if slot != EMPTY_SLOT {
                let off = r * dim;
                let g_off = slot as usize * dim;
                adamw_row_impl(
                    simd,
                    &mut state.emb[off..off + dim],
                    &mut state.m[off..off + dim],
                    &mut state.v[off..off + dim],
                    &scratch.grad_buf[g_off..g_off + dim],
                    decay,
                    c,
                );
                state.last[r] = adam.t;
                scratch.row_to_slot[r] = EMPTY_SLOT;
            } else if state.last[r] > 0 {
                let off = r * dim;
                adamw_row_zero_grad_impl(
                    simd,
                    &mut state.emb[off..off + dim],
                    &mut state.m[off..off + dim],
                    &mut state.v[off..off + dim],
                    decay,
                    c,
                );
                state.last[r] = adam.t;
            }
        }
        scratch.touched.clear();
    }
}

/// Settle pending LazyAdamW decoupled weight decay for every untouched row in
/// one stripe up to step `t`.
pub fn stripe_finish_decay(
    level: Level,
    emb_s: &mut [f32],
    last_s: &mut [u32],
    dim: usize,
    log_keep: &[f32],
    t: u32,
) {
    dispatch!(level, simd => stripe_finish_decay_impl(simd, emb_s, last_s, dim, log_keep, t));
}

#[inline(always)]
fn stripe_finish_decay_impl<S: Simd>(
    simd: S,
    emb_s: &mut [f32],
    last_s: &mut [u32],
    dim: usize,
    log_keep: &[f32],
    t: u32,
) {
    let lk_t = log_keep[t as usize];
    for (r, last) in last_s.iter_mut().enumerate() {
        if *last == t || *last == 0 {
            *last = t;
            continue;
        }
        let decay = (lk_t - log_keep[*last as usize]).exp();
        let v_decay = f32x8::splat(simd, decay);
        let row = &mut emb_s[r * dim..(r + 1) * dim];
        let (rc, rr) = row.as_chunks_mut::<8>();
        for c in rc {
            (f32x8::load_array_ref(simd, c) * v_decay).store_slice(c);
        }
        for v in rr {
            *v *= decay;
        }
        *last = t;
    }
}

/// Dense SIMD AdamW step for linear head weights `W` or bias `b`.
pub fn adamw_dense_slice(
    level: Level,
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    adam: AdamWStep,
) {
    dispatch!(
        level,
        simd => adamw_dense_slice_impl(simd, params, m, v, grad, adam)
    );
}

#[inline(always)]
fn adamw_dense_slice_impl<S: Simd>(
    simd: S,
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    adam: AdamWStep,
) {
    let decay = 1.0 - adam.lr * adam.wd;
    adamw_row_impl(simd, params, m, v, grad, decay, adam.coeffs());
}

/// Fold `P = E · W^T` in parallel with SIMD dot products, returning
/// `[D + 1, NUM_MODEL_LANGS]` with padding row `D` zeroed.
pub fn fold_matmul_par(level: Level, emb: &[f32], w: &[f32], dim: usize) -> Vec<f32> {
    let d = emb.len() / dim;
    let mut p = vec![0.0f32; (d + 1) * NUM_MODEL_LANGS];
    p[..d * NUM_MODEL_LANGS]
        .par_chunks_exact_mut(NUM_MODEL_LANGS)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let e_row = &emb[r * dim..(r + 1) * dim];
            dispatch!(level, simd => fold_row_impl(simd, e_row, w, dim, dst_row));
        });
    p
}

#[inline(always)]
fn fold_row_impl<S: Simd>(simd: S, e_row: &[f32], w: &[f32], dim: usize, dst_row: &mut [f32]) {
    for (c, dst) in dst_row.iter_mut().enumerate() {
        *dst = dot_impl(simd, e_row, &w[c * dim..(c + 1) * dim]);
    }
}
