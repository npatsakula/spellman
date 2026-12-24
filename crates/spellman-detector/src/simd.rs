//! Safe, portable runtime-dispatched SIMD kernels powered by `fearless_simd`.
//!
//! Three hot-path kernels live here:
//! - [`accumulate_tokens`]: branchless, overflow-proof `i8 → i16 → i32`
//!   gather-accumulate over an un-doubled `[D, TABLE_COLS]` int8 table, with
//!   compile-time ISA-width specialization (AVX-512 `i8x64::widen`, NEON/SSE
//!   `widening_add`, AVX2 4× unrolled `i8x32::widen`);
//! - [`fmix32_pack_tokens`]: native-width `S::u64s → bitcast → deinterleave`
//!   MurmurHash3-32 finalizer packing `u64` feature keys directly into `u32`
//!   packed tokens (`bucket | (neg << 31)`);
//! - [`readout_softmax`]: fused `i32 → f32` scale/bias FMA, argmax, and
//!   vectorized degree-6 polynomial `exp(l - max)` softmax over padded lanes.
//!
//! Signed hashing uses an algebraic identity so the table stays half-size
//! (~8 MiB instead of 16 MiB at `D = 2^18`), keeping more rows hot in L2/L3:
//!
//! - `neg == 0`: `mask = 0x00`, `(x ^ mask) as i16 ==  x`, `neg_count += 0`
//! - `neg == 1`: `mask = 0xFF`, `(x ^ mask) as i16 == -x - 1`, `neg_count += 1`
//!
//! Adding `neg_count` once per lane in `i32` at the end recovers exact `Σ (±x)`
//! for every `x: i8`, including `-128` (where `-(-128)` would overflow `i8`).
//! Because `x ^ mask` fits in `-128..=127`, summing up to 255 rows in `i16`
//! stays strictly within `[-32640, 32385] ⊂ [i16::MIN, i16::MAX]`.

use fearless_simd::{
    Bytes, Level, Simd, dispatch, f32x8, i8x32, i16x16, i16x32, i32x8, i32x16, prelude::*,
};

/// Columns of each aligned table row. Fixed at 32 bytes so every row fits
/// half a 64-byte cache line and never straddles a cache-line boundary.
pub const TABLE_COLS: usize = 32;
const _: () = assert!(
    crate::route::NUM_MODEL_LANGS <= TABLE_COLS,
    "trained languages must fit inside one 32-byte SIMD table row"
);

/// One 32-byte, 32-byte-aligned row of the quantized score table `P`.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TableRow(pub [i8; TABLE_COLS]);

/// Chunk size for 2-accumulator AVX-512 path (254 pairs → ≤ 254 rows per acc,
/// plus optional odd tail row → ≤ 255 rows per acc, strictly inside `i16`).
const I16_CHUNK_LEN_512: usize = 508;

/// Chunk size for 4-way unrolled 2-accumulator-pair NEON/SSE/AVX2 paths
/// (126 quads → ≤ 252 rows per acc pair, plus up to 3 tail rows → ≤ 253 rows).
const I16_CHUNK_LEN_4X: usize = 504;

/// Accumulate signed table rows for `tokens` into exact `i32` column sums.
///
/// Each token packs `bucket` in bits `0..log2_d` and the sign bit (`1` = negate)
/// in bit 31. `table.len()` must be a power of two (`1 << log2_d`).
///
/// Caller ensures `tokens.len()` fits comfortably within `i32` accumulation
/// (`<= ~16M` tokens guarantees no `i32` overflow even if every lane hits `-128`).
pub fn accumulate_tokens(level: Level, table: &[TableRow], tokens: &[u32]) -> [i32; TABLE_COLS] {
    assert!(
        table.len().is_power_of_two(),
        "table len {} must be a power of two",
        table.len()
    );
    const { assert!(TABLE_COLS == 32, "SIMD kernel assumes 32 table columns") };

    if tokens.is_empty() {
        return [0; TABLE_COLS];
    }

    dispatch!(level, simd => accumulate_tokens_impl(simd, table, tokens))
}

/// Accumulate signed table rows for `tokens` directly into `acc`.
pub fn accumulate_tokens_into(
    level: Level,
    table: &[TableRow],
    tokens: &[u32],
    acc: &mut [i32; TABLE_COLS],
) {
    assert!(
        table.len().is_power_of_two(),
        "table len {} must be a power of two",
        table.len()
    );
    const { assert!(TABLE_COLS == 32, "SIMD kernel assumes 32 table columns") };

    if tokens.is_empty() {
        return;
    }

    let delta = dispatch!(level, simd => accumulate_tokens_impl(simd, table, tokens));
    for (a, d) in acc.iter_mut().zip(delta) {
        *a += d;
    }
}

/// Hash `keys` with `fmix32` into caller-provided `tok_buf` and accumulate the
/// resulting signed table rows directly into `acc` inside a single
/// `dispatch!` call (zero stack allocation, zero `_bzero`).
pub fn fmix32_accumulate_into(
    level: Level,
    table: &[TableRow],
    keys: &[u64],
    seed: u32,
    log2_d: u32,
    tok_buf: &mut [u32],
    acc: &mut [i32; TABLE_COLS],
) {
    assert!(
        table.len().is_power_of_two(),
        "table len {} must be a power of two",
        table.len()
    );
    debug_assert!(log2_d > 0 && log2_d < 31);
    assert!(!tok_buf.is_empty(), "tok_buf must be non-empty");
    const { assert!(TABLE_COLS == 32, "SIMD kernel assumes 32 table columns") };

    if keys.is_empty() {
        return;
    }

    let delta = dispatch!(level, simd => {
        if keys.len() <= tok_buf.len() {
            let n = keys.len();
            fmix32_pack_tokens_impl(simd, keys, seed, log2_d, &mut tok_buf[..n]);
            accumulate_tokens_impl(simd, table, &tok_buf[..n])
        } else {
            let mut total = [0i32; TABLE_COLS];
            for chunk in keys.chunks(tok_buf.len()) {
                let n = chunk.len();
                fmix32_pack_tokens_impl(simd, chunk, seed, log2_d, &mut tok_buf[..n]);
                let part = accumulate_tokens_impl(simd, table, &tok_buf[..n]);
                for (t, p) in total.iter_mut().zip(part) {
                    *t += p;
                }
            }
            total
        }
    });
    for (a, d) in acc.iter_mut().zip(delta) {
        *a += d;
    }
}

#[inline(always)]
fn load_signed_row<S: Simd>(
    simd: S,
    table: &[TableRow],
    mask_idx: usize,
    tok: u32,
) -> (i8x32<S>, i32) {
    let row = &table[(tok as usize) & mask_idx].0;
    let sign = (tok as i32) >> 31; // 0 or -1
    let v = i8x32::load_array_ref(simd, row) ^ i8x32::splat(simd, sign as i8);
    (v, sign)
}

#[inline(always)]
fn accumulate_tokens_impl<S: Simd>(
    simd: S,
    table: &[TableRow],
    tokens: &[u32],
) -> [i32; TABLE_COLS] {
    // Checked INSIDE the `#[target_feature]` boundary so LLVM unconditionally
    // proves `(tok as usize) & bucket_mask < table.len()` and removes bounds checks.
    let Some(bucket_mask) = table.len().checked_sub(1) else {
        return [0; TABLE_COLS];
    };

    if const { S::i8s::LEN == 64 } {
        accumulate_tokens_avx512(simd, table, bucket_mask, tokens)
    } else if const { S::i8s::LEN == 32 } {
        accumulate_tokens_avx2(simd, table, bucket_mask, tokens)
    } else {
        accumulate_tokens_neon_sse(simd, table, bucket_mask, tokens)
    }
}

/// AVX-512 path: combines two 32-byte rows into `i8x64` and widens in one
/// `vpmovsxbw zmm, ymm` per row (2.5× fewer ops than 256-bit widening).
#[inline(always)]
fn accumulate_tokens_avx512<S: Simd>(
    simd: S,
    table: &[TableRow],
    bucket_mask: usize,
    tokens: &[u32],
) -> [i32; TABLE_COLS] {
    let mut sum_lo = i32x16::splat(simd, 0);
    let mut sum_hi = i32x16::splat(simd, 0);
    let mut neg_acc: i32 = 0;

    for chunk in tokens.chunks(I16_CHUNK_LEN_512) {
        let mut acc_a = i16x32::splat(simd, 0);
        let mut acc_b = i16x32::splat(simd, 0);

        let (pairs, rem) = chunk.as_chunks::<2>();
        for &[t0, t1] in pairs {
            let (v0, s0) = load_signed_row(simd, table, bucket_mask, t0);
            let (v1, s1) = load_signed_row(simd, table, bucket_mask, t1);
            let (w0, w1) = v0.combine(v1).widen();
            acc_a += w0;
            acc_b += w1;
            neg_acc += s0 + s1;
        }
        if let &[t0] = rem {
            let (v0, s0) = load_signed_row(simd, table, bucket_mask, t0);
            let (w0, _) = v0.combine(i8x32::splat(simd, 0)).widen();
            acc_a += w0;
            neg_acc += s0;
        }

        let (a0, a1) = acc_a.widen();
        let (b0, b1) = acc_b.widen();
        sum_lo += a0 + b0;
        sum_hi += a1 + b1;
    }

    let corr = i32x16::splat(simd, -neg_acc);
    sum_lo += corr;
    sum_hi += corr;

    let mut out = [0i32; TABLE_COLS];
    let (p0, p1) = out.split_first_chunk_mut::<16>().unwrap();
    sum_lo.store_array(p0);
    sum_hi.store_array(p1.first_chunk_mut::<16>().unwrap());
    out
}

/// AVX2 path: 4× unrolled with 2 independent accumulator pairs using
/// `i8x32::widen()` (avoids `widening_add_i8x32`'s extra `vperm2i128` shuffles).
#[inline(always)]
fn accumulate_tokens_avx2<S: Simd>(
    simd: S,
    table: &[TableRow],
    bucket_mask: usize,
    tokens: &[u32],
) -> [i32; TABLE_COLS] {
    let mut acc0 = i32x8::splat(simd, 0);
    let mut acc1 = i32x8::splat(simd, 0);
    let mut acc2 = i32x8::splat(simd, 0);
    let mut acc3 = i32x8::splat(simd, 0);
    let mut neg_acc: i32 = 0;

    for chunk in tokens.chunks(I16_CHUNK_LEN_4X) {
        let mut s0_lo = i16x16::splat(simd, 0);
        let mut s0_hi = i16x16::splat(simd, 0);
        let mut s1_lo = i16x16::splat(simd, 0);
        let mut s1_hi = i16x16::splat(simd, 0);

        let (quads, rem) = chunk.as_chunks::<4>();
        for &[t0, t1, t2, t3] in quads {
            let (v0, sn0) = load_signed_row(simd, table, bucket_mask, t0);
            let (v1, sn1) = load_signed_row(simd, table, bucket_mask, t1);
            let (v2, sn2) = load_signed_row(simd, table, bucket_mask, t2);
            let (v3, sn3) = load_signed_row(simd, table, bucket_mask, t3);

            let (l0, h0) = v0.widen();
            let (l1, h1) = v1.widen();
            let (l2, h2) = v2.widen();
            let (l3, h3) = v3.widen();

            s0_lo += l0 + l2;
            s0_hi += h0 + h2;
            s1_lo += l1 + l3;
            s1_hi += h1 + h3;
            neg_acc += (sn0 + sn1) + (sn2 + sn3);
        }
        for &t in rem {
            let (v, sn) = load_signed_row(simd, table, bucket_mask, t);
            let (l, h) = v.widen();
            s0_lo += l;
            s0_hi += h;
            neg_acc += sn;
        }

        let (a0, a1) = s0_lo.widen();
        let (b0, b1) = s1_lo.widen();
        let (a2, a3) = s0_hi.widen();
        let (b2, b3) = s1_hi.widen();
        acc0 += a0 + b0;
        acc1 += a1 + b1;
        acc2 += a2 + b2;
        acc3 += a3 + b3;
    }

    let corr = i32x8::splat(simd, -neg_acc);
    store_i32x8_4(acc0 + corr, acc1 + corr, acc2 + corr, acc3 + corr)
}

/// NEON / SSE / fallback path: 4× unrolled with 2 independent accumulator pairs
/// using `v0.widening_add(v1)` (lowers to `vaddl_s8` / `vaddl_high_s8` on NEON).
#[inline(always)]
fn accumulate_tokens_neon_sse<S: Simd>(
    simd: S,
    table: &[TableRow],
    bucket_mask: usize,
    tokens: &[u32],
) -> [i32; TABLE_COLS] {
    let mut acc0 = i32x8::splat(simd, 0);
    let mut acc1 = i32x8::splat(simd, 0);
    let mut acc2 = i32x8::splat(simd, 0);
    let mut acc3 = i32x8::splat(simd, 0);
    let mut neg_acc: i32 = 0;

    for chunk in tokens.chunks(I16_CHUNK_LEN_4X) {
        let mut s0_lo = i16x16::splat(simd, 0);
        let mut s0_hi = i16x16::splat(simd, 0);
        let mut s1_lo = i16x16::splat(simd, 0);
        let mut s1_hi = i16x16::splat(simd, 0);

        let (quads, rem) = chunk.as_chunks::<4>();
        for &[t0, t1, t2, t3] in quads {
            let (v0, sn0) = load_signed_row(simd, table, bucket_mask, t0);
            let (v1, sn1) = load_signed_row(simd, table, bucket_mask, t1);
            let (v2, sn2) = load_signed_row(simd, table, bucket_mask, t2);
            let (v3, sn3) = load_signed_row(simd, table, bucket_mask, t3);

            let (l01, h01) = v0.widening_add(v1);
            let (l23, h23) = v2.widening_add(v3);

            s0_lo += l01;
            s0_hi += h01;
            s1_lo += l23;
            s1_hi += h23;
            neg_acc += (sn0 + sn1) + (sn2 + sn3);
        }
        let (pairs, single) = rem.as_chunks::<2>();
        if let &[[t0, t1]] = pairs {
            let (v0, sn0) = load_signed_row(simd, table, bucket_mask, t0);
            let (v1, sn1) = load_signed_row(simd, table, bucket_mask, t1);
            let (l, h) = v0.widening_add(v1);
            s0_lo += l;
            s0_hi += h;
            neg_acc += sn0 + sn1;
        }
        if let &[t0] = single {
            let (v0, sn0) = load_signed_row(simd, table, bucket_mask, t0);
            let (l, h) = v0.widen();
            s1_lo += l;
            s1_hi += h;
            neg_acc += sn0;
        }

        let (a0, a1) = s0_lo.widen();
        let (b0, b1) = s1_lo.widen();
        let (a2, a3) = s0_hi.widen();
        let (b2, b3) = s1_hi.widen();
        acc0 += a0 + b0;
        acc1 += a1 + b1;
        acc2 += a2 + b2;
        acc3 += a3 + b3;
    }

    let corr = i32x8::splat(simd, -neg_acc);
    store_i32x8_4(acc0 + corr, acc1 + corr, acc2 + corr, acc3 + corr)
}

#[inline(always)]
fn store_i32x8_4<S: Simd>(
    a0: i32x8<S>,
    a1: i32x8<S>,
    a2: i32x8<S>,
    a3: i32x8<S>,
) -> [i32; TABLE_COLS] {
    let mut out = [0i32; TABLE_COLS];
    let (p0, rest) = out.split_first_chunk_mut::<8>().unwrap();
    let (p1, rest) = rest.split_first_chunk_mut::<8>().unwrap();
    let (p2, rest) = rest.split_first_chunk_mut::<8>().unwrap();
    let p3 = rest.first_chunk_mut::<8>().unwrap();
    a0.store_array(p0);
    a1.store_array(p1);
    a2.store_array(p2);
    a3.store_array(p3);
    out
}

/// Scalar reference implementation of [`accumulate_tokens`] (used by tests and
/// benches).
pub fn accumulate_tokens_scalar(table: &[TableRow], tokens: &[u32]) -> [i32; TABLE_COLS] {
    assert!(table.len().is_power_of_two());
    let mask = table.len() - 1;
    let mut acc = [0i32; TABLE_COLS];
    for &tok in tokens {
        let row = &table[(tok as usize) & mask].0;
        let neg = (tok >> 31) != 0;
        if neg {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a -= i32::from(v);
            }
        } else {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += i32::from(v);
            }
        }
    }
    acc
}

/// Hash `u64` feature keys with `fmix32` and write packed tokens
/// `bucket | (neg << 31)` to `out[..keys.len()]`.
///
/// Bit-identical to [`crate::hash::FeatureHasher::packed_token`] with
/// [`crate::hash::HashId::Fmix32`].
pub fn fmix32_pack_tokens(level: Level, keys: &[u64], seed: u32, log2_d: u32, out: &mut [u32]) {
    debug_assert!(log2_d > 0 && log2_d < 31);
    let out = &mut out[..keys.len()];
    if keys.is_empty() {
        return;
    }
    dispatch!(level, simd => fmix32_pack_tokens_impl(simd, keys, seed, log2_d, out));
}

#[inline(always)]
fn fmix32_pack_one_vec<S: Simd>(
    simd: S,
    kc: &[u64],
    half: usize,
    v_seed_k1: S::u32s,
    v_c1: S::u32s,
    v_c2: S::u32s,
    shift: u32,
) -> S::u32s {
    let (k0, k1) = kc.split_at(half);
    let a: S::u32s = S::u64s::from_slice(simd, k0).bitcast();
    let b: S::u32s = S::u64s::from_slice(simd, k1).bitcast();
    #[cfg(target_endian = "little")]
    let (lo, hi) = a.deinterleave(b);
    #[cfg(target_endian = "big")]
    let (hi, lo) = a.deinterleave(b);

    let mut h = lo ^ v_seed_k1 ^ (hi * v_c2);
    h ^= h >> 16;
    h *= v_c1;
    h ^= h >> 13;
    h *= v_c2;
    h ^= h >> 16;
    (h >> shift) | (h << 31)
}

#[inline(always)]
fn fmix32_pack_tokens_impl<S: Simd>(
    simd: S,
    keys: &[u64],
    seed: u32,
    log2_d: u32,
    out: &mut [u32],
) {
    let seed_k1 = seed.wrapping_mul(0x85EB_CA6B);
    let shift = 32 - log2_d;

    let v_seed_k1 = S::u32s::splat(simd, seed_k1);
    let v_c1 = S::u32s::splat(simd, 0x85EB_CA6B);
    let v_c2 = S::u32s::splat(simd, 0xC2B2_AE35);

    let half = S::u64s::LEN; // 2 (NEON/SSE), 4 (AVX2), 8 (AVX-512)
    let n = half * 2; // == S::u32s::LEN
    debug_assert_eq!(n, S::u32s::LEN);

    // 2× unrolled loop for ILP on 128-bit targets (NEON/SSE).
    let mut key_pairs = keys.chunks_exact(n * 2);
    let mut out_pairs = out.chunks_exact_mut(n * 2);
    for (kc, oc) in (&mut key_pairs).zip(&mut out_pairs) {
        let (kc0, kc1) = kc.split_at(n);
        let (oc0, oc1) = oc.split_at_mut(n);

        let (k0a, k0b) = kc0.split_at(half);
        let (k1a, k1b) = kc1.split_at(half);
        let a0: S::u32s = S::u64s::from_slice(simd, k0a).bitcast();
        let b0: S::u32s = S::u64s::from_slice(simd, k0b).bitcast();
        let a1: S::u32s = S::u64s::from_slice(simd, k1a).bitcast();
        let b1: S::u32s = S::u64s::from_slice(simd, k1b).bitcast();
        #[cfg(target_endian = "little")]
        let ((lo0, hi0), (lo1, hi1)) = (a0.deinterleave(b0), a1.deinterleave(b1));
        #[cfg(target_endian = "big")]
        let ((hi0, lo0), (hi1, lo1)) = (a0.deinterleave(b0), a1.deinterleave(b1));

        let mut h0 = lo0 ^ v_seed_k1 ^ (hi0 * v_c2);
        let mut h1 = lo1 ^ v_seed_k1 ^ (hi1 * v_c2);
        h0 ^= h0 >> 16;
        h1 ^= h1 >> 16;
        h0 *= v_c1;
        h1 *= v_c1;
        h0 ^= h0 >> 13;
        h1 ^= h1 >> 13;
        h0 *= v_c2;
        h1 *= v_c2;
        h0 ^= h0 >> 16;
        h1 ^= h1 >> 16;
        ((h0 >> shift) | (h0 << 31)).store_slice(oc0);
        ((h1 >> shift) | (h1 << 31)).store_slice(oc1);
    }

    // Remaining single vector chunk (if any).
    let mut key_chunks = key_pairs.remainder().chunks_exact(n);
    let mut out_chunks = out_pairs.into_remainder().chunks_exact_mut(n);
    for (kc, oc) in (&mut key_chunks).zip(&mut out_chunks) {
        fmix32_pack_one_vec(simd, kc, half, v_seed_k1, v_c1, v_c2, shift).store_slice(oc);
    }

    // Scalar tail.
    for (o, &k) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(key_chunks.remainder())
    {
        let mut h = (k as u32) ^ seed_k1 ^ ((k >> 32) as u32).wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        *o = (h >> shift) | (h << 31);
    }
}

/// Fast vectorized `exp(x)` for `x <= 0.0` using Cody-Waite range reduction
/// and a degree-6 Taylor polynomial in `f32x8`.
///
/// Values `x <= -87.0` return exact `0.0` (including `-inf` padding lanes).
#[inline(always)]
fn fast_exp_neg_f32x8<S: Simd>(simd: S, x: f32x8<S>) -> f32x8<S> {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    const C2: f32 = 0.5_f32;
    const C3: f32 = 1.0_f32 / 6.0_f32;
    const C4: f32 = 1.0_f32 / 24.0_f32;
    const C5: f32 = 1.0_f32 / 120.0_f32;
    const C6: f32 = 1.0_f32 / 720.0_f32;

    let min_x = f32x8::splat(simd, -87.0_f32);
    let in_range = x.simd_gt(min_x);
    let xc = x.max(min_x);

    let k = (xc * f32x8::splat(simd, LOG2_E)).round_ties_even();
    let r = k.mul_add(f32x8::splat(simd, -LN2_HI), xc);
    let r = k.mul_add(f32x8::splat(simd, -LN2_LO), r);

    let mut p = f32x8::splat(simd, C6);
    p = p.mul_add(r, f32x8::splat(simd, C5));
    p = p.mul_add(r, f32x8::splat(simd, C4));
    p = p.mul_add(r, f32x8::splat(simd, C3));
    p = p.mul_add(r, f32x8::splat(simd, C2));
    p = p.mul_add(r, f32x8::splat(simd, 1.0_f32));
    p = p.mul_add(r, f32x8::splat(simd, 1.0_f32));

    let ki: i32x8<S> = k.to_int();
    let pow2k: f32x8<S> = ((ki + i32x8::splat(simd, 127)) << 23).bitcast();
    let res = p * pow2k;
    in_range.select(res, f32x8::splat(simd, 0.0_f32))
}

/// Fused SIMD readout: converts `i32` column sums to `f32`, applies
/// `scale / count + bias`, finds `(best_id, max)`, and computes softmax
/// confidence `1.0 / Σ exp(logit - max)` using [`fast_exp_neg_f32x8`].
///
/// Callers must pad `scales[num_cols..TABLE_COLS]` with `0.0` and
/// `bias[num_cols..TABLE_COLS]` with `f32::NEG_INFINITY` so padding lanes
/// never win argmax and contribute exactly `0.0` to the softmax sum.
pub fn readout_softmax(
    level: Level,
    acc: &[i32; TABLE_COLS],
    count: usize,
    scales: &[f32; TABLE_COLS],
    bias: &[f32; TABLE_COLS],
) -> (usize, f32) {
    const { assert!(TABLE_COLS == 32, "SIMD readout assumes 32 table columns") };
    let inv = if count > 0 { 1.0 / count as f32 } else { 0.0 };
    dispatch!(level, simd => readout_softmax_impl(simd, acc, inv, scales, bias))
}

#[inline(always)]
fn readout_softmax_impl<S: Simd>(
    simd: S,
    acc: &[i32; TABLE_COLS],
    inv: f32,
    scales: &[f32; TABLE_COLS],
    bias: &[f32; TABLE_COLS],
) -> (usize, f32) {
    let (a0, rest) = acc.split_first_chunk::<8>().unwrap();
    let (a1, rest) = rest.split_first_chunk::<8>().unwrap();
    let (a2, rest) = rest.split_first_chunk::<8>().unwrap();
    let a3 = rest.first_chunk::<8>().unwrap();

    let (s0, rest) = scales.split_first_chunk::<8>().unwrap();
    let (s1, rest) = rest.split_first_chunk::<8>().unwrap();
    let (s2, rest) = rest.split_first_chunk::<8>().unwrap();
    let s3 = rest.first_chunk::<8>().unwrap();

    let (b0, rest) = bias.split_first_chunk::<8>().unwrap();
    let (b1, rest) = rest.split_first_chunk::<8>().unwrap();
    let (b2, rest) = rest.split_first_chunk::<8>().unwrap();
    let b3 = rest.first_chunk::<8>().unwrap();

    let v_inv = f32x8::splat(simd, inv);
    let l0: f32x8<S> = i32x8::load_array_ref(simd, a0)
        .to_float::<f32x8<S>>()
        .mul_add(
            f32x8::load_array_ref(simd, s0) * v_inv,
            f32x8::load_array_ref(simd, b0),
        );
    let l1: f32x8<S> = i32x8::load_array_ref(simd, a1)
        .to_float::<f32x8<S>>()
        .mul_add(
            f32x8::load_array_ref(simd, s1) * v_inv,
            f32x8::load_array_ref(simd, b1),
        );
    let l2: f32x8<S> = i32x8::load_array_ref(simd, a2)
        .to_float::<f32x8<S>>()
        .mul_add(
            f32x8::load_array_ref(simd, s2) * v_inv,
            f32x8::load_array_ref(simd, b2),
        );
    let l3: f32x8<S> = i32x8::load_array_ref(simd, a3)
        .to_float::<f32x8<S>>()
        .mul_add(
            f32x8::load_array_ref(simd, s3) * v_inv,
            f32x8::load_array_ref(simd, b3),
        );

    let idx0 = i32x8::simd_from(simd, [0, 1, 2, 3, 4, 5, 6, 7]);
    let idx1 = i32x8::simd_from(simd, [8, 9, 10, 11, 12, 13, 14, 15]);
    let idx2 = i32x8::simd_from(simd, [16, 17, 18, 19, 20, 21, 22, 23]);
    let idx3 = i32x8::simd_from(simd, [24, 25, 26, 27, 28, 29, 30, 31]);

    // Padding lanes 30..31 carry `bias = -inf`, so they never beat finite lanes
    // in `simd_ge`. Ties go to the highest index, matching `Iterator::max_by`.
    let m01 = l1.simd_ge(l0);
    let max01 = m01.select(l1, l0);
    let idx01 = m01.select(idx1, idx0);

    let m23 = l3.simd_ge(l2);
    let max23 = m23.select(l3, l2);
    let idx23 = m23.select(idx3, idx2);

    let m_all = max23.simd_ge(max01);
    let max_v = m_all.select(max23, max01);
    let idx_v = m_all.select(idx23, idx01);

    let max = max_v.reduce_max();
    let v_max = f32x8::splat(simd, max);
    let best_id = max_v
        .simd_eq(v_max)
        .select(idx_v, i32x8::splat(simd, -1))
        .reduce_max() as usize;
    let e0 = fast_exp_neg_f32x8(simd, l0 - v_max);
    let e1 = fast_exp_neg_f32x8(simd, l1 - v_max);
    let e2 = fast_exp_neg_f32x8(simd, l2 - v_max);
    let e3 = fast_exp_neg_f32x8(simd, l3 - v_max);
    let sum = ((e0 + e1) + (e2 + e3)).reduce_sum();
    (best_id, 1.0 / sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{FeatureHasher, HashId};
    use crate::route::NUM_MODEL_LANGS;

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn accumulate_empty_and_single_tokens() {
        let level = Level::new();
        let mut table = vec![TableRow::default(); 4];
        for c in 0..NUM_MODEL_LANGS {
            table[0].0[c] = (c as i8) - 15;
            table[1].0[c] = i8::MIN;
            table[2].0[c] = i8::MAX;
            table[3].0[c] = -1;
        }
        assert_eq!(accumulate_tokens(level, &table, &[]), [0; TABLE_COLS]);

        for idx in 0..4u32 {
            for sign in [0u32, 1u32 << 31] {
                let toks = [idx | sign];
                assert_eq!(
                    accumulate_tokens(level, &table, &toks),
                    accumulate_tokens_scalar(&table, &toks),
                    "idx={idx} sign={sign:#x}"
                );
            }
        }
    }

    #[test]
    fn accumulate_extremes_and_chunk_boundaries() {
        let level = Level::new();
        let mut table = vec![TableRow::default(); 4];
        table[0].0[..NUM_MODEL_LANGS].fill(i8::MIN);
        table[1].0[..NUM_MODEL_LANGS].fill(i8::MAX);
        table[2].0[..NUM_MODEL_LANGS].fill(-1);
        table[3].0[..NUM_MODEL_LANGS].fill(0);

        for len in [
            1, 2, 3, 4, 5, 254, 255, 256, 503, 504, 505, 507, 508, 509, 510, 511, 512, 1000, 1024,
        ] {
            // All -128 negated: worst-case positive sum per lane.
            let all_neg_min = vec![1u32 << 31; len];
            assert_eq!(
                accumulate_tokens(level, &table, &all_neg_min),
                accumulate_tokens_scalar(&table, &all_neg_min),
                "all_neg_min len={len}"
            );
            // All -128 positive: worst-case negative sum per lane.
            let all_pos_min = vec![0u32; len];
            assert_eq!(
                accumulate_tokens(level, &table, &all_pos_min),
                accumulate_tokens_scalar(&table, &all_pos_min),
                "all_pos_min len={len}"
            );
            // All +127 negated.
            let all_neg_max = vec![1u32 | (1u32 << 31); len];
            assert_eq!(
                accumulate_tokens(level, &table, &all_neg_max),
                accumulate_tokens_scalar(&table, &all_neg_max),
                "all_neg_max len={len}"
            );
        }
    }

    #[test]
    fn accumulate_random_stress() {
        let level = Level::new();
        let log2_d = 10;
        let d = 1usize << log2_d;
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut table = vec![TableRow::default(); d];
        for row in &mut table {
            for v in &mut row.0[..NUM_MODEL_LANGS] {
                *v = (xorshift64(&mut rng) & 0xff) as i8;
            }
        }
        let tokens: Vec<u32> = (0..10_000)
            .map(|_| {
                let r = xorshift64(&mut rng) as u32;
                (r & ((d - 1) as u32)) | (r & (1u32 << 31))
            })
            .collect();
        assert_eq!(
            accumulate_tokens(level, &table, &tokens),
            accumulate_tokens_scalar(&table, &tokens)
        );
    }

    #[test]
    fn fmix32_pack_tokens_matches_scalar() {
        let level = Level::new();
        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        let keys: Vec<u64> = (0..1003).map(|_| xorshift64(&mut rng)).collect();
        let seed = 0x9E37_79B9u32;
        let hasher = FeatureHasher {
            id: HashId::Fmix32,
            seed,
        };
        for log2_d in [1u32, 4, 12, 17, 18, 24, 30] {
            for len in (0..=33).chain([63, 64, 65, 1003]) {
                let mut got = vec![0u32; len];
                fmix32_pack_tokens(level, &keys[..len], seed, log2_d, &mut got);
                for (i, &k) in keys[..len].iter().enumerate() {
                    assert_eq!(
                        got[i],
                        hasher.packed_token(k, log2_d),
                        "mismatch log2_d={log2_d} len={len} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_exp_neg_accuracy() {
        let level = Level::new();
        let mut max_err = 0.0f32;
        for step in (0..=10_000).step_by(8) {
            let mut input = [0.0f32; 8];
            for (j, slot) in input.iter_mut().enumerate() {
                *slot = -((step + j) as f32) * 0.01;
            }
            let got = dispatch!(level, simd => {
                let mut out = [0.0f32; 8];
                fast_exp_neg_f32x8(simd, f32x8::load_array_ref(simd, &input)).store_array(&mut out);
                out
            });
            for (&x, &g) in input.iter().zip(&got) {
                let exp = x.exp();
                let err = (g - exp).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-6,
                    "fast_exp_neg({x}) = {g}, expected {exp}, err = {err}"
                );
            }
        }
        // Check -inf explicitly -> exact 0.0.
        let neg_inf = [f32::NEG_INFINITY; 8];
        let got = dispatch!(level, simd => {
            let mut out = [0.0f32; 8];
            fast_exp_neg_f32x8(simd, f32x8::load_array_ref(simd, &neg_inf)).store_array(&mut out);
            out
        });
        assert_eq!(got, [0.0; 8]);
        assert!(max_err < 1e-6);
    }

    #[test]
    fn readout_softmax_argmax_and_ties() {
        assert_eq!(std::mem::size_of::<TableRow>(), 32);
        let level = Level::new();

        for num_cols in [30usize, TABLE_COLS] {
            let mut scales = [0.0f32; TABLE_COLS];
            scales[..num_cols].fill(1.0);
            let mut base_bias = [f32::NEG_INFINITY; TABLE_COLS];
            base_bias[..num_cols].fill(0.0);

            // Winning at every valid column `0..num_cols` (any `-inf` padding lanes never win).
            for win in 0..num_cols {
                let mut acc = [0i32; TABLE_COLS];
                acc[win] = 5;
                for lane in &mut acc[num_cols..] {
                    *lane = 1000;
                }
                let (best, conf) = readout_softmax(level, &acc, 1, &scales, &base_bias);
                assert_eq!(best, win, "winner mismatch num_cols={num_cols} col={win}");
                let expected = 1.0 / (1.0 + (num_cols - 1) as f32 * (-5.0f32).exp());
                assert!(
                    (conf - expected).abs() < 1e-6,
                    "conf mismatch num_cols={num_cols} col={win}: {conf} vs {expected}"
                );
            }

            // Exact ties across all active columns: highest active index wins.
            let zeros = [0i32; TABLE_COLS];
            let (best, conf) = readout_softmax(level, &zeros, 10, &scales, &base_bias);
            assert_eq!(best, num_cols - 1);
            assert!((conf - 1.0 / num_cols as f32).abs() < 1e-6);

            // Partial tie between columns 3 and 19.
            let mut tie = [0i32; TABLE_COLS];
            tie[3] = 7;
            tie[19] = 7;
            let (best, conf) = readout_softmax(level, &tie, 1, &scales, &base_bias);
            assert_eq!(best, 19);
            let expected = 1.0 / (2.0 + (num_cols - 2) as f32 * (-7.0f32).exp());
            assert!((conf - expected).abs() < 1e-6);

            // All negative logits (e.g. around -50.0) with winner at column 4.
            let mut neg_acc = [-50i32; TABLE_COLS];
            neg_acc[4] = -48;
            let (best, conf) = readout_softmax(level, &neg_acc, 1, &scales, &base_bias);
            assert_eq!(best, 4);
            let expected = 1.0 / (1.0 + (num_cols - 1) as f32 * (-2.0f32).exp());
            assert!((conf - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn fmix32_accumulate_into_matches_separate_passes() {
        let level = Level::new();
        let log2_d = 10u32;
        let d = 1usize << log2_d;
        let seed = 0x9E37_79B9u32;
        let mut rng = 0xABCD_EF01_2345_6789u64;
        let mut table = vec![TableRow::default(); d];
        for row in &mut table {
            for v in &mut row.0[..NUM_MODEL_LANGS] {
                *v = (xorshift64(&mut rng) & 0xff) as i8;
            }
        }
        let keys: Vec<u64> = (0..1000).map(|_| xorshift64(&mut rng)).collect();
        let mut tok_buf = [0u32; 288];
        for len in [0, 1, 17, 256, 288, 1000] {
            let mut toks = vec![0u32; len];
            fmix32_pack_tokens(level, &keys[..len], seed, log2_d, &mut toks);
            let expected = accumulate_tokens(level, &table, &toks);

            let mut got = [0i32; TABLE_COLS];
            fmix32_accumulate_into(
                level,
                &table,
                &keys[..len],
                seed,
                log2_d,
                &mut tok_buf,
                &mut got,
            );
            assert_eq!(got, expected, "mismatch len={len}");
        }
    }
}
