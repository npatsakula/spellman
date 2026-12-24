//! Per-column symmetric int8 quantization, f16 fold rounding, validation
//! gating, and v3 safetensors export matching `spellman-detector`'s loader.

use std::fmt;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use spellman_detector::features::FeatureConfig;
use spellman_detector::hash::HashId;
use spellman_detector::model::{ModelMetadata, QuantSpec};
use spellman_detector::{MODEL_LANGS, NUM_MODEL_LANGS};

use crate::data::Ragged;

const INT8_MAX: f32 = 127.0;

#[derive(Debug)]
pub enum ExportError {
    Io {
        source: std::io::Error,
    },
    Safetensors {
        source: safetensors::SafeTensorError,
    },
    Json {
        source: serde_json::Error,
    },
    QuantGateFailed {
        drop_pp: f64,
        max_drop_pp: f64,
    },
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExportError::Io { source } => write!(f, "io: {source}"),
            ExportError::Safetensors { source } => write!(f, "safetensors: {source}"),
            ExportError::Json { source } => write!(f, "json: {source}"),
            ExportError::QuantGateFailed {
                drop_pp,
                max_drop_pp,
            } => write!(
                f,
                "quantization drop {drop_pp:+.2}pp exceeds --quant-max-drop {max_drop_pp:.2}pp"
            ),
        }
    }
}

impl std::error::Error for ExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ExportError::Io { source } => Some(source),
            ExportError::Safetensors { source } => Some(source),
            ExportError::Json { source } => Some(source),
            ExportError::QuantGateFailed { .. } => None,
        }
    }
}

impl From<std::io::Error> for ExportError {
    fn from(source: std::io::Error) -> Self {
        ExportError::Io { source }
    }
}

impl From<safetensors::SafeTensorError> for ExportError {
    fn from(source: safetensors::SafeTensorError) -> Self {
        ExportError::Safetensors { source }
    }
}

impl From<serde_json::Error> for ExportError {
    fn from(source: serde_json::Error) -> Self {
        ExportError::Json { source }
    }
}

/// Round an `f32` to IEEE-754 binary16 (round-to-nearest-even) and back to
/// `f32`. Matches `train.py`'s `(emb @ w.T).astype(np.float16)` step prior to
/// int8/column quantization.
#[inline]
pub fn f32_to_f16_round_to_f32(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> inf
    }
    if unbiased >= -14 {
        let h_exp = (unbiased + 15) as u32;
        let round_bit = 1u32 << 12;
        let sticky = mant & (round_bit - 1);
        let lsb = (mant >> 13) & 1;
        let mut h_mant = mant >> 13;
        if (mant & round_bit) != 0 && (sticky != 0 || lsb != 0) {
            h_mant += 1;
            if h_mant == 0x0400 {
                let next_exp = h_exp + 1;
                if next_exp >= 0x1F {
                    return sign | 0x7C00;
                }
                return sign | ((next_exp as u16) << 10);
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_mant as u16);
    }
    if unbiased >= -25 {
        // Subnormal binary16 (possibly rounds up to smallest normal 0x0400).
        let shift = (-14 - unbiased) as u32; // 1..=11
        let full = mant | 0x0080_0000;
        let total_shift = shift + 13; // 14..=24
        if total_shift >= 32 {
            return sign;
        }
        let half = 1u32 << (total_shift - 1);
        let rem = full & ((1u32 << total_shift) - 1);
        let mut h_mant = full >> total_shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    sign
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 1i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = (e + (127 - 15)) as u32;
            sign | (f32_exp << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Quantize a row-major `[num_rows, NUM_MODEL_LANGS]` table into symmetric int8 with
/// one `f32` scale per column. The last row (`num_rows - 1`, padding row `D`)
/// is forced to zero.
pub fn quantize_int8_col(p: &[f32], num_rows: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(p.len(), num_rows * NUM_MODEL_LANGS);
    let active_rows = num_rows.saturating_sub(1);
    let mut max_abs = [0.0f32; NUM_MODEL_LANGS];
    for row in p[..active_rows * NUM_MODEL_LANGS]
        .as_chunks::<NUM_MODEL_LANGS>()
        .0
    {
        for (m, &v) in max_abs.iter_mut().zip(row) {
            let a = v.abs();
            if a > *m {
                *m = a;
            }
        }
    }
    let scales: Vec<f32> = max_abs
        .iter()
        .map(|&m| if m == 0.0 { 1.0 } else { m / INT8_MAX })
        .collect();
    let inv_scales: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();

    let mut q = vec![0i8; num_rows * NUM_MODEL_LANGS];
    for (dst_row, src_row) in q[..active_rows * NUM_MODEL_LANGS]
        .as_chunks_mut::<NUM_MODEL_LANGS>()
        .0
        .iter_mut()
        .zip(
            p[..active_rows * NUM_MODEL_LANGS]
                .as_chunks::<NUM_MODEL_LANGS>()
                .0,
        )
    {
        for ((d, &v), &inv) in dst_row.iter_mut().zip(src_row).zip(&inv_scales) {
            let scaled = (v * inv).round_ties_even().clamp(-INT8_MAX, INT8_MAX);
            *d = scaled as i8;
        }
    }
    (q, scales)
}

/// Reconstruct the `f32` table from quantized int8 values + per-column scales.
pub fn dequantize_int8_col(q: &[i8], scales: &[f32]) -> Vec<f32> {
    assert_eq!(scales.len(), NUM_MODEL_LANGS);
    let mut out = vec![0.0f32; q.len()];
    for (dst_row, src_row) in out
        .as_chunks_mut::<NUM_MODEL_LANGS>()
        .0
        .iter_mut()
        .zip(q.as_chunks::<NUM_MODEL_LANGS>().0)
    {
        for ((d, &qv), &s) in dst_row.iter_mut().zip(src_row).zip(scales) {
            *d = (qv as f32) * s;
        }
    }
    out
}

/// One-line quantization diagnostics matching `quantize.py:stats`.
pub fn quant_stats(p: &[f32], q: &[i8], scales: &[f32]) -> String {
    let deq = dequantize_int8_col(q, scales);
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    let mut zeros = 0usize;
    for ((&orig, &d), &qv) in p.iter().zip(&deq).zip(q) {
        let e = (d - orig).abs();
        if e > max_err {
            max_err = e;
        }
        sum_err += e as f64;
        if qv == 0 {
            zeros += 1;
        }
    }
    let n = p.len().max(1) as f64;
    let bytes_q = q.len() + scales.len() * 4;
    let bytes_f16 = p.len() * 2;
    format!(
        "int8/column: quant err max {max_err:.4} mean {:.6}, {:.1}% entries exact zero; artifact {:.2} MB vs {:.2} MB f16",
        sum_err / n,
        100.0 * zeros as f64 / n,
        bytes_q as f64 / 1e6,
        bytes_f16 as f64 / 1e6,
    )
}

/// Accuracy of the folded-table scorer over a featurized validation set.
/// Matches the runtime's computation (`mean(±P[bucket]) + bias`).
pub fn table_accuracy(p: &[f32], bias: &[f32], data: &Ragged) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    let bucket_mask = (1usize << data.log2_d) - 1;
    let correct: usize = (0..data.len())
        .into_par_iter()
        .map(|i| {
            let tokens = data.row_tokens(i);
            let mut acc = [0.0f32; NUM_MODEL_LANGS];
            for &tok in tokens {
                let bucket = (tok as usize) & bucket_mask;
                let row = &p[bucket * NUM_MODEL_LANGS..(bucket + 1) * NUM_MODEL_LANGS];
                let sign = if (tok >> 31) != 0 { -1.0f32 } else { 1.0f32 };
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += sign * v;
                }
            }
            let inv = if tokens.is_empty() {
                0.0
            } else {
                1.0 / tokens.len() as f32
            };
            let mut best = 0usize;
            let mut max = f32::NEG_INFINITY;
            for (c, (&a, &b)) in acc.iter().zip(bias).enumerate() {
                let v = a * inv + b;
                if v.total_cmp(&max).is_ge() {
                    best = c;
                    max = v;
                }
            }
            usize::from(best == data.y[i] as usize)
        })
        .sum();
    correct as f64 / data.len() as f64
}

/// Metadata and quantization-gate settings for [`export_model`].
#[derive(Clone, Debug)]
pub struct ExportConfig {
    pub log2_d: u32,
    pub hash_id: HashId,
    pub seed: u32,
    pub features: FeatureConfig,
    pub theta: f32,
    pub max_drop_pp: f64,
}

/// Round the folded table to f16, quantize to per-column int8, run the
/// validation drop gate, and write `model.safetensors` + `model.json`.
pub fn export_model(
    p_folded: &[f32],
    bias: &[f32],
    cfg: &ExportConfig,
    val: &Ragged,
    out_dir: &Path,
) -> Result<(), ExportError> {
    let d = 1usize << cfg.log2_d;
    let num_rows = d + 1;
    assert_eq!(p_folded.len(), num_rows * NUM_MODEL_LANGS);
    assert_eq!(bias.len(), NUM_MODEL_LANGS);

    let mut p16 = vec![0.0f32; num_rows * NUM_MODEL_LANGS];
    p16[..d * NUM_MODEL_LANGS]
        .par_iter_mut()
        .zip(&p_folded[..d * NUM_MODEL_LANGS])
        .for_each(|(dst, &src)| *dst = f32_to_f16_round_to_f32(src));

    let (stored, scales) = quantize_int8_col(&p16, num_rows);
    let deq = dequantize_int8_col(&stored, &scales);

    if !val.is_empty() {
        let base_acc = table_accuracy(&p16, bias, val);
        let quant_acc = table_accuracy(&deq, bias, val);
        let drop_pp = 100.0 * (base_acc - quant_acc);
        println!(
            "quantization gate (int8-col): val acc {base_acc:.4} -> {quant_acc:.4} ({drop_pp:+.2}pp)"
        );
        println!("  {}", quant_stats(&p16, &stored, &scales));
        if drop_pp > cfg.max_drop_pp {
            return Err(ExportError::QuantGateFailed {
                drop_pp,
                max_drop_pp: cfg.max_drop_pp,
            });
        }
    } else {
        println!("  {}", quant_stats(&p16, &stored, &scales));
    }

    fs::create_dir_all(out_dir)?;

    let stored_bytes: Vec<u8> = stored.iter().map(|&v| v as u8).collect();
    let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();

    let p_view = safetensors::tensor::TensorView::new(
        safetensors::Dtype::I8,
        vec![num_rows, NUM_MODEL_LANGS],
        &stored_bytes,
    )?;
    let scales_view = safetensors::tensor::TensorView::new(
        safetensors::Dtype::F32,
        vec![NUM_MODEL_LANGS],
        &scales_bytes,
    )?;
    let bias_view = safetensors::tensor::TensorView::new(
        safetensors::Dtype::F32,
        vec![NUM_MODEL_LANGS],
        &bias_bytes,
    )?;

    safetensors::serialize_to_file(
        vec![("P", p_view), ("scales", scales_view), ("bias", bias_view)],
        None,
        &out_dir.join("model.safetensors"),
    )?;

    let meta = ModelMetadata {
        format: "spellman-model".into(),
        version: 3,
        languages: MODEL_LANGS.iter().map(|l| l.code().to_string()).collect(),
        log2_d: cfg.log2_d,
        hash: cfg.hash_id.id().into(),
        seed: cfg.seed,
        n_min: cfg.features.n_min,
        n_max: cfg.features.n_max,
        canonicalize: true,
        lexical: true,
        theta: cfg.theta,
        quant: QuantSpec {
            dtype: "int8".into(),
            scheme: "column".into(),
        },
    };
    let json = serde_json::to_string_pretty(&meta)?;
    fs::write(out_dir.join("model.json"), format!("{json}\n"))?;
    println!(
        "exported model to {} (theta={:.3}, int8-col)",
        out_dir.display(),
        cfg.theta
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_edge_cases() {
        assert_eq!(f32_to_f16_round_to_f32(0.0), 0.0);
        assert_eq!(f32_to_f16_round_to_f32(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16_round_to_f32(1.0), 1.0);
        assert_eq!(f32_to_f16_round_to_f32(-2.5), -2.5);
        assert_eq!(f32_to_f16_round_to_f32(100_000.0), f32::INFINITY);
        assert_eq!(f32_to_f16_round_to_f32(-100_000.0), f32::NEG_INFINITY);
        assert!(f32_to_f16_round_to_f32(1e-9) == 0.0);
        // Smallest positive f16 subnormal is 2^-24.
        let tiny = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_round_to_f32(tiny), tiny);
        // Round-to-nearest-even at 1.0 + 2^-11 (exact midpoint between 1.0 and 1.0 + 2^-10).
        let mid = 1.0 + 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_round_to_f32(mid), 1.0);
        // 1.0 + 3 * 2^-11 rounds up to even (1.0 + 2^-9).
        let mid_odd = 1.0 + 3.0 * 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_round_to_f32(mid_odd), 1.0 + 2.0f32.powi(-9));
    }

    #[test]
    fn quantize_int8_col_preserves_zero_column_and_padding_row() {
        let num_rows = 4;
        let mut p = vec![0.0f32; num_rows * NUM_MODEL_LANGS];
        p[0] = 1.27; // col 0 row 0 -> scale 0.01 -> q = 127
        p[NUM_MODEL_LANGS] = -0.635; // col 0 row 1 -> q = -64 (ties even)
        // Non-zero garbage in padding row must be zeroed.
        p[(num_rows - 1) * NUM_MODEL_LANGS + 1] = 99.0;

        let (q, scales) = quantize_int8_col(&p, num_rows);
        assert!((scales[0] - 0.01).abs() < 1e-6);
        assert_eq!(scales[1], 1.0);
        assert_eq!(q[0], 127);
        assert_eq!(q[NUM_MODEL_LANGS], -64);
        assert!(
            q[(num_rows - 1) * NUM_MODEL_LANGS..]
                .iter()
                .all(|&v| v == 0)
        );
    }
}
