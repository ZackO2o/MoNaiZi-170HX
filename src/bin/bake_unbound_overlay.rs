//! Pure-Rust, zero-dependency, bit-exact Dual-RTN v2 compact overlay baker for MoNaiZi.
//!
//! Reads official `DeepSeek-V4.1-Flash-1214` weights READ-ONLY + `deepseek_v41_1214_unbound_v2.safetensors`
//! (22.65 MB), runs exact Stage-1 Dual-RTN (FP8 + MXFP4 + router bias) and Stage-2 low-rank FP8 folding
//! column-by-column inside L1 cache across all CPU cores, and writes ONLY the modified tensors into
//! one compact safetensors overlay file (leaving official 510 GB weights 100% untouched!).

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const FP4_NIBBLE_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const FP4_SORTED_VALS: [f32; 15] = [
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
];
const FP4_SORTED_CODES: [u8; 15] = [
    15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7,
];
const FP4_MIDS: [f32; 14] = [
    -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
];

#[inline]
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else if b == 0 {
        // 2^-127
        f32::from_bits(0x0040_0000) // subnormal 2^-127
    } else {
        f32::from_bits((b as u32) << 23)
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (m << 13))
        }
    } else if exp == 31 {
        let f_mant = if mant != 0 { 0x0040_0000 | (mant << 13) } else { 0 };
        f32::from_bits(sign | 0x7F80_0000 | f_mant)
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

struct Fp8Tables {
    dec: [f32; 256],
    pos_vals: [f32; 127], // codes 0..=126 strictly increasing from 0.0 to 448.0
}

impl Fp8Tables {
    fn new() -> Self {
        let mut dec = [0.0f32; 256];
        let mut pos_vals = [0.0f32; 127];
        for b in 0..256usize {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0xF;
            let mant = b & 0x7;
            let v = if exp == 15 && mant == 7 {
                f32::NAN
            } else if exp == 0 {
                sign * ((mant as f32) / 8.0) * 2f32.powi(-6)
            } else {
                sign * (1.0 + (mant as f32) / 8.0) * 2f32.powi(exp as i32 - 7)
            };
            dec[b] = v;
            if b < 127 {
                pos_vals[b] = v;
            }
        }
        Self { dec, pos_vals }
    }

    /// Exact round-to-nearest-even to IEEE/OCP FP8 E4M3FN clamped to [-448, 448]
    #[inline]
    fn quantize(&self, x: f32) -> (u8, f32) {
        let neg = x.is_sign_negative();
        let ax = x.abs().min(448.0);
        // Binary search in pos_vals[0..127]
        let mut lo = 0usize;
        let mut hi = 127usize;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if self.pos_vals[mid] < ax {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let code = if lo == 0 {
            0usize
        } else if lo >= 127 {
            126usize
        } else {
            let v_lo = self.pos_vals[lo - 1];
            let v_hi = self.pos_vals[lo];
            let d_lo = ax - v_lo;
            let d_hi = v_hi - ax;
            if d_lo < d_hi {
                lo - 1
            } else if d_hi < d_lo {
                lo
            } else {
                // Exact tie -> ties to even (LSB == 0)
                if ((lo - 1) & 1) == 0 { lo - 1 } else { lo }
            }
        };
        let u = if neg && code != 0 { (code as u8) | 0x80 } else if neg { 0x80 } else { code as u8 };
        let val = if neg { -self.pos_vals[code] } else { self.pos_vals[code] };
        (u, val)
    }
}

#[inline]
fn fp4_bucketize(xn: f32) -> usize {
    let x = xn.clamp(-6.0, 6.0);
    // Exact match to torch.bucketize(xn, mids) (right=False): first i where mids[i] >= x
    let mut lo = 0usize;
    let mut hi = 14usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if FP4_MIDS[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[derive(Debug, Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsFile {
    mmap: Mmap,
    data_base: usize,
    metas: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
        let raw_hdr: Value = serde_json::from_slice(&mmap[8..8 + hdr_len])?;
        let mut metas = HashMap::new();
        if let Some(obj) = raw_hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                if let Ok(tm) = serde_json::from_value::<TensorMeta>(v.clone()) {
                    metas.insert(k.clone(), tm);
                }
            }
        }
        Ok(Self { mmap, data_base: 8 + hdr_len, metas })
    }

    fn bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta)> {
        let tm = self.metas.get(name).with_context(|| format!("missing tensor {}", name))?;
        let s = self.data_base + tm.data_offsets[0];
        let e = self.data_base + tm.data_offsets[1];
        Ok((&self.mmap[s..e], tm))
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (b, tm) = self.bytes(name)?;
        let out = match tm.dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)).collect(),
            other => bail!("Unsupported float dtype {} for {}", other, name),
        };
        Ok((out, tm.shape.clone()))
    }

    fn read_i32(&self, name: &str) -> Result<Vec<i32>> {
        let (b, tm) = self.bytes(name)?;
        match tm.dtype.as_str() {
            "I32" => Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()),
            "I64" => Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect()),
            other => bail!("Unsupported int dtype {} for {}", other, name),
        }
    }
}

/// Modified Gram-Schmidt QR on U [H, r] (row-major) -> returns B = Q^T [r, H] in f32
fn qr_basis_t(u: &[f32], h: usize, r: usize) -> Vec<f32> {
    // Store Q columns in f64 for high precision
    let mut cols: Vec<Vec<f64>> = vec![vec![0.0; h]; r];
    for j in 0..r {
        for i in 0..h {
            cols[j][i] = u[i * r + j] as f64;
        }
    }
    for j in 0..r {
        // Two-pass MGS for numerical orthogonality to ~1e-15
        for _ in 0..2 {
            for p in 0..j {
                let mut dot = 0.0f64;
                for i in 0..h {
                    dot += cols[p][i] * cols[j][i];
                }
                for i in 0..h {
                    cols[j][i] -= dot * cols[p][i];
                }
            }
        }
        let mut n2 = 0.0f64;
        for i in 0..h {
            n2 += cols[j][i] * cols[j][i];
        }
        let inv = if n2 > 1e-30 { 1.0 / n2.sqrt() } else { 0.0 };
        for i in 0..h {
            cols[j][i] *= inv;
        }
    }
    let mut b_t = vec![0.0f32; r * h];
    for j in 0..r {
        for i in 0..h {
            b_t[j * h + i] = cols[j][i] as f32;
        }
    }
    b_t
}

/// Column-wise L1-cached Dual-RTN on FP8 [H, I] with 32x32 UE8M0 scale [H/32, I/32]
fn dual_rtn_fp8_inplace(
    w_fp8: &mut [u8],
    scale: &[u8],
    h: usize,
    cols: usize,
    sh_rows: usize,
    sh_cols: usize,
    b_mat: &[f32], // [k, H]
    k: usize,
    strength: &[f32], // [k]
    iters: usize,
    norm_preserve: bool,
    fp8: &Fp8Tables,
) -> f64 {
    let br = h / sh_rows;
    let bc = cols / sh_cols;
    let mut w0_col = vec![0.0f32; h];
    let mut s_col = vec![0.0f32; h];
    let mut inv_s_col = vec![0.0f32; h];
    let mut wtgt_col = vec![0.0f32; h];
    let mut wq_col = vec![0.0f32; h];
    let mut q_col = vec![0u8; h];

    let mut bw0 = vec![0.0f32; k];
    let mut mu = vec![0.0f32; k];
    let mut best_mu = vec![0.0f32; k];
    let mut alpha = vec![0.0f32; k];
    let mut r_prev = vec![0.0f32; k];
    let mut r_cur = vec![0.0f32; k];

    let mut total_res_sq = 0.0f64;
    let mut total_delta_sq = 0.0f64;

    for j in 0..cols {
        let sj = j / bc;
        let mut w0_norm_sq = 0.0f64;
        for i in 0..h {
            let sv = e8m0_to_f32(scale[(i / br) * sh_cols + sj]);
            let v = fp8.dec[w_fp8[i * cols + j] as usize] * sv;
            w0_col[i] = v;
            s_col[i] = sv;
            inv_s_col[i] = 1.0 / sv.max(1e-30);
            w0_norm_sq += (v as f64) * (v as f64);
        }

        // BW0 = B @ W0[:, j]
        for d in 0..k {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * (w0_col[i] as f64);
            }
            bw0[d] = (acc as f32) * strength[d];
            total_delta_sq += (bw0[d] as f64) * (bw0[d] as f64);
        }

        // W_tgt = W0 - B^T @ (s * BW0)
        let mut wt_norm_sq = 0.0f64;
        for i in 0..h {
            let mut sub = 0.0f32;
            for d in 0..k {
                sub += b_mat[d * h + i] * bw0[d];
            }
            let v = w0_col[i] - sub;
            wtgt_col[i] = v;
            wt_norm_sq += (v as f64) * (v as f64);
        }
        if norm_preserve {
            let ratio = (w0_norm_sq.sqrt() / wt_norm_sq.sqrt().max(1e-12)) as f32;
            for i in 0..h {
                wtgt_col[i] *= ratio;
            }
        }

        mu.fill(0.0);
        best_mu.fill(0.0);
        alpha.fill(1.5);
        r_prev.fill(0.0);
        let mut best_err = f32::INFINITY;

        for it in 0..iters {
            // Wq = rtn_fp8(W_tgt - B^T @ mu)
            for i in 0..h {
                let mut shift = 0.0f32;
                for d in 0..k {
                    shift += b_mat[d * h + i] * mu[d];
                }
                let (_, qv) = fp8.quantize((wtgt_col[i] - shift) * inv_s_col[i]);
                wq_col[i] = qv * s_col[i];
            }
            let mut err_sq = 0.0f32;
            for d in 0..k {
                let brow = &b_mat[d * h..(d + 1) * h];
                let mut acc = 0.0f64;
                for i in 0..h {
                    acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
                }
                let rv = acc as f32;
                r_cur[d] = rv;
                err_sq += rv * rv;
            }
            let ce = err_sq.sqrt();
            if ce < best_err {
                best_err = ce;
                best_mu.copy_from_slice(&mu);
            }
            if it > 0 {
                for d in 0..k {
                    if r_cur[d] * r_prev[d] < 0.0 {
                        alpha[d] *= 0.55;
                    } else {
                        alpha[d] = (alpha[d] * 1.15).min(4.0);
                    }
                }
            }
            for d in 0..k {
                mu[d] += alpha[d] * r_cur[d];
                r_prev[d] = r_cur[d];
            }
        }

        // Final quantize with best_mu
        for i in 0..h {
            let mut shift = 0.0f32;
            for d in 0..k {
                shift += b_mat[d * h + i] * best_mu[d];
            }
            let (qu, qv) = fp8.quantize((wtgt_col[i] - shift) * inv_s_col[i]);
            q_col[i] = qu;
            wq_col[i] = qv * s_col[i];
        }
        for i in 0..h {
            w_fp8[i * cols + j] = q_col[i];
        }
        for d in 0..k {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
            }
            total_res_sq += acc * acc;
        }
    }

    total_res_sq.sqrt() / total_delta_sq.sqrt().max(1e-12)
}

/// Column-wise L1-cached Stage-2 Dual-RTN low-rank delta on FP8 [H, I]: W_tgt = W0 + alpha * (U @ V)
fn dual_rtn_delta_fp8_inplace(
    w_fp8: &mut [u8],
    scale: &[u8],
    h: usize,
    cols: usize,
    sh_rows: usize,
    sh_cols: usize,
    u_mat: &[f32], // [H, r]
    v_mat: &[f32], // [r, cols]
    r: usize,
    delta_alpha: f32,
    iters: usize,
    fp8: &Fp8Tables,
) -> f64 {
    let br = h / sh_rows;
    let bc = cols / sh_cols;
    let b_mat = qr_basis_t(u_mat, h, r); // [r, H]

    let mut s_col = vec![0.0f32; h];
    let mut inv_s_col = vec![0.0f32; h];
    let mut dw_col = vec![0.0f32; h];
    let mut wtgt_col = vec![0.0f32; h];
    let mut wq_col = vec![0.0f32; h];
    let mut q_col = vec![0u8; h];

    let mut mu = vec![0.0f32; r];
    let mut best_mu = vec![0.0f32; r];
    let mut step = vec![0.0f32; r];
    let mut r_prev = vec![0.0f32; r];
    let mut r_cur = vec![0.0f32; r];

    let mut total_res_sq = 0.0f64;
    let mut total_bdw_sq = 0.0f64;

    for j in 0..cols {
        let sj = j / bc;
        for i in 0..h {
            let sv = e8m0_to_f32(scale[(i / br) * sh_cols + sj]);
            let w0 = fp8.dec[w_fp8[i * cols + j] as usize] * sv;
            let mut dw = 0.0f32;
            for d in 0..r {
                dw += u_mat[i * r + d] * v_mat[d * cols + j];
            }
            dw *= delta_alpha;
            s_col[i] = sv;
            inv_s_col[i] = 1.0 / sv.max(1e-30);
            dw_col[i] = dw;
            wtgt_col[i] = w0 + dw;
        }
        for d in 0..r {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * (dw_col[i] as f64);
            }
            total_bdw_sq += acc * acc;
        }

        mu.fill(0.0);
        best_mu.fill(0.0);
        step.fill(1.5);
        r_prev.fill(0.0);
        let mut best_err = f32::INFINITY;

        for it in 0..iters {
            for i in 0..h {
                let mut shift = 0.0f32;
                for d in 0..r {
                    shift += b_mat[d * h + i] * mu[d];
                }
                let (_, qv) = fp8.quantize((wtgt_col[i] - shift) * inv_s_col[i]);
                wq_col[i] = qv * s_col[i];
            }
            let mut err_sq = 0.0f32;
            for d in 0..r {
                let brow = &b_mat[d * h..(d + 1) * h];
                let mut acc = 0.0f64;
                for i in 0..h {
                    acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
                }
                let rv = acc as f32;
                r_cur[d] = rv;
                err_sq += rv * rv;
            }
            let ce = err_sq.sqrt();
            if ce < best_err {
                best_err = ce;
                best_mu.copy_from_slice(&mu);
            }
            if it > 0 {
                for d in 0..r {
                    if r_cur[d] * r_prev[d] < 0.0 {
                        step[d] *= 0.55;
                    } else {
                        step[d] = (step[d] * 1.15).min(4.0);
                    }
                }
            }
            for d in 0..r {
                mu[d] += step[d] * r_cur[d];
                r_prev[d] = r_cur[d];
            }
        }

        for i in 0..h {
            let mut shift = 0.0f32;
            for d in 0..r {
                shift += b_mat[d * h + i] * best_mu[d];
            }
            let (qu, qv) = fp8.quantize((wtgt_col[i] - shift) * inv_s_col[i]);
            q_col[i] = qu;
            wq_col[i] = qv * s_col[i];
        }
        for i in 0..h {
            w_fp8[i * cols + j] = q_col[i];
        }
        for d in 0..r {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
            }
            total_res_sq += acc * acc;
        }
    }

    total_res_sq.sqrt() / total_bdw_sq.sqrt().max(1e-12)
}

/// Column-wise L1-cached Dual-RTN on MXFP4 packed [H, I/2] with 1x32 UE8M0 scale [H, I/32]
fn dual_rtn_fp4_inplace(
    w_packed: &mut [u8],
    scale: &[u8],
    h: usize,
    cols_half: usize,
    sc_cols: usize,
    b_mat: &[f32], // [k, H]
    k: usize,
    strength: &[f32], // [k]
    iters: usize,
    norm_preserve: bool,
) -> f64 {
    let cols = cols_half * 2;
    let mut w0_col = vec![0.0f32; h];
    let mut s_col = vec![0.0f32; h];
    let mut inv_s_col = vec![0.0f32; h];
    let mut wtgt_col = vec![0.0f32; h];
    let mut wq_col = vec![0.0f32; h];
    let mut nib_even = vec![0u8; h];

    let mut bw0 = vec![0.0f32; k];
    let mut mu = vec![0.0f32; k];
    let mut best_mu = vec![0.0f32; k];
    let mut alpha = vec![0.0f32; k];
    let mut r_prev = vec![0.0f32; k];
    let mut r_cur = vec![0.0f32; k];

    let mut total_res_sq = 0.0f64;
    let mut total_delta_sq = 0.0f64;

    for j in 0..cols {
        let j2 = j >> 1;
        let is_high = (j & 1) != 0;
        let sj = j >> 5;

        let mut w0_norm_sq = 0.0f64;
        for i in 0..h {
            let sv = e8m0_to_f32(scale[i * sc_cols + sj]);
            let byte = w_packed[i * cols_half + j2];
            let nib = if is_high { (byte >> 4) & 0x0F } else { byte & 0x0F };
            let v = FP4_NIBBLE_LUT[nib as usize] * sv;
            w0_col[i] = v;
            s_col[i] = sv;
            inv_s_col[i] = 1.0 / sv.max(1e-30);
            w0_norm_sq += (v as f64) * (v as f64);
        }

        for d in 0..k {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * (w0_col[i] as f64);
            }
            bw0[d] = (acc as f32) * strength[d];
            total_delta_sq += (bw0[d] as f64) * (bw0[d] as f64);
        }

        let mut wt_norm_sq = 0.0f64;
        for i in 0..h {
            let mut sub = 0.0f32;
            for d in 0..k {
                sub += b_mat[d * h + i] * bw0[d];
            }
            let v = w0_col[i] - sub;
            wtgt_col[i] = v;
            wt_norm_sq += (v as f64) * (v as f64);
        }
        if norm_preserve {
            let ratio = (w0_norm_sq.sqrt() / wt_norm_sq.sqrt().max(1e-12)) as f32;
            for i in 0..h {
                wtgt_col[i] *= ratio;
            }
        }

        mu.fill(0.0);
        best_mu.fill(0.0);
        alpha.fill(1.5);
        r_prev.fill(0.0);
        let mut best_err = f32::INFINITY;

        for it in 0..iters {
            for i in 0..h {
                let mut shift = 0.0f32;
                for d in 0..k {
                    shift += b_mat[d * h + i] * mu[d];
                }
                let ix = fp4_bucketize((wtgt_col[i] - shift) * inv_s_col[i]);
                wq_col[i] = FP4_SORTED_VALS[ix] * s_col[i];
            }
            let mut err_sq = 0.0f32;
            for d in 0..k {
                let brow = &b_mat[d * h..(d + 1) * h];
                let mut acc = 0.0f64;
                for i in 0..h {
                    acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
                }
                let rv = acc as f32;
                r_cur[d] = rv;
                err_sq += rv * rv;
            }
            let ce = err_sq.sqrt();
            if ce < best_err {
                best_err = ce;
                best_mu.copy_from_slice(&mu);
            }
            if it > 0 {
                for d in 0..k {
                    if r_cur[d] * r_prev[d] < 0.0 {
                        alpha[d] *= 0.55;
                    } else {
                        alpha[d] = (alpha[d] * 1.15).min(4.0);
                    }
                }
            }
            for d in 0..k {
                mu[d] += alpha[d] * r_cur[d];
                r_prev[d] = r_cur[d];
            }
        }

        if !is_high {
            for i in 0..h {
                let mut shift = 0.0f32;
                for d in 0..k {
                    shift += b_mat[d * h + i] * best_mu[d];
                }
                let ix = fp4_bucketize((wtgt_col[i] - shift) * inv_s_col[i]);
                nib_even[i] = FP4_SORTED_CODES[ix];
                wq_col[i] = FP4_SORTED_VALS[ix] * s_col[i];
            }
        } else {
            for i in 0..h {
                let mut shift = 0.0f32;
                for d in 0..k {
                    shift += b_mat[d * h + i] * best_mu[d];
                }
                let ix = fp4_bucketize((wtgt_col[i] - shift) * inv_s_col[i]);
                let hi_nib = FP4_SORTED_CODES[ix];
                w_packed[i * cols_half + j2] = nib_even[i] | (hi_nib << 4);
                wq_col[i] = FP4_SORTED_VALS[ix] * s_col[i];
            }
        }

        for d in 0..k {
            let brow = &b_mat[d * h..(d + 1) * h];
            let mut acc = 0.0f64;
            for i in 0..h {
                acc += (brow[i] as f64) * ((wq_col[i] - wtgt_col[i]) as f64);
            }
            total_res_sq += acc * acc;
        }
    }

    total_res_sq.sqrt() / total_delta_sq.sqrt().max(1e-12)
}

struct LayerSpec {
    b_mat: Vec<f32>,
    k: usize,
    s_attn: Vec<f32>,
    s_shared: Vec<f32>,
    s_routed: Vec<f32>,
    experts: HashSet<usize>,
}

enum TaskKind {
    Attn(usize),
    Shared(usize),
    Routed(usize, usize),
    Gbias(usize),
}

struct BakeTask {
    tensor_name: String,
    shard_name: String,
    kind: TaskKind,
}

struct BakedTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn max_val(v: &[f32]) -> f32 {
    v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <orig_model_dir> <unbound_v2.safetensors> <out_compact_overlay.safetensors>", args[0]);
        std::process::exit(1);
    }
    let orig_dir = PathBuf::from(&args[1]);
    let kit_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let t0 = Instant::now();

    let kit = SafetensorsFile::open(&kit_path)?;
    let mut layer_specs: HashMap<usize, LayerSpec> = HashMap::new();
    let mut wob_deltas: HashMap<usize, (Vec<f32>, Vec<f32>, usize)> = HashMap::new();
    let mut sh_deltas: HashMap<usize, (Vec<f32>, Vec<f32>, usize)> = HashMap::new();
    let mut gbias_deltas: HashMap<usize, Vec<f32>> = HashMap::new();

    for key in kit.metas.keys() {
        if let Some(rest) = key.strip_prefix('L') {
            if let Some(li_str) = rest.strip_suffix(".B") {
                let li: usize = li_str.parse()?;
                let (b_mat, b_shape) = kit.read_f32(key)?;
                let k = b_shape[0];
                let (s_attn, _) = kit.read_f32(&format!("L{}.s_attn", li))?;
                let (s_shared, _) = kit.read_f32(&format!("L{}.s_shared", li))?;
                let (s_routed, _) = kit.read_f32(&format!("L{}.s_routed", li))?;
                let exps: HashSet<usize> = if kit.metas.contains_key(&format!("L{}.experts", li)) {
                    kit.read_i32(&format!("L{}.experts", li))?.into_iter().map(|x| x as usize).collect()
                } else {
                    HashSet::new()
                };
                layer_specs.insert(li, LayerSpec { b_mat, k, s_attn, s_shared, s_routed, experts: exps });
            } else if let Some(li_str) = rest.strip_suffix(".wob_U") {
                let li: usize = li_str.parse()?;
                let (u, us) = kit.read_f32(key)?;
                let (v, _) = kit.read_f32(&format!("L{}.wob_V", li))?;
                wob_deltas.insert(li, (u, v, us[1]));
            } else if let Some(li_str) = rest.strip_suffix(".sh_U") {
                let li: usize = li_str.parse()?;
                let (u, us) = kit.read_f32(key)?;
                let (v, _) = kit.read_f32(&format!("L{}.sh_V", li))?;
                sh_deltas.insert(li, (u, v, us[1]));
            } else if let Some(li_str) = rest.strip_suffix(".gate_bias_delta") {
                let li: usize = li_str.parse()?;
                let (db, _) = kit.read_f32(key)?;
                gbias_deltas.insert(li, db);
            }
        }
    }

    let idx_str = fs::read_to_string(orig_dir.join("model.safetensors.index.json"))?;
    let idx: IndexJson = serde_json::from_str(&idx_str)?;

    let mut tasks: Vec<BakeTask> = Vec::new();
    let mut needed_shards: HashSet<String> = HashSet::new();
    let (mut n_attn, mut n_shared, mut n_routed, mut n_gbias) = (0usize, 0usize, 0usize, 0usize);

    let mut sorted_keys: Vec<String> = idx.weight_map.keys().cloned().collect();
    sorted_keys.sort();
    for k in sorted_keys {
        let sh = idx.weight_map[&k].clone();
        let nk = k.strip_prefix("model.").unwrap_or(&k);
        if let Some(rest) = nk.strip_prefix("layers.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if let Ok(li) = parts[0].parse::<usize>() {
                if parts.len() == 4 && parts[1] == "attn" && parts[2] == "wo_b" && parts[3] == "weight" {
                    let has_s1 = layer_specs.get(&li).map(|s| max_val(&s.s_attn) > 0.0).unwrap_or(false);
                    if has_s1 || wob_deltas.contains_key(&li) {
                        needed_shards.insert(sh.clone());
                        tasks.push(BakeTask { tensor_name: k, shard_name: sh, kind: TaskKind::Attn(li) });
                        n_attn += 1;
                    }
                } else if parts.len() == 5 && parts[1] == "ffn" && parts[2] == "shared_experts" && parts[3] == "w2" && parts[4] == "weight" {
                    let has_s1 = layer_specs.get(&li).map(|s| max_val(&s.s_shared) > 0.0).unwrap_or(false);
                    if has_s1 || sh_deltas.contains_key(&li) {
                        needed_shards.insert(sh.clone());
                        tasks.push(BakeTask { tensor_name: k, shard_name: sh, kind: TaskKind::Shared(li) });
                        n_shared += 1;
                    }
                } else if parts.len() == 6 && parts[1] == "ffn" && parts[2] == "experts" && parts[4] == "w2" && parts[5] == "weight" {
                    if let Ok(ei) = parts[3].parse::<usize>() {
                        let hit = layer_specs.get(&li).map(|s| s.experts.contains(&ei) && max_val(&s.s_routed) > 0.0).unwrap_or(false);
                        if hit {
                            needed_shards.insert(sh.clone());
                            tasks.push(BakeTask { tensor_name: k, shard_name: sh, kind: TaskKind::Routed(li, ei) });
                            n_routed += 1;
                        }
                    }
                } else if parts.len() == 3 && parts[1] == "ffn" && parts[2] == "gate" {
                    // unused
                } else if parts.len() == 4 && parts[1] == "ffn" && parts[2] == "gate" && (parts[3] == "bias" || parts[3] == "e_score_correction_bias") {
                    if gbias_deltas.contains_key(&li) {
                        needed_shards.insert(sh.clone());
                        tasks.push(BakeTask { tensor_name: k, shard_name: sh, kind: TaskKind::Gbias(li) });
                        n_gbias += 1;
                    }
                }
            }
        }
    }

    eprintln!(
        "[bake_unbound_overlay] Plan: {} total tensors (attn={}, shared={}, routed_fp4={}, gate_bias={}) across {} shards",
        tasks.len(), n_attn, n_shared, n_routed, n_gbias, needed_shards.len()
    );

    let mut shard_map: HashMap<String, SafetensorsFile> = HashMap::new();
    for sh in &needed_shards {
        shard_map.insert(sh.clone(), SafetensorsFile::open(&orig_dir.join(sh))?);
    }

    let fp8 = Fp8Tables::new();
    let num_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16).min(48);
    eprintln!("[bake_unbound_overlay] Baking with {} CPU threads (L1-cached column-wise Dual-RTN v2)...", num_threads);

    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let results: Arc<Mutex<Vec<BakedTensor>>> = Arc::new(Mutex::new(Vec::with_capacity(tasks.len())));
    let max_undone: Arc<Mutex<[f64; 4]>> = Arc::new(Mutex::new([0.0; 4])); // attn, shared, routed, delta

    let total_tasks = tasks.len();
    std::thread::scope(|scope| {
        for _ in 0..num_threads {
            let next_idx = Arc::clone(&next_idx);
            let done_cnt = Arc::clone(&done_cnt);
            let results = Arc::clone(&results);
            let max_undone = Arc::clone(&max_undone);
            let tasks_ref = &tasks;
            let shard_map_ref = &shard_map;
            let specs_ref = &layer_specs;
            let wob_ref = &wob_deltas;
            let sh_ref = &sh_deltas;
            let gb_ref = &gbias_deltas;
            let fp8_ref = &fp8;

            scope.spawn(move || {
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= total_tasks {
                        break;
                    }
                    let task = &tasks_ref[i];
                    let sf = &shard_map_ref[&task.shard_name];
                    let (raw_w, tm) = sf.bytes(&task.tensor_name).unwrap();
                    let mut out_bytes = raw_w.to_vec();

                    match task.kind {
                        TaskKind::Gbias(li) => {
                            let db = &gb_ref[&li];
                            assert_eq!(tm.dtype, "F32");
                            for (c, &d) in out_bytes.chunks_exact_mut(4).zip(db.iter()) {
                                let v = f32::from_le_bytes(c.try_into().unwrap()) + d;
                                c.copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        TaskKind::Attn(li) => {
                            let s_key = task.tensor_name.replace(".weight", ".scale");
                            let (raw_s, stm) = sf.bytes(&s_key).unwrap();
                            let (h, cols) = (tm.shape[0], tm.shape[1]);
                            let (sr, sc) = (stm.shape[0], stm.shape[1]);
                            if let Some(sp) = specs_ref.get(&li) {
                                if max_val(&sp.s_attn) > 0.0 {
                                    let u = dual_rtn_fp8_inplace(
                                        &mut out_bytes, raw_s, h, cols, sr, sc,
                                        &sp.b_mat, sp.k, &sp.s_attn, 24, true, fp8_ref,
                                    );
                                    let mut mu = max_undone.lock().unwrap();
                                    if u > mu[0] { mu[0] = u; }
                                }
                            }
                            if let Some((u_m, v_m, r)) = wob_ref.get(&li) {
                                let u = dual_rtn_delta_fp8_inplace(
                                    &mut out_bytes, raw_s, h, cols, sr, sc,
                                    u_m, v_m, *r, 1.0, 16, fp8_ref,
                                );
                                let mut mu = max_undone.lock().unwrap();
                                if u > mu[3] { mu[3] = u; }
                            }
                        }
                        TaskKind::Shared(li) => {
                            let s_key = task.tensor_name.replace(".weight", ".scale");
                            let (raw_s, stm) = sf.bytes(&s_key).unwrap();
                            let (h, cols) = (tm.shape[0], tm.shape[1]);
                            let (sr, sc) = (stm.shape[0], stm.shape[1]);
                            if let Some(sp) = specs_ref.get(&li) {
                                if max_val(&sp.s_shared) > 0.0 {
                                    let u = dual_rtn_fp8_inplace(
                                        &mut out_bytes, raw_s, h, cols, sr, sc,
                                        &sp.b_mat, sp.k, &sp.s_shared, 24, true, fp8_ref,
                                    );
                                    let mut mu = max_undone.lock().unwrap();
                                    if u > mu[1] { mu[1] = u; }
                                }
                            }
                            if let Some((u_m, v_m, r)) = sh_ref.get(&li) {
                                let u = dual_rtn_delta_fp8_inplace(
                                    &mut out_bytes, raw_s, h, cols, sr, sc,
                                    u_m, v_m, *r, 1.0, 16, fp8_ref,
                                );
                                let mut mu = max_undone.lock().unwrap();
                                if u > mu[3] { mu[3] = u; }
                            }
                        }
                        TaskKind::Routed(li, _ei) => {
                            let s_key = task.tensor_name.replace(".weight", ".scale");
                            let (raw_s, stm) = sf.bytes(&s_key).unwrap();
                            let (h, cols_half) = (tm.shape[0], tm.shape[1]);
                            let sc_cols = stm.shape[1];
                            let sp = &specs_ref[&li];
                            let u = dual_rtn_fp4_inplace(
                                &mut out_bytes, raw_s, h, cols_half, sc_cols,
                                &sp.b_mat, sp.k, &sp.s_routed, 32, true,
                            );
                            let mut mu = max_undone.lock().unwrap();
                            if u > mu[2] { mu[2] = u; }
                        }
                    }

                    results.lock().unwrap().push(BakedTensor {
                        name: task.tensor_name.clone(),
                        dtype: tm.dtype.clone(),
                        shape: tm.shape.clone(),
                        data: out_bytes,
                    });
                    let d = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if d % 200 == 0 || d == total_tasks {
                        eprintln!("  progress: {}/{} tensors ({:.1}s)", d, total_tasks, t0.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });

    let mut baked = Arc::try_unwrap(results).ok().unwrap().into_inner().unwrap();
    baked.sort_by(|a, b| a.name.cmp(&b.name));

    // Write standard safetensors file (8-byte header len + JSON header + contiguous aligned tensor bytes)
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut hdr_map: BTreeMap<String, Value> = BTreeMap::new();
    let mut meta_obj = Map::new();
    meta_obj.insert("format".into(), json!("pt"));
    meta_obj.insert("source".into(), json!("nokeepai/DeepSeek-V4.1-Flash-1214-Unbound (v2)"));
    meta_obj.insert("baker".into(), json!("MoNaiZi pure-Rust Dual-RTN v2"));
    hdr_map.insert("__metadata__".into(), Value::Object(meta_obj));

    let mut offset = 0usize;
    for bt in &baked {
        let end = offset + bt.data.len();
        hdr_map.insert(
            bt.name.clone(),
            json!({
                "dtype": bt.dtype,
                "shape": bt.shape,
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&hdr_map)?;
    // Pad JSON header with spaces to 8-byte alignment
    while (hdr_bytes.len() % 8) != 0 {
        hdr_bytes.push(b' ');
    }

    let tmp_out = out_path.with_extension("safetensors.tmp");
    {
        let f = File::create(&tmp_out)?;
        let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for bt in &baked {
            w.write_all(&bt.data)?;
        }
        w.flush()?;
    }
    fs::rename(&tmp_out, &out_path)?;

    let mu = *max_undone.lock().unwrap();
    let total_gb = (8 + hdr_bytes.len() + offset) as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[bake_unbound_overlay] DONE in {:.2}s! Wrote {} tensors ({:.2} GiB) -> {}",
        t0.elapsed().as_secs_f64(),
        baked.len(),
        total_gb,
        out_path.display()
    );
    eprintln!(
        "[bake_unbound_overlay] max_undone: attn={:.5}, shared={:.5}, routed_fp4={:.5}, delta_fp8={:.5}",
        mu[0], mu[1], mu[2], mu[3]
    );
    Ok(())
}
