use crate::ffi::{cudaFreeHost, cudaHostAlloc, MzVisionHostWeights};
use crate::loader::SafetensorsStore;
use anyhow::{bail, Context, Result};
use base64::Engine as _;
use image::imageops::FilterType;
use image::{ImageReader, Limits};
use libc::c_void;
use rayon::prelude::*;
use std::io::Cursor;
use std::net::{IpAddr, ToSocketAddrs};
use std::process::Command;

pub const IMAGE_TOKEN_ID: i32 = 129264;
pub const ENGRAM_PAD_ID: i32 = 2;

const CUDA_HOST_ALLOC_PORTABLE: libc::c_uint = 1;
const MAX_RAW_IMAGE_BYTES: usize = 25 * 1024 * 1024; // 25 MiB compressed input cap
const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_DECODE_ALLOC_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB decompression-bomb cap

/// All 266 `deepseek_v41_vision` + `aligner` + `image_start/newline/end` BF16 weights
/// stored contiguously in page-locked (pinned) Host RAM (~925.58 MiB):
///   0.00 MiB persistent GPU VRAM!
///   Full ~25 GB/s PCIe Gen4 async DMA (4-6x faster than pageable bounce copies!)
pub struct VisionHostWeights {
    arena_ptr: *mut u8,
    arena_pinned: bool,
    _fallback_vec: Vec<u8>,
    pub ffi: MzVisionHostWeights,
}

unsafe impl Send for VisionHostWeights {}
unsafe impl Sync for VisionHostWeights {}

impl Drop for VisionHostWeights {
    fn drop(&mut self) {
        if self.arena_pinned && !self.arena_ptr.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.arena_ptr as *mut c_void);
            }
            self.arena_ptr = std::ptr::null_mut();
        }
    }
}

impl VisionHostWeights {
    pub fn load(store: &SafetensorsStore) -> Result<Option<Self>> {
        if !store.has("vision.patch_embed.proj.weight") || !store.has("aligner.w1.weight") {
            return Ok(None);
        }
        let mut names: Vec<String> = Vec::with_capacity(266);
        names.push("vision.patch_embed.proj.weight".into());
        names.push("vision.patch_embed.proj.bias".into());
        for l in 0..32 {
            names.push(format!("vision.blocks.{}.norm1.weight", l));
            names.push(format!("vision.blocks.{}.attn.wqkv.weight", l));
            names.push(format!("vision.blocks.{}.attn.wqkv.bias", l));
            names.push(format!("vision.blocks.{}.attn.wo.weight", l));
            names.push(format!("vision.blocks.{}.attn.wo.bias", l));
            names.push(format!("vision.blocks.{}.norm2.weight", l));
            names.push(format!("vision.blocks.{}.mlp.w1.weight", l));
            names.push(format!("vision.blocks.{}.mlp.w2.weight", l));
        }
        names.push("vision.norm.weight".into());
        names.push("aligner.w1.weight".into());
        names.push("aligner.w1.bias".into());
        names.push("aligner.w2.weight".into());
        names.push("aligner.w2.bias".into());
        names.push("image_start".into());
        names.push("image_newline".into());
        names.push("image_end".into());

        let mut total_bytes = 0usize;
        let mut slices: Vec<&[u8]> = Vec::with_capacity(names.len());
        for n in &names {
            let (b, _) = store.get_bytes(n)?;
            total_bytes += (b.len() + 255) & !255;
            slices.push(b);
        }

        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { cudaHostAlloc(&mut raw_ptr, total_bytes, CUDA_HOST_ALLOC_PORTABLE) };
        let (arena_ptr, arena_pinned, fallback_vec) = if rc == 0 && !raw_ptr.is_null() {
            (raw_ptr as *mut u8, true, Vec::new())
        } else {
            let mut v = vec![0u8; total_bytes];
            let p = v.as_mut_ptr();
            (p, false, v)
        };

        let mut ptrs: Vec<*const c_void> = Vec::with_capacity(names.len());
        let mut off = 0usize;
        for b in slices {
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), arena_ptr.add(off), b.len());
                ptrs.push(arena_ptr.add(off) as *const c_void);
            }
            off += (b.len() + 255) & !255;
        }

        let mut idx = 0usize;
        let mut next = || {
            let p = ptrs[idx];
            idx += 1;
            p
        };
        let patch_proj_w = next();
        let patch_proj_b = next();
        let mut norm1_w = [std::ptr::null(); 32];
        let mut wqkv_w = [std::ptr::null(); 32];
        let mut wqkv_b = [std::ptr::null(); 32];
        let mut wo_w = [std::ptr::null(); 32];
        let mut wo_b = [std::ptr::null(); 32];
        let mut norm2_w = [std::ptr::null(); 32];
        let mut mlp_w1 = [std::ptr::null(); 32];
        let mut mlp_w2 = [std::ptr::null(); 32];
        for l in 0..32 {
            norm1_w[l] = next();
            wqkv_w[l] = next();
            wqkv_b[l] = next();
            wo_w[l] = next();
            wo_b[l] = next();
            norm2_w[l] = next();
            mlp_w1[l] = next();
            mlp_w2[l] = next();
        }
        let final_norm_w = next();
        let aligner_w1_w = next();
        let aligner_w1_b = next();
        let aligner_w2_w = next();
        let aligner_w2_b = next();
        let image_start = next();
        let image_newline = next();
        let image_end = next();

        eprintln!(
            "[Vision] Loaded 32-layer deepseek_v41_vision + 3x3 Aligner ({:.2} MiB in {} Host RAM, 0.00 MiB GPU VRAM!)",
            total_bytes as f64 / (1024.0 * 1024.0),
            if arena_pinned { "Pinned DMA" } else { "Pageable" }
        );
        Ok(Some(Self {
            arena_ptr,
            arena_pinned,
            _fallback_vec: fallback_vec,
            ffi: MzVisionHostWeights {
                patch_proj_w,
                patch_proj_b,
                norm1_w,
                wqkv_w,
                wqkv_b,
                wo_w,
                wo_b,
                norm2_w,
                mlp_w1,
                mlp_w2,
                final_norm_w,
                aligner_w1_w,
                aligner_w1_b,
                aligner_w2_w,
                aligner_w2_b,
                image_start,
                image_newline,
                image_end,
            },
        }))
    }
}

pub struct PreprocessedImage {
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_tokens: usize,
    pub patches_bf16: Vec<u16>,
}

fn build_u8_to_bf16_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    for x in 0..256usize {
        let v: f32 = ((x as f32) / 255.0 - 0.5) * 2.0;
        let bits = v.to_bits();
        let rne = (bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16;
        lut[x] = rne as u16;
    }
    lut
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xC0) == 64) // CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg[0] & 0xFE00) == 0xFC00 // ULA fc00::/7
                || (seg[0] & 0xFFC0) == 0xFE80 // link-local fe80::/10
                || (seg[0] & 0xFFC0) == 0xFEC0 // deprecated site-local fec0::/10
                || v6.to_ipv4_mapped().map(|v4| is_disallowed_ip(IpAddr::V4(v4))).unwrap_or(false)
                || v6.to_ipv4().map(|v4| is_disallowed_ip(IpAddr::V4(v4))).unwrap_or(false)
        }
    }
}

/// Fail-closed SSRF guard for remote `http(s)://` image URLs.
/// Returns `Some((host, port, ip))` for domain names so `curl --resolve` pins the exact validated IP
/// (eliminating DNS-rebinding TOCTOU), or `None` when the URL already uses a literal IP.
pub fn validate_remote_image_url(url: &str) -> Result<Option<(String, u16, IpAddr)>> {
    let (is_https, rest) = if url.len() >= 8 && url[..8].eq_ignore_ascii_case("https://") {
        (true, &url[8..])
    } else if url.len() >= 7 && url[..7].eq_ignore_ascii_case("http://") {
        (false, &url[7..])
    } else {
        bail!("Unsupported image URL scheme (only http:// and https:// allowed)");
    };
    let default_port = if is_https { 443u16 } else { 80u16 };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        bail!("Invalid or credentialed image URL authority");
    }
    let (host, port) = if let Some(h) = authority.strip_prefix('[') {
        let (ip_str, after) = h
            .split_once(']')
            .ok_or_else(|| anyhow::anyhow!("Malformed IPv6 host in image URL"))?;
        let port = if after.is_empty() {
            default_port
        } else if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>().context("Invalid IPv6 port in image URL")?
        } else {
            bail!("Malformed trailing characters after IPv6 host in image URL");
        };
        (ip_str, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p.parse::<u16>().context("Invalid port in image URL")?;
        (h, port)
    } else {
        (authority, default_port)
    };
    let h_low = host.to_ascii_lowercase();
    if h_low.is_empty()
        || h_low == "localhost"
        || h_low.ends_with(".localhost")
        || h_low.ends_with(".local")
        || h_low.ends_with(".internal")
    {
        bail!("Blocked private/local image URL host '{}'", host);
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_disallowed_ip(ip) {
            bail!("Blocked private/loopback/metadata IP '{}'", ip);
        }
        return Ok(None);
    }
    let addrs = (host, port)
        .to_socket_addrs()
        .with_context(|| format!("Failed to resolve image URL host '{}'", host))?;
    let mut first_ip: Option<IpAddr> = None;
    for sa in addrs {
        if is_disallowed_ip(sa.ip()) {
            bail!("Image URL host '{}' resolved to disallowed IP {}", host, sa.ip());
        }
        if first_ip.is_none() {
            first_ip = Some(sa.ip());
        }
    }
    let ip = first_ip.ok_or_else(|| anyhow::anyhow!("Image URL host '{}' resolved to no addresses", host))?;
    Ok(Some((host.to_string(), port, ip)))
}

fn decode_base64_capped(b64: &str, label: &str) -> Result<Vec<u8>> {
    if b64.len() > (MAX_RAW_IMAGE_BYTES * 4) / 3 + 1024 {
        bail!("Base64 image exceeds {} MiB limit", MAX_RAW_IMAGE_BYTES / (1024 * 1024));
    }
    let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    let raw = base64::engine::general_purpose::STANDARD
        .decode(cleaned)
        .with_context(|| format!("Failed to base64-decode {}", label))?;
    if raw.len() > MAX_RAW_IMAGE_BYTES {
        bail!("Decoded image exceeds {} MiB limit", MAX_RAW_IMAGE_BYTES / (1024 * 1024));
    }
    Ok(raw)
}

fn decode_image_bytes(url_or_b64: &str) -> Result<Vec<u8>> {
    let s = url_or_b64.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let (_, b64_part) = rest
            .split_once(',')
            .ok_or_else(|| anyhow::anyhow!("Malformed data: image URL"))?;
        return decode_base64_capped(b64_part, "data: image URL");
    }
    if (s.len() >= 7 && s[..7].eq_ignore_ascii_case("http://"))
        || (s.len() >= 8 && s[..8].eq_ignore_ascii_case("https://"))
    {
        let pinned = validate_remote_image_url(s)?;
        let max_sz = MAX_RAW_IMAGE_BYTES.to_string();
        let mut cmd = Command::new("curl");
        // Disable HTTP redirects (--max-redirs 0) and pin resolved IP (--resolve) to block SSRF & DNS rebinding.
        cmd.args([
            "-fsS",
            "--proto",
            "=http,https",
            "--max-redirs",
            "0",
            "--max-filesize",
            &max_sz,
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
        ]);
        if let Some((host, port, ip)) = pinned {
            let ip_str = match ip {
                IpAddr::V4(v4) => v4.to_string(),
                IpAddr::V6(v6) => format!("[{}]", v6),
            };
            cmd.args(["--resolve", &format!("{}:{}:{}", host, port, ip_str)]);
        }
        cmd.args(["--", s]);
        let out = cmd.output().context("Failed to invoke curl for image URL")?;
        if !out.status.success() {
            bail!(
                "Image URL fetch failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        if out.stdout.len() > MAX_RAW_IMAGE_BYTES {
            bail!("Downloaded image exceeds {} MiB limit", MAX_RAW_IMAGE_BYTES / (1024 * 1024));
        }
        return Ok(out.stdout);
    }
    if s.contains("://") {
        bail!("Unsupported image URL scheme");
    }
    decode_base64_capped(s, "image payload")
}

/// Pure-Rust DeepSeek-V4.1-Flash vision preprocessing (zero Python):
///   SSRF + DNS-rebinding protection, 25 MiB payload cap, 16K/512 MiB decompression-bomb cap
///   Exact `plan_image_grid` (min_pixels=295936, patch_size=14, downsample_ratio=3, max_image_tokens=1024)
///   Exact Bicubic (CatmullRom) aspect-preserving center pad with gray (127, 127, 127)
///   Precomputed 256-entry u8->BF16 LUT + Rayon parallel patchify [n_vit_h, n_vit_w, 3, 14, 14]
pub fn preprocess_image_to_patches(url_or_b64: &str) -> Result<PreprocessedImage> {
    let raw = decode_image_bytes(url_or_b64)?;
    let mut reader = ImageReader::new(Cursor::new(&raw))
        .with_guessed_format()
        .context("Failed to identify image format")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let dyn_img = reader.decode().context("Failed to decode image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let orig_w = rgb.width() as usize;
    let orig_h = rgb.height() as usize;
    if orig_w == 0 || orig_h == 0 {
        bail!("Empty image dimensions {}x{}", orig_w, orig_h);
    }

    let p: usize = 14;
    let r: usize = 3;
    let max_tok: usize = 1024;
    let min_pix: usize = 295_936;

    let mut w = orig_w;
    let mut h = orig_h;
    if w * h < min_pix {
        let ratio = (min_pix as f64 / (w * h) as f64).sqrt();
        w = ((w as f64) * ratio) as usize;
        h = ((h as f64) * ratio) as usize;
    }
    let mut bw = ((w + p - 1) / p) * p;
    let mut bh = ((h + p - 1) / p) * p;

    let llm_grid = |hh: usize, ww: usize| -> (usize, usize) {
        (((hh / p) + r - 1) / r, ((ww / p) + r - 1) / r)
    };
    let (mut nh, mut nw) = llm_grid(bh, bw);
    if nh * (nw + 1) + 2 > max_tok {
        let aspect = (h as f64) / (w.max(1) as f64);
        let max_w_f = (((max_tok - 2) as f64) / aspect + 0.25).sqrt() - 0.5;
        let max_h_f = max_w_f * aspect;
        let cell = p * r;
        if max_w_f < 1.0 {
            bh = ((max_tok - 2) / 2) * cell;
            bw = cell;
        } else if max_h_f < 1.0 {
            bh = cell;
            bw = (max_tok - 3) * cell;
        } else {
            let beta = ((max_w_f.floor() * cell as f64) / (w.max(1) as f64))
                .min((max_h_f.floor() * cell as f64) / (h.max(1) as f64));
            bh = (((h as f64 * beta) / p as f64).floor() as usize * p).max(p);
            bw = (((w as f64 * beta) / p as f64).floor() as usize * p).max(p);
        }
        let g = llm_grid(bh, bw);
        nh = g.0;
        nw = g.1;
    }

    let scale = (bw as f64 / orig_w as f64).min(bh as f64 / orig_h as f64);
    let new_w = ((orig_w as f64 * scale).round() as usize).clamp(1, bw);
    let new_h = ((orig_h as f64 * scale).round() as usize).clamp(1, bh);
    let resized = if new_w == orig_w && new_h == orig_h {
        rgb
    } else {
        image::imageops::resize(&rgb, new_w as u32, new_h as u32, FilterType::CatmullRom)
    };

    let mut canvas = vec![127u8; bw * bh * 3];
    let x_off = (bw - new_w) / 2;
    let y_off = (bh - new_h) / 2;
    let src_raw = resized.as_raw();
    let row_copy_bytes = new_w * 3;
    for y in 0..new_h {
        let src_start = y * row_copy_bytes;
        let dst_start = ((y + y_off) * bw + x_off) * 3;
        canvas[dst_start..dst_start + row_copy_bytes]
            .copy_from_slice(&src_raw[src_start..src_start + row_copy_bytes]);
    }

    let n_vit_h = bh / p;
    let n_vit_w = bw / p;
    let lut = build_u8_to_bf16_lut();
    let mut patches_bf16 = vec![0u16; n_vit_h * n_vit_w * 588];
    let row_patches = n_vit_w * 588;

    patches_bf16
        .par_chunks_exact_mut(row_patches)
        .enumerate()
        .for_each(|(vh, out_row)| {
            for vw in 0..n_vit_w {
                let mut pos = vw * 588;
                for c in 0..3usize {
                    for ph in 0..p {
                        let base = ((vh * p + ph) * bw + vw * p) * 3 + c;
                        for pw in 0..p {
                            out_row[pos] = lut[canvas[base + pw * 3] as usize];
                            pos += 1;
                        }
                    }
                }
            }
        });

    let n_llm_tokens = nh * (nw + 1) + 2;
    Ok(PreprocessedImage {
        n_vit_h,
        n_vit_w,
        n_llm_tokens,
        patches_bf16,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssrf_url_guard() {
        assert!(validate_remote_image_url("http://127.0.0.1:8100/health").is_err());
        assert!(validate_remote_image_url("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(validate_remote_image_url("http://192.168.1.10/a.png").is_err());
        assert!(validate_remote_image_url("http://10.0.0.1/a.png").is_err());
        assert!(validate_remote_image_url("http://[::1]:8100/a.png").is_err());
        assert!(validate_remote_image_url("http://[::127.0.0.1]/a.png").is_err());
        assert!(validate_remote_image_url("http://[8.8.8.8]evil/a.png").is_err());
        assert!(validate_remote_image_url("http://[2001:db8::1]:notaport/a.png").is_err());
        assert!(validate_remote_image_url("http://localhost/a.png").is_err());
        assert!(validate_remote_image_url("file:///etc/passwd").is_err());
        assert!(validate_remote_image_url("http://user:pass@1.1.1.1/a.png").is_err());
        assert!(validate_remote_image_url("https://8.8.8.8/img.png").is_ok());
        assert!(validate_remote_image_url("HTTPS://8.8.8.8/img.png").is_ok());
    }

    #[test]
    fn test_u8_to_bf16_lut_bounds() {
        let lut = build_u8_to_bf16_lut();
        let f = |u: u16| f32::from_bits((u as u32) << 16);
        assert!((f(lut[0]) + 1.0).abs() < 1e-6);
        assert!((f(lut[255]) - 1.0).abs() < 1e-6);
        assert!(f(lut[127]).abs() < 0.02);
    }

    #[test]
    fn test_preprocess_solid_png() {
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 0]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let prep = preprocess_image_to_patches(&format!("data:image/png;base64,{}", b64)).unwrap();
        assert!(prep.n_vit_h > 0 && prep.n_vit_w > 0);
        assert_eq!(prep.patches_bf16.len(), prep.n_vit_h * prep.n_vit_w * 588);
        assert!(prep.n_llm_tokens > 2 && prep.n_llm_tokens <= 1024);
    }
}
