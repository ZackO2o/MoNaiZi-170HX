use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_cuda_home() -> PathBuf {
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.join("bin/nvcc").exists() {
                    return p;
                }
            }
        }
    }
    for candidate in ["/usr/local/cuda", "/usr/local/cuda-12.8", "/usr/local/cuda-12.6"] {
        let p = PathBuf::from(candidate);
        if p.join("bin/nvcc").exists() {
            return p;
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn command_exists(bin: &str) -> bool {
    Command::new(bin)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn detect_ccbin() -> String {
    if let Ok(val) = env::var("NVCC_CCBIN") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    // Prefer g++-14 (upstream 170HX default) when present, then fall back to system g++ / g++-13 / g++-12.
    for candidate in ["g++-14", "g++", "g++-13", "g++-12"] {
        if command_exists(candidate) {
            return candidate.to_string();
        }
    }
    "g++".to_string()
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda_dir = PathBuf::from("cuda");

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=MONAIZI_CUDA_ARCH");
    println!("cargo:rerun-if-changed=cuda/monaizi_ops.h");
    println!("cargo:rerun-if-changed=cuda/monaizi_quant_dequant.cuh");

    let cuda_home = detect_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    let cuda_inc = cuda_home.join("include");
    let ccbin = detect_ccbin();
    let arch = env::var("MONAIZI_CUDA_ARCH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "sm_80".to_string());
    let arch_flag = format!("-arch={}", arch);

    let cu_files = [
        "monaizi_mxfp4_sm80.cu",
        "monaizi_fp8_sm80.cu",
        "monaizi_norm_mhc_rope.cu",
        "monaizi_p2p.cu",
        "monaizi_csa2_attn.cu",
        "monaizi_dspark.cu",
        "monaizi_vision.cu",
        "monaizi_lora_sm80.cu",
    ];

    let mut obj_files = Vec::new();
    for cu in &cu_files {
        let src = cuda_dir.join(cu);
        assert!(src.exists(), "missing required CUDA source: {}", src.display());
        println!("cargo:rerun-if-changed={}", src.display());
        let obj = out_dir.join(cu.replace(".cu", ".o"));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                &arch_flag,
                "--fmad=true",
                "-ccbin",
                &ccbin,
                "-D__GLIBC_USE_IEC_60559_FUNCS_EXT_C23=0",
                "-Xcompiler",
                "-fPIC,-O3",
                "-I",
                "cuda",
            ])
            .arg("-I")
            .arg(&cuda_inc)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {}", nvcc.display(), e));
        assert!(status.success(), "nvcc failed compiling {} (ccbin={})", cu, ccbin);
        obj_files.push(obj);
    }

    if !obj_files.is_empty() {
        let lib = out_dir.join("libmonaizi_cuda.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib);
        for o in &obj_files {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to invoke ar");
        assert!(status.success(), "ar failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=monaizi_cuda");
    }

    let lib64 = cuda_home.join("lib64");
    if lib64.exists() {
        println!("cargo:rustc-link-search=native={}", lib64.display());
    }
    let targets_lib = cuda_home.join("targets/x86_64-linux/lib");
    if targets_lib.exists() {
        println!("cargo:rustc-link-search=native={}", targets_lib.display());
    }
    if Path::new("/usr/lib/x86_64-linux-gnu").exists() {
        println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
