use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda_dir = PathBuf::from("cuda");

    println!("cargo:rerun-if-changed=cuda/monaizi_ops.h");
    println!("cargo:rerun-if-changed=cuda/monaizi_quant_dequant.cuh");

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
        let status = Command::new("/usr/local/cuda/bin/nvcc")
            .args([
                "-O3",
                "-std=c++17",
                "-arch=sm_80",
                "--fmad=true",
                "-ccbin", "g++-14",
                "-D__GLIBC_USE_IEC_60559_FUNCS_EXT_C23=0",
                "-Xcompiler", "-fPIC,-O3",
                "-I", "cuda",
                "-I", "/usr/local/cuda/include",
                "-c",
            ])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {}", cu);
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

    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
