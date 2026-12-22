use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

/// Structured 12-path fatal fault classification (inspired by NaiZi TP2 `FatalWatchdog`).
/// Any unrecoverable GPU/runtime fault records its fault counter and exits with code 2
/// so `systemd` (`Restart=on-failure`) auto-heals the process instead of leaving Axum
/// serving zombie HTTP 200 `/health` while GPU/scheduler threads are dead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
#[repr(usize)]
pub enum FatalFaultKind {
    CudaXidOrStickyError = 0,
    CudaIllegalAddress = 1,
    CudaOom = 2,
    CudaLaunchFailure = 3,
    CudaMisalignedAddress = 4,
    CublasFailure = 5,
    P2pFailure = 6,
    GraphCaptureFailure = 7,
    KvPoolExhausted = 8,
    EngramIoFailure = 9,
    WorkerThreadPanic = 10,
    SchedulerInvariantViolation = 11,
}

pub const NUM_FAULT_KINDS: usize = 12;

static FAULT_COUNTERS: [AtomicU64; NUM_FAULT_KINDS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

pub const FAULT_NAMES: [&str; NUM_FAULT_KINDS] = [
    "cuda_xid_or_sticky",
    "cuda_illegal_address",
    "cuda_oom",
    "cuda_launch_failure",
    "cuda_misaligned_address",
    "cublas_failure",
    "p2p_failure",
    "graph_capture_failure",
    "kv_pool_exhausted",
    "engram_io_failure",
    "worker_thread_panic",
    "scheduler_invariant_violation",
];

pub fn classify_cuda_error(code: i32, ctx: &str) -> FatalFaultKind {
    let ctx_l = ctx.to_ascii_lowercase();
    if ctx_l.contains("graph") {
        return FatalFaultKind::GraphCaptureFailure;
    }
    if ctx_l.contains("p2p") {
        return FatalFaultKind::P2pFailure;
    }
    if ctx_l.contains("cublas") {
        return FatalFaultKind::CublasFailure;
    }
    match code {
        2 => FatalFaultKind::CudaOom,
        700 => FatalFaultKind::CudaIllegalAddress,
        716 => FatalFaultKind::CudaMisalignedAddress,
        719 => FatalFaultKind::CudaLaunchFailure,
        _ => FatalFaultKind::CudaXidOrStickyError,
    }
}

pub fn record_fault(kind: FatalFaultKind) -> u64 {
    FAULT_COUNTERS[kind as usize].fetch_add(1, Ordering::Relaxed) + 1
}

pub fn total_faults() -> u64 {
    FAULT_COUNTERS.iter().map(|c| c.load(Ordering::Relaxed)).sum()
}

pub fn snapshot_json() -> Value {
    let mut map = serde_json::Map::with_capacity(NUM_FAULT_KINDS + 1);
    for (i, name) in FAULT_NAMES.iter().enumerate() {
        let v = FAULT_COUNTERS[i].load(Ordering::Relaxed);
        map.insert((*name).to_string(), json!(v));
    }
    map.insert("total".to_string(), json!(total_faults()));
    Value::Object(map)
}

/// Record a fatal CUDA/cuBLAS failure and terminate cleanly with exit code 2
/// so systemd auto-heals the engine instead of stranding live HTTP requests.
#[cfg(not(test))]
pub fn handle_fatal_cuda(code: i32, msg: &str, ctx: &str) -> ! {
    use std::io::Write;
    let kind = classify_cuda_error(code, ctx);
    let cnt = record_fault(kind);
    eprintln!(
        "[MoNaiZi FATAL WATCHDOG] kind={} count={} cuda_code={} ({}) at {} -> exiting(2) for systemd auto-heal",
        FAULT_NAMES[kind as usize], cnt, code, msg, ctx
    );
    let _ = std::io::stderr().flush();
    std::process::exit(2);
}

#[cfg(test)]
pub fn handle_fatal_cuda(code: i32, msg: &str, ctx: &str) -> ! {
    let kind = classify_cuda_error(code, ctx);
    let _ = record_fault(kind);
    panic!("CUDA/cuBLAS error {} ({}) at {} [{:?}]", code, msg, ctx, kind);
}

/// Install a panic hook that keeps HTTP request panics isolated (unwind),
/// while immediately exiting(2) if a critical GPU worker or scheduler thread panics.
pub fn install_worker_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        prev(info);
        let tname = std::thread::current()
            .name()
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_critical = tname.contains("monaizi-scheduler")
            || tname.contains("monaizi-gpu")
            || tname.contains("gpu-worker");
        if is_critical {
            use std::io::Write;
            let cnt = record_fault(FatalFaultKind::WorkerThreadPanic);
            eprintln!(
                "[MoNaiZi FATAL WATCHDOG] critical thread '{}' panicked (count={}) -> exiting(2) for systemd auto-heal",
                tname, cnt
            );
            let _ = std::io::stderr().flush();
            std::process::exit(2);
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_cuda_errors() {
        assert_eq!(classify_cuda_error(2, "cudaMalloc"), FatalFaultKind::CudaOom);
        assert_eq!(classify_cuda_error(700, "stream_sync"), FatalFaultKind::CudaIllegalAddress);
        assert_eq!(classify_cuda_error(716, "kernel"), FatalFaultKind::CudaMisalignedAddress);
        assert_eq!(classify_cuda_error(719, "kernel"), FatalFaultKind::CudaLaunchFailure);
        assert_eq!(classify_cuda_error(999, "cudaGraphInstantiate"), FatalFaultKind::GraphCaptureFailure);
        assert_eq!(classify_cuda_error(999, "tbo_p2p_attn0"), FatalFaultKind::P2pFailure);
        assert_eq!(classify_cuda_error(1, "cublasGemmEx"), FatalFaultKind::CublasFailure);
        assert_eq!(classify_cuda_error(999, "unknown"), FatalFaultKind::CudaXidOrStickyError);
    }

    #[test]
    fn test_watchdog_snapshot_json() {
        let before = total_faults();
        record_fault(FatalFaultKind::KvPoolExhausted);
        assert_eq!(total_faults(), before + 1);
        let snap = snapshot_json();
        assert!(snap["total"].as_u64().unwrap() >= 1);
        assert!(snap["kv_pool_exhausted"].as_u64().unwrap() >= 1);
    }
}
