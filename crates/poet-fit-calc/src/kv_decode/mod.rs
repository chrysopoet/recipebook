//! Two-regime KV-cache decode, paged-KV, Metal 4 MPP prefill, and hybrid linear/full-attention
//! KV-sizing roofline estimator.
//!
//! Captures:
//! - Contiguous and paged scalar Split-K decode across DRAM STREAM bandwidth, the SLC-spill
//!   transition band, block-table fragmentation overhead, and FP16/INT8 scalar online-softmax
//!   compute ridges (`materith/gpu/kv-cache-attention`, batch `20270101T001148-c74c`).
//! - Zero-`tgKV` GQA-packed Metal 4 MPP FlashAttention-2 crossover across `M = 1..64`, the
//!   `5.7–5.8x` `tgKV` staging cliff when paged `block_size < BN = 64` vs zero-copy `B == 64`
//!   device block tensor slices (`16 KiB` = 1 macOS ARM64 VM page), and fused `BM = 32` prefill
//!   vs `BM = 64`, `cooperative_tensor_layout::linear`, and materialized 3-pass `O(M * S)`
//!   attention (`materith/gpu/kv-cache-paged-and-prefill-attention`, batch `20270101T105412-0aac`).
//! - Hybrid full-attention vs linear/GDN/SSM layer-split KV-cache sizing and quantization bounds,
//!   separating compressible full-attention KV bytes from incompressible fixed recurrent state so
//!   INT8, Q4, and sub-4-bit KV compression savings are credited strictly to full-attention layers.
//! - Sliding-window attention (SWA) vs full-context tiled layer patterns (`SSSL`, `SL`, `SSL`,
//!   dense `L`), separating stored `kv_bytes_per_token` from active decode-step `kv_read_bytes`,
//!   exact piecewise prefill attention FLOPs, dual MBU%/MFU% batch-sweep rooflines, and single-line
//!   JSON footers accepted verbatim by `poet-fit record`.

mod attention;
mod decode;
mod hybrid;
mod swa;
#[cfg(test)]
mod tests;

pub use attention::*;
pub use decode::*;
pub use hybrid::*;
pub use swa::*;

/// Storage precision of a layer's key/value cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    /// IEEE 754 binary16 keys and values (`2 * head_dim` bytes per head-token vector).
    Fp16,
    /// Symmetric 8-bit integer keys and values with one FP16 scale per head-token
    /// (`head_dim + 2` bytes per head-token vector).
    Int8PerHeadToken,
}

impl KvPrecision {
    /// Bytes stored for one key OR value vector of length `head_dim`.
    pub fn bytes_per_vector(self, head_dim: u64) -> Option<u64> {
        match self {
            KvPrecision::Fp16 => head_dim.checked_mul(2),
            KvPrecision::Int8PerHeadToken => head_dim.checked_add(2),
        }
    }
}

/// Validation or arithmetic error for KV-cache decode roofline estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDecodeError {
    /// A required shape dimension was zero.
    Zero(&'static str),
    /// `q_heads` is not a multiple of `kv_heads`.
    Grouping,
    /// A hardware calibration parameter was non-finite or out of range.
    InvalidHardware(&'static str),
    /// Intermediate byte or FLOP arithmetic overflowed `u64`.
    Overflow(&'static str),
    /// The requested kernel and precision/layout combination is not calibrated or supported.
    UnsupportedCombination(&'static str),
}

pub(super) fn checked_product(name: &'static str, factors: &[u64]) -> Result<u64, KvDecodeError> {
    factors.iter().try_fold(1u64, |acc, &f| {
        acc.checked_mul(f).ok_or(KvDecodeError::Overflow(name))
    })
}
