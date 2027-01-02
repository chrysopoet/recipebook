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
//! - Sub-4-bit affine (`aff_q4`, `aff_q2`) and TurboQuant (`tq_2b`, `tq_3b`, `tq_4b`,
//!   `tq_2b_qjl`, `tq_3b_qjl`) KV-cache rooflines capturing the M5 Pro `Q = 1` ALU dequantization
//!   wall, deferred output-space inverse FWHT `R^T`, Metal 4 NA `Q*` crossover, and `< 3 ms` GPU
//!   DVFS P-state bimodality risk (`materith/gpu/turboquant-kv-metal4-roofline`, batch
//!   `20270101T162604-ccff`).
//! - DeepSeek Native Sparse Attention (NSA) and per-head MoBA block-sparse Metal 4 rooflines
//!   capturing the `S* ~= 8,192` Dense-NA crossover, `77%` routing-bound (`cmp + topk`) regime at
//!   `S = 64k`, `5.09–10.78x` GQA-shared NA vs per-head MoBA SIMD advantage, `2.95–2.97x`
//!   `B = 64 == BN` zero-`tgKV` cliff, `1.49–1.99x` Q4_0 sparse dequantization inversion, and
//!   unfused split-block dominance over `slc + win + gate` fusion
//!   (`materith/gpu/nsa-block-sparse-metal4-roofline`, batch `20270101T165610-7a62`).
//! - Metal 4 chunked-prefill and continuous-batching decode interference rooflines capturing the
//!   `M_lin = C + B_d` tile-boundary spill cliff (`1.54–1.57x` aligned speedup via
//!   `C_eff = C_budget - B_d`), `BM = 16` unified ragged vs `BM = 32` + Split-K attention
//!   crossover, non-preemptible dual-queue `p99` ITL inflation and host-pacing `p50`/`p99`
//!   decoupling, absence of SLC thrash, and single-queue tile-aligned Pareto dominance
//!   (`materith/gpu/chunked-prefill-decode-interference-metal4`, batch `20270101T183334-fdac`).

mod attention;
mod chunked_prefill;
mod decode;
mod hybrid;
mod nsa;
mod swa;
#[cfg(test)]
mod tests;
mod turboquant;

pub use attention::*;
pub use chunked_prefill::*;
pub use decode::*;
pub use hybrid::*;
pub use nsa::*;
pub use swa::*;
pub use turboquant::*;

/// Storage precision of a layer's key/value cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    /// IEEE 754 binary16 keys and values (`2 * head_dim` bytes per head-token vector; `512 B` K+V at `d = 128`).
    Fp16,
    /// Symmetric 8-bit integer keys and values with one FP16 scale per head-token
    /// (`head_dim + 2` bytes per head-token vector; `260 B` K+V at `d = 128`).
    Int8PerHeadToken,
    /// Symmetric 4-bit per-group (`gs = 32`) affine quantization (`18 B` / 32 values; `144 B` K+V at `d = 128`).
    AffQ4,
    /// Symmetric 2-bit per-group (`gs = 32`) affine quantization (`10 B` / 32 values; `80 B` K+V at `d = 128`).
    AffQ2,
    /// Pure-LUT 2-bit Walsh-Hadamard + Lloyd-Max TurboQuant (`d/4 + 2` per vector; `68 B` K+V at `d = 128`).
    Tq2b,
    /// Pure-LUT 3-bit Walsh-Hadamard + Lloyd-Max TurboQuant (`3*d/8 + 2` per vector; `100 B` K+V at `d = 128`).
    Tq3b,
    /// Pure-LUT 4-bit Walsh-Hadamard + Lloyd-Max TurboQuant (`d/2 + 2` per vector; `132 B` K+V at `d = 128`).
    Tq4b,
    /// 2-bit TurboQuant + 1-bit QJL residual correction on keys (`52 B` K + `34 B` V = `86 B` K+V at `d = 128`).
    Tq2bQjl,
    /// 3-bit TurboQuant + 1-bit QJL residual correction on keys (`68 B` K + `50 B` V = `118 B` K+V at `d = 128`).
    Tq3bQjl,
}

impl KvPrecision {
    /// Stable machine-readable name of this KV precision.
    pub const fn name(self) -> &'static str {
        match self {
            KvPrecision::Fp16 => "fp16",
            KvPrecision::Int8PerHeadToken => "int8_per_head_token",
            KvPrecision::AffQ4 => "aff_q4",
            KvPrecision::AffQ2 => "aff_q2",
            KvPrecision::Tq2b => "tq_2b",
            KvPrecision::Tq3b => "tq_3b",
            KvPrecision::Tq4b => "tq_4b",
            KvPrecision::Tq2bQjl => "tq_2b_qjl",
            KvPrecision::Tq3bQjl => "tq_3b_qjl",
        }
    }

    /// Returns `true` for Walsh-Hadamard + Lloyd-Max TurboQuant precisions.
    pub const fn is_turboquant(self) -> bool {
        matches!(
            self,
            KvPrecision::Tq2b
                | KvPrecision::Tq3b
                | KvPrecision::Tq4b
                | KvPrecision::Tq2bQjl
                | KvPrecision::Tq3bQjl
        )
    }

    /// Returns `true` when 1-bit QJL residual inner-product correction is stored on keys.
    pub const fn uses_qjl(self) -> bool {
        matches!(self, KvPrecision::Tq2bQjl | KvPrecision::Tq3bQjl)
    }

    /// Returns `true` for sub-4-bit affine and TurboQuant precisions modeled by
    /// [`TurboQuantHardware`].
    pub const fn is_sub_4bit_or_turboquant(self) -> bool {
        matches!(
            self,
            KvPrecision::AffQ4
                | KvPrecision::AffQ2
                | KvPrecision::Tq2b
                | KvPrecision::Tq3b
                | KvPrecision::Tq4b
                | KvPrecision::Tq2bQjl
                | KvPrecision::Tq3bQjl
        )
    }

    /// Bytes stored for one key vector of length `head_dim`.
    pub fn bytes_per_key_vector(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        if head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        match self {
            KvPrecision::Fp16 => head_dim
                .checked_mul(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            KvPrecision::Int8PerHeadToken => head_dim
                .checked_add(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            KvPrecision::AffQ4 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_q32",
                    ));
                }
                (head_dim / 32)
                    .checked_mul(18)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::AffQ2 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_q32",
                    ));
                }
                (head_dim / 32)
                    .checked_mul(10)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::Tq2b => {
                if !head_dim.is_multiple_of(4) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_tq2",
                    ));
                }
                (head_dim / 4)
                    .checked_add(2)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::Tq3b => {
                if !head_dim.is_multiple_of(8) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_tq3",
                    ));
                }
                (head_dim / 8)
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(2))
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::Tq4b => {
                if !head_dim.is_multiple_of(2) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_tq4",
                    ));
                }
                (head_dim / 2)
                    .checked_add(2)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::Tq2bQjl => {
                if !head_dim.is_multiple_of(8) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_qjl",
                    ));
                }
                let base = (head_dim / 4)
                    .checked_add(2)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?;
                let qjl = (head_dim / 8)
                    .checked_add(2)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?;
                base.checked_add(qjl)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
            KvPrecision::Tq3bQjl => {
                if !head_dim.is_multiple_of(8) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_qjl",
                    ));
                }
                let base = (head_dim / 8)
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(2))
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?;
                let qjl = (head_dim / 8)
                    .checked_add(2)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?;
                base.checked_add(qjl)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
        }
    }

    /// Bytes stored for one value vector of length `head_dim` (QJL is stored on keys only).
    pub fn bytes_per_value_vector(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        match self {
            KvPrecision::Tq2bQjl => KvPrecision::Tq2b.bytes_per_key_vector(head_dim),
            KvPrecision::Tq3bQjl => KvPrecision::Tq3b.bytes_per_key_vector(head_dim),
            other => other.bytes_per_key_vector(head_dim),
        }
    }

    /// Combined K+V bytes stored per token per KV head for a head vector of length `head_dim`.
    pub fn bytes_per_kv_pair(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        let k = self.bytes_per_key_vector(head_dim)?;
        let v = self.bytes_per_value_vector(head_dim)?;
        k.checked_add(v)
            .ok_or(KvDecodeError::Overflow("kv_pair_bytes"))
    }

    /// Bytes stored for one key OR value vector of length `head_dim`.
    ///
    /// For asymmetric QJL formats (`Tq2bQjl`, `Tq3bQjl`), returns the average per-vector byte
    /// count when `bytes_per_kv_pair` is even; prefer [`Self::bytes_per_kv_pair`],
    /// [`Self::bytes_per_key_vector`], and [`Self::bytes_per_value_vector`] for exact accounting.
    pub fn bytes_per_vector(self, head_dim: u64) -> Option<u64> {
        match self {
            KvPrecision::Fp16 => head_dim.checked_mul(2),
            KvPrecision::Int8PerHeadToken => head_dim.checked_add(2),
            KvPrecision::Tq2bQjl | KvPrecision::Tq3bQjl => {
                let pair = self.bytes_per_kv_pair(head_dim).ok()?;
                pair.is_multiple_of(2).then_some(pair / 2)
            }
            other => other.bytes_per_key_vector(head_dim).ok(),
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
