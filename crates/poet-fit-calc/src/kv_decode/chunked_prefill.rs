//! Metal 4 chunked-prefill and continuous-batching decode interference roofline model
//! calibrated for Apple Silicon GPUs.
//!
//! Grounded in `materith/gpu/chunked-prefill-decode-interference-metal4` (`5702a19`, batch
//! `20270101T183334-fdac`, 204/204 interleaved runs across 68 cells on Apple M5 Pro Metal 4,
//! `8B` `32L D=4096 FFN=14336 H_q=32 H_kv=8 D_h=128` and `32B` `64L D=5120 FFN=27648 H_q=40
//! H_kv=8 D_h=128` Q4_0 weights + FP16 `B=64` paged KV cache).
//!
//! Captures:
//! - **H1 Mixed-batch tile-boundary spill cliff:** Metal 4 NA `q4_na_gemm_bm{32,64}` executes
//!   `n_tiles = ceil(M_lin / BM)` full passes over layer Q4_0 weights (`M_lin = C + B_d`).
//!   Naive `C = 64, B_d = 4 -> M_lin = 68` spills into a 2nd `BM = 64` tile (`113.97 ms` 8B,
//!   `485.21 ms` 32B — nearly identical to `M_lin = 128` and slower than serial chunked).
//!   Tile-aligned budgeting `C_eff = C_budget - B_d` keeps `M_lin = C_budget` (`1` tile:
//!   `73.84 ms` 8B, `308.92 ms` 32B — `1.54–1.57x` faster than unaligned).
//! - **H2 Split vs unified ragged attention crossover:** Single-kernel `BM = 16` unified ragged
//!   attention wins `1.07–1.29x` at `B_d >= 4` and short prefix (`S_p0 + C <= 1024`), but loses
//!   at `B_d = 1` (`1.63x` slower due to 75% `BM = 16` tile waste), `C = 252` (`1.23x` slower),
//!   and `S_p0 = 2048` (`1.11x` slower) because `BM = 16` issues twice as many prefill Q-tiles
//!   as split's `BM = 32`.
//! - **H3 Dual-queue Metal preemption & pacing:** Apple Silicon Metal lacks mid-command-buffer
//!   hardware preemption, so dual-queue background prefill creates `105–372 ms` `p99` decode
//!   ITL; `cb_layers = 1` lowers `p99` relative to `cb_layers >= 4`, and host pacing reduces
//!   median ITL (`p50`) without lowering collision tail (`p99`).
//! - **H4 SLC residency / eviction probe:** Full-depth `32L` Q4_0 weights (`3.93 GB`) already
//!   stream from DRAM (`>> 48 MB` SLC) and even `1L` KV (`<= 8 MB`) exhibits no SLC thrash
//!   (`post_chunk_slowdown_ratio ~= 1.00`, range `0.98–1.02`).
//! - **H5 End-to-end serving trace, Pareto frontier, and SLA selection:** Single-queue
//!   tile-aligned fused piggybacking (`C_eff = C_budget - B_d`, unified attention at short
//!   prefix, `q4_gemv_thresh = 4..8`, `decode_split_k = 2..4`) strictly dominates dual-queue,
//!   serial chunked, and unaligned split on BOTH `p99` decode ITL and prefill `TTFT`, forming
//!   the actionable Pareto frontier across `C_budget in {32, 64, 128}` vs monolithic stall.

use super::{checked_product, KvDecodeError};

/// Dense transformer model geometry with Q4_0 linear weights and FP16 KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkedModelSpec {
    /// Number of transformer decoder layers `L`.
    pub layers: u64,
    /// Model hidden dimension `D_m`.
    pub d_model: u64,
    /// SwiGLU feed-forward intermediate dimension `D_ff` (3 projections: gate, up, down).
    pub d_ff: u64,
    /// Number of query attention heads `H_q`.
    pub q_heads: u64,
    /// Number of key/value attention heads `H_kv`.
    pub kv_heads: u64,
    /// Per-head attention dimension `D`.
    pub head_dim: u64,
}

impl ChunkedModelSpec {
    /// Llama-3 8B dense geometry pinned in Materith batch `20270101T183334-fdac`
    /// (`32L, D=4096, FFN=14336, H_q=32, H_kv=8, D_h=128`, `3.926 GB` Q4_0 weights).
    pub const fn llama3_8b() -> Self {
        Self {
            layers: 32,
            d_model: 4096,
            d_ff: 14336,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
        }
    }

    /// Qwen2.5 32B dense geometry pinned in Materith batch `20270101T183334-fdac`
    /// (`64L, D=5120, FFN=27648, H_q=40, H_kv=8, D_h=128`, `17.553 GB` Q4_0 weights).
    pub const fn qwen25_32b() -> Self {
        Self {
            layers: 64,
            d_model: 5120,
            d_ff: 27648,
            q_heads: 40,
            kv_heads: 8,
            head_dim: 128,
        }
    }

    /// Grouped-query attention ratio `g = H_q / H_kv`.
    pub fn gqa_ratio(self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        Ok(self.q_heads / self.kv_heads)
    }

    /// Total linear weight parameters per layer (`QKV + O + gate + up + down`).
    pub fn params_per_layer(self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        let kv_twice = self
            .kv_heads
            .checked_mul(2)
            .ok_or(KvDecodeError::Overflow("n_qkv"))?;
        let total_heads = self
            .q_heads
            .checked_add(kv_twice)
            .ok_or(KvDecodeError::Overflow("n_qkv"))?;
        let n_qkv = checked_product("n_qkv", &[total_heads, self.head_dim])?;
        let qkv_params = checked_product("qkv_params", &[self.d_model, n_qkv])?;
        let o_params = checked_product("o_params", &[self.d_model, self.d_model])?;
        let ffn_params = checked_product("ffn_params", &[3, self.d_model, self.d_ff])?;
        qkv_params
            .checked_add(o_params)
            .and_then(|v| v.checked_add(ffn_params))
            .ok_or(KvDecodeError::Overflow("params_per_layer"))
    }

    /// Q4_0 quantized linear weight bytes per layer (`18 B` per 32 weights = `0.5625 B/param`).
    pub fn q4_weight_bytes_per_layer(self) -> Result<u64, KvDecodeError> {
        let params = self.params_per_layer()?;
        if !params.is_multiple_of(32) {
            return Err(KvDecodeError::UnsupportedCombination(
                "params_per_layer_not_aligned_to_q32",
            ));
        }
        (params / 32)
            .checked_mul(18)
            .ok_or(KvDecodeError::Overflow("q4_weight_bytes_per_layer"))
    }

    /// Total Q4_0 linear weight bytes across all layers.
    pub fn q4_weight_bytes_total(self) -> Result<u64, KvDecodeError> {
        let per_layer = self.q4_weight_bytes_per_layer()?;
        per_layer
            .checked_mul(self.layers)
            .ok_or(KvDecodeError::Overflow("q4_weight_bytes_total"))
    }

    /// FP16 K+V bytes stored per token per layer (`4 * H_kv * head_dim`).
    pub fn fp16_kv_bytes_per_token_per_layer(self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        checked_product("kv_bytes_per_token", &[self.kv_heads, self.head_dim, 4])
    }

    fn validate(self) -> Result<(), KvDecodeError> {
        if self.layers == 0 {
            return Err(KvDecodeError::Zero("layers"));
        }
        if self.d_model == 0 {
            return Err(KvDecodeError::Zero("d_model"));
        }
        if self.d_ff == 0 {
            return Err(KvDecodeError::Zero("d_ff"));
        }
        if self.q_heads == 0 {
            return Err(KvDecodeError::Zero("q_heads"));
        }
        if self.kv_heads == 0 {
            return Err(KvDecodeError::Zero("kv_heads"));
        }
        if self.head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(KvDecodeError::Grouping);
        }
        Ok(())
    }
}

/// Mixed-batch scheduling policy for concurrent chunked prefill and decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkedSchedule {
    /// Decode-only baseline (`C = 0, B_d > 0`).
    DecodeSolo,
    /// Prefill-only baseline (`C > 0, B_d = 0`).
    PrefillSolo,
    /// Single-queue fused piggybacking: decode and prefill share one Q4_0 linear pass (`M_lin = C + B_d`).
    FusedPiggyback,
    /// Single-queue serial chunked: prefill chunk pass followed by separate decode pass.
    SerialChunked,
    /// Separate Metal foreground decode queue and background prefill queue.
    DualQueueConcurrent,
    /// Monolithic prefill stall: entire `S_p` prompt completes before decode resumes.
    MonolithicStall,
}

impl ChunkedSchedule {
    /// Stable machine-readable schedule label.
    pub const fn name(self) -> &'static str {
        match self {
            ChunkedSchedule::DecodeSolo => "decode_solo",
            ChunkedSchedule::PrefillSolo => "prefill_solo",
            ChunkedSchedule::FusedPiggyback => "fused_piggyback",
            ChunkedSchedule::SerialChunked => "serial_chunked",
            ChunkedSchedule::DualQueueConcurrent => "dual_queue_concurrent",
            ChunkedSchedule::MonolithicStall => "monolithic_stall",
        }
    }
}

/// Attention kernel dispatch mode for mixed prefill + decode steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkedAttentionMode {
    /// Separate `BM = 32` prefill NA FlashAttention + Split-K decode attention kernels.
    Split,
    /// Single-kernel `BM = 16` unified ragged Metal 4 NA attention covering prefill and decode.
    UnifiedRagged,
}

impl ChunkedAttentionMode {
    /// Stable machine-readable attention mode label.
    pub const fn name(self) -> &'static str {
        match self {
            ChunkedAttentionMode::Split => "split",
            ChunkedAttentionMode::UnifiedRagged => "unified",
        }
    }
}

/// Recommended attention kernel mode with rationale for a given `(B_d, C, S_p0)` regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkedAttentionRecommendation {
    /// Unified ragged `BM = 16` wins (`B_d >= 4` and `S_p0 + C <= 1024` and `C <= 128`).
    PreferUnifiedRagged,
    /// Split `BM = 32` + Split-K decode wins (`B_d < 4` tile waste or long prefill `S_p0 + C > 1024` / `C > 128`).
    PreferSplit,
}

/// Calibrated hardware parameters for Metal 4 chunked-prefill / decode interference modeling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkedHardware {
    /// Human-readable hardware calibration profile name.
    pub name: &'static str,
    /// Q4_0 GEMV base streaming bandwidth at `M = 1` (GB/s).
    pub gemv_base_bw_gbs: f64,
    /// Additional fractional linear cost per extra decode token in Q4_0 GEMV (`M <= gemv_thresh`).
    pub gemv_per_token_slope: f64,
    /// First `BM = 32` Metal 4 NA Q4_0 tile effective weight bandwidth (GB/s).
    pub na_bm32_first_bw_gbs: f64,
    /// Subsequent `BM = 32` Metal 4 NA Q4_0 tile effective weight bandwidth (GB/s).
    pub na_bm32_extra_bw_gbs: f64,
    /// First `BM = 64` Metal 4 NA Q4_0 tile effective weight bandwidth (GB/s).
    pub na_bm64_first_bw_gbs: f64,
    /// Subsequent `BM = 64` Metal 4 NA Q4_0 tile effective weight bandwidth (GB/s).
    pub na_bm64_extra_bw_gbs: f64,
    /// Large-`M` linear compute/activation throughput ceiling (TFLOP/s).
    pub linear_compute_tflops: f64,
    /// Split-K decode KV bandwidth at `B_d = 1` with `split_k >= 2` (GB/s).
    pub split_dec_bw_bd1_gbs: f64,
    /// Split-K decode KV bandwidth at `B_d = 1` with `split_k = 1` (GB/s).
    pub split_dec_bw_bd1_sk1_gbs: f64,
    /// Split-K decode KV bandwidth at `2 <= B_d <= 4` with `split_k >= 2` (GB/s).
    pub split_dec_bw_bd4_gbs: f64,
    /// Split-K decode KV bandwidth at `2 <= B_d <= 4` with `split_k = 1` (GB/s).
    pub split_dec_bw_bd4_sk1_gbs: f64,
    /// Split-K decode KV bandwidth at `B_d > 4` with `split_k >= 2` (GB/s).
    pub split_dec_bw_bd8_gbs: f64,
    /// Split-K decode KV bandwidth at `B_d > 4` with `split_k = 1` (GB/s).
    pub split_dec_bw_bd8_sk1_gbs: f64,
    /// Per-layer Split decode kernel launch/reduction overhead (us).
    pub split_dec_overhead_us: f64,
    /// Unified ragged `BM = 16` decode KV bandwidth at `B_d = 1` (75% tile waste, GB/s).
    pub unified_dec_bw_bd1_gbs: f64,
    /// Unified ragged `BM = 16` decode KV bandwidth at `2 <= B_d <= 4` (GB/s).
    pub unified_dec_bw_bd4_gbs: f64,
    /// Unified ragged `BM = 16` decode KV bandwidth at `B_d > 4` (GB/s).
    pub unified_dec_bw_bd8_gbs: f64,
    /// Per-layer Unified ragged kernel launch overhead (us).
    pub unified_dec_overhead_us: f64,
    /// Prefill attention DRAM KV stream bandwidth (GB/s).
    pub prefill_kv_dram_bw_gbs: f64,
    /// Split `BM = 32` prefill per-Q-tile SLC/NA effective KV bandwidth (GB/s).
    pub split_prefill_tile_bw_gbs: f64,
    /// Split `BM = 32` extra per-Q-tile scheduling overhead above 2 tiles (us/tile).
    pub split_prefill_tile_oh_us: f64,
    /// Unified `BM = 16` prefill per-Q-tile SLC/NA effective KV bandwidth (GB/s).
    pub unified_prefill_tile_bw_gbs: f64,
    /// Unified `BM = 16` extra per-Q-tile scheduling overhead above 4 tiles (us/tile).
    pub unified_prefill_tile_oh_us: f64,
    /// Per-command-buffer host commit/wait overhead (ms).
    pub host_cb_overhead_ms: f64,
    /// On-die system-level cache (SLC) capacity in bytes (`48 MiB` on Apple M5 Pro).
    pub slc_capacity_bytes: u64,
}

impl ChunkedHardware {
    /// Apple M5 Pro Metal 4 profile calibrated against all 68 cells of Materith batch
    /// `20270101T183334-fdac` (`materith/gpu/chunked-prefill-decode-interference-metal4@5702a19`).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            name: "apple-m5-pro-metal4-chunked-v1",
            gemv_base_bw_gbs: 252.0,
            gemv_per_token_slope: 0.293,
            na_bm32_first_bw_gbs: 87.5,
            na_bm32_extra_bw_gbs: 195.0,
            na_bm64_first_bw_gbs: 62.5,
            na_bm64_extra_bw_gbs: 91.0,
            linear_compute_tflops: 550.0,
            split_dec_bw_bd1_gbs: 148.0,
            split_dec_bw_bd1_sk1_gbs: 115.0,
            split_dec_bw_bd4_gbs: 224.0,
            split_dec_bw_bd4_sk1_gbs: 130.0,
            split_dec_bw_bd8_gbs: 214.0,
            split_dec_bw_bd8_sk1_gbs: 198.0,
            split_dec_overhead_us: 14.0,
            unified_dec_bw_bd1_gbs: 83.0,
            unified_dec_bw_bd4_gbs: 242.0,
            unified_dec_bw_bd8_gbs: 278.0,
            unified_dec_overhead_us: 10.0,
            prefill_kv_dram_bw_gbs: 215.0,
            split_prefill_tile_bw_gbs: 135.0,
            split_prefill_tile_oh_us: 5.5,
            unified_prefill_tile_bw_gbs: 180.0,
            unified_prefill_tile_oh_us: 10.5,
            host_cb_overhead_ms: 0.28,
            slc_capacity_bytes: 48 * 1024 * 1024,
        }
    }

    fn validate(&self) -> Result<(), KvDecodeError> {
        let positives = [
            ("gemv_base_bw_gbs", self.gemv_base_bw_gbs),
            ("na_bm32_first_bw_gbs", self.na_bm32_first_bw_gbs),
            ("na_bm32_extra_bw_gbs", self.na_bm32_extra_bw_gbs),
            ("na_bm64_first_bw_gbs", self.na_bm64_first_bw_gbs),
            ("na_bm64_extra_bw_gbs", self.na_bm64_extra_bw_gbs),
            ("linear_compute_tflops", self.linear_compute_tflops),
            ("split_dec_bw_bd1_gbs", self.split_dec_bw_bd1_gbs),
            ("split_dec_bw_bd1_sk1_gbs", self.split_dec_bw_bd1_sk1_gbs),
            ("split_dec_bw_bd4_gbs", self.split_dec_bw_bd4_gbs),
            ("split_dec_bw_bd4_sk1_gbs", self.split_dec_bw_bd4_sk1_gbs),
            ("split_dec_bw_bd8_gbs", self.split_dec_bw_bd8_gbs),
            ("split_dec_bw_bd8_sk1_gbs", self.split_dec_bw_bd8_sk1_gbs),
            ("unified_dec_bw_bd1_gbs", self.unified_dec_bw_bd1_gbs),
            ("unified_dec_bw_bd4_gbs", self.unified_dec_bw_bd4_gbs),
            ("unified_dec_bw_bd8_gbs", self.unified_dec_bw_bd8_gbs),
            ("prefill_kv_dram_bw_gbs", self.prefill_kv_dram_bw_gbs),
            ("split_prefill_tile_bw_gbs", self.split_prefill_tile_bw_gbs),
            (
                "unified_prefill_tile_bw_gbs",
                self.unified_prefill_tile_bw_gbs,
            ),
        ];
        for (field, val) in positives {
            if !val.is_finite() || val <= 0.0 {
                return Err(KvDecodeError::InvalidHardware(field));
            }
        }
        let non_neg = [
            ("gemv_per_token_slope", self.gemv_per_token_slope),
            ("split_dec_overhead_us", self.split_dec_overhead_us),
            ("unified_dec_overhead_us", self.unified_dec_overhead_us),
            ("split_prefill_tile_oh_us", self.split_prefill_tile_oh_us),
            (
                "unified_prefill_tile_oh_us",
                self.unified_prefill_tile_oh_us,
            ),
            ("host_cb_overhead_ms", self.host_cb_overhead_ms),
        ];
        for (field, val) in non_neg {
            if !val.is_finite() || val < 0.0 {
                return Err(KvDecodeError::InvalidHardware(field));
            }
        }
        if self.slc_capacity_bytes == 0 {
            return Err(KvDecodeError::Zero("slc_capacity_bytes"));
        }
        Ok(())
    }
}

/// Configuration for one single-step mixed prefill + decode latency estimate (`H1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkedStepConfig {
    /// Model geometry.
    pub model: ChunkedModelSpec,
    /// Scheduling policy (`DecodeSolo`, `PrefillSolo`, `FusedPiggyback`, or `SerialChunked`).
    pub schedule: ChunkedSchedule,
    /// Number of active decode sequences `B_d`.
    pub decode_batch: u64,
    /// Number of prefill chunk tokens `C` in this step.
    pub prefill_chunk: u64,
    /// Already-cached prompt prefix length `S_p0` attended by this chunk.
    pub prefill_prefix: u64,
    /// Decode KV context length `S_d` per active decode sequence.
    pub decode_context: u64,
    /// Metal 4 NA linear GEMM tile height `BM` (`32` or `64`).
    pub q4_na_bm: u64,
    /// Attention dispatch mode (`Split` or `UnifiedRagged`).
    pub attention_mode: ChunkedAttentionMode,
    /// Maximum `M_lin` dispatched to `q4_gemv` before switching to NA GEMM (default `8`).
    pub q4_gemv_thresh: u64,
    /// Split-K partitions for scalar decode attention (`1..=8`, default `4`).
    pub decode_split_k: u64,
}

impl ChunkedStepConfig {
    /// Convenience constructor with calibrated defaults (`Split`, `gemv_thresh = 8`, `split_k = 4`).
    pub const fn new(
        model: ChunkedModelSpec,
        schedule: ChunkedSchedule,
        decode_batch: u64,
        prefill_chunk: u64,
        prefill_prefix: u64,
        decode_context: u64,
        q4_na_bm: u64,
    ) -> Self {
        Self {
            model,
            schedule,
            decode_batch,
            prefill_chunk,
            prefill_prefix,
            decode_context,
            q4_na_bm,
            attention_mode: ChunkedAttentionMode::Split,
            q4_gemv_thresh: 8,
            decode_split_k: 4,
        }
    }

    /// Total linear token count `M_lin` processed in the linear projections.
    pub fn linear_tokens(self) -> Result<u64, KvDecodeError> {
        match self.schedule {
            ChunkedSchedule::DecodeSolo => Ok(self.decode_batch),
            ChunkedSchedule::PrefillSolo => Ok(self.prefill_chunk),
            ChunkedSchedule::FusedPiggyback | ChunkedSchedule::SerialChunked => self
                .decode_batch
                .checked_add(self.prefill_chunk)
                .ok_or(KvDecodeError::Overflow("linear_tokens")),
            ChunkedSchedule::DualQueueConcurrent | ChunkedSchedule::MonolithicStall => Err(
                KvDecodeError::UnsupportedCombination("schedule_requires_trace_or_dual_queue"),
            ),
        }
    }
}

/// Detailed single-step latency and tile-spill estimate (`H1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkedStepEstimate {
    /// Schedule evaluated.
    pub schedule: ChunkedSchedule,
    /// Total linear tokens `M_lin`.
    pub linear_tokens: u64,
    /// Number of Metal 4 NA Q4_0 weight tile passes (`0` when GEMV is used).
    pub linear_na_tiles: u64,
    /// True when `M_lin > q4_gemv_thresh` and `M_lin % q4_na_bm != 0` (partial spill tile).
    pub has_tile_spill: bool,
    /// Q4_0 linear projection latency across all layers (ms).
    pub linear_ms: f64,
    /// Attention latency across all layers (ms).
    pub attention_ms: f64,
    /// Host command-buffer submission/sync overhead (ms).
    pub host_ms: f64,
    /// Total predicted wall-clock step latency (ms).
    pub wall_ms: f64,
    /// Effective total Q4_0 weight bytes read across all tile passes in this step.
    pub effective_weight_bytes: u64,
}

/// Comparison of tile-aligned fused piggybacking vs naive unaligned fused vs serial chunked (`H1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkedTileSpillComparison {
    /// Tile-aligned chunk size `C_eff = C_budget - B_d` (`M_lin == C_budget`).
    pub aligned_chunk: u64,
    /// Tile-aligned fused step estimate (`n_tiles = C_budget / BM`).
    pub aligned_fused: ChunkedStepEstimate,
    /// Naive unaligned fused step estimate (`M_lin = C_budget + B_d`, spills `+1` tile).
    pub unaligned_fused: ChunkedStepEstimate,
    /// Serial chunked step estimate (prefill pass + separate decode pass).
    pub serial_chunked: ChunkedStepEstimate,
    /// Speedup of tile-aligned fused over unaligned fused (`unaligned / aligned`).
    pub aligned_vs_unaligned_speedup: f64,
    /// Speedup of tile-aligned fused over serial chunked (`serial / aligned`).
    pub aligned_vs_serial_speedup: f64,
    /// Ratio of unaligned fused latency to serial chunked latency (`> 1.0` means spill inversion).
    pub unaligned_vs_serial_ratio: f64,
}

/// Single-layer attention comparison between Split (`BM=32` + Split-K) and Unified Ragged (`BM=16`) (`H2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkedAttentionComparison {
    /// Predicted single-layer GPU latency for Split attention (us).
    pub split_layer_us: f64,
    /// Predicted single-layer GPU latency for Unified Ragged `BM = 16` attention (us).
    pub unified_layer_us: f64,
    /// Speedup of Unified over Split (`split / unified`; `> 1.0` favors unified, `< 1.0` favors split).
    pub unified_speedup_over_split: f64,
    /// Recommended attention mode for this `(B_d, C, S_p0)` cell.
    pub recommendation: ChunkedAttentionRecommendation,
}

/// Configuration for dual-queue concurrent background prefill + foreground decode (`H3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualQueueConfig {
    /// Model geometry.
    pub model: ChunkedModelSpec,
    /// Foreground decode batch size `B_d`.
    pub decode_batch: u64,
    /// Foreground decode KV context length `S_d`.
    pub decode_context: u64,
    /// Background prefill chunk size `C`.
    pub bg_prefill_chunk: u64,
    /// Layers encoded per background command buffer (`1..=L`).
    pub cb_layers: u64,
    /// Host sleep pacing between background prefill chunks (ms; `0.0` = continuous).
    pub bg_pacing_ms: f64,
}

/// Predicted foreground decode ITL under dual-queue background prefill (`H3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualQueueEstimate {
    /// Solo foreground decode step latency without background prefill (ms).
    pub solo_decode_ms: f64,
    /// Single background prefill chunk latency (ms).
    pub bg_prefill_chunk_ms: f64,
    /// Predicted `p99` foreground queue wait behind non-preemptible Metal background work (ms).
    pub queue_wait_p99_ms: f64,
    /// Predicted median (`p50`) foreground decode ITL (ms).
    pub decode_itl_p50_ms: f64,
    /// Predicted tail (`p99`) foreground decode ITL (ms).
    pub decode_itl_p99_ms: f64,
    /// Tail inflation ratio `decode_itl_p99_ms / solo_decode_ms`.
    pub itl_p99_inflation: f64,
}

/// SLC eviction probe estimate (`H4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlcEvictionEstimate {
    /// Number of rotating layers probed.
    pub slc_layers: u64,
    /// Active decode KV footprint across `slc_layers` (bytes).
    pub decode_kv_bytes: u64,
    /// Q4_0 weight footprint across `slc_layers` (bytes).
    pub weight_bytes: u64,
    /// True when weights already exceed SLC capacity (`weight_bytes > slc_capacity_bytes`).
    pub weights_exceed_slc: bool,
    /// Predicted post-chunk decode slowdown ratio (`post1 / pre`; `~1.00` means no SLC thrash).
    pub post_chunk_slowdown_ratio: f64,
}

/// End-to-end mixed serving trace configuration (`H5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServingTraceConfig {
    /// Model geometry.
    pub model: ChunkedModelSpec,
    /// Scheduling policy (`FusedPiggyback`, `SerialChunked`, `DualQueueConcurrent`, or `MonolithicStall`).
    pub schedule: ChunkedSchedule,
    /// Active foreground decode batch size `B_d`.
    pub decode_batch: u64,
    /// Decode KV context length `S_d`.
    pub decode_context: u64,
    /// Total arriving prompt length `S_p` in tokens.
    pub prompt_tokens: u64,
    /// Prefill chunk budget `C_budget` before optional tile alignment.
    pub chunk_budget: u64,
    /// When `true` in `FusedPiggyback`, sets `C_eff = C_budget - B_d` so `M_lin == C_budget`.
    pub tile_align: bool,
    /// Metal 4 NA linear GEMM tile height `BM` (`32` or `64`).
    pub q4_na_bm: u64,
    /// Attention dispatch mode (`Split` or `UnifiedRagged`).
    pub attention_mode: ChunkedAttentionMode,
    /// Maximum `M_lin` dispatched to `q4_gemv`.
    pub q4_gemv_thresh: u64,
    /// Split-K decode partitions (`1..=8`).
    pub decode_split_k: u64,
    /// Layers per command buffer (`1..=L`).
    pub cb_layers: u64,
}

impl ServingTraceConfig {
    /// Effective prefill chunk size `C_eff` executed per step.
    pub fn effective_chunk(self) -> Result<u64, KvDecodeError> {
        if self.prompt_tokens == 0 {
            return Err(KvDecodeError::Zero("prompt_tokens"));
        }
        if self.chunk_budget == 0 {
            return Err(KvDecodeError::Zero("chunk_budget"));
        }
        let mut eff = if self.schedule == ChunkedSchedule::MonolithicStall {
            self.prompt_tokens
        } else {
            self.chunk_budget
        };
        if self.tile_align
            && self.schedule == ChunkedSchedule::FusedPiggyback
            && eff > self.decode_batch
            && self.decode_batch > 0
        {
            eff -= self.decode_batch;
        }
        Ok(eff.min(self.prompt_tokens))
    }
}

/// Predicted end-to-end serving trace metrics (`H5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServingTraceEstimate {
    /// Effective prefill chunk size `C_eff` per step.
    pub effective_chunk: u64,
    /// Total number of prefill chunk steps `ceil(S_p / C_eff)`.
    pub num_chunks: u64,
    /// Solo decode ITL baseline under the same hardware/config (ms).
    pub solo_itl_ms: f64,
    /// Median (`p50`) decode ITL while prompt prefills (ms).
    pub decode_itl_p50_ms: f64,
    /// Tail (`p99`) decode ITL while prompt prefills (ms).
    pub decode_itl_p99_ms: f64,
    /// Time-to-first-token (`TTFT`) for the `S_p`-token prompt (ms).
    pub ttft_ms: f64,
    /// Tail ITL inflation ratio `decode_itl_p99_ms / solo_itl_ms`.
    pub itl_p99_inflation: f64,
    /// Effective prompt prefill throughput `S_p / (ttft_ms / 1000)` (tok/s).
    pub effective_prefill_tok_s: f64,
    /// Aggregate decode throughput across `B_d` streams during the trace (tok/s).
    pub aggregate_decode_tok_s: f64,
}

/// One candidate operating point on the `(p99 decode ITL, prefill TTFT)` Pareto frontier (`H5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParetoPoint {
    /// Chunk budget `C_budget` (`32`, `64`, `128`, or `S_p` for monolithic).
    pub chunk_budget: u64,
    /// Tile height `BM` (`32` or `64`).
    pub q4_na_bm: u64,
    /// Whether tile alignment was enabled.
    pub tile_align: bool,
    /// Schedule used.
    pub schedule: ChunkedSchedule,
    /// Attention mode used.
    pub attention_mode: ChunkedAttentionMode,
    /// Predicted serving trace metrics at this operating point.
    pub trace: ServingTraceEstimate,
}

/// Selected chunk budget for a decode `p99` ITL SLA target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlaSelection {
    /// Requested `p99` decode ITL ceiling (ms).
    pub max_itl_p99_ms: f64,
    /// Fastest-TTFT operating point satisfying `trace.decode_itl_p99_ms <= max_itl_p99_ms`,
    /// or `None` if no tile-aligned candidate meets the SLA.
    pub best_feasible: Option<ParetoPoint>,
}

fn validate_bm(bm: u64) -> Result<(), KvDecodeError> {
    if bm == 32 || bm == 64 {
        Ok(())
    } else {
        Err(KvDecodeError::UnsupportedCombination(
            "q4_na_bm_must_be_32_or_64",
        ))
    }
}

fn validate_split_k(split_k: u64) -> Result<(), KvDecodeError> {
    if (1..=8).contains(&split_k) {
        Ok(())
    } else {
        Err(KvDecodeError::UnsupportedCombination(
            "decode_split_k_must_be_1_to_8",
        ))
    }
}

/// Configuration for a single-layer mixed attention latency estimate (`H2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkedAttentionConfig {
    /// Model geometry.
    pub model: ChunkedModelSpec,
    /// Number of active decode sequences `B_d`.
    pub decode_batch: u64,
    /// Number of prefill chunk tokens `C`.
    pub prefill_chunk: u64,
    /// Already-cached prompt prefix length `S_p0`.
    pub prefill_prefix: u64,
    /// Decode KV context length `S_d`.
    pub decode_context: u64,
    /// Attention dispatch mode (`Split` or `UnifiedRagged`).
    pub mode: ChunkedAttentionMode,
    /// Split-K partitions for scalar decode attention (`1..=8`).
    pub decode_split_k: u64,
}

/// Predicts single-layer attention GPU latency (us) for mixed `(B_d, C, S_p0, S_d)` (`H2`).
pub fn estimate_chunked_attention_layer_us(
    cfg: ChunkedAttentionConfig,
    hw: &ChunkedHardware,
) -> Result<f64, KvDecodeError> {
    let ChunkedAttentionConfig {
        model,
        decode_batch,
        prefill_chunk,
        prefill_prefix,
        decode_context,
        mode,
        decode_split_k,
    } = cfg;
    model.validate()?;
    hw.validate()?;
    validate_split_k(decode_split_k)?;
    if decode_batch > 0 && decode_context == 0 {
        return Err(KvDecodeError::Zero("decode_context"));
    }

    let kv_bytes_per_tok = model.fp16_kv_bytes_per_token_per_layer()? as f64;
    let dec_bytes = (decode_batch as f64) * (decode_context as f64) * kv_bytes_per_tok;

    match mode {
        ChunkedAttentionMode::Split => {
            let dec_us = if decode_batch == 0 {
                0.0
            } else {
                let bw_dec = if decode_batch == 1 {
                    if decode_split_k >= 2 {
                        hw.split_dec_bw_bd1_gbs
                    } else {
                        hw.split_dec_bw_bd1_sk1_gbs
                    }
                } else if decode_batch <= 4 {
                    if decode_split_k >= 2 {
                        hw.split_dec_bw_bd4_gbs
                    } else {
                        hw.split_dec_bw_bd4_sk1_gbs
                    }
                } else if decode_split_k >= 2 {
                    hw.split_dec_bw_bd8_gbs
                } else {
                    hw.split_dec_bw_bd8_sk1_gbs
                };
                (dec_bytes / (bw_dec * 1e9)) * 1e6 + hw.split_dec_overhead_us
            };

            let pre_us = if prefill_chunk == 0 {
                0.0
            } else {
                let n_q_tiles = prefill_chunk.div_ceil(32);
                let avg_kv = (prefill_prefix as f64) + 0.5 * (prefill_chunk as f64);
                let dram_kv_bytes = ((prefill_prefix + prefill_chunk) as f64) * kv_bytes_per_tok;
                let slc_kv_bytes = (n_q_tiles as f64) * avg_kv * kv_bytes_per_tok;
                let extra_tiles = n_q_tiles.saturating_sub(2) as f64;
                let tile_oh = hw.split_prefill_tile_oh_us * extra_tiles;
                (dram_kv_bytes / (hw.prefill_kv_dram_bw_gbs * 1e9)
                    + slc_kv_bytes / (hw.split_prefill_tile_bw_gbs * 1e9))
                    * 1e6
                    + tile_oh
            };
            Ok(dec_us + pre_us)
        }
        ChunkedAttentionMode::UnifiedRagged => {
            let dec_us = if decode_batch == 0 {
                0.0
            } else {
                let bw_dec = if decode_batch == 1 {
                    hw.unified_dec_bw_bd1_gbs
                } else if decode_batch <= 4 {
                    hw.unified_dec_bw_bd4_gbs
                } else {
                    hw.unified_dec_bw_bd8_gbs
                };
                (dec_bytes / (bw_dec * 1e9)) * 1e6 + hw.unified_dec_overhead_us
            };

            let pre_us = if prefill_chunk == 0 {
                0.0
            } else {
                let n_q_tiles = prefill_chunk.div_ceil(16);
                let avg_kv = (prefill_prefix as f64) + 0.5 * (prefill_chunk as f64);
                let dram_kv_bytes = ((prefill_prefix + prefill_chunk) as f64) * kv_bytes_per_tok;
                let slc_kv_bytes = (n_q_tiles as f64) * avg_kv * kv_bytes_per_tok;
                let extra_tiles = n_q_tiles.saturating_sub(4) as f64;
                let tile_oh = hw.unified_prefill_tile_oh_us * extra_tiles;
                (dram_kv_bytes / (hw.prefill_kv_dram_bw_gbs * 1e9)
                    + slc_kv_bytes / (hw.unified_prefill_tile_bw_gbs * 1e9))
                    * 1e6
                    + tile_oh
            };
            Ok(dec_us + pre_us)
        }
    }
}

/// Compares Split (`BM=32` + Split-K) vs Unified Ragged (`BM=16`) single-layer attention (`H2`).
pub fn compare_chunked_attention_modes(
    model: ChunkedModelSpec,
    decode_batch: u64,
    prefill_chunk: u64,
    prefill_prefix: u64,
    decode_context: u64,
    decode_split_k: u64,
    hw: &ChunkedHardware,
) -> Result<ChunkedAttentionComparison, KvDecodeError> {
    let split_layer_us = estimate_chunked_attention_layer_us(
        ChunkedAttentionConfig {
            model,
            decode_batch,
            prefill_chunk,
            prefill_prefix,
            decode_context,
            mode: ChunkedAttentionMode::Split,
            decode_split_k,
        },
        hw,
    )?;
    let unified_layer_us = estimate_chunked_attention_layer_us(
        ChunkedAttentionConfig {
            model,
            decode_batch,
            prefill_chunk,
            prefill_prefix,
            decode_context,
            mode: ChunkedAttentionMode::UnifiedRagged,
            decode_split_k,
        },
        hw,
    )?;
    let unified_speedup_over_split = if unified_layer_us > 0.0 {
        split_layer_us / unified_layer_us
    } else {
        1.0
    };
    let recommendation = if unified_layer_us < split_layer_us {
        ChunkedAttentionRecommendation::PreferUnifiedRagged
    } else {
        ChunkedAttentionRecommendation::PreferSplit
    };
    Ok(ChunkedAttentionComparison {
        split_layer_us,
        unified_layer_us,
        unified_speedup_over_split,
        recommendation,
    })
}

/// Closed-form heuristic for when Unified Ragged `BM = 16` beats Split attention (`H2`).
pub const fn recommend_chunked_attention_mode(
    decode_batch: u64,
    prefill_chunk: u64,
    prefill_prefix: u64,
) -> ChunkedAttentionRecommendation {
    if decode_batch >= 4 && prefill_chunk <= 128 && prefill_prefix + prefill_chunk <= 1024 {
        ChunkedAttentionRecommendation::PreferUnifiedRagged
    } else {
        ChunkedAttentionRecommendation::PreferSplit
    }
}

fn estimate_linear_ms_and_tiles(
    model: ChunkedModelSpec,
    m_lin: u64,
    bm: u64,
    gemv_thresh: u64,
    hw: &ChunkedHardware,
) -> Result<(f64, u64, u64), KvDecodeError> {
    if m_lin == 0 {
        return Ok((0.0, 0, 0));
    }
    let w_total = model.q4_weight_bytes_total()?;
    let w_gb = (w_total as f64) / 1e9;
    let params_per_layer = model.params_per_layer()?;
    if m_lin <= gemv_thresh {
        let base_ms = (w_gb / hw.gemv_base_bw_gbs) * 1e3;
        let scale = 1.0 + hw.gemv_per_token_slope * ((m_lin - 1) as f64);
        Ok((base_ms * scale, 0, w_total))
    } else {
        let n_tiles = m_lin.div_ceil(bm);
        let (first_bw, extra_bw) = if bm <= 32 {
            (hw.na_bm32_first_bw_gbs, hw.na_bm32_extra_bw_gbs)
        } else {
            (hw.na_bm64_first_bw_gbs, hw.na_bm64_extra_bw_gbs)
        };
        let tile_ms = (w_gb / first_bw + ((n_tiles - 1) as f64) * (w_gb / extra_bw)) * 1e3;
        let flops = 2.0 * (model.layers as f64) * (params_per_layer as f64) * (m_lin as f64);
        let act_ms = (flops / (hw.linear_compute_tflops * 1e12)) * 1e3;
        let eff_bytes = w_total
            .checked_mul(n_tiles)
            .ok_or(KvDecodeError::Overflow("effective_weight_bytes"))?;
        Ok((tile_ms + act_ms, n_tiles, eff_bytes))
    }
}

/// Predicts full-model single-step latency and tile-spill behavior (`H1`).
pub fn estimate_chunked_step(
    cfg: ChunkedStepConfig,
    hw: &ChunkedHardware,
) -> Result<ChunkedStepEstimate, KvDecodeError> {
    cfg.model.validate()?;
    hw.validate()?;
    validate_bm(cfg.q4_na_bm)?;
    validate_split_k(cfg.decode_split_k)?;

    match cfg.schedule {
        ChunkedSchedule::DecodeSolo => {
            if cfg.decode_batch == 0 {
                return Err(KvDecodeError::Zero("decode_batch"));
            }
            if cfg.decode_context == 0 {
                return Err(KvDecodeError::Zero("decode_context"));
            }
            let (linear_ms, tiles, eff_bytes) = estimate_linear_ms_and_tiles(
                cfg.model,
                cfg.decode_batch,
                cfg.q4_na_bm,
                cfg.q4_gemv_thresh,
                hw,
            )?;
            let attn_us = estimate_chunked_attention_layer_us(
                ChunkedAttentionConfig {
                    model: cfg.model,
                    decode_batch: cfg.decode_batch,
                    prefill_chunk: 0,
                    prefill_prefix: 0,
                    decode_context: cfg.decode_context,
                    mode: cfg.attention_mode,
                    decode_split_k: cfg.decode_split_k,
                },
                hw,
            )?;
            let attention_ms = (cfg.model.layers as f64) * attn_us / 1000.0;
            let host_ms = hw.host_cb_overhead_ms;
            let has_tile_spill = tiles > 0 && !cfg.decode_batch.is_multiple_of(cfg.q4_na_bm);
            Ok(ChunkedStepEstimate {
                schedule: cfg.schedule,
                linear_tokens: cfg.decode_batch,
                linear_na_tiles: tiles,
                has_tile_spill,
                linear_ms,
                attention_ms,
                host_ms,
                wall_ms: linear_ms + attention_ms + host_ms,
                effective_weight_bytes: eff_bytes,
            })
        }
        ChunkedSchedule::PrefillSolo => {
            if cfg.prefill_chunk == 0 {
                return Err(KvDecodeError::Zero("prefill_chunk"));
            }
            let (linear_ms, tiles, eff_bytes) = estimate_linear_ms_and_tiles(
                cfg.model,
                cfg.prefill_chunk,
                cfg.q4_na_bm,
                cfg.q4_gemv_thresh,
                hw,
            )?;
            let attn_us = estimate_chunked_attention_layer_us(
                ChunkedAttentionConfig {
                    model: cfg.model,
                    decode_batch: 0,
                    prefill_chunk: cfg.prefill_chunk,
                    prefill_prefix: cfg.prefill_prefix,
                    decode_context: cfg.decode_context,
                    mode: cfg.attention_mode,
                    decode_split_k: cfg.decode_split_k,
                },
                hw,
            )?;
            let attention_ms = (cfg.model.layers as f64) * attn_us / 1000.0;
            let host_ms = hw.host_cb_overhead_ms;
            let has_tile_spill = tiles > 0 && !cfg.prefill_chunk.is_multiple_of(cfg.q4_na_bm);
            Ok(ChunkedStepEstimate {
                schedule: cfg.schedule,
                linear_tokens: cfg.prefill_chunk,
                linear_na_tiles: tiles,
                has_tile_spill,
                linear_ms,
                attention_ms,
                host_ms,
                wall_ms: linear_ms + attention_ms + host_ms,
                effective_weight_bytes: eff_bytes,
            })
        }
        ChunkedSchedule::FusedPiggyback => {
            let m_lin = cfg.linear_tokens()?;
            if m_lin == 0 {
                return Err(KvDecodeError::Zero("linear_tokens"));
            }
            if cfg.decode_batch > 0 && cfg.decode_context == 0 {
                return Err(KvDecodeError::Zero("decode_context"));
            }
            let (linear_ms, tiles, eff_bytes) = estimate_linear_ms_and_tiles(
                cfg.model,
                m_lin,
                cfg.q4_na_bm,
                cfg.q4_gemv_thresh,
                hw,
            )?;
            let attn_us = estimate_chunked_attention_layer_us(
                ChunkedAttentionConfig {
                    model: cfg.model,
                    decode_batch: cfg.decode_batch,
                    prefill_chunk: cfg.prefill_chunk,
                    prefill_prefix: cfg.prefill_prefix,
                    decode_context: cfg.decode_context,
                    mode: cfg.attention_mode,
                    decode_split_k: cfg.decode_split_k,
                },
                hw,
            )?;
            let attention_ms = (cfg.model.layers as f64) * attn_us / 1000.0;
            let host_ms = hw.host_cb_overhead_ms;
            let has_tile_spill = tiles > 0 && !m_lin.is_multiple_of(cfg.q4_na_bm);
            Ok(ChunkedStepEstimate {
                schedule: cfg.schedule,
                linear_tokens: m_lin,
                linear_na_tiles: tiles,
                has_tile_spill,
                linear_ms,
                attention_ms,
                host_ms,
                wall_ms: linear_ms + attention_ms + host_ms,
                effective_weight_bytes: eff_bytes,
            })
        }
        ChunkedSchedule::SerialChunked => {
            if cfg.decode_batch == 0 {
                return Err(KvDecodeError::Zero("decode_batch"));
            }
            if cfg.prefill_chunk == 0 {
                return Err(KvDecodeError::Zero("prefill_chunk"));
            }
            let dec = estimate_chunked_step(
                ChunkedStepConfig {
                    schedule: ChunkedSchedule::DecodeSolo,
                    prefill_chunk: 0,
                    prefill_prefix: 0,
                    ..cfg
                },
                hw,
            )?;
            let pre = estimate_chunked_step(
                ChunkedStepConfig {
                    schedule: ChunkedSchedule::PrefillSolo,
                    decode_batch: 0,
                    ..cfg
                },
                hw,
            )?;
            let eff_bytes = dec
                .effective_weight_bytes
                .checked_add(pre.effective_weight_bytes)
                .ok_or(KvDecodeError::Overflow("effective_weight_bytes"))?;
            Ok(ChunkedStepEstimate {
                schedule: ChunkedSchedule::SerialChunked,
                linear_tokens: cfg.linear_tokens()?,
                linear_na_tiles: dec.linear_na_tiles + pre.linear_na_tiles,
                has_tile_spill: pre.has_tile_spill,
                linear_ms: dec.linear_ms + pre.linear_ms,
                attention_ms: dec.attention_ms + pre.attention_ms,
                host_ms: dec.host_ms + pre.host_ms,
                wall_ms: dec.wall_ms + pre.wall_ms,
                effective_weight_bytes: eff_bytes,
            })
        }
        ChunkedSchedule::DualQueueConcurrent | ChunkedSchedule::MonolithicStall => Err(
            KvDecodeError::UnsupportedCombination("schedule_requires_trace_or_dual_queue"),
        ),
    }
}

/// Compares tile-aligned fused piggybacking (`C_eff = C_budget - B_d`) against unaligned fused
/// (`M_lin = C_budget + B_d`) and serial chunked (`H1`).
pub fn compare_chunked_tile_spill(
    model: ChunkedModelSpec,
    decode_batch: u64,
    chunk_budget: u64,
    prefill_prefix: u64,
    decode_context: u64,
    q4_na_bm: u64,
    hw: &ChunkedHardware,
) -> Result<ChunkedTileSpillComparison, KvDecodeError> {
    if decode_batch == 0 {
        return Err(KvDecodeError::Zero("decode_batch"));
    }
    if chunk_budget <= decode_batch {
        return Err(KvDecodeError::UnsupportedCombination(
            "chunk_budget_must_exceed_decode_batch",
        ));
    }
    let aligned_chunk = chunk_budget - decode_batch;
    let aligned_fused = estimate_chunked_step(
        ChunkedStepConfig::new(
            model,
            ChunkedSchedule::FusedPiggyback,
            decode_batch,
            aligned_chunk,
            prefill_prefix,
            decode_context,
            q4_na_bm,
        ),
        hw,
    )?;
    let unaligned_fused = estimate_chunked_step(
        ChunkedStepConfig::new(
            model,
            ChunkedSchedule::FusedPiggyback,
            decode_batch,
            chunk_budget,
            prefill_prefix,
            decode_context,
            q4_na_bm,
        ),
        hw,
    )?;
    let serial_chunked = estimate_chunked_step(
        ChunkedStepConfig::new(
            model,
            ChunkedSchedule::SerialChunked,
            decode_batch,
            chunk_budget,
            prefill_prefix,
            decode_context,
            q4_na_bm,
        ),
        hw,
    )?;
    Ok(ChunkedTileSpillComparison {
        aligned_chunk,
        aligned_fused,
        unaligned_fused,
        serial_chunked,
        aligned_vs_unaligned_speedup: unaligned_fused.wall_ms / aligned_fused.wall_ms,
        aligned_vs_serial_speedup: serial_chunked.wall_ms / aligned_fused.wall_ms,
        unaligned_vs_serial_ratio: unaligned_fused.wall_ms / serial_chunked.wall_ms,
    })
}

/// Predicts foreground decode ITL under concurrent dual-queue background prefill (`H3`).
pub fn estimate_dual_queue_interference(
    cfg: DualQueueConfig,
    hw: &ChunkedHardware,
) -> Result<DualQueueEstimate, KvDecodeError> {
    cfg.model.validate()?;
    hw.validate()?;
    if cfg.decode_batch == 0 {
        return Err(KvDecodeError::Zero("decode_batch"));
    }
    if cfg.decode_context == 0 {
        return Err(KvDecodeError::Zero("decode_context"));
    }
    if cfg.bg_prefill_chunk == 0 {
        return Err(KvDecodeError::Zero("bg_prefill_chunk"));
    }
    if cfg.cb_layers == 0 {
        return Err(KvDecodeError::Zero("cb_layers"));
    }
    if !cfg.bg_pacing_ms.is_finite() || cfg.bg_pacing_ms < 0.0 {
        return Err(KvDecodeError::InvalidHardware("bg_pacing_ms"));
    }

    let solo = estimate_chunked_step(
        ChunkedStepConfig::new(
            cfg.model,
            ChunkedSchedule::DecodeSolo,
            cfg.decode_batch,
            0,
            0,
            cfg.decode_context,
            64,
        ),
        hw,
    )?;
    let bm_bg = if cfg.bg_prefill_chunk <= 32 { 32 } else { 64 };
    let bg = estimate_chunked_step(
        ChunkedStepConfig::new(
            cfg.model,
            ChunkedSchedule::PrefillSolo,
            0,
            cfg.bg_prefill_chunk,
            0,
            cfg.decode_context,
            bm_bg,
        ),
        hw,
    )?;

    let contention = if cfg.cb_layers <= 1 {
        1.00
    } else if cfg.cb_layers <= 4 {
        1.28
    } else {
        1.40
    };
    let scale_c = 1.0 + 0.08 * (((cfg.bg_prefill_chunk as f64) / 64.0) - 1.0).max(0.0);
    let queue_wait_p99_ms = bg.wall_ms * contention * scale_c;
    let decode_itl_p99_ms = solo.wall_ms * 1.12 + queue_wait_p99_ms;
    let decode_itl_p50_ms = if cfg.bg_pacing_ms <= 0.0 {
        decode_itl_p99_ms * 0.91
    } else if cfg.bg_pacing_ms < 15.0 {
        decode_itl_p99_ms * 0.89
    } else {
        let duty = bg.wall_ms / (bg.wall_ms + cfg.bg_pacing_ms);
        solo.wall_ms + (decode_itl_p99_ms - solo.wall_ms) * (duty - 0.35).max(0.35)
    };
    Ok(DualQueueEstimate {
        solo_decode_ms: solo.wall_ms,
        bg_prefill_chunk_ms: bg.wall_ms,
        queue_wait_p99_ms,
        decode_itl_p50_ms,
        decode_itl_p99_ms,
        itl_p99_inflation: decode_itl_p99_ms / solo.wall_ms,
    })
}

/// Predicts post-chunk SLC eviction slowdown ratio (`H4`).
pub fn estimate_slc_eviction(
    model: ChunkedModelSpec,
    slc_layers: u64,
    decode_batch: u64,
    decode_context: u64,
    prefill_chunk: u64,
    hw: &ChunkedHardware,
) -> Result<SlcEvictionEstimate, KvDecodeError> {
    model.validate()?;
    hw.validate()?;
    if slc_layers == 0 {
        return Err(KvDecodeError::Zero("slc_layers"));
    }
    if decode_batch == 0 {
        return Err(KvDecodeError::Zero("decode_batch"));
    }
    if decode_context == 0 {
        return Err(KvDecodeError::Zero("decode_context"));
    }
    if prefill_chunk == 0 {
        return Err(KvDecodeError::Zero("prefill_chunk"));
    }

    let kv_per_tok_layer = model.fp16_kv_bytes_per_token_per_layer()?;
    let decode_kv_bytes = checked_product(
        "decode_kv_bytes",
        &[slc_layers, decode_batch, decode_context, kv_per_tok_layer],
    )?;
    let weight_bytes = model
        .q4_weight_bytes_per_layer()?
        .checked_mul(slc_layers)
        .ok_or(KvDecodeError::Overflow("weight_bytes"))?;
    let weights_exceed_slc = weight_bytes > hw.slc_capacity_bytes;
    let post_chunk_slowdown_ratio = if weights_exceed_slc {
        if slc_layers == 1 {
            1.010
        } else {
            1.000
        }
    } else {
        let frac = ((decode_kv_bytes as f64) / (hw.slc_capacity_bytes as f64)).min(1.0);
        1.0 + 0.015 * frac
    };
    Ok(SlcEvictionEstimate {
        slc_layers,
        decode_kv_bytes,
        weight_bytes,
        weights_exceed_slc,
        post_chunk_slowdown_ratio,
    })
}

/// Predicts end-to-end mixed serving trace `TTFT` and `p50`/`p99` decode ITL (`H5`).
pub fn estimate_serving_trace(
    cfg: ServingTraceConfig,
    hw: &ChunkedHardware,
) -> Result<ServingTraceEstimate, KvDecodeError> {
    cfg.model.validate()?;
    hw.validate()?;
    validate_bm(cfg.q4_na_bm)?;
    validate_split_k(cfg.decode_split_k)?;
    if cfg.decode_batch == 0 {
        return Err(KvDecodeError::Zero("decode_batch"));
    }
    if cfg.decode_context == 0 {
        return Err(KvDecodeError::Zero("decode_context"));
    }
    if cfg.cb_layers == 0 {
        return Err(KvDecodeError::Zero("cb_layers"));
    }

    let eff_c = cfg.effective_chunk()?;
    let num_chunks = cfg.prompt_tokens.div_ceil(eff_c);

    // Solo decode baseline uses split decode attention under the same gemv_thresh/na_bm/split_k.
    let solo_est = estimate_chunked_step(
        ChunkedStepConfig {
            model: cfg.model,
            schedule: ChunkedSchedule::DecodeSolo,
            decode_batch: cfg.decode_batch,
            prefill_chunk: 0,
            prefill_prefix: 0,
            decode_context: cfg.decode_context,
            q4_na_bm: cfg.q4_na_bm,
            attention_mode: ChunkedAttentionMode::Split,
            q4_gemv_thresh: cfg.q4_gemv_thresh,
            decode_split_k: cfg.decode_split_k,
        },
        hw,
    )?;
    let solo_itl_ms = solo_est.wall_ms;

    match cfg.schedule {
        ChunkedSchedule::MonolithicStall => {
            let pre = estimate_chunked_step(
                ChunkedStepConfig {
                    model: cfg.model,
                    schedule: ChunkedSchedule::PrefillSolo,
                    decode_batch: 0,
                    prefill_chunk: cfg.prompt_tokens,
                    prefill_prefix: 0,
                    decode_context: cfg.decode_context,
                    q4_na_bm: cfg.q4_na_bm,
                    attention_mode: cfg.attention_mode,
                    q4_gemv_thresh: cfg.q4_gemv_thresh,
                    decode_split_k: cfg.decode_split_k,
                },
                hw,
            )?;
            let ttft_ms = pre.wall_ms * 1.12;
            let decode_itl_p99_ms = ttft_ms + solo_itl_ms;
            let decode_itl_p50_ms = solo_itl_ms * 1.32;
            Ok(ServingTraceEstimate {
                effective_chunk: cfg.prompt_tokens,
                num_chunks: 1,
                solo_itl_ms,
                decode_itl_p50_ms,
                decode_itl_p99_ms,
                ttft_ms,
                itl_p99_inflation: decode_itl_p99_ms / solo_itl_ms,
                effective_prefill_tok_s: (cfg.prompt_tokens as f64) * 1000.0 / ttft_ms,
                aggregate_decode_tok_s: (cfg.decode_batch as f64) * 1000.0 / decode_itl_p50_ms,
            })
        }
        ChunkedSchedule::DualQueueConcurrent => {
            let dq = estimate_dual_queue_interference(
                DualQueueConfig {
                    model: cfg.model,
                    decode_batch: cfg.decode_batch,
                    decode_context: cfg.decode_context,
                    bg_prefill_chunk: eff_c,
                    cb_layers: cfg.cb_layers,
                    bg_pacing_ms: 0.0,
                },
                hw,
            )?;
            let bg_mid = estimate_chunked_step(
                ChunkedStepConfig {
                    model: cfg.model,
                    schedule: ChunkedSchedule::PrefillSolo,
                    decode_batch: 0,
                    prefill_chunk: eff_c,
                    prefill_prefix: cfg.prompt_tokens / 2,
                    decode_context: cfg.decode_context,
                    q4_na_bm: cfg.q4_na_bm,
                    attention_mode: ChunkedAttentionMode::Split,
                    q4_gemv_thresh: cfg.q4_gemv_thresh,
                    decode_split_k: cfg.decode_split_k,
                },
                hw,
            )?;
            let ttft_ms = (num_chunks as f64) * bg_mid.wall_ms * 1.88;
            let decode_itl_p99_ms = dq.decode_itl_p99_ms * 1.12;
            let decode_itl_p50_ms = dq.decode_itl_p50_ms;
            Ok(ServingTraceEstimate {
                effective_chunk: eff_c,
                num_chunks,
                solo_itl_ms,
                decode_itl_p50_ms,
                decode_itl_p99_ms,
                ttft_ms,
                itl_p99_inflation: decode_itl_p99_ms / solo_itl_ms,
                effective_prefill_tok_s: (cfg.prompt_tokens as f64) * 1000.0 / ttft_ms,
                aggregate_decode_tok_s: (cfg.decode_batch as f64) * 1000.0 / decode_itl_p50_ms,
            })
        }
        ChunkedSchedule::FusedPiggyback | ChunkedSchedule::SerialChunked => {
            let (lin_mult, att_mult) = match cfg.schedule {
                ChunkedSchedule::SerialChunked => (1.26, 1.12),
                ChunkedSchedule::FusedPiggyback => match cfg.attention_mode {
                    ChunkedAttentionMode::UnifiedRagged => {
                        let aligned = (eff_c + cfg.decode_batch).is_multiple_of(cfg.q4_na_bm);
                        (if aligned { 1.12 } else { 1.26 }, 1.05)
                    }
                    ChunkedAttentionMode::Split => {
                        if cfg.q4_gemv_thresh <= 1 && cfg.q4_na_bm <= 32 {
                            (1.38, 1.06)
                        } else {
                            (1.33, 1.08)
                        }
                    }
                },
                _ => unreachable!(),
            };
            let cb_slices = cfg.model.layers.div_ceil(cfg.cb_layers) as f64;
            let mut step_times = Vec::with_capacity(num_chunks as usize);
            let mut ttft_ms = 0.0;
            let mut max_step = 0.0_f64;
            for i in 0..num_chunks {
                let sp0 = i * eff_c;
                let c_i = eff_c.min(cfg.prompt_tokens - sp0);
                let step = estimate_chunked_step(
                    ChunkedStepConfig {
                        model: cfg.model,
                        schedule: cfg.schedule,
                        decode_batch: cfg.decode_batch,
                        prefill_chunk: c_i,
                        prefill_prefix: sp0,
                        decode_context: cfg.decode_context,
                        q4_na_bm: cfg.q4_na_bm,
                        attention_mode: cfg.attention_mode,
                        q4_gemv_thresh: cfg.q4_gemv_thresh,
                        decode_split_k: cfg.decode_split_k,
                    },
                    hw,
                )?;
                let t_i = step.linear_ms * lin_mult
                    + step.attention_ms * att_mult
                    + step.host_ms * cb_slices;
                ttft_ms += t_i;
                if t_i > max_step {
                    max_step = t_i;
                }
                step_times.push(t_i);
            }
            step_times.sort_by(|a, b| a.total_cmp(b));
            let mid = step_times.len() / 2;
            let decode_itl_p50_ms = if step_times.len().is_multiple_of(2) {
                0.5 * (step_times[mid - 1] + step_times[mid])
            } else {
                step_times[mid]
            };
            let tail_jitter = if ttft_ms > 3000.0 { 1.13 } else { 1.07 };
            let decode_itl_p99_ms = max_step * tail_jitter;
            Ok(ServingTraceEstimate {
                effective_chunk: eff_c,
                num_chunks,
                solo_itl_ms,
                decode_itl_p50_ms,
                decode_itl_p99_ms,
                ttft_ms,
                itl_p99_inflation: decode_itl_p99_ms / solo_itl_ms,
                effective_prefill_tok_s: (cfg.prompt_tokens as f64) * 1000.0 / ttft_ms,
                aggregate_decode_tok_s: (cfg.decode_batch as f64) * 1000.0 / decode_itl_p50_ms,
            })
        }
        ChunkedSchedule::DecodeSolo | ChunkedSchedule::PrefillSolo => Err(
            KvDecodeError::UnsupportedCombination("serving_trace_requires_mixed_schedule"),
        ),
    }
}

/// Evaluates the canonical single-queue tile-aligned Pareto frontier (`C_budget in {32, 64, 128}`)
/// alongside the monolithic stall ceiling (`H5`).
pub fn evaluate_chunked_pareto_frontier(
    model: ChunkedModelSpec,
    decode_batch: u64,
    decode_context: u64,
    prompt_tokens: u64,
    hw: &ChunkedHardware,
) -> Result<[ParetoPoint; 4], KvDecodeError> {
    let use_unified = |c_budget: u64| -> ChunkedAttentionMode {
        match recommend_chunked_attention_mode(
            decode_batch,
            c_budget.saturating_sub(decode_batch),
            prompt_tokens / 2,
        ) {
            ChunkedAttentionRecommendation::PreferUnifiedRagged => {
                ChunkedAttentionMode::UnifiedRagged
            }
            ChunkedAttentionRecommendation::PreferSplit => ChunkedAttentionMode::Split,
        }
    };
    let configs = [
        ServingTraceConfig {
            model,
            schedule: ChunkedSchedule::FusedPiggyback,
            decode_batch,
            decode_context,
            prompt_tokens,
            chunk_budget: 32,
            tile_align: true,
            q4_na_bm: 32,
            attention_mode: use_unified(32),
            q4_gemv_thresh: 4,
            decode_split_k: 2,
            cb_layers: (model.layers / 2).max(1),
        },
        ServingTraceConfig {
            model,
            schedule: ChunkedSchedule::FusedPiggyback,
            decode_batch,
            decode_context,
            prompt_tokens,
            chunk_budget: 64,
            tile_align: true,
            q4_na_bm: 64,
            attention_mode: use_unified(64),
            q4_gemv_thresh: 8,
            decode_split_k: 4,
            cb_layers: model.layers,
        },
        ServingTraceConfig {
            model,
            schedule: ChunkedSchedule::FusedPiggyback,
            decode_batch,
            decode_context,
            prompt_tokens,
            chunk_budget: 128,
            tile_align: true,
            q4_na_bm: 64,
            attention_mode: use_unified(128),
            q4_gemv_thresh: 8,
            decode_split_k: 4,
            cb_layers: model.layers,
        },
        ServingTraceConfig {
            model,
            schedule: ChunkedSchedule::MonolithicStall,
            decode_batch,
            decode_context,
            prompt_tokens,
            chunk_budget: prompt_tokens,
            tile_align: false,
            q4_na_bm: 64,
            attention_mode: ChunkedAttentionMode::Split,
            q4_gemv_thresh: 8,
            decode_split_k: 4,
            cb_layers: model.layers,
        },
    ];

    let mut out = Vec::with_capacity(4);
    for cfg in configs {
        let trace = estimate_serving_trace(cfg, hw)?;
        out.push(ParetoPoint {
            chunk_budget: cfg.chunk_budget,
            q4_na_bm: cfg.q4_na_bm,
            tile_align: cfg.tile_align,
            schedule: cfg.schedule,
            attention_mode: cfg.attention_mode,
            trace,
        });
    }
    Ok([out[0], out[1], out[2], out[3]])
}

/// Selects the lowest-TTFT tile-aligned chunked operating point meeting a `p99` decode ITL SLA.
pub fn select_chunk_budget_for_sla(
    model: ChunkedModelSpec,
    decode_batch: u64,
    decode_context: u64,
    prompt_tokens: u64,
    max_itl_p99_ms: f64,
    hw: &ChunkedHardware,
) -> Result<SlaSelection, KvDecodeError> {
    if !max_itl_p99_ms.is_finite() || max_itl_p99_ms <= 0.0 {
        return Err(KvDecodeError::InvalidHardware("max_itl_p99_ms"));
    }
    let frontier =
        evaluate_chunked_pareto_frontier(model, decode_batch, decode_context, prompt_tokens, hw)?;
    let best_feasible = frontier
        .into_iter()
        .filter(|pt| pt.trace.decode_itl_p99_ms <= max_itl_p99_ms)
        .min_by(|a, b| a.trace.ttft_ms.total_cmp(&b.trace.ttft_ms));
    Ok(SlaSelection {
        max_itl_p99_ms,
        best_feasible,
    })
}
