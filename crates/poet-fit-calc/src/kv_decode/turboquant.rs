//! Sub-4-bit affine and TurboQuant (Walsh-Hadamard + Lloyd-Max + QJL) KV-cache roofline model
//! calibrated for Apple Silicon Metal 4 GPUs.
//!
//! Grounded in `materith/gpu/turboquant-kv-metal4-roofline` (`c62903e`, batch
//! `20270101T162604-ccff`, 267/267 interleaved runs on Apple M5 Pro Metal 4, `H_q = 32`,
//! `H_kv = 8/4`, `D = 128`) and cross-checked against
//! `ordinith/coreml/turboquant-kv-dispatch-and-qjl-gating-policy` (`15c2dfc`, batch
//! `20270101T191307-8721`).
//!
//! Captures:
//! - Exact K+V storage per token per KV head (`512`, `144`, `80`, `68`, `86`, `100`, `118`, `132`
//!   bytes at `D = 128`), where 1-bit QJL adds `D/8 + 2 = 18 B` to keys only.
//! - The `Q = 1` ALU dequantization wall on Apple M5 Pro (no `FEAT_LUT`): 1-bit QJL adds
//!   `+29.6–35.3%` ALU overhead (`tq_2b_qjl` / `tq_3b_qjl` slower than `FP16`), pure-LUT
//!   `tq_2b` (`1.18x`) and `tq_4b` (`1.15x`) beat `FP16` and `aff_q4` at GQA `4:1`, and at
//!   GQA `8:1` (`H_kv = 4`) `FP16` enters the compute ridge and beats `aff_q4` and QJL formats.
//! - Deferred output-space inverse FWHT `R^T` (`1.41–1.52x` faster than naive per-token `R^T`
//!   in `16L S = 16384` rotating DRAM), 32-byte TG-SRAM LUT vs register-select LUT (`1.19x`),
//!   and planar `2+1`-bit vs interleaved 3-bit packing (`1.18x`).
//! - Tile-quantized Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d<32,64,64>`) `Q*`
//!   crossover (`Q* = 8` for `tq_3b_qjl`, scaling to `4.75x` at `Q = 64`, vs `Q* in (8, 32]`
//!   for `FP16`).
//! - Explicit short-burst (`< 3 ms`) GPU DVFS P-state bimodality risk classification.

use super::{AttentionHardware, AttentionShape, KvDecodeError, KvPrecision};

/// Hardware calibration constants for sub-4-bit affine and TurboQuant Metal 4 KV attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboQuantHardware {
    /// Sustained rotated Split-KV DRAM streaming bandwidth in decimal `GB/s` (`193.0`).
    pub dram_bandwidth_gbps: f64,
    /// Fixed per-layer Split-KV SIMD dispatch, query FWHT, reduction, and deferred output-space
    /// `R^T` overhead in microseconds (`15.5`).
    pub simd_launch_overhead_us: f64,
    /// Fixed per-layer Metal 4 NA fused `matmul2d` launch overhead in microseconds (`4.0`).
    pub na_launch_overhead_us: f64,
    /// Metal 4 NA query tile width `BM` in tokens (`32`), governing tile quantization
    /// `Q_eff = ceil(Q / BM) * BM`.
    pub na_bm_tokens: u64,
    /// Total burst duration threshold in microseconds (`3_000.0` = `3.0 ms`) below which Apple
    /// Silicon GPU DVFS P-state bimodality risk is flagged.
    pub dvfs_boost_lock_threshold_us: f64,
    /// `FP16` Split-KV SIMD compute ceiling at `Q = 1` in `GFLOP/s` (`895.0`).
    pub fp16_simd_q1_ridge_gflops: f64,
    /// `FP16` Split-KV SIMD compute ceiling amortized across large `Q` in `GFLOP/s` (`1140.0`).
    pub fp16_simd_multi_q_ridge_gflops: f64,
    /// `aff_q4` (`Q4_0`, `gs = 32`) Split-KV SIMD dequant+softmax ridge in `GFLOP/s` (`775.0`).
    pub aff_q4_simd_ridge_gflops: f64,
    /// `aff_q2` (`Q2_0`, `gs = 32`) Split-KV SIMD dequant+softmax ridge in `GFLOP/s` (`812.0`).
    pub aff_q2_simd_ridge_gflops: f64,
    /// Pure-LUT `tq_2b` Split-KV SIMD ridge in `GFLOP/s` (`917.0`).
    pub tq_2b_simd_ridge_gflops: f64,
    /// Pure-LUT `tq_3b` (planar 2+1-bit) Split-KV SIMD ridge in `GFLOP/s` (`695.0`).
    pub tq_3b_simd_ridge_gflops: f64,
    /// Pure-LUT `tq_4b` (nibble-aligned) Split-KV SIMD ridge in `GFLOP/s` (`898.0`).
    pub tq_4b_simd_ridge_gflops: f64,
    /// `tq_2b_qjl` (2-bit LUT + 1-bit QJL) Split-KV SIMD ridge in `GFLOP/s` (`678.0`).
    pub tq_2b_qjl_simd_ridge_gflops: f64,
    /// `tq_3b_qjl` (3-bit planar LUT + 1-bit QJL) Split-KV SIMD ridge in `GFLOP/s` (`531.0`).
    pub tq_3b_qjl_simd_ridge_gflops: f64,
    /// Effective compute ridge in `GFLOP/s` (`1200.0`) for naive per-token inverse FWHT `R^T`
    /// added in series to Split-KV SIMD compute time when [`InverseRotationMode::NaivePerToken`]
    /// is selected.
    pub per_token_inv_fwht_ridge_gflops: f64,
    /// Compute slowdown multiplier (`>= 1.0`, calibrated `1.19`) for register-select LUT vs
    /// 32-byte threadgroup SRAM LUT.
    pub register_lut_slowdown_factor: f64,
    /// Compute slowdown multiplier (`>= 1.0`, calibrated `1.181`) for interleaved 3-bit packing vs
    /// planar `2+1`-bit packing on 3-bit TurboQuant formats.
    pub interleaved_3bit_slowdown_factor: f64,
    /// `FP16` Metal 4 NA (`BM = 32` tiled) effective compute ridge in `TFLOP/s` (`3.55`).
    pub fp16_na_tflops: f64,
    /// `aff_q4` Metal 4 NA effective compute ridge in `TFLOP/s` (`3.55`).
    pub aff_q4_na_tflops: f64,
    /// `aff_q2` Metal 4 NA effective compute ridge in `TFLOP/s` (`3.10`).
    pub aff_q2_na_tflops: f64,
    /// `tq_2b` Metal 4 NA effective compute ridge in `TFLOP/s` (`3.30`).
    pub tq_2b_na_tflops: f64,
    /// `tq_3b` Metal 4 NA effective compute ridge in `TFLOP/s` (`3.05`).
    pub tq_3b_na_tflops: f64,
    /// `tq_4b` Metal 4 NA effective compute ridge in `TFLOP/s` (`3.40`).
    pub tq_4b_na_tflops: f64,
    /// `tq_2b_qjl` Metal 4 NA effective compute ridge in `TFLOP/s` (`2.63`).
    pub tq_2b_qjl_na_tflops: f64,
    /// `tq_3b_qjl` Metal 4 NA effective compute ridge in `TFLOP/s` (`2.55`).
    pub tq_3b_qjl_na_tflops: f64,
}

impl TurboQuantHardware {
    /// Apple M5 Pro 16-core Metal 4 GPU calibration grounded in
    /// `materith/gpu/turboquant-kv-metal4-roofline` (`batch 20270101T162604-ccff`, 267/267 runs).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            dram_bandwidth_gbps: 193.0,
            simd_launch_overhead_us: 15.5,
            na_launch_overhead_us: 4.0,
            na_bm_tokens: 32,
            dvfs_boost_lock_threshold_us: 3_000.0,
            fp16_simd_q1_ridge_gflops: 895.0,
            fp16_simd_multi_q_ridge_gflops: 1_140.0,
            aff_q4_simd_ridge_gflops: 775.0,
            aff_q2_simd_ridge_gflops: 812.0,
            tq_2b_simd_ridge_gflops: 917.0,
            tq_3b_simd_ridge_gflops: 695.0,
            tq_4b_simd_ridge_gflops: 898.0,
            tq_2b_qjl_simd_ridge_gflops: 678.0,
            tq_3b_qjl_simd_ridge_gflops: 531.0,
            per_token_inv_fwht_ridge_gflops: 1_200.0,
            register_lut_slowdown_factor: 1.19,
            interleaved_3bit_slowdown_factor: 1.181,
            fp16_na_tflops: 3.55,
            aff_q4_na_tflops: 3.55,
            aff_q2_na_tflops: 3.10,
            tq_2b_na_tflops: 3.30,
            tq_3b_na_tflops: 3.05,
            tq_4b_na_tflops: 3.40,
            tq_2b_qjl_na_tflops: 2.63,
            tq_3b_qjl_na_tflops: 2.55,
        }
    }

    /// Validates that every calibration constant is finite and physically valid.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        let positive = [
            ("turboquant.dram_bandwidth_gbps", self.dram_bandwidth_gbps),
            (
                "turboquant.fp16_simd_q1_ridge_gflops",
                self.fp16_simd_q1_ridge_gflops,
            ),
            (
                "turboquant.fp16_simd_multi_q_ridge_gflops",
                self.fp16_simd_multi_q_ridge_gflops,
            ),
            (
                "turboquant.aff_q4_simd_ridge_gflops",
                self.aff_q4_simd_ridge_gflops,
            ),
            (
                "turboquant.aff_q2_simd_ridge_gflops",
                self.aff_q2_simd_ridge_gflops,
            ),
            (
                "turboquant.tq_2b_simd_ridge_gflops",
                self.tq_2b_simd_ridge_gflops,
            ),
            (
                "turboquant.tq_3b_simd_ridge_gflops",
                self.tq_3b_simd_ridge_gflops,
            ),
            (
                "turboquant.tq_4b_simd_ridge_gflops",
                self.tq_4b_simd_ridge_gflops,
            ),
            (
                "turboquant.tq_2b_qjl_simd_ridge_gflops",
                self.tq_2b_qjl_simd_ridge_gflops,
            ),
            (
                "turboquant.tq_3b_qjl_simd_ridge_gflops",
                self.tq_3b_qjl_simd_ridge_gflops,
            ),
            (
                "turboquant.per_token_inv_fwht_ridge_gflops",
                self.per_token_inv_fwht_ridge_gflops,
            ),
            ("turboquant.fp16_na_tflops", self.fp16_na_tflops),
            ("turboquant.aff_q4_na_tflops", self.aff_q4_na_tflops),
            ("turboquant.aff_q2_na_tflops", self.aff_q2_na_tflops),
            ("turboquant.tq_2b_na_tflops", self.tq_2b_na_tflops),
            ("turboquant.tq_3b_na_tflops", self.tq_3b_na_tflops),
            ("turboquant.tq_4b_na_tflops", self.tq_4b_na_tflops),
            ("turboquant.tq_2b_qjl_na_tflops", self.tq_2b_qjl_na_tflops),
            ("turboquant.tq_3b_qjl_na_tflops", self.tq_3b_qjl_na_tflops),
        ];
        for (name, val) in positive {
            if !val.is_finite() || val <= 0.0 {
                return Err(KvDecodeError::InvalidHardware(name));
            }
        }
        let non_negative = [
            (
                "turboquant.simd_launch_overhead_us",
                self.simd_launch_overhead_us,
            ),
            (
                "turboquant.na_launch_overhead_us",
                self.na_launch_overhead_us,
            ),
            (
                "turboquant.dvfs_boost_lock_threshold_us",
                self.dvfs_boost_lock_threshold_us,
            ),
        ];
        for (name, val) in non_negative {
            if !val.is_finite() || val < 0.0 {
                return Err(KvDecodeError::InvalidHardware(name));
            }
        }
        if self.na_bm_tokens == 0 {
            return Err(KvDecodeError::InvalidHardware("turboquant.na_bm_tokens"));
        }
        if !self.register_lut_slowdown_factor.is_finite() || self.register_lut_slowdown_factor < 1.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "turboquant.register_lut_slowdown_factor",
            ));
        }
        if !self.interleaved_3bit_slowdown_factor.is_finite()
            || self.interleaved_3bit_slowdown_factor < 1.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "turboquant.interleaved_3bit_slowdown_factor",
            ));
        }
        Ok(())
    }

    /// Split-KV SIMD compute ceiling in `GFLOP/s` for a given precision and query count `Q`.
    pub fn simd_ridge_gflops(
        &self,
        precision: KvPrecision,
        query_len: u64,
    ) -> Result<f64, KvDecodeError> {
        match precision {
            KvPrecision::Fp16 => {
                let q = query_len.max(1) as f64;
                Ok(self.fp16_simd_q1_ridge_gflops
                    + (self.fp16_simd_multi_q_ridge_gflops - self.fp16_simd_q1_ridge_gflops)
                        * (1.0 - 1.0 / q))
            }
            KvPrecision::AffQ4 => Ok(self.aff_q4_simd_ridge_gflops),
            KvPrecision::AffQ2 => Ok(self.aff_q2_simd_ridge_gflops),
            KvPrecision::Tq2b => Ok(self.tq_2b_simd_ridge_gflops),
            KvPrecision::Tq3b => Ok(self.tq_3b_simd_ridge_gflops),
            KvPrecision::Tq4b => Ok(self.tq_4b_simd_ridge_gflops),
            KvPrecision::Tq2bQjl => Ok(self.tq_2b_qjl_simd_ridge_gflops),
            KvPrecision::Tq3bQjl => Ok(self.tq_3b_qjl_simd_ridge_gflops),
            KvPrecision::Int8PerHeadToken => Err(KvDecodeError::UnsupportedCombination(
                "turboquant_roofline_excludes_int8_per_head_token",
            )),
        }
    }

    /// Metal 4 NA (`matmul2d<32,64,64>`) effective compute ridge in `TFLOP/s`.
    pub fn na_tflops(&self, precision: KvPrecision) -> Result<f64, KvDecodeError> {
        match precision {
            KvPrecision::Fp16 => Ok(self.fp16_na_tflops),
            KvPrecision::AffQ4 => Ok(self.aff_q4_na_tflops),
            KvPrecision::AffQ2 => Ok(self.aff_q2_na_tflops),
            KvPrecision::Tq2b => Ok(self.tq_2b_na_tflops),
            KvPrecision::Tq3b => Ok(self.tq_3b_na_tflops),
            KvPrecision::Tq4b => Ok(self.tq_4b_na_tflops),
            KvPrecision::Tq2bQjl => Ok(self.tq_2b_qjl_na_tflops),
            KvPrecision::Tq3bQjl => Ok(self.tq_3b_qjl_na_tflops),
            KvPrecision::Int8PerHeadToken => Err(KvDecodeError::UnsupportedCombination(
                "turboquant_roofline_excludes_int8_per_head_token",
            )),
        }
    }
}

/// Execution kernel path evaluated by [`estimate_turboquant_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurboQuantKernel {
    /// Split-KV SIMD kernel (optimal for single-token `Q = 1` and small-`Q` decode).
    SplitKvSimd,
    /// Fused Metal 4 Neural Accelerator `mpp::tensor_ops::matmul2d<32,64,64>` kernel
    /// (optimal for speculative verify and chunked prefill above `Q*`).
    Metal4Na,
}

/// Where the inverse Walsh-Hadamard rotation `R^T` is applied for TurboQuant values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InverseRotationMode {
    /// Deferred single output-space `R^T O_rot` during Split-KV reduction (`1.41–1.52x` faster).
    DeferredOutputSpace,
    /// Naive per-token `R^T` applied to every value vector inside the inner attention loop.
    NaivePerToken,
}

/// Lloyd-Max codebook lookup table placement for TurboQuant SIMD dequantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutStorageMode {
    /// 32-byte threadgroup SRAM lookup table (`1.19x` faster on M5 Pro).
    ThreadgroupSram,
    /// Register-select conditional chain (ablation control).
    RegisterSelect,
}

/// Bit-packing layout for 3-bit TurboQuant (`tq_3b` and `tq_3b_qjl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pack3BitMode {
    /// Planar `2+1`-bit split layout (`1.18x` faster than interleaved 3-bit).
    Planar2Plus1,
    /// Interleaved 3-bit packed layout (ablation control).
    Interleaved3Bit,
}

/// Microarchitectural kernel configuration options for TurboQuant estimation and ablations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurboQuantOptions {
    /// Output-space vs per-token inverse FWHT `R^T` placement.
    pub inverse_rotation: InverseRotationMode,
    /// Codebook lookup table placement.
    pub lut_storage: LutStorageMode,
    /// 3-bit packing layout (applies to `Tq3b` and `Tq3bQjl`).
    pub pack3: Pack3BitMode,
}

impl TurboQuantOptions {
    /// Default optimized Metal 4 TurboQuant schedule (`DeferredOutputSpace`, `ThreadgroupSram`,
    /// `Planar2Plus1`).
    pub const fn default_optimized() -> Self {
        Self {
            inverse_rotation: InverseRotationMode::DeferredOutputSpace,
            lut_storage: LutStorageMode::ThreadgroupSram,
            pack3: Pack3BitMode::Planar2Plus1,
        }
    }
}

/// Dominant physical bottleneck for a sub-4-bit affine or TurboQuant attention step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurboQuantRegime {
    /// Split-KV SIMD dominated by LPDDR5X DRAM KV streaming bandwidth.
    SimdMemoryBandwidth,
    /// Split-KV SIMD dominated by inline ALU dequantization / QJL / scalar online-softmax wall.
    SimdAluDequantWall,
    /// Metal 4 NA padded to a single `BM` query tile (`Q < BM`, under-utilizing query rows).
    Metal4NaTileBound,
    /// Metal 4 NA operating on full `BM` tiles (`Q >= BM`), compute-ridge bound.
    Metal4NaComputeRidge,
}

/// GPU DVFS P-state bimodality risk classification based on total burst duration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DvfsBimodalityRisk {
    /// Total burst duration meets or exceeds the boost-lock threshold (`>= 3.0 ms` on M5 Pro).
    BoostLocked,
    /// Total burst duration is shorter than the boost-lock threshold (`< 3.0 ms` on M5 Pro),
    /// where occasional `~1.6x` GPU DVFS P-state bimodality can dominate short-burst noise.
    ShortBurstBimodalRisk,
}

/// Practical latency-vs-capacity verdict comparing a candidate precision against `FP16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurboQuantVerdict {
    /// Baseline `FP16` format.
    BaselineFp16,
    /// Candidate shrinks KV memory AND beats `FP16` latency.
    LatencyAndCapacityWin,
    /// Candidate shrinks KV memory, but the ALU dequantization / QJL wall makes it slower than
    /// `FP16` (capacity win only).
    CapacityWinOnlyAluWall,
}

/// Roofline estimate for sub-4-bit affine or TurboQuant attention on Metal 4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboQuantEstimate {
    /// KV storage precision evaluated.
    pub precision: KvPrecision,
    /// Execution kernel evaluated.
    pub kernel: TurboQuantKernel,
    /// Microarchitectural kernel options evaluated.
    pub options: TurboQuantOptions,
    /// Combined K+V bytes stored per token per KV head (`512`, `144`, `80`, `68`, `86`, `100`,
    /// `118`, `132` at `D = 128`).
    pub bytes_per_token_per_kv_head: u64,
    /// KV bytes read per transformer layer.
    pub kv_bytes_per_layer: u64,
    /// Total KV bytes read across all `layers`.
    pub total_kv_bytes: u64,
    /// Effective attention FLOPs per layer (`4 * q_heads * query_len * seq_len * head_dim`,
    /// halved if `causal`).
    pub attention_flops_per_layer: u64,
    /// Memory-bandwidth time component per layer in microseconds.
    pub memory_time_per_layer_us: f64,
    /// Compute / ALU-dequantization time component per layer in microseconds.
    pub compute_time_per_layer_us: f64,
    /// Predicted per-layer latency in microseconds.
    pub estimated_per_layer_us: f64,
    /// Predicted total burst latency across all `layers` in microseconds.
    pub estimated_total_us: f64,
    /// Predicted effective KV streaming bandwidth in decimal `GB/s`.
    pub effective_bandwidth_gbps: f64,
    /// Predicted effective attention throughput in `TFLOP/s`.
    pub effective_tflops: f64,
    /// Dominant physical bottleneck regime.
    pub regime: TurboQuantRegime,
    /// Explicit short-burst (`< 3 ms`) GPU DVFS P-state bimodality risk flag.
    pub dvfs_risk: DvfsBimodalityRisk,
}

/// Side-by-side comparison of a sub-4-bit affine or TurboQuant precision against `FP16`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboQuantVsFp16Comparison {
    /// Baseline `FP16` estimate on the same shape and kernel.
    pub fp16: TurboQuantEstimate,
    /// Candidate precision estimate.
    pub candidate: TurboQuantEstimate,
    /// Predicted latency speedup (`fp16_us / candidate_us`; `< 1.0` means slower than `FP16`).
    pub speedup_vs_fp16: f64,
    /// KV footprint ratio (`candidate_bytes / fp16_bytes`).
    pub kv_bytes_ratio: f64,
    /// KV compression factor (`fp16_bytes / candidate_bytes`).
    pub compression_ratio: f64,
    /// Practical latency-vs-capacity sizing verdict.
    pub verdict: TurboQuantVerdict,
}

/// Side-by-side comparison of deferred output-space `R^T` vs naive per-token `R^T`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotationComparison {
    /// Optimized deferred output-space inverse FWHT `R^T` estimate.
    pub deferred: TurboQuantEstimate,
    /// Naive per-token inverse FWHT `R^T` estimate.
    pub naive_per_token: TurboQuantEstimate,
    /// Speedup of deferred over naive (`naive_us / deferred_us`).
    pub deferred_speedup: f64,
    /// Per-layer microseconds saved by deferring `R^T` to output space.
    pub saved_per_layer_us: f64,
}

/// Side-by-side comparison isolating the 1-bit QJL ALU latency tax over a pure-LUT format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QjlOverheadComparison {
    /// Pure-LUT baseline (`Tq2b` or `Tq3b`).
    pub pure_lut: TurboQuantEstimate,
    /// QJL-augmented counterpart (`Tq2bQjl` or `Tq3bQjl`).
    pub with_qjl: TurboQuantEstimate,
    /// Relative per-layer latency tax in percent (`100 * (with_qjl / pure_lut - 1)`).
    pub latency_tax_pct: f64,
    /// Additional K-vector QJL metadata bytes per token per KV head (`head_dim / 8 + 2`).
    pub extra_bytes_per_token_per_kv_head: u64,
}

/// Single `query_len` point in a Split-KV SIMD vs Metal 4 NA crossover sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboQuantCrossoverPoint {
    /// Query length (`Q`) evaluated.
    pub query_len: u64,
    /// Split-KV SIMD estimate at `query_len`.
    pub simd: TurboQuantEstimate,
    /// Metal 4 NA estimate at `query_len`.
    pub metal4_na: TurboQuantEstimate,
    /// Speedup of Metal 4 NA over Split-KV SIMD (`simd_us / na_us`; `> 1.0` means NA wins).
    pub na_speedup_vs_simd: f64,
    /// `true` when Metal 4 NA strictly beats Split-KV SIMD.
    pub na_wins: bool,
}

/// Complete Split-KV SIMD vs Metal 4 NA crossover sweep report.
#[derive(Clone, Debug, PartialEq)]
pub struct TurboQuantCrossoverReport {
    /// KV storage precision swept.
    pub precision: KvPrecision,
    /// Microarchitectural kernel options swept.
    pub options: TurboQuantOptions,
    /// Per-`Q` points in the exact order requested.
    pub points: Vec<TurboQuantCrossoverPoint>,
    /// First `Q` in `points` where Metal 4 NA strictly beats Split-KV SIMD.
    pub crossover_q_in_sweep: Option<u64>,
    /// Exact smallest integer `Q >= 1` where Metal 4 NA beats Split-KV SIMD on this shape.
    pub analytical_crossover_q: u64,
}

/// Estimates per-layer and total attention latency, ALU-vs-bandwidth regime, and `< 3 ms` GPU
/// DVFS bimodality risk for `FP16`, sub-4-bit affine (`aff_q4`, `aff_q2`), and TurboQuant
/// (`tq_2b`, `tq_3b`, `tq_4b`, `tq_2b_qjl`, `tq_3b_qjl`) formats.
pub fn estimate_turboquant_attention(
    shape: AttentionShape,
    precision: KvPrecision,
    kernel: TurboQuantKernel,
    options: TurboQuantOptions,
    hw: AttentionHardware,
) -> Result<TurboQuantEstimate, KvDecodeError> {
    shape.validate()?;
    hw.validate()?;
    let tq = hw.turboquant;
    let bytes_per_tok_hkv = precision.bytes_per_kv_pair(shape.head_dim)?;
    let kv_bytes_per_layer = shape
        .kv_heads
        .checked_mul(shape.seq_len)
        .and_then(|v| v.checked_mul(bytes_per_tok_hkv))
        .ok_or(KvDecodeError::Overflow("kv_bytes_per_layer"))?;
    let total_kv_bytes = kv_bytes_per_layer
        .checked_mul(shape.layers)
        .ok_or(KvDecodeError::Overflow("total_kv_bytes"))?;
    let full_flops = 4u64
        .checked_mul(shape.q_heads)
        .and_then(|v| v.checked_mul(shape.query_len))
        .and_then(|v| v.checked_mul(shape.seq_len))
        .and_then(|v| v.checked_mul(shape.head_dim))
        .ok_or(KvDecodeError::Overflow("attention_flops_per_layer"))?;
    let attention_flops_per_layer = if shape.causal {
        full_flops >> 1
    } else {
        full_flops
    };
    let kv_bytes_f = kv_bytes_per_layer as f64;
    let flops_f = attention_flops_per_layer as f64;

    let (memory_time_per_layer_us, compute_time_per_layer_us, estimated_per_layer_us, regime) =
        match kernel {
            TurboQuantKernel::SplitKvSimd => {
                let ridge_gflops = tq.simd_ridge_gflops(precision, shape.query_len)?;
                let mem_us = kv_bytes_f / (tq.dram_bandwidth_gbps * 1e3);
                let mut comp_us = flops_f / (ridge_gflops * 1e3);
                if matches!(options.inverse_rotation, InverseRotationMode::NaivePerToken)
                    && precision.is_turboquant()
                {
                    comp_us += flops_f / (tq.per_token_inv_fwht_ridge_gflops * 1e3);
                }
                if matches!(options.lut_storage, LutStorageMode::RegisterSelect)
                    && precision.is_turboquant()
                {
                    comp_us *= tq.register_lut_slowdown_factor;
                }
                if matches!(options.pack3, Pack3BitMode::Interleaved3Bit)
                    && matches!(precision, KvPrecision::Tq3b | KvPrecision::Tq3bQjl)
                {
                    comp_us *= tq.interleaved_3bit_slowdown_factor;
                }
                let (body_us, regime) = if comp_us > mem_us {
                    (comp_us, TurboQuantRegime::SimdAluDequantWall)
                } else {
                    (mem_us, TurboQuantRegime::SimdMemoryBandwidth)
                };
                (
                    mem_us,
                    comp_us,
                    body_us + tq.simd_launch_overhead_us,
                    regime,
                )
            }
            TurboQuantKernel::Metal4Na => {
                let na_tflops = tq.na_tflops(precision)?;
                let q_tiles = shape.query_len.div_ceil(tq.na_bm_tokens);
                let q_eff = q_tiles
                    .checked_mul(tq.na_bm_tokens)
                    .ok_or(KvDecodeError::Overflow("na_effective_query_len"))?;
                let full_eff_flops = 4u64
                    .checked_mul(shape.q_heads)
                    .and_then(|v| v.checked_mul(q_eff))
                    .and_then(|v| v.checked_mul(shape.seq_len))
                    .and_then(|v| v.checked_mul(shape.head_dim))
                    .ok_or(KvDecodeError::Overflow("na_effective_flops"))?;
                let eff_flops_f = if shape.causal {
                    (full_eff_flops >> 1) as f64
                } else {
                    full_eff_flops as f64
                };
                let mem_us = kv_bytes_f / (tq.dram_bandwidth_gbps * 1e3);
                let comp_us = eff_flops_f / (na_tflops * 1e6);
                let body_us = mem_us.max(comp_us);
                let regime = if shape.query_len < tq.na_bm_tokens {
                    TurboQuantRegime::Metal4NaTileBound
                } else {
                    TurboQuantRegime::Metal4NaComputeRidge
                };
                (mem_us, comp_us, body_us + tq.na_launch_overhead_us, regime)
            }
        };

    let estimated_total_us = estimated_per_layer_us * (shape.layers as f64);
    let dvfs_risk = if estimated_total_us < tq.dvfs_boost_lock_threshold_us {
        DvfsBimodalityRisk::ShortBurstBimodalRisk
    } else {
        DvfsBimodalityRisk::BoostLocked
    };

    Ok(TurboQuantEstimate {
        precision,
        kernel,
        options,
        bytes_per_token_per_kv_head: bytes_per_tok_hkv,
        kv_bytes_per_layer,
        total_kv_bytes,
        attention_flops_per_layer,
        memory_time_per_layer_us,
        compute_time_per_layer_us,
        estimated_per_layer_us,
        estimated_total_us,
        effective_bandwidth_gbps: kv_bytes_f / (estimated_per_layer_us * 1e3),
        effective_tflops: flops_f / (estimated_per_layer_us * 1e6),
        regime,
        dvfs_risk,
    })
}

/// Compares any sub-4-bit affine or TurboQuant precision against `FP16` on the same shape and
/// kernel.
pub fn compare_turboquant_vs_fp16(
    shape: AttentionShape,
    precision: KvPrecision,
    kernel: TurboQuantKernel,
    options: TurboQuantOptions,
    hw: AttentionHardware,
) -> Result<TurboQuantVsFp16Comparison, KvDecodeError> {
    let fp16 = estimate_turboquant_attention(shape, KvPrecision::Fp16, kernel, options, hw)?;
    let candidate = estimate_turboquant_attention(shape, precision, kernel, options, hw)?;
    let speedup_vs_fp16 = fp16.estimated_per_layer_us / candidate.estimated_per_layer_us;
    let kv_bytes_ratio = (candidate.kv_bytes_per_layer as f64) / (fp16.kv_bytes_per_layer as f64);
    let compression_ratio =
        (fp16.kv_bytes_per_layer as f64) / (candidate.kv_bytes_per_layer as f64);
    let verdict = if precision == KvPrecision::Fp16 {
        TurboQuantVerdict::BaselineFp16
    } else if speedup_vs_fp16 > 1.0 {
        TurboQuantVerdict::LatencyAndCapacityWin
    } else {
        TurboQuantVerdict::CapacityWinOnlyAluWall
    };
    Ok(TurboQuantVsFp16Comparison {
        fp16,
        candidate,
        speedup_vs_fp16,
        kv_bytes_ratio,
        compression_ratio,
        verdict,
    })
}

/// Compares deferred output-space inverse FWHT `R^T` against naive per-token `R^T` on
/// Split-KV SIMD for a TurboQuant precision.
pub fn compare_deferred_vs_naive_rotation(
    shape: AttentionShape,
    precision: KvPrecision,
    hw: AttentionHardware,
) -> Result<RotationComparison, KvDecodeError> {
    if !precision.is_turboquant() {
        return Err(KvDecodeError::UnsupportedCombination(
            "inverse_rotation_comparison_requires_turboquant_precision",
        ));
    }
    let deferred = estimate_turboquant_attention(
        shape,
        precision,
        TurboQuantKernel::SplitKvSimd,
        TurboQuantOptions::default_optimized(),
        hw,
    )?;
    let naive_per_token = estimate_turboquant_attention(
        shape,
        precision,
        TurboQuantKernel::SplitKvSimd,
        TurboQuantOptions {
            inverse_rotation: InverseRotationMode::NaivePerToken,
            ..TurboQuantOptions::default_optimized()
        },
        hw,
    )?;
    let deferred_speedup = naive_per_token.estimated_per_layer_us / deferred.estimated_per_layer_us;
    let saved_per_layer_us =
        naive_per_token.estimated_per_layer_us - deferred.estimated_per_layer_us;
    Ok(RotationComparison {
        deferred,
        naive_per_token,
        deferred_speedup,
        saved_per_layer_us,
    })
}

/// Isolates the 1-bit QJL ALU latency tax and byte overhead over a pure-LUT TurboQuant format
/// (`Tq2b` -> `Tq2bQjl` or `Tq3b` -> `Tq3bQjl`).
pub fn compare_turboquant_qjl_overhead(
    shape: AttentionShape,
    base_precision: KvPrecision,
    hw: AttentionHardware,
) -> Result<QjlOverheadComparison, KvDecodeError> {
    let qjl_precision = match base_precision {
        KvPrecision::Tq2b => KvPrecision::Tq2bQjl,
        KvPrecision::Tq3b => KvPrecision::Tq3bQjl,
        _ => {
            return Err(KvDecodeError::UnsupportedCombination(
                "qjl_comparison_requires_tq_2b_or_tq_3b_base",
            ));
        }
    };
    let opts = TurboQuantOptions::default_optimized();
    let pure_lut = estimate_turboquant_attention(
        shape,
        base_precision,
        TurboQuantKernel::SplitKvSimd,
        opts,
        hw,
    )?;
    let with_qjl = estimate_turboquant_attention(
        shape,
        qjl_precision,
        TurboQuantKernel::SplitKvSimd,
        opts,
        hw,
    )?;
    let latency_tax_pct =
        100.0 * (with_qjl.estimated_per_layer_us / pure_lut.estimated_per_layer_us - 1.0);
    let extra_bytes_per_token_per_kv_head = with_qjl
        .bytes_per_token_per_kv_head
        .saturating_sub(pure_lut.bytes_per_token_per_kv_head);
    Ok(QjlOverheadComparison {
        pure_lut,
        with_qjl,
        latency_tax_pct,
        extra_bytes_per_token_per_kv_head,
    })
}

/// Evaluates Split-KV SIMD vs Metal 4 NA across `query_lens`, reporting both the first winning
/// `Q` in `query_lens` and the exact smallest integer `Q* >= 1` where Metal 4 NA beats SIMD.
pub fn evaluate_turboquant_na_crossover(
    shape_template: AttentionShape,
    precision: KvPrecision,
    query_lens: &[u64],
    options: TurboQuantOptions,
    hw: AttentionHardware,
) -> Result<TurboQuantCrossoverReport, KvDecodeError> {
    if query_lens.is_empty() {
        return Err(KvDecodeError::Zero("query_lens"));
    }
    shape_template.validate()?;
    hw.validate()?;

    let mut points = Vec::with_capacity(query_lens.len());
    let mut crossover_q_in_sweep = None;
    for &q in query_lens {
        if q == 0 {
            return Err(KvDecodeError::Zero("query_len"));
        }
        let shape = AttentionShape {
            query_len: q,
            ..shape_template
        };
        let simd = estimate_turboquant_attention(
            shape,
            precision,
            TurboQuantKernel::SplitKvSimd,
            options,
            hw,
        )?;
        let metal4_na = estimate_turboquant_attention(
            shape,
            precision,
            TurboQuantKernel::Metal4Na,
            options,
            hw,
        )?;
        let na_speedup_vs_simd = simd.estimated_per_layer_us / metal4_na.estimated_per_layer_us;
        let na_wins = metal4_na.estimated_per_layer_us < simd.estimated_per_layer_us;
        if na_wins && crossover_q_in_sweep.is_none() {
            crossover_q_in_sweep = Some(q);
        }
        points.push(TurboQuantCrossoverPoint {
            query_len: q,
            simd,
            metal4_na,
            na_speedup_vs_simd,
            na_wins,
        });
    }

    // Exact integer Q* >= 1 where Metal 4 NA first beats Split-KV SIMD.
    // Because NA cost is constant across each BM tile while SIMD increases monotonically with Q,
    // checking Q = 1..=BM (or stepping up if a pathological hardware ratio exceeds BM) finds the
    // exact integer crossover deterministically.
    let mut analytical_crossover_q = 1u64;
    let max_search_q = hw.turboquant.na_bm_tokens.saturating_mul(16).max(64);
    for q in 1..=max_search_q {
        let shape = AttentionShape {
            query_len: q,
            ..shape_template
        };
        let simd = estimate_turboquant_attention(
            shape,
            precision,
            TurboQuantKernel::SplitKvSimd,
            options,
            hw,
        )?;
        let na = estimate_turboquant_attention(
            shape,
            precision,
            TurboQuantKernel::Metal4Na,
            options,
            hw,
        )?;
        if na.estimated_per_layer_us < simd.estimated_per_layer_us {
            analytical_crossover_q = q;
            break;
        }
        analytical_crossover_q = q + 1;
    }

    Ok(TurboQuantCrossoverReport {
        precision,
        options,
        points,
        crossover_q_in_sweep,
        analytical_crossover_q,
    })
}
