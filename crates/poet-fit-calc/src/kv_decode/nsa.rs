//! DeepSeek Native Sparse Attention (NSA) and per-head MoBA block-sparse Metal 4 KV-cache
//! roofline model calibrated for Apple Silicon GPUs.
//!
//! Grounded in `materith/gpu/nsa-block-sparse-metal4-roofline` (`7fedca5`, batch
//! `20270101T165610-7a62`, 222/222 interleaved runs on Apple M5 Pro Metal 4, `D = 128`,
//! `H_kv = 4`, `g in {4, 8, 16}`, `S in [4k, 64k]`, `Q in {1, 16, 64}`).
//!
//! Captures:
//! - True Metal 4 NA crossover against steel-manned Dense Metal 4 NA FP16 (`S* ~= 8,192`,
//!   `0.66x` slower at `S = 4k`, `1.53x` / `2.15x` / `2.69x` speedup at `S = 16k/32k/64k`)
//!   and the routing-bound regime (`cmp + topk ~= 77%` of latency at `S = 64k`).
//! - GQA-shared Metal 4 NA `slc` (`BM = 16` tile packing `g in {4, 8, 16}`) advantage over
//!   per-head MoBA SIMD (`5.09–5.50x` at `Q = 1`, `10.78x` at `Q = 16`) and split-block
//!   `slc_splits = 4/8` core un-starvation on 16-core GPUs (`2.93–3.35x`).
//! - The `2.95–2.97x` zero-`tgKV` direct-device tensor slice cliff when `B >= BN = 64`
//!   (`16 KiB` macOS ARM64 VM page) vs `tgKV`-staged `B = 16/32` or forced-staged `B = 64`.
//! - The `1.49–1.99x` Q4_0 sparse dequantization latency inversion (`2.50x` on isolated `slc`),
//!   making Q4_0 inside NSA a capacity-only trade-off (`3.56x` smaller KV).
//! - Unfused split-block dominance over `slc + win + gate` fusion across `Q = 1..64`
//!   (`1.37x` slower at `Q = 1`, `1.10x` slower at `Q = 16`, `1.009x` parity at `Q = 64`).

use super::KvDecodeError;

/// KV-cache precision supported by the NSA / MoBA Metal 4 sparse roofline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaKvPrecision {
    /// IEEE 754 binary16 keys and values (`512 B` K+V per token per KV head at `D = 128`).
    Fp16,
    /// Symmetric 4-bit per-32-element group affine quantization (`144 B` K+V per token per KV
    /// head at `D = 128`, `3.56x` smaller footprint than FP16).
    Q4_0,
}

impl NsaKvPrecision {
    /// Stable machine-readable precision label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaKvPrecision::Fp16 => "fp16",
            NsaKvPrecision::Q4_0 => "q4_0",
        }
    }

    /// Bytes stored per single key or value vector of length `head_dim`.
    pub fn bytes_per_vector(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        if head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        match self {
            NsaKvPrecision::Fp16 => head_dim
                .checked_mul(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            NsaKvPrecision::Q4_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "head_dim_not_aligned_to_q32",
                    ));
                }
                (head_dim / 32)
                    .checked_mul(18)
                    .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
            }
        }
    }

    /// Combined K+V bytes stored per token per KV head.
    pub fn bytes_per_kv_pair(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        self.bytes_per_vector(head_dim)?
            .checked_mul(2)
            .ok_or(KvDecodeError::Overflow("kv_pair_bytes"))
    }
}

/// Attention geometry for NSA / MoBA block-sparse roofline estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NsaShape {
    /// Number of rotating transformer layers (`1` for SLC residency control, `8` for DRAM).
    pub layers: u64,
    /// Number of KV heads per layer (`H_kv`, e.g., `4`).
    pub kv_heads: u64,
    /// Grouped-query attention ratio `g = H_q / H_kv` (e.g., `4`, `8`, `16`).
    pub gqa_ratio: u64,
    /// Per-head dimension `D` (e.g., `128`).
    pub head_dim: u64,
    /// Sequence context length `S` in tokens (e.g., `4096..=65536`).
    pub context_tokens: u64,
    /// Query tokens processed in parallel (`Q = 1` decode, `Q = 16/64` verify/chunked prefill).
    pub query_tokens: u64,
}

impl NsaShape {
    /// Total query heads `H_q = H_kv * gqa_ratio`.
    pub fn query_heads(self) -> Result<u64, KvDecodeError> {
        self.kv_heads
            .checked_mul(self.gqa_ratio)
            .ok_or(KvDecodeError::Overflow("query_heads"))
    }

    fn validate(self) -> Result<u64, KvDecodeError> {
        if self.layers == 0 {
            return Err(KvDecodeError::Zero("layers"));
        }
        if self.kv_heads == 0 {
            return Err(KvDecodeError::Zero("kv_heads"));
        }
        if self.gqa_ratio == 0 {
            return Err(KvDecodeError::Zero("gqa_ratio"));
        }
        if self.head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        if self.context_tokens == 0 {
            return Err(KvDecodeError::Zero("context_tokens"));
        }
        if self.query_tokens == 0 {
            return Err(KvDecodeError::Zero("query_tokens"));
        }
        self.query_heads()
    }
}

/// DeepSeek Native Sparse Attention (NSA) structural hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NsaConfig {
    /// Compressed block window length `l` (default `32`).
    pub compress_block_len: u64,
    /// Compressed block stride `d` (default `16`).
    pub compress_stride: u64,
    /// Fine selection block size `B` in tokens (e.g., `16`, `32`, `64`, `128`).
    pub select_block_size: u64,
    /// Number of selected fine blocks `n` (e.g., `16` at `B = 64` for `1024` tokens).
    pub num_selected_blocks: u64,
    /// Local sliding-window token length `w` (default `512`).
    pub window_tokens: u64,
}

impl NsaConfig {
    /// DeepSeek NSA canonical configuration (`l = 32, d = 16, B = 64, n = 16, w = 512`).
    pub const fn deepseek_default() -> Self {
        Self {
            compress_block_len: 32,
            compress_stride: 16,
            select_block_size: 64,
            num_selected_blocks: 16,
            window_tokens: 512,
        }
    }

    /// Number of compressed KV entries `S_cmp = floor((S - l) / d) + 1` (at least `1`).
    pub fn compressed_tokens(self, context_tokens: u64) -> Result<u64, KvDecodeError> {
        self.validate()?;
        if context_tokens == 0 {
            return Err(KvDecodeError::Zero("context_tokens"));
        }
        if context_tokens < self.compress_block_len {
            return Ok(1);
        }
        Ok((context_tokens - self.compress_block_len) / self.compress_stride + 1)
    }

    /// Total candidate fine selection blocks `N_blocks = ceil(S / B)`.
    pub fn candidate_blocks(self, context_tokens: u64) -> Result<u64, KvDecodeError> {
        self.validate()?;
        if context_tokens == 0 {
            return Err(KvDecodeError::Zero("context_tokens"));
        }
        Ok(context_tokens.div_ceil(self.select_block_size))
    }

    /// Active selected tokens `min(n * B, S)`.
    pub fn selected_tokens(self, context_tokens: u64) -> Result<u64, KvDecodeError> {
        self.validate()?;
        let cap = self
            .num_selected_blocks
            .checked_mul(self.select_block_size)
            .ok_or(KvDecodeError::Overflow("selected_tokens"))?;
        Ok(cap.min(context_tokens))
    }

    /// Active sliding-window tokens `min(w, S)`.
    pub fn active_window_tokens(self, context_tokens: u64) -> Result<u64, KvDecodeError> {
        self.validate()?;
        Ok(self.window_tokens.min(context_tokens))
    }

    fn validate(self) -> Result<(), KvDecodeError> {
        if self.compress_block_len == 0 {
            return Err(KvDecodeError::Zero("compress_block_len"));
        }
        if self.compress_stride == 0 {
            return Err(KvDecodeError::Zero("compress_stride"));
        }
        if self.select_block_size == 0 {
            return Err(KvDecodeError::Zero("select_block_size"));
        }
        if self.num_selected_blocks == 0 {
            return Err(KvDecodeError::Zero("num_selected_blocks"));
        }
        if self.window_tokens == 0 {
            return Err(KvDecodeError::Zero("window_tokens"));
        }
        Ok(())
    }
}

/// Top-`n` block-selection reduction strategy in NSA Stage 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaTopkMode {
    /// Serial scan (`topk_mode = 0`; `7.10x` slower than multi-simdgroup parallel).
    SerialScan,
    /// Single-simdgroup SIMD-max (`topk_mode = 1`; `1.16x` slower than multi-simdgroup).
    SingleSimdgroupMax,
    /// Parallel multi-simdgroup reduction (`topk_mode = 2`; winning evolved strategy).
    MultiSimdgroupParallel,
}

impl NsaTopkMode {
    /// Stable machine-readable label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaTopkMode::SerialScan => "serial_scan",
            NsaTopkMode::SingleSimdgroupMax => "single_simdgroup_max",
            NsaTopkMode::MultiSimdgroupParallel => "multi_simdgroup_parallel",
        }
    }
}

/// Isolated fine block-selection kernel (`slc`) family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaSlcKernel {
    /// GQA-shared Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) sparse gather.
    Metal4Na,
    /// GQA-shared scalar/SIMD sparse gather.
    SharedSimd,
    /// Per-query-head MoBA SIMD gather (independent block indices per query head, incurring
    /// `g`-fold KV memory amplification).
    MobaPerHeadSimd,
}

impl NsaSlcKernel {
    /// Stable machine-readable label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaSlcKernel::Metal4Na => "nsa_slc_mpp",
            NsaSlcKernel::SharedSimd => "nsa_slc_simd",
            NsaSlcKernel::MobaPerHeadSimd => "moba_per_head_simd",
        }
    }
}

/// Kernel schedule evaluated by [`estimate_nsa_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaKernel {
    /// Steel-manned Dense Metal 4 Neural Accelerator baseline (`FP16` or `Q4_0`).
    DenseMetal4Na,
    /// Dense SIMD baseline (`FP16` or `Q4_0`).
    DenseSimd,
    /// Full 3-branch DeepSeek NSA (`cmp + topk + slc + win_gate`).
    NsaFull,
    /// Isolated Stage 3 fine sparse gather (`slc`) or MoBA equivalent.
    NsaSlcOnly(NsaSlcKernel),
}

impl NsaKernel {
    /// Stable machine-readable kernel label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaKernel::DenseMetal4Na => "dense_mpp",
            NsaKernel::DenseSimd => "dense_simd",
            NsaKernel::NsaFull => "nsa_full",
            NsaKernel::NsaSlcOnly(slc) => slc.name(),
        }
    }
}

/// Kernel scheduling knobs for DeepSeek NSA stages (`H2`, `H3`, `H5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NsaStageOptions {
    /// Use Metal 4 Neural Accelerators for Branch 1 `cmp` (`true` = `10.94x` faster than SIMD).
    pub cmp_use_na: bool,
    /// Split-block factor (`1`, `2`, `4`, `8`) for `Q = 1` `slc` core un-starvation.
    pub slc_splits: u64,
    /// Stage 2 block-importance reduction and top-`n` mode.
    pub topk_mode: NsaTopkMode,
    /// Causal control forcing `tgKV` staging even when `B >= 64` and `precision == Fp16`.
    pub force_tg_kv_staging: bool,
    /// Fuse `slc + win + gate` into one kernel (`true` triggers `Q = 1` core starvation and
    /// `Q = 16` SRAM/register occupancy loss; never beats unfused split-block).
    pub fuse_slc_win_gate: bool,
}

impl NsaStageOptions {
    /// Evolved Apple M5 Pro winner `g1-c1` (`cmp_use_na = true, slc_splits = 4, topk_mode = 2,
    /// fuse_slc_win_gate = false`).
    pub const fn evolved_m5_pro() -> Self {
        Self {
            cmp_use_na: true,
            slc_splits: 4,
            topk_mode: NsaTopkMode::MultiSimdgroupParallel,
            force_tg_kv_staging: false,
            fuse_slc_win_gate: false,
        }
    }

    /// Unoptimized baseline configuration prior to `cr8lab evolve` (`cmp_use_na = false,
    /// slc_splits = 1, topk_mode = SerialScan`).
    pub const fn baseline_unoptimized() -> Self {
        Self {
            cmp_use_na: false,
            slc_splits: 1,
            topk_mode: NsaTopkMode::SerialScan,
            force_tg_kv_staging: false,
            fuse_slc_win_gate: false,
        }
    }

    fn validate(self) -> Result<(), KvDecodeError> {
        if self.slc_splits == 0 {
            return Err(KvDecodeError::Zero("slc_splits"));
        }
        Ok(())
    }
}

/// Hardware calibration constants for DeepSeek NSA and MoBA on Apple Silicon Metal 4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaHardware {
    /// Physical GPU core count (`16` on Apple M5 Pro).
    pub gpu_cores: u64,
    /// Metal 4 NA `BN` K-tile size in tokens (`64` = `16 KiB` ARM64 VM page at `D = 128` FP16).
    pub na_bn_tokens: u64,
    /// System-level cache capacity threshold in bytes (`48 MiB` on Apple M5 Pro).
    pub slc_capacity_bytes: u64,
    /// Rotating DRAM dense Metal 4 NA FP16 streaming bandwidth in decimal `GB/s` (`283.0`).
    pub dense_na_fp16_dram_gbps: f64,
    /// SLC-resident dense Metal 4 NA FP16 effective bandwidth in decimal `GB/s` (`303.0`).
    pub dense_na_fp16_slc_gbps: f64,
    /// Dense Metal 4 NA FP16 launch overhead in microseconds (`14.0`).
    pub dense_na_fp16_launch_us: f64,
    /// Dense Metal 4 NA Q4_0 effective dequant compute ceiling in `TFLOP/s` (`2.78`).
    pub dense_na_q4_tflops: f64,
    /// Dense Metal 4 NA Q4_0 launch overhead in microseconds (`8.0`).
    pub dense_na_q4_launch_us: f64,
    /// Dense SIMD FP16 effective compute ceiling in `TFLOP/s` (`0.548`).
    pub dense_simd_fp16_tflops: f64,
    /// Dense SIMD Q4_0 effective compute ceiling in `TFLOP/s` (`0.540`).
    pub dense_simd_q4_tflops: f64,
    /// Dense SIMD fixed launch overhead in microseconds (`1.5`).
    pub dense_simd_launch_us: f64,
    /// Multi-`Q` (`Q > 1`) zero-`tgKV` Metal 4 NA FP16 throughput in `TFLOP/s` (`11.4`).
    pub na_multi_q_fp16_tflops: f64,
    /// Multi-`Q` (`Q > 1`) `tgKV`-staged FP16 NA throughput in `TFLOP/s` (`4.8`).
    pub na_multi_q_staged_tflops: f64,
    /// Multi-`Q` (`Q > 1`) Q4_0 `tgKV` NA throughput in `TFLOP/s` (`4.2`).
    pub na_multi_q_q4_tflops: f64,
    /// Multi-`Q` (`Q > 1`) NA stage (`cmp` / `win`) throughput in `TFLOP/s` (`11.1`).
    pub na_multi_q_branch_tflops: f64,
    /// `Q = 1` zero-`tgKV` `slc` base work time in microseconds at full core utilization (`11.8`).
    pub slc_zero_tgkv_base_work_us: f64,
    /// `Q = 1` zero-`tgKV` `slc` launch overhead in microseconds (`4.8`).
    pub slc_zero_tgkv_launch_us: f64,
    /// Per-`log2(slc_splits)` partial-reduction overhead in microseconds (`0.8`).
    pub slc_split_reduce_log2_us: f64,
    /// Wave-hiding latency multiplier when `TGs >= 2 * gpu_cores` (`0.72`).
    pub slc_double_wave_factor: f64,
    /// `Q = 1` forced-`tgKV` (`B < 64` or staged) `slc` base work time in microseconds (`49.8`).
    pub slc_staged_fp16_base_work_us: f64,
    /// `Q = 1` Q4_0 `tgKV` dequant `slc` base work time in microseconds (`42.5`).
    pub slc_q4_base_work_us: f64,
    /// `Q = 1` staged/Q4 `slc` launch overhead in microseconds (`4.5`).
    pub slc_staged_launch_us: f64,
    /// `Q = 1` per-head GQA packing slope relative to `g = 16` (`0.008`).
    pub slc_gqa_pack_slope: f64,
    /// `Q = 1` GQA-shared SIMD `slc` base latency in microseconds (`44.0`).
    pub slc_shared_simd_base_us: f64,
    /// `Q = 1` GQA-shared SIMD `slc` per-head-ratio slope in microseconds (`1.56`).
    pub slc_shared_simd_per_g_us: f64,
    /// `Q = 1` Q4_0 slowdown factor on SIMD `slc` (`1.035`).
    pub slc_simd_q4_factor: f64,
    /// Multi-`Q` GQA-shared SIMD `slc` compute ceiling in `TFLOP/s` (`0.661`).
    pub slc_shared_simd_multi_q_tflops: f64,
    /// `Q = 1` per-head MoBA SIMD fixed latency in microseconds (`80.5`).
    pub moba_simd_q1_base_us: f64,
    /// `Q = 1` per-head MoBA SIMD effective amplified memory slope in `GB/s` (`1180.0`).
    pub moba_simd_q1_amp_gbps: f64,
    /// Multi-`Q` per-head MoBA SIMD compute ceiling in `TFLOP/s` (`1.000`).
    pub moba_simd_multi_q_tflops: f64,
    /// Branch 1 `cmp` Metal 4 NA `Q = 1` FP16 effective bandwidth in `GB/s` (`139.0`).
    pub cmp_na_fp16_gbps: f64,
    /// Branch 1 `cmp` Metal 4 NA `Q = 1` FP16 launch overhead in microseconds (`6.2`).
    pub cmp_na_fp16_launch_us: f64,
    /// Branch 1 `cmp` Metal 4 NA `Q = 1` Q4_0 base overhead in microseconds (`32.0`).
    pub cmp_na_q4_launch_us: f64,
    /// Branch 1 `cmp` Metal 4 NA `Q = 1` Q4_0 dequant compute ceiling in `TFLOP/s` (`2.55`).
    pub cmp_na_q4_tflops: f64,
    /// Branch 1 `cmp` SIMD fallback compute ceiling in `TFLOP/s` (`0.186`).
    pub cmp_simd_tflops: f64,
    /// Branch 1 `cmp` SIMD launch overhead in microseconds (`5.5`).
    pub cmp_simd_launch_us: f64,
    /// Stage 2 `topk_mode = 2` fixed launch overhead in microseconds (`10.5`).
    pub topk_parallel_launch_us: f64,
    /// Stage 2 `topk_mode = 2` linear per-candidate-block cost in microseconds (`0.0605`).
    pub topk_parallel_per_block_us: f64,
    /// Stage 2 `topk_mode = 2` selection pass term `us / (N_blocks * n_sel)` (`0.00024`).
    pub topk_parallel_per_block_sel_us: f64,
    /// Stage 2 `topk_mode = 1` slowdown multiplier vs `topk_mode = 2` (`1.19`).
    pub topk_single_sg_factor: f64,
    /// Stage 2 `topk_mode = 0` serial scan launch overhead in microseconds (`12.0`).
    pub topk_serial_launch_us: f64,
    /// Stage 2 `topk_mode = 0` serial scan per-candidate-block cost in microseconds (`0.505`).
    pub topk_serial_per_block_us: f64,
    /// Branch 3 `win + gate` `Q = 1` FP16 latency in microseconds (`23.2`).
    pub win_gate_q1_fp16_us: f64,
    /// Branch 3 `win + gate` `Q = 1` Q4_0 latency in microseconds (`56.0`).
    pub win_gate_q1_q4_us: f64,
    /// Fusion (`fuse_slc_win_gate = true`) SRAM/register occupancy penalty at `Q <= 16` (`16.4`).
    pub fusion_occupancy_penalty_q16_us: f64,
    /// Fusion SRAM/register occupancy penalty at `Q > 16` (`5.5`).
    pub fusion_occupancy_penalty_q64_us: f64,
    /// Single-layer SLC residency speedup multiplier for full NSA (`0.885`).
    pub nsa_slc_residency_factor: f64,
}

impl NsaHardware {
    /// Apple M5 Pro 16-core Metal 4 GPU calibration grounded in
    /// `materith/gpu/nsa-block-sparse-metal4-roofline` (`batch 20270101T165610-7a62`, 222/222 runs).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            gpu_cores: 16,
            na_bn_tokens: 64,
            slc_capacity_bytes: 48 * 1024 * 1024,
            dense_na_fp16_dram_gbps: 283.0,
            dense_na_fp16_slc_gbps: 303.0,
            dense_na_fp16_launch_us: 14.0,
            dense_na_q4_tflops: 2.78,
            dense_na_q4_launch_us: 8.0,
            dense_simd_fp16_tflops: 0.548,
            dense_simd_q4_tflops: 0.540,
            dense_simd_launch_us: 1.5,
            na_multi_q_fp16_tflops: 11.4,
            na_multi_q_staged_tflops: 4.8,
            na_multi_q_q4_tflops: 4.2,
            na_multi_q_branch_tflops: 11.1,
            slc_zero_tgkv_base_work_us: 11.8,
            slc_zero_tgkv_launch_us: 4.8,
            slc_split_reduce_log2_us: 0.8,
            slc_double_wave_factor: 0.72,
            slc_staged_fp16_base_work_us: 49.8,
            slc_q4_base_work_us: 42.5,
            slc_staged_launch_us: 4.5,
            slc_gqa_pack_slope: 0.008,
            slc_shared_simd_base_us: 44.0,
            slc_shared_simd_per_g_us: 1.56,
            slc_simd_q4_factor: 1.035,
            slc_shared_simd_multi_q_tflops: 0.661,
            moba_simd_q1_base_us: 80.5,
            moba_simd_q1_amp_gbps: 1_180.0,
            moba_simd_multi_q_tflops: 1.000,
            cmp_na_fp16_gbps: 139.0,
            cmp_na_fp16_launch_us: 6.2,
            cmp_na_q4_launch_us: 32.0,
            cmp_na_q4_tflops: 2.55,
            cmp_simd_tflops: 0.186,
            cmp_simd_launch_us: 5.5,
            topk_parallel_launch_us: 10.5,
            topk_parallel_per_block_us: 0.0605,
            topk_parallel_per_block_sel_us: 0.00024,
            topk_single_sg_factor: 1.19,
            topk_serial_launch_us: 12.0,
            topk_serial_per_block_us: 0.505,
            win_gate_q1_fp16_us: 23.2,
            win_gate_q1_q4_us: 56.0,
            fusion_occupancy_penalty_q16_us: 16.4,
            fusion_occupancy_penalty_q64_us: 5.5,
            nsa_slc_residency_factor: 0.885,
        }
    }

    fn validate(self) -> Result<(), KvDecodeError> {
        if self.gpu_cores == 0 {
            return Err(KvDecodeError::Zero("gpu_cores"));
        }
        if self.na_bn_tokens == 0 {
            return Err(KvDecodeError::Zero("na_bn_tokens"));
        }
        if self.slc_capacity_bytes == 0 {
            return Err(KvDecodeError::Zero("slc_capacity_bytes"));
        }
        let positive = [
            ("dense_na_fp16_dram_gbps", self.dense_na_fp16_dram_gbps),
            ("dense_na_fp16_slc_gbps", self.dense_na_fp16_slc_gbps),
            ("dense_na_q4_tflops", self.dense_na_q4_tflops),
            ("dense_simd_fp16_tflops", self.dense_simd_fp16_tflops),
            ("dense_simd_q4_tflops", self.dense_simd_q4_tflops),
            ("na_multi_q_fp16_tflops", self.na_multi_q_fp16_tflops),
            ("na_multi_q_staged_tflops", self.na_multi_q_staged_tflops),
            ("na_multi_q_q4_tflops", self.na_multi_q_q4_tflops),
            ("na_multi_q_branch_tflops", self.na_multi_q_branch_tflops),
            (
                "slc_zero_tgkv_base_work_us",
                self.slc_zero_tgkv_base_work_us,
            ),
            ("slc_double_wave_factor", self.slc_double_wave_factor),
            (
                "slc_staged_fp16_base_work_us",
                self.slc_staged_fp16_base_work_us,
            ),
            ("slc_q4_base_work_us", self.slc_q4_base_work_us),
            ("slc_simd_q4_factor", self.slc_simd_q4_factor),
            (
                "slc_shared_simd_multi_q_tflops",
                self.slc_shared_simd_multi_q_tflops,
            ),
            ("moba_simd_q1_amp_gbps", self.moba_simd_q1_amp_gbps),
            ("moba_simd_multi_q_tflops", self.moba_simd_multi_q_tflops),
            ("cmp_na_fp16_gbps", self.cmp_na_fp16_gbps),
            ("cmp_na_q4_tflops", self.cmp_na_q4_tflops),
            ("cmp_simd_tflops", self.cmp_simd_tflops),
            ("topk_single_sg_factor", self.topk_single_sg_factor),
            ("nsa_slc_residency_factor", self.nsa_slc_residency_factor),
        ];
        for (name, val) in positive {
            if !val.is_finite() || val <= 0.0 {
                return Err(KvDecodeError::InvalidHardware(name));
            }
        }
        Ok(())
    }
}

/// Memory access path taken by a Metal 4 sparse or dense attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaAccessPath {
    /// Direct zero-copy `device` tensor slices (`B >= BN = 64` FP16, 16 KiB ARM64 VM page).
    DirectDeviceZeroTgKv,
    /// Threadgroup SRAM `tgKV` staging (`B < BN = 64` or forced staging control; `2.95–2.97x` cliff).
    TgKvStaged,
    /// Threadgroup `tgKV` dequantization (`Q4_0`; `1.49–1.99x` full / `2.50x` `slc` penalty).
    TgKvQ4Dequant,
    /// Scalar/SIMD register execution path.
    SimdCompute,
}

impl NsaAccessPath {
    /// Stable machine-readable access path label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaAccessPath::DirectDeviceZeroTgKv => "direct_device_zero_tgkv",
            NsaAccessPath::TgKvStaged => "tgkv_staged",
            NsaAccessPath::TgKvQ4Dequant => "tgkv_q4_dequant",
            NsaAccessPath::SimdCompute => "simd_compute",
        }
    }
}

/// Dominant physical bottleneck regime of an NSA / MoBA / dense attention evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsaRegime {
    /// Stage 1+2 (`cmp + topk`) exceeds 50% of full NSA runtime (routing-bound, e.g. `77%` at `64k`).
    RoutingBound,
    /// Stage 3+4 (`slc + win_gate`) exceeds 50% of full NSA runtime.
    SparseGatherBound,
    /// Dense Metal 4 NA FP16 streaming DRAM/SLC bandwidth bound.
    BandwidthBound,
    /// Compute ceiling bound (Dense SIMD, Multi-`Q` NA, or SIMD `slc`).
    ComputeBound,
    /// GPU core starvation (`TGs < gpu_cores`, e.g., `Q = 1, slc_splits = 1` -> `4/16` cores).
    CoreStarved,
    /// `B < BN = 64` or forced `tgKV` staging cliff (`2.95–2.97x` slower on isolated `slc`).
    TgKvStagingCliff,
    /// Sparse or dense `Q4_0` dequantization latency penalty (capacity-only trade-off).
    Q4DequantPenalty,
    /// `slc + win + gate` fusion core-starvation / SRAM-occupancy penalty.
    FusionOccupancyPenalty,
}

impl NsaRegime {
    /// Stable machine-readable regime label.
    pub const fn name(self) -> &'static str {
        match self {
            NsaRegime::RoutingBound => "routing_bound",
            NsaRegime::SparseGatherBound => "sparse_gather_bound",
            NsaRegime::BandwidthBound => "bandwidth_bound",
            NsaRegime::ComputeBound => "compute_bound",
            NsaRegime::CoreStarved => "core_starved",
            NsaRegime::TgKvStagingCliff => "tgkv_staging_cliff",
            NsaRegime::Q4DequantPenalty => "q4_dequant_penalty",
            NsaRegime::FusionOccupancyPenalty => "fusion_occupancy_penalty",
        }
    }
}

/// Per-stage latency decomposition for full 3-branch DeepSeek NSA (`cmp + topk + slc + win_gate`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaStageBreakdown {
    /// Branch 1 compressed-KV attention (`cmp`) latency in microseconds.
    pub cmp_us: f64,
    /// Stage 2 block-importance reduction and top-`n` selection (`topk`) latency in microseconds.
    pub topk_us: f64,
    /// Branch 2 fine block-sparse gather (`slc`) latency in microseconds.
    pub slc_us: f64,
    /// Branch 3 sliding-window attention + 3-branch sigmoid gate (`win + gate`) latency in us.
    pub win_gate_us: f64,
    /// Additional SRAM/register occupancy penalty when `fuse_slc_win_gate = true` at `Q > 1`.
    pub fusion_penalty_us: f64,
    /// Routing latency share `(cmp_us + topk_us) / total_stage_us` (`0.0..=1.0`).
    pub routing_fraction: f64,
}

/// Complete roofline prediction for one NSA, MoBA, or dense Metal 4 attention cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaEstimate {
    /// Evaluated kernel schedule.
    pub kernel: NsaKernel,
    /// KV-cache storage precision.
    pub precision: NsaKvPrecision,
    /// Physical memory access path.
    pub access_path: NsaAccessPath,
    /// Dominant bottleneck regime.
    pub regime: NsaRegime,
    /// Whether the active working set fits inside the GPU system-level cache (`SLC`).
    pub slc_resident: bool,
    /// Active KV bytes read per layer per step.
    pub kv_bytes_read_per_layer: u64,
    /// Stored KV bytes per layer (for NSA includes both base KV and compressed `K_cmp, V_cmp`).
    pub kv_bytes_stored_per_layer: u64,
    /// Total attention FLOPs per layer (`4 * H_q * D * Q * tokens_attended`).
    pub flops_per_layer: u64,
    /// Predicted per-layer latency in microseconds.
    pub latency_us_per_layer: f64,
    /// Effective achieved bandwidth in decimal `GB/s`.
    pub effective_bandwidth_gbps: f64,
    /// Effective achieved throughput in `TFLOP/s`.
    pub effective_tflops: f64,
    /// Detailed stage breakdown (populated for [`NsaKernel::NsaFull`]).
    pub stage_breakdown: Option<NsaStageBreakdown>,
}

/// Paired comparison of full 3-branch NSA against steel-manned Dense Metal 4 NA and Dense SIMD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaVsDenseComparison {
    /// Full 3-branch NSA prediction.
    pub nsa: NsaEstimate,
    /// Steel-manned Dense Metal 4 NA baseline prediction.
    pub dense_na: NsaEstimate,
    /// Dense SIMD baseline prediction.
    pub dense_simd: NsaEstimate,
    /// `dense_na.latency_us_per_layer / nsa.latency_us_per_layer` (`> 1.0` means NSA wins).
    pub speedup_vs_dense_na: f64,
    /// `dense_simd.latency_us_per_layer / nsa.latency_us_per_layer`.
    pub speedup_vs_dense_simd: f64,
    /// `true` when NSA beats or matches Dense Metal 4 NA.
    pub nsa_wins_vs_dense_na: bool,
    /// Routing fraction `(cmp + topk) / total` for the NSA evaluation.
    pub routing_fraction: f64,
}

/// Single context-length sweep point for NSA vs Dense Metal 4 NA crossover evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaCrossoverPoint {
    /// Sequence context length `S` in tokens.
    pub context_tokens: u64,
    /// Full 3-branch NSA latency in microseconds per layer.
    pub nsa_us: f64,
    /// Dense Metal 4 NA latency in microseconds per layer.
    pub dense_na_us: f64,
    /// `dense_na_us / nsa_us` (`> 1.0` means NSA beats Dense NA).
    pub speedup_vs_dense_na: f64,
    /// NSA routing fraction `(cmp + topk) / total`.
    pub routing_fraction: f64,
}

/// Context-length crossover report comparing full 3-branch NSA against Dense Metal 4 NA (`H1`).
#[derive(Clone, Debug, PartialEq)]
pub struct NsaCrossoverReport {
    /// Ordered sweep points across the caller-supplied context lengths.
    pub points: Vec<NsaCrossoverPoint>,
    /// First swept context length `S` where NSA achieves `speedup_vs_dense_na >= 1.0` (or
    /// closest parity within 2%).
    pub crossover_context_tokens: Option<u64>,
    /// Linearly interpolated crossover context `S*` in tokens between the bracketing sweep points.
    pub interpolated_crossover_tokens: Option<u64>,
}

/// Paired comparison of GQA-shared NSA Metal 4 NA `slc` vs GQA-shared SIMD and per-head MoBA SIMD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaVsMobaComparison {
    /// GQA-shared Metal 4 NA `slc` estimate.
    pub nsa_slc_na: NsaEstimate,
    /// GQA-shared SIMD `slc` estimate.
    pub nsa_slc_simd: NsaEstimate,
    /// Per-head MoBA SIMD `slc` estimate.
    pub moba_per_head_simd: NsaEstimate,
    /// `moba_per_head_simd.latency_us / nsa_slc_na.latency_us`.
    pub na_speedup_vs_moba: f64,
    /// `nsa_slc_simd.latency_us / nsa_slc_na.latency_us`.
    pub na_speedup_vs_shared_simd: f64,
    /// Per-head KV read memory amplification factor (`gqa_ratio`).
    pub moba_kv_amplification_factor: u64,
}

/// Causal block-granularity cliff comparison across `B in {16, 32, 64 (staged), 64, 128}` (`H3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaBlockCliffComparison {
    /// Isolated `slc` at `B = 16` (`tgKV` staged).
    pub slc_b16_staged: NsaEstimate,
    /// Isolated `slc` at `B = 32` (`tgKV` staged).
    pub slc_b32_staged: NsaEstimate,
    /// Causal control: isolated `slc` at `B = 64` with `force_tg_kv_staging = true`.
    pub slc_b64_forced_staged: NsaEstimate,
    /// Isolated `slc` at `B = 64` (`BN = 64` zero-`tgKV` direct `device` slices).
    pub slc_b64_zero_tgkv: NsaEstimate,
    /// Isolated `slc` at `B = 128` (`2 * BN = 64` zero-`tgKV` direct `device` slices).
    pub slc_b128_zero_tgkv: NsaEstimate,
    /// `slc_b16_staged.latency_us / slc_b64_zero_tgkv.latency_us` (`~2.95x`).
    pub zero_tgkv_cliff_speedup_vs_b16: f64,
    /// `slc_b64_forced_staged.latency_us / slc_b64_zero_tgkv.latency_us` (`~2.97x`).
    pub zero_tgkv_cliff_speedup_vs_forced_staged: f64,
}

/// Paired FP16 vs Q4_0 sparse precision comparison (`H4` negative-latency / capacity-only finding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaPrecisionComparison {
    /// FP16 baseline estimate.
    pub fp16: NsaEstimate,
    /// Q4_0 estimate.
    pub q4_0: NsaEstimate,
    /// `q4_0.latency_us / fp16.latency_us` (`> 1.0` confirms Q4_0 latency penalty).
    pub q4_slowdown_factor: f64,
    /// `fp16.kv_bytes_stored / q4_0.kv_bytes_stored` (`~3.56x` capacity savings).
    pub kv_footprint_savings_ratio: f64,
    /// `true` when Q4_0 slows latency while shrinking KV footprint (capacity-only trade-off).
    pub capacity_only_tradeoff: bool,
}

/// Paired unfused split-block vs fused `slc + win + gate` comparison (`H5` fusion negative finding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsaFusionComparison {
    /// Unfused split-block NSA estimate.
    pub unfused: NsaEstimate,
    /// Fused `slc + win + gate` NSA estimate.
    pub fused: NsaEstimate,
    /// `fused.latency_us / unfused.latency_us` (`> 1.0` confirms fusion is slower).
    pub fused_slowdown_factor: f64,
    /// `true` when unfused split-block beats or matches fusion.
    pub unfused_wins_or_ties: bool,
}

/// Classify the Metal 4 NA sparse `slc` memory access path for a given precision and block size.
pub const fn classify_nsa_slc_access_path(
    precision: NsaKvPrecision,
    select_block_size: u64,
    force_tg_kv_staging: bool,
    na_bn_tokens: u64,
) -> NsaAccessPath {
    match precision {
        NsaKvPrecision::Q4_0 => NsaAccessPath::TgKvQ4Dequant,
        NsaKvPrecision::Fp16 => {
            if force_tg_kv_staging || select_block_size < na_bn_tokens {
                NsaAccessPath::TgKvStaged
            } else {
                NsaAccessPath::DirectDeviceZeroTgKv
            }
        }
    }
}

struct SlcCall {
    slc_tokens: u64,
    slc_kernel: NsaSlcKernel,
    select_block_size: u64,
    precision: NsaKvPrecision,
    slc_splits: u64,
    force_tg_kv_staging: bool,
}

fn estimate_slc_latency_us(
    shape: NsaShape,
    call: SlcCall,
    hw: NsaHardware,
) -> Result<(f64, NsaAccessPath, u64, u64), KvDecodeError> {
    let SlcCall {
        slc_tokens,
        slc_kernel,
        select_block_size,
        precision,
        slc_splits,
        force_tg_kv_staging,
    } = call;
    let h_q = shape.query_heads()?;
    let b_pair = precision.bytes_per_kv_pair(shape.head_dim)?;
    let base_slc_bytes = slc_tokens
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(b_pair))
        .ok_or(KvDecodeError::Overflow("slc_bytes"))?;
    let slc_flops = 4u64
        .checked_mul(h_q)
        .and_then(|v| v.checked_mul(shape.head_dim))
        .and_then(|v| v.checked_mul(shape.query_tokens))
        .and_then(|v| v.checked_mul(slc_tokens))
        .ok_or(KvDecodeError::Overflow("slc_flops"))?;

    match slc_kernel {
        NsaSlcKernel::SharedSimd => {
            let us = if shape.query_tokens == 1 {
                let base = hw.slc_shared_simd_base_us
                    + hw.slc_shared_simd_per_g_us * shape.gqa_ratio as f64;
                if precision == NsaKvPrecision::Q4_0 {
                    base * hw.slc_simd_q4_factor
                } else {
                    base
                }
            } else {
                4.0 + (slc_flops as f64) / (hw.slc_shared_simd_multi_q_tflops * 1e6)
            };
            Ok((us, NsaAccessPath::SimdCompute, base_slc_bytes, slc_flops))
        }
        NsaSlcKernel::MobaPerHeadSimd => {
            // Each query head selects independent blocks -> g-fold KV memory amplification.
            let amp_bytes = base_slc_bytes
                .checked_mul(shape.gqa_ratio)
                .ok_or(KvDecodeError::Overflow("moba_amp_bytes"))?;
            let us = if shape.query_tokens == 1 {
                hw.moba_simd_q1_base_us + (amp_bytes as f64) / (hw.moba_simd_q1_amp_gbps * 1e3)
            } else {
                4.0 + (slc_flops as f64) / (hw.moba_simd_multi_q_tflops * 1e6)
            };
            Ok((us, NsaAccessPath::SimdCompute, amp_bytes, slc_flops))
        }
        NsaSlcKernel::Metal4Na => {
            let access_path = classify_nsa_slc_access_path(
                precision,
                select_block_size,
                force_tg_kv_staging,
                hw.na_bn_tokens,
            );
            let us = if shape.query_tokens == 1 {
                let tgs = shape
                    .kv_heads
                    .checked_mul(slc_splits)
                    .ok_or(KvDecodeError::Overflow("slc_threadgroups"))?;
                let core_util = (tgs.min(hw.gpu_cores) as f64) / (hw.gpu_cores as f64);
                let wave_factor = if tgs >= hw.gpu_cores.saturating_mul(2) {
                    hw.slc_double_wave_factor
                } else {
                    1.0
                };
                // GQA heads g <= 16 pack into one BM=16 Metal 4 NA matrix tile; calibrate around g=16.
                let g_delta = 16i64 - (shape.gqa_ratio.min(16) as i64);
                let g_scale = (1.0 - hw.slc_gqa_pack_slope * (g_delta as f64)).max(0.75);
                let reduce_us = if slc_splits > 1 {
                    hw.slc_split_reduce_log2_us * (slc_splits as f64).log2()
                } else {
                    0.0
                };
                match access_path {
                    NsaAccessPath::DirectDeviceZeroTgKv => {
                        let work = hw.slc_zero_tgkv_base_work_us * g_scale;
                        hw.slc_zero_tgkv_launch_us + reduce_us + (work / core_util) * wave_factor
                    }
                    NsaAccessPath::TgKvQ4Dequant => {
                        let work = hw.slc_q4_base_work_us * g_scale;
                        hw.slc_staged_launch_us + (work / core_util) * wave_factor
                    }
                    NsaAccessPath::TgKvStaged | NsaAccessPath::SimdCompute => {
                        let work = hw.slc_staged_fp16_base_work_us * g_scale;
                        hw.slc_staged_launch_us + (work / core_util) * wave_factor
                    }
                }
            } else {
                let na_tflops = match access_path {
                    NsaAccessPath::DirectDeviceZeroTgKv => hw.na_multi_q_fp16_tflops,
                    NsaAccessPath::TgKvQ4Dequant => hw.na_multi_q_q4_tflops,
                    NsaAccessPath::TgKvStaged | NsaAccessPath::SimdCompute => {
                        hw.na_multi_q_staged_tflops
                    }
                };
                2.7 + (slc_flops as f64) / (na_tflops * 1e6)
            };
            Ok((us, access_path, base_slc_bytes, slc_flops))
        }
    }
}

/// Predict latency, memory traffic, effective throughput, and physical regime for one NSA, MoBA,
/// or dense Metal 4 attention cell.
pub fn estimate_nsa_attention(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    kernel: NsaKernel,
    options: NsaStageOptions,
    hw: NsaHardware,
) -> Result<NsaEstimate, KvDecodeError> {
    let h_q = shape.validate()?;
    config.validate()?;
    options.validate()?;
    hw.validate()?;

    let b_pair = precision.bytes_per_kv_pair(shape.head_dim)?;
    let dense_kv_bytes = shape
        .context_tokens
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(b_pair))
        .ok_or(KvDecodeError::Overflow("dense_kv_bytes"))?;
    let s_cmp = config.compressed_tokens(shape.context_tokens)?;
    let cmp_kv_bytes = s_cmp
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(b_pair))
        .ok_or(KvDecodeError::Overflow("cmp_kv_bytes"))?;
    let slc_tokens = config.selected_tokens(shape.context_tokens)?;
    let win_tokens = config.active_window_tokens(shape.context_tokens)?;
    let n_blocks = config.candidate_blocks(shape.context_tokens)?;

    let total_dense_bytes = shape
        .layers
        .checked_mul(dense_kv_bytes)
        .ok_or(KvDecodeError::Overflow("total_dense_bytes"))?;
    let dense_slc_resident = total_dense_bytes <= hw.slc_capacity_bytes;

    match kernel {
        NsaKernel::DenseMetal4Na => {
            let flops = 4u64
                .checked_mul(h_q)
                .and_then(|v| v.checked_mul(shape.head_dim))
                .and_then(|v| v.checked_mul(shape.query_tokens))
                .and_then(|v| v.checked_mul(shape.context_tokens))
                .ok_or(KvDecodeError::Overflow("dense_flops"))?;
            let (us, access_path, regime) = match precision {
                NsaKvPrecision::Fp16 => {
                    let bw = if dense_slc_resident {
                        hw.dense_na_fp16_slc_gbps
                    } else {
                        hw.dense_na_fp16_dram_gbps
                    };
                    let bw_us = (dense_kv_bytes as f64) / (bw * 1e3);
                    let comp_us = (flops as f64) / (hw.na_multi_q_fp16_tflops * 1e6);
                    let regime = if bw_us >= comp_us {
                        NsaRegime::BandwidthBound
                    } else {
                        NsaRegime::ComputeBound
                    };
                    (
                        hw.dense_na_fp16_launch_us + bw_us.max(comp_us),
                        NsaAccessPath::DirectDeviceZeroTgKv,
                        regime,
                    )
                }
                NsaKvPrecision::Q4_0 => {
                    let comp_us = (flops as f64) / (hw.dense_na_q4_tflops * 1e6);
                    (
                        hw.dense_na_q4_launch_us + comp_us,
                        NsaAccessPath::TgKvQ4Dequant,
                        NsaRegime::Q4DequantPenalty,
                    )
                }
            };
            let eff_gbps = (dense_kv_bytes as f64) / (us * 1e3);
            let eff_tflops = (flops as f64) / (us * 1e6);
            Ok(NsaEstimate {
                kernel,
                precision,
                access_path,
                regime,
                slc_resident: dense_slc_resident,
                kv_bytes_read_per_layer: dense_kv_bytes,
                kv_bytes_stored_per_layer: dense_kv_bytes,
                flops_per_layer: flops,
                latency_us_per_layer: us,
                effective_bandwidth_gbps: eff_gbps,
                effective_tflops: eff_tflops,
                stage_breakdown: None,
            })
        }
        NsaKernel::DenseSimd => {
            let flops = 4u64
                .checked_mul(h_q)
                .and_then(|v| v.checked_mul(shape.head_dim))
                .and_then(|v| v.checked_mul(shape.query_tokens))
                .and_then(|v| v.checked_mul(shape.context_tokens))
                .ok_or(KvDecodeError::Overflow("dense_flops"))?;
            let ridge = match precision {
                NsaKvPrecision::Fp16 => hw.dense_simd_fp16_tflops,
                NsaKvPrecision::Q4_0 => hw.dense_simd_q4_tflops,
            };
            let us = hw.dense_simd_launch_us + (flops as f64) / (ridge * 1e6);
            let eff_gbps = (dense_kv_bytes as f64) / (us * 1e3);
            let eff_tflops = (flops as f64) / (us * 1e6);
            Ok(NsaEstimate {
                kernel,
                precision,
                access_path: NsaAccessPath::SimdCompute,
                regime: NsaRegime::ComputeBound,
                slc_resident: dense_slc_resident,
                kv_bytes_read_per_layer: dense_kv_bytes,
                kv_bytes_stored_per_layer: dense_kv_bytes,
                flops_per_layer: flops,
                latency_us_per_layer: us,
                effective_bandwidth_gbps: eff_gbps,
                effective_tflops: eff_tflops,
                stage_breakdown: None,
            })
        }
        NsaKernel::NsaSlcOnly(slc_kernel) => {
            let (us, access_path, bytes_read, flops) = estimate_slc_latency_us(
                shape,
                SlcCall {
                    slc_tokens,
                    slc_kernel,
                    select_block_size: config.select_block_size,
                    precision,
                    slc_splits: options.slc_splits,
                    force_tg_kv_staging: options.force_tg_kv_staging,
                },
                hw,
            )?;
            let regime = match slc_kernel {
                NsaSlcKernel::SharedSimd | NsaSlcKernel::MobaPerHeadSimd => NsaRegime::ComputeBound,
                NsaSlcKernel::Metal4Na => {
                    if precision == NsaKvPrecision::Q4_0 {
                        NsaRegime::Q4DequantPenalty
                    } else if access_path == NsaAccessPath::TgKvStaged {
                        NsaRegime::TgKvStagingCliff
                    } else if shape.query_tokens == 1
                        && shape.kv_heads.saturating_mul(options.slc_splits) < hw.gpu_cores
                    {
                        NsaRegime::CoreStarved
                    } else if shape.query_tokens > 1 {
                        NsaRegime::ComputeBound
                    } else {
                        NsaRegime::SparseGatherBound
                    }
                }
            };
            let stored = dense_kv_bytes
                .checked_add(cmp_kv_bytes)
                .ok_or(KvDecodeError::Overflow("nsa_stored_bytes"))?;
            let eff_gbps = (bytes_read as f64) / (us * 1e3);
            let eff_tflops = (flops as f64) / (us * 1e6);
            Ok(NsaEstimate {
                kernel,
                precision,
                access_path,
                regime,
                slc_resident: dense_slc_resident,
                kv_bytes_read_per_layer: bytes_read,
                kv_bytes_stored_per_layer: stored,
                flops_per_layer: flops,
                latency_us_per_layer: us,
                effective_bandwidth_gbps: eff_gbps,
                effective_tflops: eff_tflops,
                stage_breakdown: None,
            })
        }
        NsaKernel::NsaFull => {
            let cmp_flops = 4u64
                .checked_mul(h_q)
                .and_then(|v| v.checked_mul(shape.head_dim))
                .and_then(|v| v.checked_mul(shape.query_tokens))
                .and_then(|v| v.checked_mul(s_cmp))
                .ok_or(KvDecodeError::Overflow("cmp_flops"))?;
            let win_flops = 4u64
                .checked_mul(h_q)
                .and_then(|v| v.checked_mul(shape.head_dim))
                .and_then(|v| v.checked_mul(shape.query_tokens))
                .and_then(|v| v.checked_mul(win_tokens))
                .ok_or(KvDecodeError::Overflow("win_flops"))?;
            let win_kv_bytes = win_tokens
                .checked_mul(shape.kv_heads)
                .and_then(|v| v.checked_mul(b_pair))
                .ok_or(KvDecodeError::Overflow("win_kv_bytes"))?;

            // Stage 1: Compressed-KV branch `cmp`
            let raw_cmp_us = if options.cmp_use_na {
                if shape.query_tokens == 1 {
                    match precision {
                        NsaKvPrecision::Fp16 => {
                            hw.cmp_na_fp16_launch_us
                                + (cmp_kv_bytes as f64) / (hw.cmp_na_fp16_gbps * 1e3)
                        }
                        NsaKvPrecision::Q4_0 => {
                            hw.cmp_na_q4_launch_us
                                + (cmp_flops as f64) / (hw.cmp_na_q4_tflops * 1e6)
                        }
                    }
                } else {
                    2.5 + (cmp_flops as f64) / (hw.na_multi_q_branch_tflops * 1e6)
                }
            } else {
                hw.cmp_simd_launch_us + (cmp_flops as f64) / (hw.cmp_simd_tflops * 1e6)
            };

            // Stage 2: Block importance reduction + top-n selection `topk`
            let topk_m2_q1 = hw.topk_parallel_launch_us
                + hw.topk_parallel_per_block_us * (n_blocks as f64)
                + hw.topk_parallel_per_block_sel_us
                    * (n_blocks as f64)
                    * (config.num_selected_blocks as f64);
            let topk_q1 = match options.topk_mode {
                NsaTopkMode::MultiSimdgroupParallel => topk_m2_q1,
                NsaTopkMode::SingleSimdgroupMax => topk_m2_q1 * hw.topk_single_sg_factor,
                NsaTopkMode::SerialScan => {
                    hw.topk_serial_launch_us + hw.topk_serial_per_block_us * (n_blocks as f64)
                }
            };
            let raw_topk_us = if shape.query_tokens == 1 {
                topk_q1
            } else {
                let waves = ((shape.query_tokens as f64) / (hw.gpu_cores as f64)).max(1.0);
                topk_q1 * waves
            };

            // Stage 3: Fine block-sparse gather `slc`
            // Fusing `slc + win + gate` collapses `slc_splits` to 1 at `Q = 1` (core starvation).
            let eff_splits = if options.fuse_slc_win_gate {
                1
            } else {
                options.slc_splits
            };
            let (raw_slc_us, access_path, slc_kv_bytes, slc_flops) = estimate_slc_latency_us(
                shape,
                SlcCall {
                    slc_tokens,
                    slc_kernel: NsaSlcKernel::Metal4Na,
                    select_block_size: config.select_block_size,
                    precision,
                    slc_splits: eff_splits,
                    force_tg_kv_staging: options.force_tg_kv_staging,
                },
                hw,
            )?;

            // Stage 4: Sliding-window branch + 3-branch sigmoid gate `win + gate`
            let raw_win_us = if shape.query_tokens == 1 {
                match precision {
                    NsaKvPrecision::Fp16 => hw.win_gate_q1_fp16_us,
                    NsaKvPrecision::Q4_0 => hw.win_gate_q1_q4_us,
                }
            } else {
                3.0 + (win_flops as f64) / (hw.na_multi_q_branch_tflops * 1e6)
            };

            let raw_fusion_us = if options.fuse_slc_win_gate && shape.query_tokens > 1 {
                if shape.query_tokens <= 16 {
                    hw.fusion_occupancy_penalty_q16_us
                } else {
                    hw.fusion_occupancy_penalty_q64_us
                }
            } else {
                0.0
            };

            let active_kv_bytes = cmp_kv_bytes
                .checked_add(slc_kv_bytes)
                .and_then(|v| v.checked_add(win_kv_bytes))
                .ok_or(KvDecodeError::Overflow("nsa_active_kv_bytes"))?;
            let total_nsa_active_bytes = shape
                .layers
                .checked_mul(active_kv_bytes)
                .ok_or(KvDecodeError::Overflow("total_nsa_active_bytes"))?;
            let nsa_slc_resident =
                shape.layers == 1 && total_nsa_active_bytes <= hw.slc_capacity_bytes;

            let slc_scale = if nsa_slc_resident {
                hw.nsa_slc_residency_factor
            } else {
                1.0
            };
            let cmp_us = raw_cmp_us * slc_scale;
            let topk_us = raw_topk_us * slc_scale;
            let slc_us = raw_slc_us * slc_scale;
            let win_gate_us = raw_win_us * slc_scale;
            let fusion_penalty_us = raw_fusion_us * slc_scale;
            let total_us = cmp_us + topk_us + slc_us + win_gate_us + fusion_penalty_us;
            let routing_fraction = (cmp_us + topk_us) / total_us;

            let total_flops = cmp_flops
                .checked_add(slc_flops)
                .and_then(|v| v.checked_add(win_flops))
                .ok_or(KvDecodeError::Overflow("nsa_total_flops"))?;
            let stored_kv_bytes = dense_kv_bytes
                .checked_add(cmp_kv_bytes)
                .ok_or(KvDecodeError::Overflow("nsa_stored_kv_bytes"))?;

            let regime = if precision == NsaKvPrecision::Q4_0 {
                NsaRegime::Q4DequantPenalty
            } else if options.fuse_slc_win_gate {
                NsaRegime::FusionOccupancyPenalty
            } else if access_path == NsaAccessPath::TgKvStaged {
                NsaRegime::TgKvStagingCliff
            } else if routing_fraction >= 0.50 {
                NsaRegime::RoutingBound
            } else {
                NsaRegime::SparseGatherBound
            };

            let eff_gbps = (active_kv_bytes as f64) / (total_us * 1e3);
            let eff_tflops = (total_flops as f64) / (total_us * 1e6);
            Ok(NsaEstimate {
                kernel,
                precision,
                access_path,
                regime,
                slc_resident: nsa_slc_resident,
                kv_bytes_read_per_layer: active_kv_bytes,
                kv_bytes_stored_per_layer: stored_kv_bytes,
                flops_per_layer: total_flops,
                latency_us_per_layer: total_us,
                effective_bandwidth_gbps: eff_gbps,
                effective_tflops: eff_tflops,
                stage_breakdown: Some(NsaStageBreakdown {
                    cmp_us,
                    topk_us,
                    slc_us,
                    win_gate_us,
                    fusion_penalty_us,
                    routing_fraction,
                }),
            })
        }
    }
}

/// Compare full 3-branch NSA against steel-manned Dense Metal 4 NA and Dense SIMD baselines (`H1`).
pub fn compare_nsa_vs_dense(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    options: NsaStageOptions,
    hw: NsaHardware,
) -> Result<NsaVsDenseComparison, KvDecodeError> {
    let nsa = estimate_nsa_attention(shape, config, precision, NsaKernel::NsaFull, options, hw)?;
    let dense_na = estimate_nsa_attention(
        shape,
        config,
        precision,
        NsaKernel::DenseMetal4Na,
        options,
        hw,
    )?;
    let dense_simd =
        estimate_nsa_attention(shape, config, precision, NsaKernel::DenseSimd, options, hw)?;
    let speedup_vs_dense_na = dense_na.latency_us_per_layer / nsa.latency_us_per_layer;
    let speedup_vs_dense_simd = dense_simd.latency_us_per_layer / nsa.latency_us_per_layer;
    let routing_fraction = nsa
        .stage_breakdown
        .map_or(0.0, |breakdown| breakdown.routing_fraction);
    Ok(NsaVsDenseComparison {
        nsa,
        dense_na,
        dense_simd,
        speedup_vs_dense_na,
        speedup_vs_dense_simd,
        nsa_wins_vs_dense_na: speedup_vs_dense_na >= 1.0,
        routing_fraction,
    })
}

/// Sweep context lengths to locate the NSA vs Dense Metal 4 NA crossover `S*` (`H1`).
pub fn evaluate_nsa_context_crossover(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    options: NsaStageOptions,
    hw: NsaHardware,
    context_sweep: &[u64],
) -> Result<NsaCrossoverReport, KvDecodeError> {
    if context_sweep.is_empty() {
        return Err(KvDecodeError::Zero("context_sweep"));
    }
    let mut points: Vec<NsaCrossoverPoint> = Vec::with_capacity(context_sweep.len());
    let mut crossover_context_tokens = None;
    let mut interpolated_crossover_tokens = None;

    for &ctx in context_sweep {
        let mut s = shape;
        s.context_tokens = ctx;
        let cmp = compare_nsa_vs_dense(s, config, precision, options, hw)?;
        let point = NsaCrossoverPoint {
            context_tokens: ctx,
            nsa_us: cmp.nsa.latency_us_per_layer,
            dense_na_us: cmp.dense_na.latency_us_per_layer,
            speedup_vs_dense_na: cmp.speedup_vs_dense_na,
            routing_fraction: cmp.routing_fraction,
        };
        if crossover_context_tokens.is_none() && point.speedup_vs_dense_na >= 1.0 {
            crossover_context_tokens = Some(ctx);
            if let Some(prev) = points.last() {
                let d_prev = prev.nsa_us - prev.dense_na_us;
                let d_curr = point.nsa_us - point.dense_na_us;
                if d_prev > 0.0 && d_curr <= 0.0 {
                    let frac = d_prev / (d_prev - d_curr);
                    let s_star = (prev.context_tokens as f64)
                        + frac * ((point.context_tokens - prev.context_tokens) as f64);
                    interpolated_crossover_tokens = Some(s_star.round() as u64);
                }
            } else {
                interpolated_crossover_tokens = Some(ctx);
            }
        }
        points.push(point);
    }

    Ok(NsaCrossoverReport {
        points,
        crossover_context_tokens,
        interpolated_crossover_tokens,
    })
}

/// Compare GQA-shared Metal 4 NA `slc` against GQA-shared SIMD and per-head MoBA SIMD (`H2`).
pub fn compare_nsa_vs_moba(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    slc_splits: u64,
    hw: NsaHardware,
) -> Result<NsaVsMobaComparison, KvDecodeError> {
    let mut opts = NsaStageOptions::evolved_m5_pro();
    opts.slc_splits = slc_splits;
    let nsa_slc_na = estimate_nsa_attention(
        shape,
        config,
        precision,
        NsaKernel::NsaSlcOnly(NsaSlcKernel::Metal4Na),
        opts,
        hw,
    )?;
    let nsa_slc_simd = estimate_nsa_attention(
        shape,
        config,
        precision,
        NsaKernel::NsaSlcOnly(NsaSlcKernel::SharedSimd),
        opts,
        hw,
    )?;
    let moba_per_head_simd = estimate_nsa_attention(
        shape,
        config,
        precision,
        NsaKernel::NsaSlcOnly(NsaSlcKernel::MobaPerHeadSimd),
        opts,
        hw,
    )?;
    let na_speedup_vs_moba =
        moba_per_head_simd.latency_us_per_layer / nsa_slc_na.latency_us_per_layer;
    let na_speedup_vs_shared_simd =
        nsa_slc_simd.latency_us_per_layer / nsa_slc_na.latency_us_per_layer;
    Ok(NsaVsMobaComparison {
        nsa_slc_na,
        nsa_slc_simd,
        moba_per_head_simd,
        na_speedup_vs_moba,
        na_speedup_vs_shared_simd,
        moba_kv_amplification_factor: shape.gqa_ratio,
    })
}

/// Evaluate the `BN = 64` (`16 KiB` VM page) zero-`tgKV` cliff across `B in {16, 32, 64, 128}`
/// at fixed selected token count `n * B` (`H3`).
pub fn compare_nsa_block_cliff(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    slc_splits: u64,
    hw: NsaHardware,
) -> Result<NsaBlockCliffComparison, KvDecodeError> {
    let total_selected = config.selected_tokens(shape.context_tokens)?;
    if total_selected < 128 {
        return Err(KvDecodeError::UnsupportedCombination(
            "selected_tokens_below_128",
        ));
    }
    let mut base_opts = NsaStageOptions::evolved_m5_pro();
    base_opts.slc_splits = slc_splits;
    let slc_kernel = NsaKernel::NsaSlcOnly(NsaSlcKernel::Metal4Na);

    let eval_block = |b: u64, force_staged: bool| -> Result<NsaEstimate, KvDecodeError> {
        let mut cfg = config;
        cfg.select_block_size = b;
        cfg.num_selected_blocks = total_selected.div_ceil(b);
        let mut opts = base_opts;
        opts.force_tg_kv_staging = force_staged;
        estimate_nsa_attention(shape, cfg, precision, slc_kernel, opts, hw)
    };

    let slc_b16_staged = eval_block(16, false)?;
    let slc_b32_staged = eval_block(32, false)?;
    let slc_b64_forced_staged = eval_block(64, true)?;
    let slc_b64_zero_tgkv = eval_block(64, false)?;
    let slc_b128_zero_tgkv = eval_block(128, false)?;
    let zero_tgkv_cliff_speedup_vs_b16 =
        slc_b16_staged.latency_us_per_layer / slc_b64_zero_tgkv.latency_us_per_layer;
    let zero_tgkv_cliff_speedup_vs_forced_staged =
        slc_b64_forced_staged.latency_us_per_layer / slc_b64_zero_tgkv.latency_us_per_layer;

    Ok(NsaBlockCliffComparison {
        slc_b16_staged,
        slc_b32_staged,
        slc_b64_forced_staged,
        slc_b64_zero_tgkv,
        slc_b128_zero_tgkv,
        zero_tgkv_cliff_speedup_vs_b16,
        zero_tgkv_cliff_speedup_vs_forced_staged,
    })
}

/// Compare `FP16` vs `Q4_0` under NSA or dense Metal 4 attention (`H4` capacity-only inversion).
pub fn compare_nsa_fp16_vs_q4(
    shape: NsaShape,
    config: NsaConfig,
    kernel: NsaKernel,
    options: NsaStageOptions,
    hw: NsaHardware,
) -> Result<NsaPrecisionComparison, KvDecodeError> {
    let fp16 = estimate_nsa_attention(shape, config, NsaKvPrecision::Fp16, kernel, options, hw)?;
    let q4_0 = estimate_nsa_attention(shape, config, NsaKvPrecision::Q4_0, kernel, options, hw)?;
    let q4_slowdown_factor = q4_0.latency_us_per_layer / fp16.latency_us_per_layer;
    let kv_footprint_savings_ratio =
        (fp16.kv_bytes_stored_per_layer as f64) / (q4_0.kv_bytes_stored_per_layer as f64);
    let capacity_only_tradeoff = q4_slowdown_factor > 1.0 && kv_footprint_savings_ratio > 1.0;
    Ok(NsaPrecisionComparison {
        fp16,
        q4_0,
        q4_slowdown_factor,
        kv_footprint_savings_ratio,
        capacity_only_tradeoff,
    })
}

/// Compare unfused split-block NSA against fused `slc + win + gate` (`H5` fusion negative finding).
pub fn compare_nsa_fusion(
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    options: NsaStageOptions,
    hw: NsaHardware,
) -> Result<NsaFusionComparison, KvDecodeError> {
    let mut unfused_opts = options;
    unfused_opts.fuse_slc_win_gate = false;
    let mut fused_opts = options;
    fused_opts.fuse_slc_win_gate = true;

    let unfused = estimate_nsa_attention(
        shape,
        config,
        precision,
        NsaKernel::NsaFull,
        unfused_opts,
        hw,
    )?;
    let fused =
        estimate_nsa_attention(shape, config, precision, NsaKernel::NsaFull, fused_opts, hw)?;
    let fused_slowdown_factor = fused.latency_us_per_layer / unfused.latency_us_per_layer;
    Ok(NsaFusionComparison {
        unfused,
        fused,
        fused_slowdown_factor,
        unfused_wins_or_ties: fused_slowdown_factor >= 1.0,
    })
}
