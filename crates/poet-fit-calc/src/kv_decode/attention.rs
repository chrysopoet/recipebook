use super::{
    estimate_turboquant_attention, DecodeHardware, DecodeShape, KvDecodeError, KvPrecision,
    TurboQuantHardware, TurboQuantKernel, TurboQuantOptions,
};

/// Physical layout of the KV cache read by an attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvLayout {
    /// Contiguous linear KV buffer.
    Contiguous,
    /// Paged KV pool with sequentially assigned physical blocks of `block_size` tokens.
    PagedSequential {
        /// Number of KV tokens stored per physical block (`> 0`).
        block_size: u64,
    },
    /// Paged KV pool with randomly shuffled physical blocks of `block_size` tokens.
    PagedShuffled {
        /// Number of KV tokens stored per physical block (`> 0`).
        block_size: u64,
    },
}

impl KvLayout {
    /// Block size in tokens for paged layouts, or `None` for contiguous buffers.
    pub const fn block_size(self) -> Option<u64> {
        match self {
            KvLayout::Contiguous => None,
            KvLayout::PagedSequential { block_size } | KvLayout::PagedShuffled { block_size } => {
                Some(block_size)
            }
        }
    }

    /// Returns `true` when the KV cache uses a block table rather than a contiguous slab.
    pub const fn is_paged(self) -> bool {
        !matches!(self, KvLayout::Contiguous)
    }

    /// Validates that any paged layout specifies a positive `block_size`.
    pub fn validate(self) -> Result<(), KvDecodeError> {
        if self.block_size() == Some(0) {
            return Err(KvDecodeError::Zero("block_size"));
        }
        Ok(())
    }
}

/// Query-tile variant for Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MppBlockM {
    /// Default zero-`tgKV` fused `BM = 32` tile (`12 KiB` threadgroup SRAM, peak occupancy;
    /// uses `BM = 16` at `M <= 4`).
    Bm32,
    /// Wider `BM = 64` tile (`24 KiB` threadgroup SRAM, `-12%` occupancy penalty on M5 Pro).
    Bm64,
    /// macOS 27.3 `matmul2d_cooperative_tensor_layout::linear` (`execution_simdgroup`).
    LinearLayout,
}

/// Paged-KV access policy for Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MppPagingMode {
    /// Select zero-copy device block tensor slices whenever `block_size >= mpp_bn_tokens` and
    /// `block_size % mpp_bn_tokens == 0`; otherwise stage blocks through `16 KiB` `tgKV`.
    Auto,
    /// Force `16 KiB` `tgKV` gather staging even when `block_size == mpp_bn_tokens` (ablation).
    ForceTgKvStaging,
}

/// Attention kernel family evaluated by [`estimate_kv_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKernel {
    /// Two-stage scalar Split-K online-softmax kernel (supports FP16 and INT8 per-head-token).
    ScalarSplitK,
    /// Fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`mpp::tensor_ops::matmul2d`, FP16 KV).
    MppFlash2 {
        /// Query-tile / layout variant.
        block_m: MppBlockM,
        /// Paged-KV direct-slice vs `tgKV` staging selection.
        paging: MppPagingMode,
    },
    /// Materialized 3-pass `O(M * S)` FP32 score-matrix prefill baseline (FP16 KV).
    MppMaterialized3Pass,
}

impl AttentionKernel {
    /// Default fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`BM = 32`, automatic direct paging).
    pub const fn mpp_flash2_default() -> Self {
        Self::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::Auto,
        }
    }
}

/// Generalized attention geometry covering single-token decode (`query_len = 1`),
/// speculative verification / chunked decode (`query_len = 2..=64`), and prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    /// Number of transformer layers.
    pub layers: u64,
    /// Number of query heads per layer.
    pub q_heads: u64,
    /// Number of key/value heads per layer.
    pub kv_heads: u64,
    /// Dimension of each head (`d`).
    pub head_dim: u64,
    /// Number of query tokens (`M`).
    pub query_len: u64,
    /// Number of cached KV sequence positions (`S`).
    pub seq_len: u64,
    /// Whether causal triangular masking halves effective attention pairs.
    pub causal: bool,
}

impl AttentionShape {
    /// Constructs an attention geometry.
    pub const fn new(
        layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        query_len: u64,
        seq_len: u64,
        causal: bool,
    ) -> Self {
        Self {
            layers,
            q_heads,
            kv_heads,
            head_dim,
            query_len,
            seq_len,
            causal,
        }
    }

    /// Converts a single-token [`DecodeShape`] into a non-causal `query_len = 1` [`AttentionShape`].
    pub const fn from_decode(shape: DecodeShape) -> Self {
        Self {
            layers: shape.layers,
            q_heads: shape.q_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            query_len: 1,
            seq_len: shape.seq_len,
            causal: false,
        }
    }

    /// Validates that all dimensions are positive and `q_heads` is a multiple of `kv_heads`.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        for (name, value) in [
            ("layers", self.layers),
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("query_len", self.query_len),
            ("seq_len", self.seq_len),
        ] {
            if value == 0 {
                return Err(KvDecodeError::Zero(name));
            }
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(KvDecodeError::Grouping);
        }
        Ok(())
    }

    /// Grouped-query attention ratio (`q_heads / kv_heads`).
    pub fn gqa_ratio(&self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        Ok(self.q_heads / self.kv_heads)
    }
}

/// Hardware calibration constants for scalar Split-K, paged KV, and Metal 4 MPP prefill rooflines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionHardware {
    /// Base scalar Split-K decode hardware constants.
    pub decode: DecodeHardware,
    /// Fixed block-table address overhead fraction for paged scalar Split-K (`0.005` = `+0.5%`).
    pub scalar_paged_base_overhead: f64,
    /// Per-block loop boundary overhead numerator divided by `block_size` (`0.14`).
    pub scalar_paged_per_block_overhead: f64,
    /// Sustained Metal 4 MPP zero-`tgKV` 2D tensor DRAM streaming bandwidth in `GB/s` (`274.0`).
    pub mpp_dram_bandwidth_gbps: f64,
    /// Native MPP `BN` KV tile width in tokens (`64`: `64 * 128 * 2 B = 16 KiB` = 1 ARM64 VM page).
    pub mpp_bn_tokens: u64,
    /// Block-table overhead fraction for zero-copy direct paged MPP slices (`0.01` = `+1.0%`).
    pub mpp_direct_paged_overhead: f64,
    /// Peak fused zero-`tgKV` `BM = 32` MPP FlashAttention-2 throughput in `TFLOP/s` (`19.6`).
    pub mpp_bm32_tflops: f64,
    /// Occupancy multiplier in `(0.0, 1.0]` for `BM = 64` (`24 KiB` TG SRAM) vs `BM = 32` (`0.88`).
    pub mpp_bm64_factor: f64,
    /// Sustained throughput for `matmul2d_cooperative_tensor_layout::linear` in `TFLOP/s` (`7.9`).
    pub mpp_linear_tflops: f64,
    /// Sustained throughput ceiling on the `16 KiB` `tgKV` staging cliff in `TFLOP/s` (`2.58`).
    pub mpp_staged_tgkv_tflops: f64,
    /// Cross-wave K/V DRAM reload efficiency multiplier when `kv_bytes > slc_bytes` and `M > 8` (`0.88`).
    pub mpp_slc_spill_compute_factor: f64,
    /// Single-kernel fused Metal 4 MPP dispatch overhead in microseconds (`1.5`).
    pub mpp_launch_overhead_us: f64,
    /// DRAM bytes moved per materialized score element in 3-pass `O(M * S)` attention (`16.0`).
    pub materialized_score_bytes_per_pair: f64,
    /// Sub-4-bit affine and TurboQuant Metal 4 roofline calibration constants.
    pub turboquant: TurboQuantHardware,
}

impl AttentionHardware {
    /// Apple M5 Pro 16-core Metal 4 GPU calibration grounded in `materith/gpu/kv-cache-attention`
    /// (`20270101T001148-c74c`), `materith/gpu/kv-cache-paged-and-prefill-attention`
    /// (`20270101T105412-0aac`, `head_dim = 128`, `num_kv_heads = 8`, `gqa = 4`), and
    /// `materith/gpu/turboquant-kv-metal4-roofline` (`20270101T162604-ccff`).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            decode: DecodeHardware::apple_m5_pro_calibrated(),
            scalar_paged_base_overhead: 0.005,
            scalar_paged_per_block_overhead: 0.14,
            mpp_dram_bandwidth_gbps: 274.0,
            mpp_bn_tokens: 64,
            mpp_direct_paged_overhead: 0.01,
            mpp_bm32_tflops: 19.6,
            mpp_bm64_factor: 0.88,
            mpp_linear_tflops: 7.9,
            mpp_staged_tgkv_tflops: 2.58,
            mpp_slc_spill_compute_factor: 0.88,
            mpp_launch_overhead_us: 1.5,
            materialized_score_bytes_per_pair: 16.0,
            turboquant: TurboQuantHardware::apple_m5_pro_calibrated(),
        }
    }

    /// Validates that every calibration parameter is finite and physically valid.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        self.decode.validate()?;
        if !self.scalar_paged_base_overhead.is_finite() || self.scalar_paged_base_overhead < 0.0 {
            return Err(KvDecodeError::InvalidHardware("scalar_paged_base_overhead"));
        }
        if !self.scalar_paged_per_block_overhead.is_finite()
            || self.scalar_paged_per_block_overhead < 0.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "scalar_paged_per_block_overhead",
            ));
        }
        if !self.mpp_dram_bandwidth_gbps.is_finite() || self.mpp_dram_bandwidth_gbps <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_dram_bandwidth_gbps"));
        }
        if self.mpp_bn_tokens == 0 {
            return Err(KvDecodeError::InvalidHardware("mpp_bn_tokens"));
        }
        if !self.mpp_direct_paged_overhead.is_finite() || self.mpp_direct_paged_overhead < 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_direct_paged_overhead"));
        }
        if !self.mpp_bm32_tflops.is_finite() || self.mpp_bm32_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_bm32_tflops"));
        }
        if !self.mpp_bm64_factor.is_finite()
            || self.mpp_bm64_factor <= 0.0
            || self.mpp_bm64_factor > 1.0
        {
            return Err(KvDecodeError::InvalidHardware("mpp_bm64_factor"));
        }
        if !self.mpp_linear_tflops.is_finite() || self.mpp_linear_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_linear_tflops"));
        }
        if !self.mpp_staged_tgkv_tflops.is_finite() || self.mpp_staged_tgkv_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_staged_tgkv_tflops"));
        }
        if !self.mpp_slc_spill_compute_factor.is_finite()
            || self.mpp_slc_spill_compute_factor <= 0.0
            || self.mpp_slc_spill_compute_factor > 1.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "mpp_slc_spill_compute_factor",
            ));
        }
        if !self.mpp_launch_overhead_us.is_finite() || self.mpp_launch_overhead_us < 0.0 {
            return Err(KvDecodeError::InvalidHardware("mpp_launch_overhead_us"));
        }
        if !self.materialized_score_bytes_per_pair.is_finite()
            || self.materialized_score_bytes_per_pair <= 0.0
        {
            return Err(KvDecodeError::InvalidHardware(
                "materialized_score_bytes_per_pair",
            ));
        }
        self.turboquant.validate()?;
        Ok(())
    }
}

/// Memory access path taken by a Metal 4 MPP FlashAttention-2 kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedMppAccessPath {
    /// Not applicable (scalar Split-K or materialized 3-pass kernel).
    NotApplicable,
    /// Contiguous direct device tensor reads into `matmul2d`.
    ContiguousDirect,
    /// Paged zero-copy device block tensor slices (`block_size >= BN && block_size % BN == 0`).
    ZeroCopyBlockSlice,
    /// Paged gather through `16 KiB` threadgroup SRAM (`tgKV` staging cliff; `5.7–5.8x` slower).
    TgKvStagedCliff,
}

/// Dominant physical bottleneck for an attention step across scalar, paged, MPP, and prefill modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionRegime {
    /// Scalar Split-K dominated by sustained DRAM streaming bandwidth (plus any paged indirection).
    ScalarMemoryBandwidth,
    /// Scalar Split-K dominated by memory bandwidth inside the SLC-spill boundary transition band.
    ScalarSlcBoundary,
    /// Scalar Split-K dominated by the scalar online-softmax compute ridge.
    ScalarSoftmaxRidge,
    /// Metal 4 MPP zero-`tgKV` direct device reads, memory-bandwidth bound (e.g. `M = 1..4` decode).
    MppDirectMemoryBandwidth,
    /// Metal 4 MPP zero-`tgKV` direct device reads, tensor-op compute-ridge bound.
    MppDirectComputeRidge,
    /// Metal 4 MPP paged KV trapped on the `16 KiB` `tgKV` staging cliff (`block_size < BN`).
    MppTgKvStagingCliff,
    /// Materialized 3-pass `O(M * S)` attention dominated by score-matrix DRAM traffic.
    MaterializedScoreBandwidth,
}

/// Roofline estimate for contiguous/paged decode, speculative verify, or prefill attention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvAttentionEstimate {
    /// Kernel family evaluated.
    pub kernel: AttentionKernel,
    /// KV storage precision evaluated.
    pub precision: KvPrecision,
    /// KV buffer layout evaluated.
    pub layout: KvLayout,
    /// Metal 4 MPP paged/contiguous memory access path classification.
    pub access_path: PagedMppAccessPath,
    /// KV bytes read per transformer layer.
    pub kv_bytes_per_layer: u64,
    /// Total KV bytes read across all `layers`.
    pub total_kv_bytes: u64,
    /// Effective attention FLOPs per layer (`4 * q_heads * M * S * head_dim`, halved if causal).
    pub attention_flops_per_layer: u64,
    /// Memory-bound time component per layer in microseconds.
    pub memory_time_per_layer_us: f64,
    /// Compute-ridge time component per layer in microseconds.
    pub compute_time_per_layer_us: f64,
    /// Predicted per-layer attention latency in microseconds.
    pub estimated_per_layer_us: f64,
    /// Predicted total attention latency across all layers in microseconds.
    pub estimated_total_us: f64,
    /// Predicted effective KV streaming bandwidth in decimal `GB/s`.
    pub effective_bandwidth_gbps: f64,
    /// Predicted effective attention throughput in `TFLOP/s`.
    pub effective_tflops: f64,
    /// Dominant physical bottleneck regime.
    pub regime: AttentionRegime,
}

impl KvAttentionEstimate {
    /// Returns `true` when this configuration falls onto the Metal 4 MPP `tgKV` staging cliff.
    pub const fn hits_tgkv_staging_cliff(&self) -> bool {
        matches!(self.access_path, PagedMppAccessPath::TgKvStagedCliff)
    }
}

/// Side-by-side comparison of scalar Split-K vs zero-`tgKV` Metal 4 MPP FlashAttention-2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KernelCrossoverComparison {
    /// Baseline two-stage scalar Split-K estimate.
    pub scalar: KvAttentionEstimate,
    /// Candidate zero-`tgKV` Metal 4 MPP FlashAttention-2 (`BM = 32`) estimate.
    pub mpp: KvAttentionEstimate,
    /// Predicted speedup (`scalar_us / mpp_us`; `> 1.0` means MPP beats scalar Split-K).
    pub mpp_speedup_vs_scalar: f64,
    /// `true` when Metal 4 MPP is strictly faster than scalar Split-K.
    pub mpp_wins: bool,
}

/// Side-by-side comparison of a candidate paged block size against native `BN`-aligned zero-copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedMppCliffComparison {
    /// Candidate paged configuration (`block_size`).
    pub candidate: KvAttentionEstimate,
    /// Native `BN`-aligned zero-copy paged configuration (`block_size = hw.mpp_bn_tokens`).
    pub zero_copy: KvAttentionEstimate,
    /// Predicted speedup (`candidate_us / zero_copy_us`) from adopting `BN`-aligned zero-copy blocks.
    pub zero_copy_speedup: f64,
    /// `true` when `candidate` hits the `tgKV` staging cliff while `zero_copy` avoids it.
    pub cliff_triggered: bool,
}

/// Side-by-side prefill comparison of fused `BM = 32` against `BM = 64`, `linear`, and `O(M * S)` 3-pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillVariantComparison {
    /// Fused zero-`tgKV` `BM = 32` FlashAttention-2 (`12 KiB` TG SRAM).
    pub fused_bm32: KvAttentionEstimate,
    /// Fused `BM = 64` FlashAttention-2 (`24 KiB` TG SRAM).
    pub fused_bm64: KvAttentionEstimate,
    /// macOS 27.3 `matmul2d_cooperative_tensor_layout::linear` FlashAttention-2.
    pub linear_layout: KvAttentionEstimate,
    /// Materialized 3-pass `O(M * S)` score-matrix baseline.
    pub materialized_3pass: KvAttentionEstimate,
    /// Speedup of fused `BM = 32` over materialized 3-pass (`materialized_us / bm32_us`).
    pub bm32_speedup_vs_materialized: f64,
    /// Speedup of fused `BM = 32` over `BM = 64` (`bm64_us / bm32_us`).
    pub bm32_speedup_vs_bm64: f64,
    /// Speedup of fused `BM = 32` over `linear` layout (`linear_us / bm32_us`).
    pub bm32_speedup_vs_linear: f64,
}

/// Single configuration input for batch roofline sweeps via [`evaluate_attention_sweep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionQuery {
    /// Attention geometry (`layers`, `q_heads`, `kv_heads`, `head_dim`, `query_len`, `seq_len`, `causal`).
    pub shape: AttentionShape,
    /// KV storage precision.
    pub precision: KvPrecision,
    /// Contiguous or paged KV layout.
    pub layout: KvLayout,
    /// Attention kernel family to estimate.
    pub kernel: AttentionKernel,
}

impl AttentionQuery {
    /// Constructs an attention sweep query.
    pub const fn new(
        shape: AttentionShape,
        precision: KvPrecision,
        layout: KvLayout,
        kernel: AttentionKernel,
    ) -> Self {
        Self {
            shape,
            precision,
            layout,
            kernel,
        }
    }
}

/// Classifies whether a paged KV `block_size` achieves zero-copy Metal 4 MPP device block tensor
/// slices or falls onto the `16 KiB` `tgKV` staging cliff (`block_size < hw.mpp_bn_tokens` or
/// non-multiple of `hw.mpp_bn_tokens`).
pub fn classify_paged_mpp_block_size(
    block_size: u64,
    hw: AttentionHardware,
) -> Result<PagedMppAccessPath, KvDecodeError> {
    if block_size == 0 {
        return Err(KvDecodeError::Zero("block_size"));
    }
    hw.validate()?;
    if block_size >= hw.mpp_bn_tokens && block_size.is_multiple_of(hw.mpp_bn_tokens) {
        Ok(PagedMppAccessPath::ZeroCopyBlockSlice)
    } else {
        Ok(PagedMppAccessPath::TgKvStagedCliff)
    }
}

/// Estimates per-layer and total attention latency, effective bandwidth/throughput, access path,
/// and dominant regime across contiguous/paged scalar Split-K, Metal 4 MPP FlashAttention-2, and
/// materialized 3-pass prefill.
pub fn estimate_kv_attention(
    shape: AttentionShape,
    precision: KvPrecision,
    layout: KvLayout,
    kernel: AttentionKernel,
    hw: AttentionHardware,
) -> Result<KvAttentionEstimate, KvDecodeError> {
    hw.validate()?;
    let prep = PreparedAttentionHardware::from_validated(hw);
    estimate_prepared(shape, precision, layout, kernel, &prep)
}

/// Compares scalar Split-K against default fused zero-`tgKV` Metal 4 MPP FlashAttention-2 (`FP16`).
pub fn compare_decode_kernel(
    shape: AttentionShape,
    layout: KvLayout,
    hw: AttentionHardware,
) -> Result<KernelCrossoverComparison, KvDecodeError> {
    let scalar = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        layout,
        AttentionKernel::ScalarSplitK,
        hw,
    )?;
    let mpp = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        layout,
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let mpp_speedup_vs_scalar = scalar.estimated_per_layer_us / mpp.estimated_per_layer_us;
    Ok(KernelCrossoverComparison {
        scalar,
        mpp,
        mpp_speedup_vs_scalar,
        mpp_wins: mpp_speedup_vs_scalar > 1.0,
    })
}

/// Compares a paged KV block size (`small_block_size`) against native `BN`-aligned zero-copy
/// (`block_size = hw.mpp_bn_tokens`) under Metal 4 MPP FlashAttention-2.
pub fn compare_paged_mpp_cliff(
    shape: AttentionShape,
    candidate_block_size: u64,
    hw: AttentionHardware,
) -> Result<PagedMppCliffComparison, KvDecodeError> {
    let candidate = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled {
            block_size: candidate_block_size,
        },
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let zero_copy = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled {
            block_size: hw.mpp_bn_tokens,
        },
        AttentionKernel::mpp_flash2_default(),
        hw,
    )?;
    let zero_copy_speedup = candidate.estimated_per_layer_us / zero_copy.estimated_per_layer_us;
    let cliff_triggered =
        candidate.hits_tgkv_staging_cliff() && !zero_copy.hits_tgkv_staging_cliff();
    Ok(PagedMppCliffComparison {
        candidate,
        zero_copy,
        zero_copy_speedup,
        cliff_triggered,
    })
}

/// Compares fused zero-`tgKV` `BM = 32` prefill against `BM = 64`, `linear` layout, and
/// materialized 3-pass `O(M * S)` attention on contiguous FP16 KV caches.
pub fn compare_prefill_variants(
    shape: AttentionShape,
    hw: AttentionHardware,
) -> Result<PrefillVariantComparison, KvDecodeError> {
    let fused_bm32 = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let fused_bm64 = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm64,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let linear_layout = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::LinearLayout,
            paging: MppPagingMode::Auto,
        },
        hw,
    )?;
    let materialized_3pass = estimate_kv_attention(
        shape,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::MppMaterialized3Pass,
        hw,
    )?;
    let bm32_speedup_vs_materialized =
        materialized_3pass.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    let bm32_speedup_vs_bm64 =
        fused_bm64.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    let bm32_speedup_vs_linear =
        linear_layout.estimated_per_layer_us / fused_bm32.estimated_per_layer_us;
    Ok(PrefillVariantComparison {
        fused_bm32,
        fused_bm64,
        linear_layout,
        materialized_3pass,
        bm32_speedup_vs_materialized,
        bm32_speedup_vs_bm64,
        bm32_speedup_vs_linear,
    })
}

#[derive(Clone, Copy)]
struct PreparedAttentionHardware {
    slc_bytes: u64,
    slc_band_hi: u64,
    scalar_launch_us: f64,
    inv_dram_bw_e3: f64,
    inv_slc_bw_e3: f64,
    inv_fp16_ridge_e3: f64,
    inv_int8_ridge_e3: f64,
    scalar_paged_one_plus_base: f64,
    scalar_paged_per_block_overhead: f64,
    inv_mpp_dram_bw_e3: f64,
    inv_mpp_paged_dram_bw_e3: f64,
    mpp_bn_tokens: u64,
    mpp_bn_is_pow2: bool,
    mpp_bn_mask: u64,
    inv_mpp_bm32_e6: f64,
    inv_mpp_bm64_e6: f64,
    inv_mpp_linear_e6: f64,
    inv_mpp_staged_e6: f64,
    inv_mpp_slc_spill: f64,
    mpp_launch_us: f64,
    materialized_score_bytes_per_pair: f64,
    hw: AttentionHardware,
}

impl PreparedAttentionHardware {
    #[inline]
    fn from_validated(hw: AttentionHardware) -> Self {
        let dram_e3 = hw.decode.dram_bandwidth_gbps * 1e3;
        let mpp_bw_e3 = hw.mpp_dram_bandwidth_gbps * 1e3;
        Self {
            slc_bytes: hw.decode.slc_bytes,
            slc_band_hi: hw.decode.slc_bytes.saturating_mul(2),
            scalar_launch_us: hw.decode.launch_overhead_us,
            inv_dram_bw_e3: 1.0 / dram_e3,
            inv_slc_bw_e3: 1.0 / (dram_e3 * hw.decode.slc_boundary_factor),
            inv_fp16_ridge_e3: 1.0 / (hw.decode.fp16_softmax_ridge_gflops * 1e3),
            inv_int8_ridge_e3: 1.0 / (hw.decode.int8_softmax_ridge_gflops * 1e3),
            scalar_paged_one_plus_base: 1.0 + hw.scalar_paged_base_overhead,
            scalar_paged_per_block_overhead: hw.scalar_paged_per_block_overhead,
            inv_mpp_dram_bw_e3: 1.0 / mpp_bw_e3,
            inv_mpp_paged_dram_bw_e3: (1.0 + hw.mpp_direct_paged_overhead) / mpp_bw_e3,
            mpp_bn_tokens: hw.mpp_bn_tokens,
            mpp_bn_is_pow2: hw.mpp_bn_tokens.is_power_of_two(),
            mpp_bn_mask: hw.mpp_bn_tokens.wrapping_sub(1),
            inv_mpp_bm32_e6: 1.0 / (hw.mpp_bm32_tflops * 1e6),
            inv_mpp_bm64_e6: 1.0 / (hw.mpp_bm32_tflops * hw.mpp_bm64_factor * 1e6),
            inv_mpp_linear_e6: 1.0 / (hw.mpp_linear_tflops * 1e6),
            inv_mpp_staged_e6: 1.0 / (hw.mpp_staged_tgkv_tflops * 1e6),
            inv_mpp_slc_spill: 1.0 / hw.mpp_slc_spill_compute_factor,
            mpp_launch_us: hw.mpp_launch_overhead_us,
            materialized_score_bytes_per_pair: hw.materialized_score_bytes_per_pair,
            hw,
        }
    }

    #[inline(always)]
    fn is_zero_copy_block(&self, block_size: u64) -> bool {
        if self.mpp_bn_is_pow2 {
            block_size >= self.mpp_bn_tokens && (block_size & self.mpp_bn_mask) == 0
        } else {
            block_size >= self.mpp_bn_tokens && block_size.is_multiple_of(self.mpp_bn_tokens)
        }
    }
}

#[inline(always)]
fn fast_hypot(a: f64, b: f64) -> f64 {
    if a < 1e150 && b < 1e150 {
        (a * a + b * b).sqrt()
    } else {
        a.hypot(b)
    }
}

#[inline(always)]
fn validate_shape_fast(shape: &AttentionShape) -> Result<(), KvDecodeError> {
    if shape.layers == 0
        || shape.q_heads == 0
        || shape.kv_heads == 0
        || shape.head_dim == 0
        || shape.query_len == 0
        || shape.seq_len == 0
    {
        return shape.validate();
    }
    if !shape.q_heads.is_multiple_of(shape.kv_heads) {
        return Err(KvDecodeError::Grouping);
    }
    Ok(())
}

#[inline(always)]
fn estimate_prepared(
    shape: AttentionShape,
    precision: KvPrecision,
    layout: KvLayout,
    kernel: AttentionKernel,
    prep: &PreparedAttentionHardware,
) -> Result<KvAttentionEstimate, KvDecodeError> {
    validate_shape_fast(&shape)?;
    let block_size_opt = layout.block_size();
    if block_size_opt == Some(0) {
        return Err(KvDecodeError::Zero("block_size"));
    }

    let is_mpp = !matches!(kernel, AttentionKernel::ScalarSplitK);
    if is_mpp && precision != KvPrecision::Fp16 {
        return Err(KvDecodeError::UnsupportedCombination(
            "mpp_kernels_require_fp16_kv",
        ));
    }

    if precision.is_sub_4bit_or_turboquant() {
        let tq_est = estimate_turboquant_attention(
            shape,
            precision,
            TurboQuantKernel::SplitKvSimd,
            TurboQuantOptions::default_optimized(),
            prep.hw,
        )?;
        let paged_mult = match block_size_opt {
            None => 1.0,
            Some(b) => {
                prep.scalar_paged_one_plus_base + prep.scalar_paged_per_block_overhead / (b as f64)
            }
        };
        let memory_time_per_layer_us = tq_est.memory_time_per_layer_us * paged_mult;
        let compute_time_per_layer_us = tq_est.compute_time_per_layer_us;
        let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
            (
                compute_time_per_layer_us,
                AttentionRegime::ScalarSoftmaxRidge,
            )
        } else {
            (
                memory_time_per_layer_us,
                AttentionRegime::ScalarMemoryBandwidth,
            )
        };
        let estimated_per_layer_us = body_us + prep.hw.turboquant.simd_launch_overhead_us;
        let inv_est = 1.0 / estimated_per_layer_us;
        let kv_bytes_f = tq_est.kv_bytes_per_layer as f64;
        let flops_f = tq_est.attention_flops_per_layer as f64;
        return Ok(KvAttentionEstimate {
            kernel,
            precision,
            layout,
            access_path: PagedMppAccessPath::NotApplicable,
            kv_bytes_per_layer: tq_est.kv_bytes_per_layer,
            total_kv_bytes: tq_est.total_kv_bytes,
            attention_flops_per_layer: tq_est.attention_flops_per_layer,
            memory_time_per_layer_us,
            compute_time_per_layer_us,
            estimated_per_layer_us,
            estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
            effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
            effective_tflops: flops_f * (inv_est * 1e-6),
            regime,
        });
    }

    let vec_bytes = match precision {
        KvPrecision::Fp16 => shape
            .head_dim
            .checked_mul(2)
            .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?,
        KvPrecision::Int8PerHeadToken => shape
            .head_dim
            .checked_add(2)
            .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))?,
        _ => unreachable!("sub-4-bit and TurboQuant precisions return above"),
    };
    let kv_bytes_per_layer = 2u64
        .checked_mul(shape.kv_heads)
        .and_then(|v| v.checked_mul(shape.seq_len))
        .and_then(|v| v.checked_mul(vec_bytes))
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

    match kernel {
        AttentionKernel::ScalarSplitK => {
            let in_slc_band = prep.slc_bytes > 0
                && kv_bytes_per_layer >= prep.slc_bytes
                && kv_bytes_per_layer <= prep.slc_band_hi;
            let inv_bw = if in_slc_band {
                prep.inv_slc_bw_e3
            } else {
                prep.inv_dram_bw_e3
            };
            let paged_mult = match block_size_opt {
                None => 1.0,
                Some(b) => {
                    prep.scalar_paged_one_plus_base
                        + prep.scalar_paged_per_block_overhead / (b as f64)
                }
            };
            let inv_ridge = match precision {
                KvPrecision::Fp16 => prep.inv_fp16_ridge_e3,
                KvPrecision::Int8PerHeadToken => prep.inv_int8_ridge_e3,
                _ => unreachable!("sub-4-bit and TurboQuant precisions return above"),
            };
            let memory_time_per_layer_us = (kv_bytes_f * paged_mult) * inv_bw;
            let compute_time_per_layer_us = flops_f * inv_ridge;
            let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
                (
                    compute_time_per_layer_us,
                    AttentionRegime::ScalarSoftmaxRidge,
                )
            } else if in_slc_band {
                (memory_time_per_layer_us, AttentionRegime::ScalarSlcBoundary)
            } else {
                (
                    memory_time_per_layer_us,
                    AttentionRegime::ScalarMemoryBandwidth,
                )
            };
            let estimated_per_layer_us = body_us + prep.scalar_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path: PagedMppAccessPath::NotApplicable,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
        AttentionKernel::MppMaterialized3Pass => {
            let score_pairs = shape
                .q_heads
                .checked_mul(shape.query_len)
                .and_then(|v| v.checked_mul(shape.seq_len))
                .ok_or(KvDecodeError::Overflow("materialized_score_pairs"))?;
            let total_dram_bytes =
                (score_pairs as f64) * prep.materialized_score_bytes_per_pair + kv_bytes_f;
            let memory_time_per_layer_us = total_dram_bytes * prep.inv_dram_bw_e3;
            let compute_time_per_layer_us = flops_f * prep.inv_mpp_bm32_e6;
            let (body_us, regime) = if compute_time_per_layer_us > memory_time_per_layer_us {
                (
                    compute_time_per_layer_us,
                    AttentionRegime::MppDirectComputeRidge,
                )
            } else {
                (
                    memory_time_per_layer_us,
                    AttentionRegime::MaterializedScoreBandwidth,
                )
            };
            let estimated_per_layer_us = body_us + prep.scalar_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path: PagedMppAccessPath::NotApplicable,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
        AttentionKernel::MppFlash2 { block_m, paging } => {
            let access_path = match block_size_opt {
                None => PagedMppAccessPath::ContiguousDirect,
                Some(block_size) => match paging {
                    MppPagingMode::ForceTgKvStaging => PagedMppAccessPath::TgKvStagedCliff,
                    MppPagingMode::Auto => {
                        if prep.is_zero_copy_block(block_size) {
                            PagedMppAccessPath::ZeroCopyBlockSlice
                        } else {
                            PagedMppAccessPath::TgKvStagedCliff
                        }
                    }
                },
            };

            let (memory_time_per_layer_us, compute_time_per_layer_us, regime) = match access_path {
                PagedMppAccessPath::TgKvStagedCliff => (
                    kv_bytes_f * prep.inv_mpp_dram_bw_e3,
                    flops_f * prep.inv_mpp_staged_e6,
                    AttentionRegime::MppTgKvStagingCliff,
                ),
                PagedMppAccessPath::ContiguousDirect | PagedMppAccessPath::ZeroCopyBlockSlice => {
                    let mem_us = if matches!(access_path, PagedMppAccessPath::ContiguousDirect) {
                        kv_bytes_f * prep.inv_mpp_dram_bw_e3
                    } else {
                        kv_bytes_f * prep.inv_mpp_paged_dram_bw_e3
                    };
                    let mut inv_ridge_e6 = match block_m {
                        MppBlockM::Bm32 => prep.inv_mpp_bm32_e6,
                        MppBlockM::Bm64 => prep.inv_mpp_bm64_e6,
                        MppBlockM::LinearLayout => prep.inv_mpp_linear_e6,
                    };
                    if prep.slc_bytes > 0
                        && kv_bytes_per_layer > prep.slc_bytes
                        && shape.query_len > 8
                    {
                        inv_ridge_e6 *= prep.inv_mpp_slc_spill;
                    }
                    if shape.causal {
                        let bm = match block_m {
                            MppBlockM::Bm64 => 192.0,
                            MppBlockM::Bm32 | MppBlockM::LinearLayout => 96.0,
                        };
                        inv_ridge_e6 *= 1.0 + bm / (shape.seq_len as f64);
                    }
                    let comp_us = flops_f * inv_ridge_e6;
                    let reg = if comp_us > mem_us {
                        AttentionRegime::MppDirectComputeRidge
                    } else {
                        AttentionRegime::MppDirectMemoryBandwidth
                    };
                    (mem_us, comp_us, reg)
                }
                PagedMppAccessPath::NotApplicable => unreachable!(),
            };

            let body_us = fast_hypot(memory_time_per_layer_us, compute_time_per_layer_us);
            let estimated_per_layer_us = body_us + prep.mpp_launch_us;
            let inv_est = 1.0 / estimated_per_layer_us;
            Ok(KvAttentionEstimate {
                kernel,
                precision,
                layout,
                access_path,
                kv_bytes_per_layer,
                total_kv_bytes,
                attention_flops_per_layer,
                memory_time_per_layer_us,
                compute_time_per_layer_us,
                estimated_per_layer_us,
                estimated_total_us: estimated_per_layer_us * (shape.layers as f64),
                effective_bandwidth_gbps: kv_bytes_f * (inv_est * 1e-3),
                effective_tflops: flops_f * (inv_est * 1e-6),
                regime,
            })
        }
    }
}

/// Evaluates a batch of attention configurations against a shared calibrated [`AttentionHardware`],
/// clearing and filling `out` in order with exact parity to [`estimate_kv_attention`].
pub fn evaluate_attention_sweep(
    queries: &[AttentionQuery],
    hw: AttentionHardware,
    out: &mut Vec<KvAttentionEstimate>,
) -> Result<(), KvDecodeError> {
    hw.validate()?;
    let prep = PreparedAttentionHardware::from_validated(hw);
    out.clear();
    out.reserve(queries.len());
    for query in queries {
        out.push(estimate_prepared(
            query.shape,
            query.precision,
            query.layout,
            query.kernel,
            &prep,
        )?);
    }
    Ok(())
}
