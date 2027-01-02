use super::{
    DecodeHardware, DecodeShape, Int8Verdict, KvDecodeError, KvDecodeEstimate, KvPrecision,
};

/// KV-cache quantization format for dense and hybrid memory-sizing analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuantFormat {
    /// IEEE 754 binary16 keys and values (`2 * head_dim` bytes per head-token vector).
    Fp16,
    /// Symmetric 8-bit keys and values with one FP16 scale per head-token (`head_dim + 2` bytes).
    Int8PerHeadToken,
    /// `llama.cpp` 8-bit block quantization (`34` bytes per 32 values; `8.5` bits/value).
    Q8_0,
    /// `llama.cpp` 4-bit block quantization (`18` bytes per 32 values; `4.5` bits/value).
    Q4_0,
    /// MLX affine 8-bit groups of 64 values (`68` bytes per 64 values; `8.5` bits/value).
    MlxQ8G64,
    /// MLX affine 4-bit groups of 64 values (`36` bytes per 64 values; `4.5` bits/value).
    MlxQ4G64,
    /// Sub-4-bit 3-bit affine/LUT groups of 64 values (`28` bytes per 64 values: 24 B payload +
    /// 4 B FP16 scale/bias; `3.5` bits/value).
    Sub4Bit3BitG64,
    /// Sub-4-bit 2-bit affine/LUT groups of 64 values (`20` bytes per 64 values: 16 B payload +
    /// 4 B FP16 scale/bias; `2.5` bits/value).
    Sub4Bit2BitG64,
}

impl KvQuantFormat {
    /// Every supported KV-cache quantization format in descending bit-width order.
    pub const ALL: [KvQuantFormat; 8] = [
        Self::Fp16,
        Self::Int8PerHeadToken,
        Self::Q8_0,
        Self::MlxQ8G64,
        Self::Q4_0,
        Self::MlxQ4G64,
        Self::Sub4Bit3BitG64,
        Self::Sub4Bit2BitG64,
    ];

    /// Stable machine-readable name of this KV quantization format.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerHeadToken => "int8_per_head_token",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::MlxQ8G64 => "mlx_q8_g64",
            Self::MlxQ4G64 => "mlx_q4_g64",
            Self::Sub4Bit3BitG64 => "sub4_3bit_g64",
            Self::Sub4Bit2BitG64 => "sub4_2bit_g64",
        }
    }

    /// Converts a decode roofline [`KvPrecision`] into its closest [`KvQuantFormat`] bucket for
    /// dense/hybrid storage sizing.
    pub const fn from_kv_precision(precision: KvPrecision) -> Self {
        match precision {
            KvPrecision::Fp16 => Self::Fp16,
            KvPrecision::Int8PerHeadToken => Self::Int8PerHeadToken,
            KvPrecision::AffQ4 | KvPrecision::Tq4b => Self::Q4_0,
            KvPrecision::Tq3b | KvPrecision::Tq3bQjl => Self::Sub4Bit3BitG64,
            KvPrecision::AffQ2 | KvPrecision::Tq2b | KvPrecision::Tq2bQjl => Self::Sub4Bit2BitG64,
        }
    }

    /// Bytes stored for one key OR value vector of length `head_dim`.
    ///
    /// Returns [`KvDecodeError::Zero`] if `head_dim == 0`, [`KvDecodeError::UnsupportedCombination`]
    /// if `head_dim` is not a multiple of the format's quantization group size, or
    /// [`KvDecodeError::Overflow`] on `u64` overflow.
    pub fn bytes_per_vector(self, head_dim: u64) -> Result<u64, KvDecodeError> {
        if head_dim == 0 {
            return Err(KvDecodeError::Zero("head_dim"));
        }
        match self {
            Self::Fp16 => head_dim
                .checked_mul(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            Self::Int8PerHeadToken => head_dim
                .checked_add(2)
                .ok_or(KvDecodeError::Overflow("kv_vector_bytes")),
            Self::Q8_0 => block_quant_bytes(head_dim, 32, 34, "head_dim_not_aligned_to_q32"),
            Self::Q4_0 => block_quant_bytes(head_dim, 32, 18, "head_dim_not_aligned_to_q32"),
            Self::MlxQ8G64 => block_quant_bytes(head_dim, 64, 68, "head_dim_not_aligned_to_g64"),
            Self::MlxQ4G64 => block_quant_bytes(head_dim, 64, 36, "head_dim_not_aligned_to_g64"),
            Self::Sub4Bit3BitG64 => {
                block_quant_bytes(head_dim, 64, 28, "head_dim_not_aligned_to_g64")
            }
            Self::Sub4Bit2BitG64 => {
                block_quant_bytes(head_dim, 64, 20, "head_dim_not_aligned_to_g64")
            }
        }
    }
}

fn block_quant_bytes(
    head_dim: u64,
    group_size: u64,
    bytes_per_group: u64,
    misaligned_reason: &'static str,
) -> Result<u64, KvDecodeError> {
    if !head_dim.is_multiple_of(group_size) {
        return Err(KvDecodeError::UnsupportedCombination(misaligned_reason));
    }
    (head_dim / group_size)
        .checked_mul(bytes_per_group)
        .ok_or(KvDecodeError::Overflow("kv_vector_bytes"))
}

/// Layer-ratio split separating compressible full-attention layers from fixed-state linear,
/// Gated DeltaNet (GDN), or State Space Model (SSM) layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridLayerSplit {
    /// Number of full-attention layers whose KV cache grows with `seq_len` and compresses under
    /// KV-cache quantization.
    pub full_attention_layers: u64,
    /// Number of linear-attention / GDN / SSM layers whose recurrent state is fixed per sequence
    /// and does not compress under KV-cache quantization.
    pub linear_layers: u64,
    /// Number of query heads per full-attention layer.
    pub q_heads: u64,
    /// Number of key/value heads per full-attention layer.
    pub kv_heads: u64,
    /// Dimension of each attention head (`d`).
    pub head_dim: u64,
    /// Fixed incompressible recurrent + convolution state bytes per linear layer per sequence.
    pub recurrent_state_bytes_per_layer: u64,
}

impl HybridLayerSplit {
    /// Constructs a dense transformer split (`linear_layers = 0`, `recurrent_state_bytes_per_layer = 0`).
    pub const fn dense(layers: u64, q_heads: u64, kv_heads: u64, head_dim: u64) -> Self {
        Self {
            full_attention_layers: layers,
            linear_layers: 0,
            q_heads,
            kv_heads,
            head_dim,
            recurrent_state_bytes_per_layer: 0,
        }
    }

    /// Constructs a hybrid full-attention + linear/GDN/SSM layer split.
    pub const fn hybrid(
        full_attention_layers: u64,
        linear_layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        recurrent_state_bytes_per_layer: u64,
    ) -> Self {
        Self {
            full_attention_layers,
            linear_layers,
            q_heads,
            kv_heads,
            head_dim,
            recurrent_state_bytes_per_layer,
        }
    }

    /// Validates layer counts, recurrent-state consistency, and full-attention head geometry.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        let total = self.total_layers()?;
        if total == 0 {
            return Err(KvDecodeError::Zero("total_layers"));
        }
        if self.linear_layers > 0 && self.recurrent_state_bytes_per_layer == 0 {
            return Err(KvDecodeError::Zero("recurrent_state_bytes_per_layer"));
        }
        if self.linear_layers == 0 && self.recurrent_state_bytes_per_layer > 0 {
            return Err(KvDecodeError::UnsupportedCombination(
                "recurrent_state_without_linear_layers",
            ));
        }
        if self.full_attention_layers > 0 {
            for (name, value) in [
                ("q_heads", self.q_heads),
                ("kv_heads", self.kv_heads),
                ("head_dim", self.head_dim),
            ] {
                if value == 0 {
                    return Err(KvDecodeError::Zero(name));
                }
            }
            if !self.q_heads.is_multiple_of(self.kv_heads) {
                return Err(KvDecodeError::Grouping);
            }
        }
        Ok(())
    }

    /// Total number of decoder layers (`full_attention_layers + linear_layers`).
    pub fn total_layers(&self) -> Result<u64, KvDecodeError> {
        self.full_attention_layers
            .checked_add(self.linear_layers)
            .ok_or(KvDecodeError::Overflow("total_layers"))
    }

    /// Fraction of decoder layers using full attention (`full_attention_layers / total_layers`).
    pub fn full_attention_layer_ratio(&self) -> Result<f64, KvDecodeError> {
        self.validate()?;
        Ok((self.full_attention_layers as f64) / (self.total_layers()? as f64))
    }

    /// Fraction of decoder layers using linear/SSM recurrent state (`linear_layers / total_layers`).
    pub fn linear_layer_ratio(&self) -> Result<f64, KvDecodeError> {
        self.validate()?;
        Ok((self.linear_layers as f64) / (self.total_layers()? as f64))
    }

    /// Returns `true` when the architecture mixes both full-attention and linear/SSM layers.
    pub const fn is_hybrid(&self) -> bool {
        self.full_attention_layers > 0 && self.linear_layers > 0
    }
}

/// Memory-sizing breakdown separating compressible full-attention KV bytes from incompressible
/// fixed linear/GDN/SSM recurrent state bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridKvSizing {
    /// KV-cache quantization format applied strictly to full-attention layers.
    pub format: KvQuantFormat,
    /// Cached sequence length in tokens per sequence.
    pub seq_len: u64,
    /// Number of concurrent sequences.
    pub sequences: u64,
    /// Compressible full-attention KV bytes per full-attention layer for one sequence.
    pub full_attention_kv_bytes_per_layer: u64,
    /// Compressible full-attention KV bytes across all full-attention layers for one sequence.
    pub full_attention_kv_bytes_per_seq: u64,
    /// Compressible full-attention KV bytes across all concurrent sequences.
    pub full_attention_kv_bytes_total: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes for one sequence.
    pub recurrent_state_bytes_per_seq: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes across all concurrent sequences.
    pub recurrent_state_bytes_total: u64,
    /// Total cache + recurrent state bytes for one sequence.
    pub total_state_bytes_per_seq: u64,
    /// Total cache + recurrent state bytes across all concurrent sequences.
    pub total_state_bytes_total: u64,
    /// Fraction of total cache+state bytes belonging to full-attention layers (`full_kv / total`).
    /// For FP16 this equals the analytical Amdahl upper bound on net KV compression savings.
    pub compressible_share: f64,
}

/// Side-by-side hybrid KV quantization comparison against an FP16 baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridKvCompressionReport {
    /// Baseline sizing with FP16 full-attention KV and unchanged recurrent state.
    pub fp16: HybridKvSizing,
    /// Candidate sizing with `format` applied strictly to full-attention layers.
    pub quantized: HybridKvSizing,
    /// Savings fraction within full-attention layers alone (`1 - quant_full_kv / fp16_full_kv`).
    pub full_attention_kv_savings_fraction: f64,
    /// Net total cache+state savings fraction (`(fp16_total - quant_total) / fp16_total`).
    /// Satisfies `net_total_savings_fraction == full_attention_kv_savings_fraction * fp16.compressible_share`.
    pub net_total_savings_fraction: f64,
    /// Analytical upper bound on net total savings even at 0-bit full-attention KV
    /// (`fp16.compressible_share`).
    pub theoretical_compression_ceiling_fraction: f64,
    /// Exact total bytes saved across all concurrent sequences.
    pub saved_bytes_total: u64,
    /// Bytes a naive dense-only estimator would falsely credit by applying
    /// `full_attention_kv_savings_fraction` to the incompressible recurrent state.
    pub naive_dense_overstatement_bytes: u64,
    /// Fraction-point overstatement of naive dense compression vs true hybrid net savings
    /// (`full_attention_kv_savings_fraction - net_total_savings_fraction`).
    pub naive_dense_overstatement_fraction: f64,
}

/// Single-token hybrid decode state + attention roofline estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridDecodeEstimate {
    /// KV storage precision applied strictly to full-attention layers.
    pub precision: KvPrecision,
    /// Full-attention decode estimate over `full_attention_layers`, or `None` when
    /// `full_attention_layers == 0`.
    pub full_attention: Option<KvDecodeEstimate>,
    /// Compressible full-attention KV bytes across `full_attention_layers`.
    pub full_attention_kv_bytes: u64,
    /// Incompressible fixed linear/SSM recurrent state bytes across `linear_layers`.
    pub recurrent_state_bytes: u64,
    /// Total resident cache + recurrent state bytes per sequence.
    pub total_state_bytes: u64,
    /// DRAM read+write traffic per linear layer for one decode token (`2 * state_per_layer`).
    pub linear_state_traffic_bytes_per_layer: u64,
    /// Total DRAM traffic across all linear layers for one decode token.
    pub linear_state_traffic_bytes_total: u64,
    /// Predicted decode latency per linear/SSM layer in microseconds.
    pub linear_time_per_layer_us: f64,
    /// Predicted total decode latency across all linear/SSM layers in microseconds.
    pub linear_total_us: f64,
    /// Predicted total decode latency across all full-attention layers in microseconds.
    pub full_attention_total_us: f64,
    /// Combined single-token decode latency (`full_attention_total_us + linear_total_us`).
    pub estimated_total_us: f64,
}

/// Side-by-side hybrid FP16 vs INT8 per-head-token decode comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridPrecisionComparison {
    /// Baseline FP16 hybrid decode estimate.
    pub fp16: HybridDecodeEstimate,
    /// Candidate INT8 per-head-token hybrid decode estimate (quantizing full-attention layers only).
    pub int8: HybridDecodeEstimate,
    /// Net single-token decode speedup (`fp16.estimated_total_us / int8.estimated_total_us`).
    pub net_speedup_vs_fp16: f64,
    /// Net total resident state ratio (`int8.total_state_bytes / fp16.total_state_bytes`).
    pub net_state_bytes_ratio: f64,
    /// Full-attention-only KV ratio (`int8_full_kv / fp16_full_kv`, or `1.0` if no full layers).
    pub full_attention_kv_bytes_ratio: f64,
    /// Practical sizing verdict for the hybrid model.
    pub verdict: Int8Verdict,
}

/// Computes exact dense or hybrid cache + recurrent-state sizing with quantization credited
/// strictly to full-attention layers.
pub fn estimate_hybrid_kv_sizing(
    split: HybridLayerSplit,
    seq_len: u64,
    sequences: u64,
    format: KvQuantFormat,
) -> Result<HybridKvSizing, KvDecodeError> {
    split.validate()?;
    if seq_len == 0 {
        return Err(KvDecodeError::Zero("seq_len"));
    }
    if sequences == 0 {
        return Err(KvDecodeError::Zero("sequences"));
    }

    let full_attention_kv_bytes_per_layer = if split.full_attention_layers == 0 {
        0
    } else {
        let vec_bytes = format.bytes_per_vector(split.head_dim)?;
        super::checked_product(
            "full_attention_kv_bytes_per_layer",
            &[2, split.kv_heads, seq_len, vec_bytes],
        )?
    };
    let full_attention_kv_bytes_per_seq = full_attention_kv_bytes_per_layer
        .checked_mul(split.full_attention_layers)
        .ok_or(KvDecodeError::Overflow("full_attention_kv_bytes_per_seq"))?;
    let full_attention_kv_bytes_total = full_attention_kv_bytes_per_seq
        .checked_mul(sequences)
        .ok_or(KvDecodeError::Overflow("full_attention_kv_bytes_total"))?;

    let recurrent_state_bytes_per_seq = split
        .linear_layers
        .checked_mul(split.recurrent_state_bytes_per_layer)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes_per_seq"))?;
    let recurrent_state_bytes_total = recurrent_state_bytes_per_seq
        .checked_mul(sequences)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes_total"))?;

    let total_state_bytes_per_seq = full_attention_kv_bytes_per_seq
        .checked_add(recurrent_state_bytes_per_seq)
        .ok_or(KvDecodeError::Overflow("total_state_bytes_per_seq"))?;
    let total_state_bytes_total = full_attention_kv_bytes_total
        .checked_add(recurrent_state_bytes_total)
        .ok_or(KvDecodeError::Overflow("total_state_bytes_total"))?;
    let compressible_share =
        (full_attention_kv_bytes_total as f64) / (total_state_bytes_total as f64);

    Ok(HybridKvSizing {
        format,
        seq_len,
        sequences,
        full_attention_kv_bytes_per_layer,
        full_attention_kv_bytes_per_seq,
        full_attention_kv_bytes_total,
        recurrent_state_bytes_per_seq,
        recurrent_state_bytes_total,
        total_state_bytes_per_seq,
        total_state_bytes_total,
        compressible_share,
    })
}

/// Compares an FP16 baseline against a candidate [`KvQuantFormat`] across a dense or hybrid
/// layer split, reporting true net savings, the analytical compression ceiling, and naive-dense
/// overstatement.
pub fn compare_hybrid_kv_quantization(
    split: HybridLayerSplit,
    seq_len: u64,
    sequences: u64,
    format: KvQuantFormat,
) -> Result<HybridKvCompressionReport, KvDecodeError> {
    let fp16 = estimate_hybrid_kv_sizing(split, seq_len, sequences, KvQuantFormat::Fp16)?;
    let quantized = estimate_hybrid_kv_sizing(split, seq_len, sequences, format)?;

    let full_attention_kv_savings_fraction = if fp16.full_attention_kv_bytes_total == 0 {
        0.0
    } else {
        let fp16_f = fp16.full_attention_kv_bytes_total as f64;
        let quant_f = quantized.full_attention_kv_bytes_total as f64;
        (fp16_f - quant_f) / fp16_f
    };
    let fp16_total_f = fp16.total_state_bytes_total as f64;
    let quant_total_f = quantized.total_state_bytes_total as f64;
    let net_total_savings_fraction = (fp16_total_f - quant_total_f) / fp16_total_f;
    let theoretical_compression_ceiling_fraction = fp16.compressible_share;
    let saved_bytes_total = fp16
        .total_state_bytes_total
        .saturating_sub(quantized.total_state_bytes_total);
    let naive_dense_overstatement_bytes = ((fp16.recurrent_state_bytes_total as f64)
        * full_attention_kv_savings_fraction)
        .round()
        .max(0.0) as u64;
    let naive_dense_overstatement_fraction =
        full_attention_kv_savings_fraction - net_total_savings_fraction;

    Ok(HybridKvCompressionReport {
        fp16,
        quantized,
        full_attention_kv_savings_fraction,
        net_total_savings_fraction,
        theoretical_compression_ceiling_fraction,
        saved_bytes_total,
        naive_dense_overstatement_bytes,
        naive_dense_overstatement_fraction,
    })
}

/// Estimates single-token decode state traffic and latency across both full-attention and
/// fixed-state linear/GDN/SSM layers.
///
/// For a dense model (`linear_layers == 0`), this matches [`estimate_kv_decode`] with `0.000 us`
/// and `0`-byte drift.
pub fn estimate_hybrid_kv_decode(
    split: HybridLayerSplit,
    seq_len: u64,
    precision: KvPrecision,
    hw: DecodeHardware,
) -> Result<HybridDecodeEstimate, KvDecodeError> {
    split.validate()?;
    hw.validate()?;
    if seq_len == 0 {
        return Err(KvDecodeError::Zero("seq_len"));
    }

    let (full_attention, full_attention_kv_bytes, full_attention_total_us) =
        if split.full_attention_layers == 0 {
            (None, 0, 0.0)
        } else {
            let est = super::estimate_kv_decode(
                DecodeShape::new(
                    split.full_attention_layers,
                    split.q_heads,
                    split.kv_heads,
                    split.head_dim,
                    seq_len,
                ),
                precision,
                hw,
            )?;
            let kv_bytes = est.total_kv_bytes;
            let total_us = est.estimated_total_us;
            (Some(est), kv_bytes, total_us)
        };

    let recurrent_state_bytes = split
        .linear_layers
        .checked_mul(split.recurrent_state_bytes_per_layer)
        .ok_or(KvDecodeError::Overflow("recurrent_state_bytes"))?;
    let total_state_bytes = full_attention_kv_bytes
        .checked_add(recurrent_state_bytes)
        .ok_or(KvDecodeError::Overflow("total_state_bytes"))?;

    let (
        linear_state_traffic_bytes_per_layer,
        linear_state_traffic_bytes_total,
        linear_time_per_layer_us,
        linear_total_us,
    ) =
        if split.linear_layers == 0 {
            (0, 0, 0.0, 0.0)
        } else {
            // Each linear/SSM layer reads and updates its fixed recurrent state once per decode step.
            let traffic_per_layer = split.recurrent_state_bytes_per_layer.checked_mul(2).ok_or(
                KvDecodeError::Overflow("linear_state_traffic_bytes_per_layer"),
            )?;
            let traffic_total = traffic_per_layer
                .checked_mul(split.linear_layers)
                .ok_or(KvDecodeError::Overflow("linear_state_traffic_bytes_total"))?;
            let per_layer_us =
                (traffic_per_layer as f64) / (hw.dram_bandwidth_gbps * 1e3) + hw.launch_overhead_us;
            let total_us = per_layer_us * (split.linear_layers as f64);
            (traffic_per_layer, traffic_total, per_layer_us, total_us)
        };

    Ok(HybridDecodeEstimate {
        precision,
        full_attention,
        full_attention_kv_bytes,
        recurrent_state_bytes,
        total_state_bytes,
        linear_state_traffic_bytes_per_layer,
        linear_state_traffic_bytes_total,
        linear_time_per_layer_us,
        linear_total_us,
        full_attention_total_us,
        estimated_total_us: full_attention_total_us + linear_total_us,
    })
}

/// Compares FP16 and INT8 per-head-token decode on a dense or hybrid architecture.
pub fn compare_hybrid_kv_precision(
    split: HybridLayerSplit,
    seq_len: u64,
    hw: DecodeHardware,
) -> Result<HybridPrecisionComparison, KvDecodeError> {
    let fp16 = estimate_hybrid_kv_decode(split, seq_len, KvPrecision::Fp16, hw)?;
    let int8 = estimate_hybrid_kv_decode(split, seq_len, KvPrecision::Int8PerHeadToken, hw)?;
    let net_speedup_vs_fp16 = fp16.estimated_total_us / int8.estimated_total_us;
    let net_state_bytes_ratio = (int8.total_state_bytes as f64) / (fp16.total_state_bytes as f64);
    let full_attention_kv_bytes_ratio = if fp16.full_attention_kv_bytes == 0 {
        1.0
    } else {
        (int8.full_attention_kv_bytes as f64) / (fp16.full_attention_kv_bytes as f64)
    };
    let verdict = if net_speedup_vs_fp16 > 1.0 {
        Int8Verdict::LatencyAndCapacityWin
    } else {
        Int8Verdict::CapacityWinOnly
    };
    Ok(HybridPrecisionComparison {
        fp16,
        int8,
        net_speedup_vs_fp16,
        net_state_bytes_ratio,
        full_attention_kv_bytes_ratio,
        verdict,
    })
}
