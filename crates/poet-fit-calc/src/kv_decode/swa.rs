//! Sliding-window attention (SWA) vs full-context KV-read accounting, piecewise prefill FLOPs,
//! dual MBU%/MFU% batch-sweep rooflines, and single-line `poet-fit record` JSON footers.
//!
//! Separates stored per-token KV cache allocation (`kv_bytes_per_token`) from active decode-step
//! KV bandwidth reads (`kv_read_bytes(context_len)`) where sliding-window layers cap reads at
//! `min(context_len, window_i)` while full-context (`L`) layers read all `context_len` positions.

use std::fmt::Write as _;

use poet_fit::{CacheType, Condition, Conditions, FactName, ModelId, Record, Value};

use super::{checked_product, KvDecodeError, KvQuantFormat};

/// Per-layer attention context span in a sliding-window / full-context architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowLayerKind {
    /// Sliding-window attention layer attending to at most `window` recent tokens (`'S'`).
    ShortWindow {
        /// Maximum number of cached KV tokens read per decode step (`> 0`).
        window: u64,
    },
    /// Full-context global attention layer attending to the entire cached sequence (`'L'`).
    FullContext,
}

impl WindowLayerKind {
    /// Effective number of cached KV positions attended by this layer at `context_len`.
    pub const fn effective_context(self, context_len: u64) -> u64 {
        match self {
            Self::ShortWindow { window } => {
                if context_len < window {
                    context_len
                } else {
                    window
                }
            }
            Self::FullContext => context_len,
        }
    }

    /// Returns `Some(window)` for a sliding-window layer and `None` for a full-context layer.
    pub const fn window(self) -> Option<u64> {
        match self {
            Self::ShortWindow { window } => Some(window),
            Self::FullContext => None,
        }
    }

    /// Single-character pattern code (`'S'` for short-window, `'L'` for full-context).
    pub const fn code(self) -> char {
        match self {
            Self::ShortWindow { .. } => 'S',
            Self::FullContext => 'L',
        }
    }
}

/// Validated per-layer schedule of sliding-window (`S`) and full-context (`L`) attention layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowPattern {
    layers: Vec<WindowLayerKind>,
    pattern_code: String,
    window_size: Option<u64>,
    short_window_layers: u64,
    full_context_layers: u64,
}

impl WindowPattern {
    /// Constructs a dense full-context (`L`-only) schedule across `layers` transformer layers.
    pub fn dense(layers: u64) -> Result<Self, KvDecodeError> {
        let count = usize::try_from(layers).map_err(|_| KvDecodeError::Overflow("layers"))?;
        if count == 0 {
            return Err(KvDecodeError::Zero("layers"));
        }
        Ok(Self {
            layers: vec![WindowLayerKind::FullContext; count],
            pattern_code: "L".to_string(),
            window_size: None,
            short_window_layers: 0,
            full_context_layers: layers,
        })
    }

    /// Tiles a pattern string of `'S'` (short sliding window) and `'L'` (full context) across
    /// `layers` transformer layers, forcing the final layer to [`WindowLayerKind::FullContext`]
    /// (`'L'`) to guarantee global context routing (matching `nanochat/gpt.py`).
    ///
    /// Supported patterns include `"SSSL"`, `"SL"`, `"SSL"`, `"L"`, or any non-empty ASCII string
    /// composed of `'S'`/`'s'` and `'L'`/`'l'`.
    pub fn tiled(layers: u64, pattern: &str, window_size: u64) -> Result<Self, KvDecodeError> {
        Self::tiled_with_final_full(layers, pattern, window_size, true)
    }

    /// Tiles a pattern string of `'S'` and `'L'` across `layers` layers with explicit control over
    /// whether the final layer is forced to [`WindowLayerKind::FullContext`].
    pub fn tiled_with_final_full(
        layers: u64,
        pattern: &str,
        window_size: u64,
        force_final_full: bool,
    ) -> Result<Self, KvDecodeError> {
        let count = usize::try_from(layers).map_err(|_| KvDecodeError::Overflow("layers"))?;
        if count == 0 {
            return Err(KvDecodeError::Zero("layers"));
        }
        let trimmed = pattern.trim();
        if trimmed.is_empty() {
            return Err(KvDecodeError::UnsupportedCombination(
                "empty_window_pattern",
            ));
        }

        let mut parsed_tile = Vec::with_capacity(trimmed.len());
        let mut canonical_code = String::with_capacity(trimmed.len());
        for ch in trimmed.chars() {
            match ch {
                'S' | 's' => {
                    parsed_tile.push(true);
                    canonical_code.push('S');
                }
                'L' | 'l' => {
                    parsed_tile.push(false);
                    canonical_code.push('L');
                }
                _ => {
                    return Err(KvDecodeError::UnsupportedCombination(
                        "invalid_window_pattern_char",
                    ));
                }
            }
        }

        let mut layer_kinds = Vec::with_capacity(count);
        let mut short_window_layers = 0u64;
        let mut full_context_layers = 0u64;
        for idx in 0..count {
            let is_last = idx + 1 == count;
            let is_short = if force_final_full && is_last {
                false
            } else {
                parsed_tile[idx % parsed_tile.len()]
            };
            if is_short {
                if window_size == 0 {
                    return Err(KvDecodeError::Zero("window_size"));
                }
                layer_kinds.push(WindowLayerKind::ShortWindow {
                    window: window_size,
                });
                short_window_layers += 1;
            } else {
                layer_kinds.push(WindowLayerKind::FullContext);
                full_context_layers += 1;
            }
        }

        let effective_window = if short_window_layers > 0 {
            Some(window_size)
        } else {
            None
        };

        Ok(Self {
            layers: layer_kinds,
            pattern_code: canonical_code,
            window_size: effective_window,
            short_window_layers,
            full_context_layers,
        })
    }

    /// Constructs a schedule directly from per-layer window lengths (`Some(w)` for sliding window,
    /// `None` for full context).
    pub fn from_layer_windows(windows: &[Option<u64>]) -> Result<Self, KvDecodeError> {
        if windows.is_empty() {
            return Err(KvDecodeError::Zero("layers"));
        }
        let mut layer_kinds = Vec::with_capacity(windows.len());
        let mut pattern_code = String::with_capacity(windows.len());
        let mut short_window_layers = 0u64;
        let mut full_context_layers = 0u64;
        let mut uniform_window: Option<Option<u64>> = None;

        for &win in windows {
            match win {
                Some(0) => return Err(KvDecodeError::Zero("window_size")),
                Some(w) => {
                    layer_kinds.push(WindowLayerKind::ShortWindow { window: w });
                    pattern_code.push('S');
                    short_window_layers += 1;
                    uniform_window = match uniform_window {
                        None => Some(Some(w)),
                        Some(Some(prev)) if prev == w => Some(Some(w)),
                        Some(_) => Some(None),
                    };
                }
                None => {
                    layer_kinds.push(WindowLayerKind::FullContext);
                    pattern_code.push('L');
                    full_context_layers += 1;
                }
            }
        }

        Ok(Self {
            layers: layer_kinds,
            pattern_code,
            window_size: uniform_window.flatten(),
            short_window_layers,
            full_context_layers,
        })
    }

    /// Per-layer window schedule in decoder layer order.
    pub fn layer_kinds(&self) -> &[WindowLayerKind] {
        &self.layers
    }

    /// Total number of decoder attention layers.
    pub fn layers(&self) -> u64 {
        self.layers.len() as u64
    }

    /// Number of sliding-window (`S`) layers.
    pub const fn short_window_layers(&self) -> u64 {
        self.short_window_layers
    }

    /// Number of full-context (`L`) layers.
    pub const fn full_context_layers(&self) -> u64 {
        self.full_context_layers
    }

    /// Uniform sliding-window size if all short-window layers share one window, or `None` for
    /// dense (`L`-only) or heterogeneous-window schedules.
    pub const fn window_size(&self) -> Option<u64> {
        self.window_size
    }

    /// Canonical pattern label (`"SSSL"`, `"SL"`, `"SSL"`, `"L"`, or per-layer code).
    pub fn pattern_code(&self) -> &str {
        &self.pattern_code
    }

    /// Full per-layer code string of length `layers()` (for example `"SSSLSSSL"`).
    pub fn expanded_pattern(&self) -> String {
        self.layers.iter().map(|kind| kind.code()).collect()
    }

    /// Returns `true` when every layer is full-context (`short_window_layers == 0`).
    pub const fn is_dense(&self) -> bool {
        self.short_window_layers == 0
    }

    /// Returns `true` when the final layer is [`WindowLayerKind::FullContext`].
    pub fn final_layer_is_full(&self) -> bool {
        matches!(self.layers.last(), Some(WindowLayerKind::FullContext))
    }
}

/// Architecture and active compute/weight geometry for SWA KV-read and MBU/MFU roofline modeling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwaAttentionShape {
    /// Per-layer sliding-window / full-context pattern.
    pub pattern: WindowPattern,
    /// Number of query heads per layer.
    pub q_heads: u64,
    /// Number of key/value heads per layer.
    pub kv_heads: u64,
    /// Dimension of each attention head (`d`).
    pub head_dim: u64,
    /// KV-cache storage quantization format.
    pub kv_format: KvQuantFormat,
    /// Active model weight bytes streamed per decode or prefill forward pass.
    pub weight_bytes: u64,
    /// Non-attention FLOPs per token (QKV/O projections, MLP, and output head; typically `2 * active_params`).
    pub non_attn_flops_per_token: u64,
}

impl SwaAttentionShape {
    /// Constructs a sliding-window attention roofline shape.
    pub const fn new(
        pattern: WindowPattern,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        kv_format: KvQuantFormat,
        weight_bytes: u64,
        non_attn_flops_per_token: u64,
    ) -> Self {
        Self {
            pattern,
            q_heads,
            kv_heads,
            head_dim,
            kv_format,
            weight_bytes,
            non_attn_flops_per_token,
        }
    }

    /// Validates head geometry, KV format alignment, weights, and non-attention FLOPs.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        if self.pattern.layers() == 0 {
            return Err(KvDecodeError::Zero("layers"));
        }
        for (name, value) in [
            ("q_heads", self.q_heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("weight_bytes", self.weight_bytes),
            ("non_attn_flops_per_token", self.non_attn_flops_per_token),
        ] {
            if value == 0 {
                return Err(KvDecodeError::Zero(name));
            }
        }
        if !self.q_heads.is_multiple_of(self.kv_heads) {
            return Err(KvDecodeError::Grouping);
        }
        let _ = self.kv_format.bytes_per_vector(self.head_dim)?;
        Ok(())
    }

    /// KV bytes stored per layer for one token position (`2 * kv_heads * bytes_per_vector(head_dim)`).
    pub fn kv_bytes_per_layer_per_token(&self) -> Result<u64, KvDecodeError> {
        self.validate()?;
        let vec_bytes = self.kv_format.bytes_per_vector(self.head_dim)?;
        checked_product(
            "kv_bytes_per_layer_per_token",
            &[2, self.kv_heads, vec_bytes],
        )
    }
}

/// Separation of stored per-token KV allocation from active decode-step KV reads under SWA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaKvAccounting {
    /// KV-cache quantization format evaluated.
    pub kv_format: KvQuantFormat,
    /// Cached sequence length in tokens.
    pub context_len: u64,
    /// Total transformer layers.
    pub total_layers: u64,
    /// Number of sliding-window (`S`) layers.
    pub short_window_layers: u64,
    /// Number of full-context (`L`) layers.
    pub full_context_layers: u64,
    /// KV bytes per layer for one cached token.
    pub kv_bytes_per_layer_per_token: u64,
    /// Stored KV bytes per token across all layers prior to sliding-window ring-buffer eviction
    /// (`total_layers * kv_bytes_per_layer_per_token`).
    pub stored_kv_bytes_per_token: u64,
    /// Per-token KV bytes contributed by full-context (`L`) layers that grow unboundedly with
    /// `context_len`.
    pub full_context_kv_bytes_per_token: u64,
    /// Per-token KV bytes contributed by sliding-window (`S`) layers whose active reads cap at
    /// each layer's window length.
    pub short_window_kv_bytes_per_token: u64,
    /// Active decode-step KV bytes read across all layers for one sequence at `context_len`
    /// (`sum_i(kv_bytes_per_layer_per_token * min(context_len, window_i))`).
    pub kv_read_bytes: u64,
    /// Equivalent dense (`L`-only) decode-step KV bytes (`stored_kv_bytes_per_token * context_len`).
    pub dense_kv_read_bytes: u64,
    /// Active KV bytes saved per decode step vs an equivalent dense (`L`-only) architecture.
    pub kv_read_saved_bytes: u64,
    /// Ratio of active SWA KV reads to dense KV reads (`kv_read_bytes / dense_kv_read_bytes`, in `(0, 1]`).
    pub kv_read_reduction_ratio: f64,
    /// Amortized active KV bytes read per token of context (`kv_read_bytes / context_len`).
    pub effective_kv_bytes_per_token: f64,
}

/// Exact piecewise causal prefill attention pair and FLOP accounting for SWA vs dense layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaPrefillFlops {
    /// Prompt length in tokens (`N`).
    pub prefill_tokens: u64,
    /// Attended causal token pairs per query head in one full-context (`L`) layer: `N * (N + 1) / 2`.
    pub full_layer_attended_pairs: u64,
    /// Sum of attended causal token pairs per query head across all layers (`L` and `S`).
    pub total_attended_pairs_per_head: u64,
    /// Equivalent dense (`L`-only) attended pairs per query head (`total_layers * full_layer_attended_pairs`).
    pub dense_attended_pairs_per_head: u64,
    /// Total causal self-attention FLOPs across all layers under SWA (`4 * q_heads * head_dim * pairs`).
    pub swa_attention_flops: u64,
    /// Equivalent dense (`L`-only) causal self-attention FLOPs across all layers.
    pub dense_attention_flops: u64,
    /// Attention FLOPs saved by sliding-window masking (`dense - swa`).
    pub attention_flops_saved: u64,
    /// Fractional attention FLOPs reduction (`(dense - swa) / dense`, in `[0.0, 1.0)`).
    pub attention_flops_savings_fraction: f64,
    /// Non-attention prefill FLOPs (`prefill_tokens * non_attn_flops_per_token`).
    pub non_attention_flops: u64,
    /// Combined prefill FLOPs (`non_attention_flops + swa_attention_flops`).
    pub total_prefill_flops: u64,
}

/// Hardware memory-bandwidth and dense-compute ceilings for dual MBU%/MFU% roofline analysis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RooflineHardware {
    /// Sustained DRAM streaming bandwidth in decimal `GB/s` (`1e9 B/s`).
    pub dram_bandwidth_gbps: f64,
    /// Peak dense matrix/compute throughput in decimal `TFLOP/s` (`1e12 FLOP/s`).
    pub peak_tflops: f64,
    /// Fixed per-step launch/framework overhead in microseconds (`>= 0.0`).
    pub fixed_step_overhead_us: f64,
}

impl RooflineHardware {
    /// Apple M5 Pro 16-core GPU roofline ceiling (`245 GB/s` sustained DRAM STREAM bandwidth from
    /// `DecodeHardware::apple_m5_pro_calibrated()`, `16.0 TFLOP/s` FP16 dense matrix ceiling,
    /// `0.0 us` fixed overhead for ideal roofline utilization).
    pub const fn apple_m5_pro_calibrated() -> Self {
        Self {
            dram_bandwidth_gbps: 245.0,
            peak_tflops: 16.0,
            fixed_step_overhead_us: 0.0,
        }
    }

    /// Validates that hardware ceilings are finite and physically valid.
    pub fn validate(&self) -> Result<(), KvDecodeError> {
        if !self.dram_bandwidth_gbps.is_finite() || self.dram_bandwidth_gbps <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("dram_bandwidth_gbps"));
        }
        if !self.peak_tflops.is_finite() || self.peak_tflops <= 0.0 {
            return Err(KvDecodeError::InvalidHardware("peak_tflops"));
        }
        if !self.fixed_step_overhead_us.is_finite() || self.fixed_step_overhead_us < 0.0 {
            return Err(KvDecodeError::InvalidHardware("fixed_step_overhead_us"));
        }
        Ok(())
    }

    /// Hardware roofline ridge point in `FLOP / byte` (`peak_tflops * 1e3 / dram_bandwidth_gbps`).
    pub fn ridge_point_flops_per_byte(&self) -> Result<f64, KvDecodeError> {
        self.validate()?;
        Ok((self.peak_tflops * 1e3) / self.dram_bandwidth_gbps)
    }
}

/// Dominant roofline bottleneck for a decode batch point or prefill pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RooflineRegime {
    /// Dominated by DRAM memory bandwidth (`MBU%` governs step latency).
    MemoryBandwidthBound,
    /// Dominated by dense matrix/compute throughput (`MFU%` governs step latency).
    ComputeBound,
}

impl RooflineRegime {
    /// Stable machine-readable name of this roofline regime.
    pub const fn name(self) -> &'static str {
        match self {
            Self::MemoryBandwidthBound => "memory_bandwidth_bound",
            Self::ComputeBound => "compute_bound",
        }
    }
}

/// Dual MBU%/MFU% roofline evaluation for one decode batch size at a fixed `context_len`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaBatchSweepPoint {
    /// Number of concurrent decode sequences (`B >= 1`).
    pub batch_size: u64,
    /// Total active bytes moved per decode step (`weight_bytes + batch_size * kv_read_bytes`).
    pub bytes_moved: u64,
    /// Total active FLOPs executed per decode step (`batch_size * (non_attn_flops + decode_attn_flops)`).
    pub flops: u64,
    /// Arithmetic intensity (`flops / bytes_moved` in `FLOP / byte`).
    pub arithmetic_intensity: f64,
    /// Memory-bandwidth-bound time component in microseconds.
    pub bandwidth_time_us: f64,
    /// Compute-bound time component in microseconds.
    pub compute_time_us: f64,
    /// Predicted decode step latency in microseconds (`max(bw, compute) + fixed_step_overhead_us`).
    pub step_time_us: f64,
    /// Aggregate decode throughput across the batch in `tokens/s`.
    pub tokens_per_sec: f64,
    /// Per-sequence decode throughput in `tokens/s`.
    pub per_sequence_tokens_per_sec: f64,
    /// Model Bandwidth Utilization (`0.0..=100.0` %).
    pub mbu_pct: f64,
    /// Model FLOPs Utilization (`0.0..=100.0` %).
    pub mfu_pct: f64,
    /// Dominant roofline bottleneck at this batch size.
    pub regime: RooflineRegime,
}

/// Dual MBU%/MFU% roofline summary for causal prefill of `prefill_tokens` tokens (`batch_size = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaPrefillRoofline {
    /// Exact piecewise SWA prefill FLOP accounting.
    pub flops: SwaPrefillFlops,
    /// Total bytes moved during prefill (`weight_bytes + stored_kv_bytes_per_token * prefill_tokens`).
    pub bytes_moved: u64,
    /// Arithmetic intensity (`total_prefill_flops / bytes_moved` in `FLOP / byte`).
    pub arithmetic_intensity: f64,
    /// Memory-bandwidth-bound prefill time in microseconds.
    pub bandwidth_time_us: f64,
    /// Compute-bound prefill time in microseconds.
    pub compute_time_us: f64,
    /// Predicted prefill latency in microseconds.
    pub prefill_time_us: f64,
    /// Predicted prefill throughput in `tokens/s`.
    pub tokens_per_sec: f64,
    /// Model Bandwidth Utilization during prefill (`0.0..=100.0` %).
    pub mbu_pct: f64,
    /// Model FLOPs Utilization during prefill (`0.0..=100.0` %).
    pub mfu_pct: f64,
    /// Dominant roofline bottleneck during prefill.
    pub regime: RooflineRegime,
}

/// Empirical MBU% and MFU% derived from an observed step latency against [`RooflineHardware`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservedUtilization {
    /// Observed latency in microseconds.
    pub observed_step_time_us: f64,
    /// Observed throughput in `tokens/s`.
    pub tokens_per_sec: f64,
    /// Observed Model Bandwidth Utilization (%).
    pub mbu_pct: f64,
    /// Observed Model FLOPs Utilization (%).
    pub mfu_pct: f64,
}

/// Complete SWA KV-read, piecewise prefill, and dual MBU%/MFU% batch-sweep roofline report.
#[derive(Clone, Debug, PartialEq)]
pub struct SwaBatchSweepReport {
    /// Canonical window pattern code (for example `"SSSL"`, `"SL"`, `"SSL"`, `"L"`).
    pub pattern_code: String,
    /// Uniform sliding-window size, if applicable.
    pub window_size: Option<u64>,
    /// Hardware ceilings used for the sweep.
    pub hardware: RooflineHardware,
    /// Hardware ridge point in `FLOP / byte`.
    pub ridge_point_flops_per_byte: f64,
    /// Stored vs active decode-step KV accounting at `context_len`.
    pub accounting: SwaKvAccounting,
    /// Prefill roofline summary at `prefill_tokens = context_len`.
    pub prefill: SwaPrefillRoofline,
    /// Per-token decode FLOPs (`non_attn_flops_per_token + decode_attn_flops_per_token`).
    pub decode_flops_per_token: u64,
    /// Exact continuous batch size where decode crosses from memory-bandwidth bound to compute
    /// bound, or `None` if per-sequence KV reads saturate DRAM faster than compute for all `B`.
    pub analytical_crossover_batch: Option<f64>,
    /// Smallest integer batch size `B >= 1` at or above the MBU-to-MFU crossover, or `None`.
    pub crossover_batch: Option<u64>,
    /// First batch size present in `points` that enters [`RooflineRegime::ComputeBound`], if any.
    pub first_compute_bound_batch_in_sweep: Option<u64>,
    /// Evaluated batch-sweep points in caller-supplied order.
    pub points: Vec<SwaBatchSweepPoint>,
}

/// Metadata needed to format a single-line JSON footer accepted verbatim by `poet-fit record`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwaRecordContext {
    /// 64-hex-digit SHA-256 model identity (`poet_fit::ModelId`).
    pub model: ModelId,
    /// Inference engine or estimator name (`Condition::Engine`).
    pub engine: String,
    /// Engine or estimator version (`Condition::EngineVersion`).
    pub engine_version: String,
    /// Machine identifier (`Condition::Machine`).
    pub machine: String,
    /// Measurement timestamp in milliseconds since Unix epoch.
    pub measured_at_ms: u64,
    /// Optional explicit `poet_fit::CacheType` override when `kv_format` does not map directly to
    /// one of `poet_fit::CacheType`'s variants.
    pub cache_type_override: Option<CacheType>,
}

impl SwaRecordContext {
    /// Constructs a record context without a cache-type override.
    pub fn new(
        model: ModelId,
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        machine: impl Into<String>,
        measured_at_ms: u64,
    ) -> Self {
        Self {
            model,
            engine: engine.into(),
            engine_version: engine_version.into(),
            machine: machine.into(),
            measured_at_ms,
            cache_type_override: None,
        }
    }

    /// Sets an explicit `poet_fit::CacheType` override for formats not natively in [`CacheType`].
    pub const fn with_cache_type_override(mut self, cache_type: CacheType) -> Self {
        self.cache_type_override = Some(cache_type);
        self
    }
}

/// Maps a [`KvQuantFormat`] to its exact [`poet_fit::CacheType`] counterpart when one exists.
pub const fn kv_quant_format_to_cache_type(format: KvQuantFormat) -> Option<CacheType> {
    match format {
        KvQuantFormat::Fp16 => Some(CacheType::F16),
        KvQuantFormat::Q8_0 => Some(CacheType::Q8_0),
        KvQuantFormat::Q4_0 => Some(CacheType::Q4_0),
        KvQuantFormat::MlxQ8G64 => Some(CacheType::MlxQ8G64),
        KvQuantFormat::MlxQ4G64 => Some(CacheType::MlxQ4G64),
        KvQuantFormat::Int8PerHeadToken
        | KvQuantFormat::Sub4Bit3BitG64
        | KvQuantFormat::Sub4Bit2BitG64 => None,
    }
}

/// Computes stored per-token KV allocation vs active decode-step KV reads at `context_len`.
pub fn estimate_swa_kv_accounting(
    shape: &SwaAttentionShape,
    context_len: u64,
) -> Result<SwaKvAccounting, KvDecodeError> {
    shape.validate()?;
    if context_len == 0 {
        return Err(KvDecodeError::Zero("context_len"));
    }

    let kv_bytes_per_layer_per_token = shape.kv_bytes_per_layer_per_token()?;
    let total_layers = shape.pattern.layers();
    let short_window_layers = shape.pattern.short_window_layers();
    let full_context_layers = shape.pattern.full_context_layers();

    let stored_kv_bytes_per_token = kv_bytes_per_layer_per_token
        .checked_mul(total_layers)
        .ok_or(KvDecodeError::Overflow("stored_kv_bytes_per_token"))?;
    let full_context_kv_bytes_per_token = kv_bytes_per_layer_per_token
        .checked_mul(full_context_layers)
        .ok_or(KvDecodeError::Overflow("full_context_kv_bytes_per_token"))?;
    let short_window_kv_bytes_per_token = kv_bytes_per_layer_per_token
        .checked_mul(short_window_layers)
        .ok_or(KvDecodeError::Overflow("short_window_kv_bytes_per_token"))?;

    let mut kv_read_bytes = 0u64;
    for &layer in shape.pattern.layer_kinds() {
        let effective_ctx = layer.effective_context(context_len);
        let layer_bytes = kv_bytes_per_layer_per_token
            .checked_mul(effective_ctx)
            .ok_or(KvDecodeError::Overflow("kv_read_bytes"))?;
        kv_read_bytes = kv_read_bytes
            .checked_add(layer_bytes)
            .ok_or(KvDecodeError::Overflow("kv_read_bytes"))?;
    }

    let dense_kv_read_bytes = stored_kv_bytes_per_token
        .checked_mul(context_len)
        .ok_or(KvDecodeError::Overflow("dense_kv_read_bytes"))?;
    let kv_read_saved_bytes = dense_kv_read_bytes.saturating_sub(kv_read_bytes);
    let kv_read_reduction_ratio = (kv_read_bytes as f64) / (dense_kv_read_bytes as f64);
    let effective_kv_bytes_per_token = (kv_read_bytes as f64) / (context_len as f64);

    Ok(SwaKvAccounting {
        kv_format: shape.kv_format,
        context_len,
        total_layers,
        short_window_layers,
        full_context_layers,
        kv_bytes_per_layer_per_token,
        stored_kv_bytes_per_token,
        full_context_kv_bytes_per_token,
        short_window_kv_bytes_per_token,
        kv_read_bytes,
        dense_kv_read_bytes,
        kv_read_saved_bytes,
        kv_read_reduction_ratio,
        effective_kv_bytes_per_token,
    })
}

/// Computes exact piecewise causal prefill attention FLOPs for an SWA vs dense architecture.
///
/// For each layer at prompt length `N`:
/// - Full-context (`L`): `N * (N + 1) / 2` attended pairs.
/// - Sliding-window (`S`, window `w`): `N * (N + 1) / 2` when `N <= w`, else
///   `w * (w + 1) / 2 + (N - w) * w`.
pub fn estimate_swa_prefill_flops(
    shape: &SwaAttentionShape,
    prefill_tokens: u64,
) -> Result<SwaPrefillFlops, KvDecodeError> {
    shape.validate()?;
    if prefill_tokens == 0 {
        return Err(KvDecodeError::Zero("prefill_tokens"));
    }

    let full_layer_attended_pairs = triangular_pairs(prefill_tokens)?;
    let mut total_attended_pairs_per_head = 0u64;
    for &layer in shape.pattern.layer_kinds() {
        let pairs = match layer {
            WindowLayerKind::FullContext => full_layer_attended_pairs,
            WindowLayerKind::ShortWindow { window } => window_pairs(prefill_tokens, window)?,
        };
        total_attended_pairs_per_head = total_attended_pairs_per_head
            .checked_add(pairs)
            .ok_or(KvDecodeError::Overflow("total_attended_pairs_per_head"))?;
    }

    let dense_attended_pairs_per_head = full_layer_attended_pairs
        .checked_mul(shape.pattern.layers())
        .ok_or(KvDecodeError::Overflow("dense_attended_pairs_per_head"))?;
    let flops_per_pair = checked_product("flops_per_pair", &[4, shape.q_heads, shape.head_dim])?;
    let swa_attention_flops = flops_per_pair
        .checked_mul(total_attended_pairs_per_head)
        .ok_or(KvDecodeError::Overflow("swa_attention_flops"))?;
    let dense_attention_flops = flops_per_pair
        .checked_mul(dense_attended_pairs_per_head)
        .ok_or(KvDecodeError::Overflow("dense_attention_flops"))?;
    let attention_flops_saved = dense_attention_flops.saturating_sub(swa_attention_flops);
    let attention_flops_savings_fraction =
        (attention_flops_saved as f64) / (dense_attention_flops as f64);

    let non_attention_flops = prefill_tokens
        .checked_mul(shape.non_attn_flops_per_token)
        .ok_or(KvDecodeError::Overflow("non_attention_flops"))?;
    let total_prefill_flops = non_attention_flops
        .checked_add(swa_attention_flops)
        .ok_or(KvDecodeError::Overflow("total_prefill_flops"))?;

    Ok(SwaPrefillFlops {
        prefill_tokens,
        full_layer_attended_pairs,
        total_attended_pairs_per_head,
        dense_attended_pairs_per_head,
        swa_attention_flops,
        dense_attention_flops,
        attention_flops_saved,
        attention_flops_savings_fraction,
        non_attention_flops,
        total_prefill_flops,
    })
}

/// Evaluates empirical MBU%, MFU%, and tokens/s from a measured step latency.
pub fn measure_roofline_utilization(
    tokens_processed: u64,
    bytes_moved: u64,
    flops: u64,
    observed_step_time_us: f64,
    hw: RooflineHardware,
) -> Result<ObservedUtilization, KvDecodeError> {
    hw.validate()?;
    if tokens_processed == 0 {
        return Err(KvDecodeError::Zero("tokens_processed"));
    }
    if bytes_moved == 0 {
        return Err(KvDecodeError::Zero("bytes_moved"));
    }
    if flops == 0 {
        return Err(KvDecodeError::Zero("flops"));
    }
    if !observed_step_time_us.is_finite() || observed_step_time_us <= 0.0 {
        return Err(KvDecodeError::InvalidHardware("observed_step_time_us"));
    }
    let bw_time_us = (bytes_moved as f64) / (hw.dram_bandwidth_gbps * 1e3);
    let compute_time_us = (flops as f64) / (hw.peak_tflops * 1e6);
    Ok(ObservedUtilization {
        observed_step_time_us,
        tokens_per_sec: (tokens_processed as f64) * 1e6 / observed_step_time_us,
        mbu_pct: 100.0 * (bw_time_us / observed_step_time_us),
        mfu_pct: 100.0 * (compute_time_us / observed_step_time_us),
    })
}

/// Evaluates dual MBU%/MFU% decode batch-sweep and prefill rooflines for an SWA architecture.
pub fn evaluate_swa_batch_sweep(
    shape: &SwaAttentionShape,
    context_len: u64,
    batch_sizes: &[u64],
    hw: RooflineHardware,
) -> Result<SwaBatchSweepReport, KvDecodeError> {
    shape.validate()?;
    hw.validate()?;
    if batch_sizes.is_empty() {
        return Err(KvDecodeError::Zero("batch_sizes"));
    }

    let accounting = estimate_swa_kv_accounting(shape, context_len)?;
    let prefill_flops = estimate_swa_prefill_flops(shape, context_len)?;
    let ridge_point = hw.ridge_point_flops_per_byte()?;

    // Prefill writes `stored_kv_bytes_per_token * context_len` KV bytes alongside reading weights.
    let prefill_bytes_moved = shape
        .weight_bytes
        .checked_add(accounting.dense_kv_read_bytes)
        .ok_or(KvDecodeError::Overflow("prefill_bytes_moved"))?;
    let prefill_bw_us = (prefill_bytes_moved as f64) / (hw.dram_bandwidth_gbps * 1e3);
    let prefill_compute_us = (prefill_flops.total_prefill_flops as f64) / (hw.peak_tflops * 1e6);
    let prefill_regime = if prefill_compute_us >= prefill_bw_us {
        RooflineRegime::ComputeBound
    } else {
        RooflineRegime::MemoryBandwidthBound
    };
    let prefill_time_us = prefill_bw_us.max(prefill_compute_us) + hw.fixed_step_overhead_us;
    let prefill = SwaPrefillRoofline {
        flops: prefill_flops,
        bytes_moved: prefill_bytes_moved,
        arithmetic_intensity: (prefill_flops.total_prefill_flops as f64)
            / (prefill_bytes_moved as f64),
        bandwidth_time_us: prefill_bw_us,
        compute_time_us: prefill_compute_us,
        prefill_time_us,
        tokens_per_sec: (context_len as f64) * 1e6 / prefill_time_us,
        mbu_pct: 100.0 * (prefill_bw_us / prefill_time_us),
        mfu_pct: 100.0 * (prefill_compute_us / prefill_time_us),
        regime: prefill_regime,
    };

    // Per-token decode attention FLOPs sum `4 * q_heads * head_dim * min(context_len, window_i)`.
    let mut effective_ctx_sum = 0u64;
    for &layer in shape.pattern.layer_kinds() {
        effective_ctx_sum = effective_ctx_sum
            .checked_add(layer.effective_context(context_len))
            .ok_or(KvDecodeError::Overflow("effective_ctx_sum"))?;
    }
    let flops_per_token_pos =
        checked_product("flops_per_pair", &[4, shape.q_heads, shape.head_dim])?;
    let decode_attn_flops_per_token = flops_per_token_pos
        .checked_mul(effective_ctx_sum)
        .ok_or(KvDecodeError::Overflow("decode_attn_flops_per_token"))?;
    let decode_flops_per_token = shape
        .non_attn_flops_per_token
        .checked_add(decode_attn_flops_per_token)
        .ok_or(KvDecodeError::Overflow("decode_flops_per_token"))?;

    // Exact analytical crossover where `compute_time_us >= bandwidth_time_us`:
    //   B * decode_flops_per_token >= ridge_point * (weight_bytes + B * kv_read_bytes)
    //   B * (decode_flops_per_token - ridge_point * kv_read_bytes) >= ridge_point * weight_bytes
    let net_flops_margin =
        (decode_flops_per_token as f64) - ridge_point * (accounting.kv_read_bytes as f64);
    let (analytical_crossover_batch, crossover_batch) = if net_flops_margin > 0.0 {
        let exact = (ridge_point * (shape.weight_bytes as f64)) / net_flops_margin;
        let discrete = if exact.is_finite() && exact <= (u64::MAX as f64) {
            Some(exact.ceil().max(1.0) as u64)
        } else {
            None
        };
        (Some(exact), discrete)
    } else {
        (None, None)
    };

    let mut points = Vec::with_capacity(batch_sizes.len());
    let mut first_compute_bound_batch_in_sweep = None;
    for &batch_size in batch_sizes {
        if batch_size == 0 {
            return Err(KvDecodeError::Zero("batch_size"));
        }
        let kv_batch_bytes = accounting
            .kv_read_bytes
            .checked_mul(batch_size)
            .ok_or(KvDecodeError::Overflow("kv_batch_bytes"))?;
        let bytes_moved = shape
            .weight_bytes
            .checked_add(kv_batch_bytes)
            .ok_or(KvDecodeError::Overflow("bytes_moved"))?;
        let flops = decode_flops_per_token
            .checked_mul(batch_size)
            .ok_or(KvDecodeError::Overflow("decode_batch_flops"))?;
        let arithmetic_intensity = (flops as f64) / (bytes_moved as f64);
        let bandwidth_time_us = (bytes_moved as f64) / (hw.dram_bandwidth_gbps * 1e3);
        let compute_time_us = (flops as f64) / (hw.peak_tflops * 1e6);
        let regime = if compute_time_us >= bandwidth_time_us {
            if first_compute_bound_batch_in_sweep.is_none() {
                first_compute_bound_batch_in_sweep = Some(batch_size);
            }
            RooflineRegime::ComputeBound
        } else {
            RooflineRegime::MemoryBandwidthBound
        };
        let step_time_us = bandwidth_time_us.max(compute_time_us) + hw.fixed_step_overhead_us;
        let tokens_per_sec = (batch_size as f64) * 1e6 / step_time_us;
        let per_sequence_tokens_per_sec = 1e6 / step_time_us;
        let mbu_pct = 100.0 * (bandwidth_time_us / step_time_us);
        let mfu_pct = 100.0 * (compute_time_us / step_time_us);

        points.push(SwaBatchSweepPoint {
            batch_size,
            bytes_moved,
            flops,
            arithmetic_intensity,
            bandwidth_time_us,
            compute_time_us,
            step_time_us,
            tokens_per_sec,
            per_sequence_tokens_per_sec,
            mbu_pct,
            mfu_pct,
            regime,
        });
    }

    Ok(SwaBatchSweepReport {
        pattern_code: shape.pattern.pattern_code().to_string(),
        window_size: shape.pattern.window_size(),
        hardware: hw,
        ridge_point_flops_per_byte: ridge_point,
        accounting,
        prefill,
        decode_flops_per_token,
        analytical_crossover_batch,
        crossover_batch,
        first_compute_bound_batch_in_sweep,
        points,
    })
}

/// Formats a validated [`poet_fit::Record`] as a strict single-line JSON object accepted verbatim
/// by `poet-fit record`.
pub fn format_poet_fit_record_json(
    model: &ModelId,
    record: &Record,
) -> Result<String, KvDecodeError> {
    record
        .validate()
        .map_err(|_| KvDecodeError::UnsupportedCombination("invalid_poet_fit_record"))?;

    let mut out = String::with_capacity(256);
    out.push_str("{\"model\":");
    push_json_str(&mut out, model.as_str());
    out.push_str(",\"fact\":");
    push_json_str(&mut out, record.fact.key());
    out.push_str(",\"value\":");
    match &record.value {
        Value::Integer(n) => {
            let _ = write!(&mut out, "{n}");
        }
        Value::Float(x) => {
            if !x.is_finite() {
                return Err(KvDecodeError::InvalidHardware("record_value"));
            }
            push_json_f64(&mut out, *x);
        }
        Value::Text(t) => push_json_str(&mut out, t),
        Value::Flag(b) => out.push_str(if *b { "true" } else { "false" }),
    }
    out.push_str(",\"conditions\":{");
    for (idx, (cond, val)) in record.conditions.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(&mut out, cond.name());
        out.push(':');
        push_json_str(&mut out, val);
    }
    let _ = write!(
        &mut out,
        "}},\"measured_at_ms\":{}}}",
        record.measured_at_ms
    );
    Ok(out)
}

impl SwaBatchSweepReport {
    /// Builds a validated [`poet_fit::Record`] for `generation_tokens_per_second` at `batch_size`
    /// and formats it as a strict single-line JSON footer compatible with `poet-fit record`.
    pub fn decode_record_json_footer(
        &self,
        batch_size: u64,
        ctx: &SwaRecordContext,
    ) -> Result<String, KvDecodeError> {
        let point = self
            .points
            .iter()
            .find(|p| p.batch_size == batch_size)
            .ok_or(KvDecodeError::UnsupportedCombination(
                "batch_size_not_in_sweep",
            ))?;
        self.speed_record_json_footer(
            FactName::GenerationTokensPerSecond,
            point.tokens_per_sec,
            ctx,
        )
    }

    /// Builds a validated [`poet_fit::Record`] for `prompt_tokens_per_second` from this report's
    /// prefill roofline and formats it as a strict single-line JSON footer compatible with
    /// `poet-fit record`.
    pub fn prefill_record_json_footer(
        &self,
        ctx: &SwaRecordContext,
    ) -> Result<String, KvDecodeError> {
        self.speed_record_json_footer(
            FactName::PromptTokensPerSecond,
            self.prefill.tokens_per_sec,
            ctx,
        )
    }

    fn speed_record_json_footer(
        &self,
        fact: FactName,
        tokens_per_sec: f64,
        ctx: &SwaRecordContext,
    ) -> Result<String, KvDecodeError> {
        let cache_type = ctx
            .cache_type_override
            .or_else(|| kv_quant_format_to_cache_type(self.accounting.kv_format))
            .ok_or(KvDecodeError::UnsupportedCombination(
                "kv_format_not_in_poet_fit_cache_type",
            ))?;
        let context_str = self.accounting.context_len.to_string();
        let conditions = Conditions::none()
            .with(Condition::Engine, &ctx.engine)
            .and_then(|c| c.with(Condition::EngineVersion, &ctx.engine_version))
            .and_then(|c| c.with(Condition::Machine, &ctx.machine))
            .and_then(|c| c.with(Condition::CacheType, cache_type.name()))
            .and_then(|c| c.with(Condition::Context, &context_str))
            .map_err(|_| KvDecodeError::UnsupportedCombination("invalid_record_conditions"))?;
        let record = Record {
            fact,
            value: Value::Float(tokens_per_sec),
            conditions,
            measured_at_ms: ctx.measured_at_ms,
        };
        format_poet_fit_record_json(&ctx.model, &record)
    }

    /// Formats the complete SWA accounting, piecewise prefill FLOPs, crossover, and batch sweep as
    /// a single-line JSON summary.
    pub fn summary_json_line(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"pattern\":");
        push_json_str(&mut out, &self.pattern_code);
        out.push_str(",\"window_size\":");
        match self.window_size {
            Some(w) => {
                let _ = write!(&mut out, "{w}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            &mut out,
            ",\"context_len\":{},\"kv_format\":",
            self.accounting.context_len
        );
        push_json_str(&mut out, self.accounting.kv_format.name());
        let _ = write!(
            &mut out,
            ",\"stored_kv_bytes_per_token\":{},\"kv_read_bytes\":{},\"dense_kv_read_bytes\":{},\"kv_read_reduction_ratio\":",
            self.accounting.stored_kv_bytes_per_token,
            self.accounting.kv_read_bytes,
            self.accounting.dense_kv_read_bytes
        );
        push_json_f64(&mut out, self.accounting.kv_read_reduction_ratio);
        let _ = write!(
            &mut out,
            ",\"swa_prefill_attention_flops\":{},\"dense_prefill_attention_flops\":{},\"prefill_mfu_pct\":",
            self.prefill.flops.swa_attention_flops,
            self.prefill.flops.dense_attention_flops
        );
        push_json_f64(&mut out, self.prefill.mfu_pct);
        out.push_str(",\"prefill_tokens_per_sec\":");
        push_json_f64(&mut out, self.prefill.tokens_per_sec);
        out.push_str(",\"ridge_point_flops_per_byte\":");
        push_json_f64(&mut out, self.ridge_point_flops_per_byte);
        out.push_str(",\"crossover_batch\":");
        match self.crossover_batch {
            Some(b) => {
                let _ = write!(&mut out, "{b}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"sweep\":[");
        for (idx, p) in self.points.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                &mut out,
                "{{\"batch_size\":{},\"bytes_moved\":{},\"flops\":{},\"arithmetic_intensity\":",
                p.batch_size, p.bytes_moved, p.flops
            );
            push_json_f64(&mut out, p.arithmetic_intensity);
            out.push_str(",\"step_time_us\":");
            push_json_f64(&mut out, p.step_time_us);
            out.push_str(",\"tokens_per_sec\":");
            push_json_f64(&mut out, p.tokens_per_sec);
            out.push_str(",\"mbu_pct\":");
            push_json_f64(&mut out, p.mbu_pct);
            out.push_str(",\"mfu_pct\":");
            push_json_f64(&mut out, p.mfu_pct);
            out.push_str(",\"regime\":");
            push_json_str(&mut out, p.regime.name());
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// Renders a human-readable dual MBU%/MFU% batch-sweep summary whose final line is the strict
    /// single-line JSON footer accepted verbatim by `poet-fit record`.
    pub fn render_with_record_footer(
        &self,
        batch_size: u64,
        ctx: &SwaRecordContext,
    ) -> Result<String, KvDecodeError> {
        let footer = self.decode_record_json_footer(batch_size, ctx)?;
        let mut out = String::with_capacity(512);
        let _ = writeln!(
            &mut out,
            "pattern={} window={:?} ctx={} stored_kv_b_per_tok={} active_kv_read_b={} reduction={:.4} prefill_mfu={:.2}% crossover_batch={:?}",
            self.pattern_code,
            self.window_size,
            self.accounting.context_len,
            self.accounting.stored_kv_bytes_per_token,
            self.accounting.kv_read_bytes,
            self.accounting.kv_read_reduction_ratio,
            self.prefill.mfu_pct,
            self.crossover_batch
        );
        for p in &self.points {
            let _ = writeln!(
                &mut out,
                "B={:<4} bytes={:<12} ai={:<7.2} us={:<9.2} tok/s={:<10.2} MBU={:<6.2}% MFU={:<6.2}% regime={}",
                p.batch_size,
                p.bytes_moved,
                p.arithmetic_intensity,
                p.step_time_us,
                p.tokens_per_sec,
                p.mbu_pct,
                p.mfu_pct,
                p.regime.name()
            );
        }
        out.push_str(&footer);
        Ok(out)
    }
}

fn triangular_pairs(n: u64) -> Result<u64, KvDecodeError> {
    let n128 = u128::from(n);
    let pairs = n128 * (n128 + 1) / 2;
    u64::try_from(pairs).map_err(|_| KvDecodeError::Overflow("prefill_attention_pairs"))
}

fn window_pairs(n: u64, window: u64) -> Result<u64, KvDecodeError> {
    if n <= window {
        triangular_pairs(n)
    } else {
        let w128 = u128::from(window);
        let pairs = w128 * (w128 + 1) / 2 + u128::from(n - window) * w128;
        u64::try_from(pairs).map_err(|_| KvDecodeError::Overflow("prefill_attention_pairs"))
    }
}

fn push_json_f64(out: &mut String, x: f64) {
    let normalized = if x == 0.0 { 0.0 } else { x };
    let _ = write!(out, "{normalized}");
}

fn push_json_str(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
