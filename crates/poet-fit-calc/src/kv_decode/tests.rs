use super::*;

#[test]
fn two_regime_kv_decode_captures_slc_dip_and_gqa8_int8_capacity_only_verdict() {
    let hw = DecodeHardware::apple_m5_pro_calibrated();

    let slc_fp16 = estimate_kv_decode(
        DecodeShape::new(1, 32, 8, 128, 8_192),
        KvPrecision::Fp16,
        hw,
    )
    .expect("valid test input");
    assert_eq!(slc_fp16.regime, DecodeRegime::SlcBoundary);
    assert_eq!(slc_fp16.kv_bytes_per_layer, 32 << 20);

    let gqa1_128k = estimate_kv_decode(
        DecodeShape::new(1, 8, 8, 128, 131_072),
        KvPrecision::Fp16,
        hw,
    )
    .expect("valid test input");
    let gqa4_128k = estimate_kv_decode(
        DecodeShape::new(1, 32, 8, 128, 131_072),
        KvPrecision::Fp16,
        hw,
    )
    .expect("valid test input");
    assert_eq!(gqa1_128k.regime, DecodeRegime::MemoryBandwidth);
    assert_eq!(gqa4_128k.regime, DecodeRegime::MemoryBandwidth);
    assert!((gqa4_128k.estimated_per_layer_us - gqa1_128k.estimated_per_layer_us).abs() < 1e-9);

    let gqa8_128k = estimate_kv_decode(
        DecodeShape::new(1, 64, 8, 128, 131_072),
        KvPrecision::Fp16,
        hw,
    )
    .expect("valid test input");
    assert_eq!(gqa8_128k.regime, DecodeRegime::ScalarSoftmaxRidge);
    assert!(gqa8_128k.estimated_per_layer_us > gqa4_128k.estimated_per_layer_us * 1.25);

    let cmp1 = compare_kv_precision(DecodeShape::new(1, 8, 8, 128, 131_072), hw)
        .expect("valid test input");
    assert_eq!(cmp1.verdict, Int8Verdict::LatencyAndCapacityWin);
    assert!(cmp1.speedup_vs_fp16 > 1.7);

    let cmp4 = compare_kv_precision(DecodeShape::new(1, 32, 8, 128, 131_072), hw)
        .expect("valid test input");
    assert_eq!(cmp4.verdict, Int8Verdict::LatencyAndCapacityWin);
    assert!(cmp4.speedup_vs_fp16 > 1.15 && cmp4.speedup_vs_fp16 < 1.45);
    assert_eq!(cmp4.int8.regime, DecodeRegime::ScalarSoftmaxRidge);

    let cmp8 = compare_kv_precision(DecodeShape::new(1, 64, 8, 128, 131_072), hw)
        .expect("valid test input");
    assert_eq!(cmp8.verdict, Int8Verdict::CapacityWinOnly);
    assert!(cmp8.speedup_vs_fp16 < 1.0);
    assert_eq!(cmp8.fp16.regime, DecodeRegime::ScalarSoftmaxRidge);
    assert_eq!(cmp8.int8.regime, DecodeRegime::ScalarSoftmaxRidge);
}

#[test]
fn rejects_invalid_shapes_and_hardware() {
    let hw = DecodeHardware::apple_m5_pro_calibrated();
    assert_eq!(
        estimate_kv_decode(DecodeShape::new(0, 8, 8, 128, 1024), KvPrecision::Fp16, hw),
        Err(KvDecodeError::Zero("layers"))
    );
    assert_eq!(
        estimate_kv_decode(DecodeShape::new(1, 10, 8, 128, 1024), KvPrecision::Fp16, hw),
        Err(KvDecodeError::Grouping)
    );
    let mut bad = hw;
    bad.dram_bandwidth_gbps = -1.0;
    assert_eq!(
        estimate_kv_decode(DecodeShape::new(1, 8, 8, 128, 1024), KvPrecision::Fp16, bad),
        Err(KvDecodeError::InvalidHardware("dram_bandwidth_gbps"))
    );

    let attn_hw = AttentionHardware::apple_m5_pro_calibrated();
    assert_eq!(
        estimate_kv_attention(
            AttentionShape::new(0, 8, 8, 128, 1, 1024, false),
            KvPrecision::Fp16,
            KvLayout::Contiguous,
            AttentionKernel::ScalarSplitK,
            attn_hw,
        ),
        Err(KvDecodeError::Zero("layers"))
    );
    assert_eq!(
        estimate_kv_attention(
            AttentionShape::new(1, 8, 8, 128, 0, 1024, false),
            KvPrecision::Fp16,
            KvLayout::Contiguous,
            AttentionKernel::ScalarSplitK,
            attn_hw,
        ),
        Err(KvDecodeError::Zero("query_len"))
    );
}

#[test]
fn paged_kv_and_metal4_mpp_prefill_roofline_captures_cliff_crossover_and_prefill() {
    let hw = AttentionHardware::apple_m5_pro_calibrated();

    // 1. M=1 scalar Split-K paged fragmentation is tiny (+0.7-4.0% across B=64..4).
    let s32k = AttentionShape::new(1, 32, 8, 128, 1, 32_768, false);
    let contig = estimate_kv_attention(
        s32k,
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::ScalarSplitK,
        hw,
    )
    .expect("valid test input");
    let paged_b64 = estimate_kv_attention(
        s32k,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled { block_size: 64 },
        AttentionKernel::ScalarSplitK,
        hw,
    )
    .expect("valid test input");
    let paged_b16 = estimate_kv_attention(
        s32k,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled { block_size: 16 },
        AttentionKernel::ScalarSplitK,
        hw,
    )
    .expect("valid test input");
    let paged_b4 = estimate_kv_attention(
        s32k,
        KvPrecision::Fp16,
        KvLayout::PagedShuffled { block_size: 4 },
        AttentionKernel::ScalarSplitK,
        hw,
    )
    .expect("valid test input");
    assert!(paged_b64.estimated_per_layer_us > contig.estimated_per_layer_us);
    assert!(paged_b16.estimated_per_layer_us > paged_b64.estimated_per_layer_us);
    assert!(paged_b4.estimated_per_layer_us > paged_b16.estimated_per_layer_us);
    assert!(paged_b16.estimated_per_layer_us / contig.estimated_per_layer_us < 1.03);
    assert!(paged_b4.estimated_per_layer_us / contig.estimated_per_layer_us < 1.05);

    // 2. Zero-tgKV Metal 4 MPP beats scalar Split-K starting at M=1, makes M=4 nearly free,
    //    and scales to ~10x at M=64.
    let m1 = compare_decode_kernel(
        AttentionShape::new(1, 32, 8, 128, 1, 8_192, false),
        KvLayout::Contiguous,
        hw,
    )
    .expect("valid test input");
    assert!(m1.mpp_wins);
    assert!(m1.mpp_speedup_vs_scalar > 1.3 && m1.mpp_speedup_vs_scalar < 1.6);
    assert_eq!(m1.mpp.regime, AttentionRegime::MppDirectMemoryBandwidth);

    let m4 = compare_decode_kernel(
        AttentionShape::new(1, 32, 8, 128, 4, 8_192, false),
        KvLayout::Contiguous,
        hw,
    )
    .expect("valid test input");
    assert!(m4.mpp_wins);
    assert!(m4.mpp_speedup_vs_scalar > 2.5);
    assert!(m4.mpp.estimated_per_layer_us / m1.mpp.estimated_per_layer_us < 1.05);

    let m64 = compare_decode_kernel(
        AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
        KvLayout::Contiguous,
        hw,
    )
    .expect("valid test input");
    assert!(m64.mpp_wins);
    assert!(m64.mpp_speedup_vs_scalar > 9.0);
    assert_eq!(m64.mpp.regime, AttentionRegime::MppDirectComputeRidge);

    // 3. Paged MPP tgKV staging cliff whenever block_size < BN=64 vs zero-copy at B==64.
    assert_eq!(
        classify_paged_mpp_block_size(16, hw).expect("valid test input"),
        PagedMppAccessPath::TgKvStagedCliff
    );
    assert_eq!(
        classify_paged_mpp_block_size(64, hw).expect("valid test input"),
        PagedMppAccessPath::ZeroCopyBlockSlice
    );
    let cliff =
        compare_paged_mpp_cliff(AttentionShape::new(1, 32, 8, 128, 64, 8_192, false), 16, hw)
            .expect("valid test input");
    assert!(cliff.cliff_triggered);
    assert_eq!(cliff.candidate.regime, AttentionRegime::MppTgKvStagingCliff);
    assert_eq!(
        cliff.zero_copy.access_path,
        PagedMppAccessPath::ZeroCopyBlockSlice
    );
    assert!(cliff.zero_copy_speedup > 5.0);

    // 4. Fused BM=32 prefill beats materialized 3-pass O(S^2), BM=64, and linear layout.
    let prefill_full =
        compare_prefill_variants(AttentionShape::new(1, 32, 8, 128, 2_048, 2_048, false), hw)
            .expect("valid test input");
    assert!(prefill_full.bm32_speedup_vs_materialized > 2.2);
    assert!(prefill_full.bm32_speedup_vs_bm64 > 1.1);
    assert!(prefill_full.bm32_speedup_vs_linear > 2.2);
    assert_eq!(
        prefill_full.materialized_3pass.regime,
        AttentionRegime::MaterializedScoreBandwidth
    );

    // 5. Fail-closed on unsupported INT8 + MPP and invalid block_size == 0.
    assert_eq!(
        estimate_kv_attention(
            s32k,
            KvPrecision::Int8PerHeadToken,
            KvLayout::Contiguous,
            AttentionKernel::mpp_flash2_default(),
            hw,
        ),
        Err(KvDecodeError::UnsupportedCombination(
            "mpp_kernels_require_fp16_kv"
        ))
    );
    assert_eq!(
        classify_paged_mpp_block_size(0, hw),
        Err(KvDecodeError::Zero("block_size"))
    );

    // 6. Batch sweep matches per-query estimation bit-for-bit.
    let queries = [
        AttentionQuery::new(
            s32k,
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 16 },
            AttentionKernel::ScalarSplitK,
        ),
        AttentionQuery::new(
            AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 16 },
            AttentionKernel::mpp_flash2_default(),
        ),
        AttentionQuery::new(
            AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
            KvPrecision::Fp16,
            KvLayout::PagedShuffled { block_size: 64 },
            AttentionKernel::mpp_flash2_default(),
        ),
        AttentionQuery::new(
            AttentionShape::new(1, 32, 8, 128, 2_048, 2_048, true),
            KvPrecision::Fp16,
            KvLayout::Contiguous,
            AttentionKernel::MppMaterialized3Pass,
        ),
    ];
    let mut sweep = Vec::new();
    evaluate_attention_sweep(&queries, hw, &mut sweep).expect("valid test input");
    assert_eq!(sweep.len(), queries.len());
    for (q, est) in queries.iter().zip(sweep.iter()) {
        let single = estimate_kv_attention(q.shape, q.precision, q.layout, q.kernel, hw)
            .expect("valid test input");
        assert_eq!(est, &single);
    }

    // 7. Edge cases: B=96 non-multiple triggers cliff, B=128 multiple stays zero-copy,
    //    ForceTgKvStaging overrides B=64 to cliff, and from_decode matches estimate_kv_decode.
    assert_eq!(
        classify_paged_mpp_block_size(96, hw).expect("valid test input"),
        PagedMppAccessPath::TgKvStagedCliff
    );
    assert_eq!(
        classify_paged_mpp_block_size(128, hw).expect("valid test input"),
        PagedMppAccessPath::ZeroCopyBlockSlice
    );
    let forced = estimate_kv_attention(
        AttentionShape::new(1, 32, 8, 128, 64, 8_192, false),
        KvPrecision::Fp16,
        KvLayout::PagedShuffled { block_size: 64 },
        AttentionKernel::MppFlash2 {
            block_m: MppBlockM::Bm32,
            paging: MppPagingMode::ForceTgKvStaging,
        },
        hw,
    )
    .expect("valid test input");
    assert!(forced.hits_tgkv_staging_cliff());
    assert_eq!(forced.regime, AttentionRegime::MppTgKvStagingCliff);

    let dec_shape = DecodeShape::new(32, 32, 8, 128, 32_768);
    let legacy =
        estimate_kv_decode(dec_shape, KvPrecision::Fp16, hw.decode).expect("valid test input");
    let unified = estimate_kv_attention(
        AttentionShape::from_decode(dec_shape),
        KvPrecision::Fp16,
        KvLayout::Contiguous,
        AttentionKernel::ScalarSplitK,
        hw,
    )
    .expect("valid test input");
    assert_eq!(legacy.estimated_total_us, unified.estimated_total_us);
    assert_eq!(
        legacy.estimated_per_layer_us,
        unified.estimated_per_layer_us
    );
    assert_eq!(
        legacy.effective_bandwidth_gbps,
        unified.effective_bandwidth_gbps
    );
}

#[test]
fn hybrid_kv_sizing_splits_full_attention_and_recurrent_state_with_amdahl_bounds() {
    // Qwen3.5/3.6/3.8-style 40-layer hybrid: 10 full-attention + 30 linear/GDN layers.
    // 4 KV heads x 128 head_dim => 2 * 4 * 128 * 2 B = 2048 B/tok/full-layer = 20,480 B/tok.
    // At S = 8,192 tokens: full-attention FP16 KV = 160 MiB (167,772,160 B).
    // 30 linear layers x 8 MiB fixed recurrent state/layer = 240 MiB (251,658,240 B).
    // Compressible share = 160 / (160 + 240) = 0.40 exactly.
    let recurrent_per_layer = 8 << 20;
    let hybrid = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, recurrent_per_layer);
    let dense = HybridLayerSplit::dense(40, 32, 4, 128);

    assert!(hybrid.is_hybrid());
    assert!(!dense.is_hybrid());
    assert_eq!(hybrid.total_layers().expect("valid test input"), 40);
    assert!(
        (hybrid
            .full_attention_layer_ratio()
            .expect("valid test input")
            - 0.25)
            .abs()
            < 1e-12
    );
    assert!((hybrid.linear_layer_ratio().expect("valid test input") - 0.75).abs() < 1e-12);

    // Compare sub-4-bit 3-bit KV quantization on hybrid vs dense:
    // Dense full-attention savings = 1 - (28*2)/(128*2) = 1 - 56/256 = 78.125%.
    // Hybrid net savings = 78.125% * 0.40 = 31.25% (~31% hybrid vs ~78% dense).
    let dense_3bit = compare_hybrid_kv_quantization(dense, 8_192, 1, KvQuantFormat::Sub4Bit3BitG64)
        .expect("valid test input");
    let hybrid_3bit =
        compare_hybrid_kv_quantization(hybrid, 8_192, 1, KvQuantFormat::Sub4Bit3BitG64)
            .expect("valid test input");

    assert_eq!(dense_3bit.fp16.recurrent_state_bytes_total, 0);
    assert_eq!(dense_3bit.naive_dense_overstatement_bytes, 0);
    assert!((dense_3bit.theoretical_compression_ceiling_fraction - 1.0).abs() < 1e-12);
    assert!((dense_3bit.full_attention_kv_savings_fraction - 0.78125).abs() < 1e-12);
    assert!((dense_3bit.net_total_savings_fraction - 0.78125).abs() < 1e-12);

    assert_eq!(hybrid_3bit.fp16.full_attention_kv_bytes_total, 160 << 20);
    assert_eq!(hybrid_3bit.fp16.recurrent_state_bytes_total, 240 << 20);
    assert_eq!(hybrid_3bit.quantized.recurrent_state_bytes_total, 240 << 20);
    assert_eq!(hybrid_3bit.fp16.total_state_bytes_total, 400 << 20);
    assert_eq!(
        hybrid_3bit.quantized.full_attention_kv_bytes_total,
        35 << 20
    );
    assert_eq!(hybrid_3bit.quantized.total_state_bytes_total, 275 << 20);
    assert_eq!(hybrid_3bit.saved_bytes_total, 125 << 20);
    assert!((hybrid_3bit.theoretical_compression_ceiling_fraction - 0.40).abs() < 1e-12);
    assert!((hybrid_3bit.full_attention_kv_savings_fraction - 0.78125).abs() < 1e-12);
    assert!((hybrid_3bit.net_total_savings_fraction - 0.3125).abs() < 1e-12);
    assert!(
        hybrid_3bit.net_total_savings_fraction
            < hybrid_3bit.theoretical_compression_ceiling_fraction
    );
    // Naive dense formula falsely claims 78.125% of 240 MiB = 187.5 MiB extra savings.
    assert_eq!(hybrid_3bit.naive_dense_overstatement_bytes, 196_608_000);
    assert!((hybrid_3bit.naive_dense_overstatement_fraction - 0.46875).abs() < 1e-12);

    // Verify exact Amdahl law identity across all 8 KV quantization formats and multi-sequence.
    for format in KvQuantFormat::ALL {
        let r1 =
            compare_hybrid_kv_quantization(hybrid, 32_768, 1, format).expect("valid test input");
        let r4 =
            compare_hybrid_kv_quantization(hybrid, 32_768, 4, format).expect("valid test input");
        assert_eq!(
            r1.quantized.recurrent_state_bytes_total,
            r1.fp16.recurrent_state_bytes_total
        );
        assert_eq!(r4.saved_bytes_total, r1.saved_bytes_total * 4);
        let amdahl =
            r1.full_attention_kv_savings_fraction * r1.theoretical_compression_ceiling_fraction;
        assert!((r1.net_total_savings_fraction - amdahl).abs() < 1e-12);
        assert!(
            r1.net_total_savings_fraction <= r1.theoretical_compression_ceiling_fraction + 1e-12
        );
    }

    // Compressible share grows monotonically with sequence length because recurrent state is O(1).
    let short_ctx =
        estimate_hybrid_kv_sizing(hybrid, 2_048, 1, KvQuantFormat::Fp16).expect("valid test input");
    let long_ctx = estimate_hybrid_kv_sizing(hybrid, 65_536, 1, KvQuantFormat::Fp16)
        .expect("valid test input");
    assert_eq!(
        short_ctx.recurrent_state_bytes_total,
        long_ctx.recurrent_state_bytes_total
    );
    assert!(long_ctx.compressible_share > short_ctx.compressible_share);

    // Pure linear/SSM model (0 full layers): KV quantization saves 0 bytes.
    let pure_linear = HybridLayerSplit::hybrid(0, 32, 0, 0, 0, 1 << 20);
    let linear_q4 = compare_hybrid_kv_quantization(pure_linear, 16_384, 1, KvQuantFormat::Q4_0)
        .expect("valid test input");
    assert_eq!(linear_q4.saved_bytes_total, 0);
    assert_eq!(linear_q4.full_attention_kv_savings_fraction, 0.0);
    assert_eq!(linear_q4.net_total_savings_fraction, 0.0);
    assert_eq!(linear_q4.theoretical_compression_ceiling_fraction, 0.0);
}

#[test]
fn hybrid_kv_decode_matches_dense_zero_drift_and_rejects_invalid_splits() {
    let hw = DecodeHardware::apple_m5_pro_calibrated();

    // Dense hybrid split (0 linear layers) must have 0.000 us and 0-byte drift vs estimate_kv_decode.
    let dense = HybridLayerSplit::dense(32, 32, 8, 128);
    let dense_shape = DecodeShape::new(32, 32, 8, 128, 32_768);
    for prec in [KvPrecision::Fp16, KvPrecision::Int8PerHeadToken] {
        let baseline = estimate_kv_decode(dense_shape, prec, hw).expect("valid test input");
        let via_hybrid =
            estimate_hybrid_kv_decode(dense, 32_768, prec, hw).expect("valid test input");
        assert_eq!(via_hybrid.full_attention, Some(baseline));
        assert_eq!(via_hybrid.full_attention_kv_bytes, baseline.total_kv_bytes);
        assert_eq!(via_hybrid.recurrent_state_bytes, 0);
        assert_eq!(via_hybrid.total_state_bytes, baseline.total_kv_bytes);
        assert_eq!(via_hybrid.linear_total_us, 0.0);
        assert_eq!(via_hybrid.estimated_total_us, baseline.estimated_total_us);
    }

    // Hybrid 10 full + 30 linear decode: INT8 reduces full-attention KV bytes (~0.5078x)
    // while leaving recurrent state bytes and linear step latency strictly unchanged.
    let hybrid = HybridLayerSplit::hybrid(10, 30, 32, 4, 128, 4 << 20);
    let cmp = compare_hybrid_kv_precision(hybrid, 65_536, hw).expect("valid test input");
    assert_eq!(cmp.fp16.recurrent_state_bytes, 120 << 20);
    assert_eq!(cmp.int8.recurrent_state_bytes, 120 << 20);
    assert_eq!(cmp.fp16.linear_total_us, cmp.int8.linear_total_us);
    assert!(cmp.fp16.linear_total_us > 0.0);
    assert!(cmp.full_attention_kv_bytes_ratio < 0.52);
    assert!(cmp.net_state_bytes_ratio > cmp.full_attention_kv_bytes_ratio);
    assert!(cmp.net_state_bytes_ratio < 1.0);

    // Negative controls: fail closed on invalid layer splits, misaligned head_dim, zero inputs.
    assert_eq!(
        estimate_hybrid_kv_sizing(
            HybridLayerSplit::hybrid(0, 0, 32, 8, 128, 0),
            1024,
            1,
            KvQuantFormat::Fp16
        ),
        Err(KvDecodeError::Zero("total_layers"))
    );
    assert_eq!(
        estimate_hybrid_kv_sizing(
            HybridLayerSplit::hybrid(10, 30, 32, 4, 128, 0),
            1024,
            1,
            KvQuantFormat::Fp16
        ),
        Err(KvDecodeError::Zero("recurrent_state_bytes_per_layer"))
    );
    assert_eq!(
        estimate_hybrid_kv_sizing(
            HybridLayerSplit::hybrid(32, 0, 32, 8, 128, 1024),
            1024,
            1,
            KvQuantFormat::Fp16
        ),
        Err(KvDecodeError::UnsupportedCombination(
            "recurrent_state_without_linear_layers"
        ))
    );
    assert_eq!(
        estimate_hybrid_kv_sizing(
            HybridLayerSplit::dense(32, 32, 8, 96),
            1024,
            1,
            KvQuantFormat::MlxQ4G64
        ),
        Err(KvDecodeError::UnsupportedCombination(
            "head_dim_not_aligned_to_g64"
        ))
    );
    assert_eq!(
        estimate_hybrid_kv_sizing(dense, 0, 1, KvQuantFormat::Fp16),
        Err(KvDecodeError::Zero("seq_len"))
    );
    assert_eq!(
        estimate_hybrid_kv_sizing(dense, 1024, 0, KvQuantFormat::Fp16),
        Err(KvDecodeError::Zero("sequences"))
    );
}

#[test]
fn swa_window_patterns_tile_and_force_final_full_context_layer() {
    let sssl_12 = WindowPattern::tiled(12, "SSSL", 1_024).expect("valid pattern");
    assert_eq!(sssl_12.expanded_pattern(), "SSSLSSSLSSSL");
    assert_eq!(sssl_12.short_window_layers(), 9);
    assert_eq!(sssl_12.full_context_layers(), 3);
    assert_eq!(sssl_12.window_size(), Some(1_024));
    assert!(sssl_12.final_layer_is_full());
    assert!(!sssl_12.is_dense());

    // Non-multiple layer count still forces the final layer to `L`.
    let sssl_10 = WindowPattern::tiled(10, "sssl", 512).expect("valid pattern");
    assert_eq!(sssl_10.pattern_code(), "SSSL");
    assert_eq!(sssl_10.expanded_pattern(), "SSSLSSSLSL");
    assert_eq!(sssl_10.short_window_layers(), 7);
    assert_eq!(sssl_10.full_context_layers(), 3);
    assert!(sssl_10.final_layer_is_full());

    let sl_8 = WindowPattern::tiled(8, "SL", 2_048).expect("valid pattern");
    assert_eq!(sl_8.expanded_pattern(), "SLSLSLSL");
    assert_eq!(sl_8.short_window_layers(), 4);
    assert_eq!(sl_8.full_context_layers(), 4);

    let ssl_9 = WindowPattern::tiled(9, "SSL", 1_024).expect("valid pattern");
    assert_eq!(ssl_9.expanded_pattern(), "SSLSSLSSL");
    assert_eq!(ssl_9.short_window_layers(), 6);
    assert_eq!(ssl_9.full_context_layers(), 3);

    // Dense L-only pattern ignores window_size and reports is_dense() == true.
    let dense_32 = WindowPattern::tiled(32, "L", 0).expect("dense L pattern");
    assert!(dense_32.is_dense());
    assert_eq!(dense_32.window_size(), None);
    assert_eq!(dense_32.short_window_layers(), 0);
    assert_eq!(dense_32.full_context_layers(), 32);
    assert_eq!(dense_32, WindowPattern::dense(32).expect("dense"));

    // Single-layer S forced to L becomes dense.
    let single = WindowPattern::tiled(1, "S", 256).expect("single layer forced L");
    assert!(single.is_dense());
    assert_eq!(single.expanded_pattern(), "L");

    // Negative controls.
    assert_eq!(
        WindowPattern::tiled(0, "SSSL", 1_024),
        Err(KvDecodeError::Zero("layers"))
    );
    assert_eq!(
        WindowPattern::tiled(8, "", 1_024),
        Err(KvDecodeError::UnsupportedCombination(
            "empty_window_pattern"
        ))
    );
    assert_eq!(
        WindowPattern::tiled(8, "SSXL", 1_024),
        Err(KvDecodeError::UnsupportedCombination(
            "invalid_window_pattern_char"
        ))
    );
    assert_eq!(
        WindowPattern::tiled(8, "SSSL", 0),
        Err(KvDecodeError::Zero("window_size"))
    );
}

#[test]
fn swa_kv_read_bytes_separates_stored_from_active_and_matches_dense_zero_drift() {
    let hw_decode = DecodeHardware::apple_m5_pro_calibrated();
    // 32 layers, 32 Q heads, 8 KV heads, head_dim 128, FP16 -> 4096 B/layer/tok, 131072 B/tok stored.
    let dense_shape = SwaAttentionShape::new(
        WindowPattern::dense(32).expect("dense"),
        32,
        8,
        128,
        KvQuantFormat::Fp16,
        16_000_000_000,
        16_000_000_000,
    );
    for seq_len in [512, 4_096, 32_768] {
        let acct = estimate_swa_kv_accounting(&dense_shape, seq_len).expect("dense accounting");
        let baseline = estimate_kv_decode(
            DecodeShape::new(32, 32, 8, 128, seq_len),
            KvPrecision::Fp16,
            hw_decode,
        )
        .expect("baseline decode");
        assert_eq!(acct.kv_bytes_per_layer_per_token, 4_096);
        assert_eq!(acct.stored_kv_bytes_per_token, 131_072);
        assert_eq!(acct.kv_read_bytes, baseline.total_kv_bytes);
        assert_eq!(acct.dense_kv_read_bytes, baseline.total_kv_bytes);
        assert_eq!(acct.kv_read_saved_bytes, 0);
        assert!((acct.kv_read_reduction_ratio - 1.0).abs() < 1e-12);
    }

    // SSSL (24 S + 8 L) with window = 1024:
    let sssl_shape = SwaAttentionShape::new(
        WindowPattern::tiled(32, "SSSL", 1_024).expect("SSSL"),
        32,
        8,
        128,
        KvQuantFormat::Fp16,
        16_000_000_000,
        16_000_000_000,
    );
    // Below window (ctx = 512 <= 1024): active reads equal dense reads.
    let below = estimate_swa_kv_accounting(&sssl_shape, 512).expect("below window");
    assert_eq!(below.stored_kv_bytes_per_token, 131_072);
    assert_eq!(below.kv_read_bytes, below.dense_kv_read_bytes);
    assert_eq!(below.kv_read_saved_bytes, 0);

    // Beyond window (ctx = 16384 = 16 * 1024):
    // 8 full layers read 16384 tokens, 24 short layers cap at 1024 tokens.
    // Expected active tokens across layers = 8*16384 + 24*1024 = 131072 + 24576 = 155648.
    // Active KV read bytes = 155648 * 4096 = 637_534_208 B (vs dense 2_147_483_648 B = 0.296875x).
    let beyond = estimate_swa_kv_accounting(&sssl_shape, 16_384).expect("beyond window");
    assert_eq!(beyond.stored_kv_bytes_per_token, 131_072);
    assert_eq!(beyond.full_context_kv_bytes_per_token, 32_768);
    assert_eq!(beyond.short_window_kv_bytes_per_token, 98_304);
    assert_eq!(beyond.kv_read_bytes, 637_534_208);
    assert_eq!(beyond.dense_kv_read_bytes, 2_147_483_648);
    assert_eq!(beyond.kv_read_saved_bytes, 1_509_949_440);
    assert!((beyond.kv_read_reduction_ratio - (155_648.0 / 524_288.0)).abs() < 1e-12);
    assert!(beyond.effective_kv_bytes_per_token < beyond.stored_kv_bytes_per_token as f64);
}

#[test]
fn swa_piecewise_prefill_flops_and_dual_mbu_mfu_batch_crossover() {
    // 12-layer SSSL model with window=1024, 16 Q heads, 4 KV heads, head_dim=128.
    let sssl = SwaAttentionShape::new(
        WindowPattern::tiled(12, "SSSL", 1_024).expect("SSSL"),
        16,
        4,
        128,
        KvQuantFormat::Fp16,
        2_000_000_000, // 2 GB weights (e.g. 1B FP16 or 4B 4-bit)
        8_000_000_000, // 8 GFLOP/tok non-attention (4B active params)
    );

    // Piecewise prefill knot check:
    // At N = 1024 (== window): SWA == dense (0 savings).
    let at_knot = estimate_swa_prefill_flops(&sssl, 1_024).expect("at knot");
    assert_eq!(at_knot.full_layer_attended_pairs, 1_024 * 1_025 / 2);
    assert_eq!(at_knot.swa_attention_flops, at_knot.dense_attention_flops);
    assert_eq!(at_knot.attention_flops_saved, 0);

    // At N = 4096 (> window = 1024):
    // Full layer pairs = 4096 * 4097 / 2 = 8_390_656
    // Short layer pairs = 1024 * 1025 / 2 + (4096 - 1024) * 1024 = 524_800 + 3_145_728 = 3_670_528
    // 3 full + 9 short => total pairs = 3 * 8_390_656 + 9 * 3_670_528 = 25_171_968 + 33_034_752 = 58_206_720
    let above = estimate_swa_prefill_flops(&sssl, 4_096).expect("above window");
    assert_eq!(above.full_layer_attended_pairs, 8_390_656);
    assert_eq!(above.total_attended_pairs_per_head, 58_206_720);
    assert_eq!(above.dense_attended_pairs_per_head, 12 * 8_390_656);
    assert_eq!(above.swa_attention_flops, 4 * 16 * 128 * 58_206_720);
    assert!(above.attention_flops_savings_fraction > 0.42);

    // Dual MBU%/MFU% batch sweep on Apple M5 Pro (245 GB/s, 16 TFLOP/s, ridge ~65.31 FLOP/B).
    let hw = RooflineHardware::apple_m5_pro_calibrated();
    let report =
        evaluate_swa_batch_sweep(&sssl, 8_192, &[1, 4, 16, 32, 64, 128], hw).expect("sweep");
    assert_eq!(report.points.len(), 6);
    assert_eq!(
        report.points[0].regime,
        RooflineRegime::MemoryBandwidthBound
    );
    assert!((report.points[0].mbu_pct - 100.0).abs() < 1e-9);
    assert!(report.points[0].mfu_pct < 15.0);

    let crossover = report
        .crossover_batch
        .expect("SWA at 8K context must cross into compute-bound regime");
    assert_eq!(crossover, 35);
    assert_eq!(report.first_compute_bound_batch_in_sweep, Some(64));
    let last = report.points.last().expect("non-empty sweep");
    assert_eq!(last.regime, RooflineRegime::ComputeBound);
    assert!((last.mfu_pct - 100.0).abs() < 1e-9);
    assert!(last.mbu_pct < 100.0);
    assert_eq!(report.prefill.regime, RooflineRegime::ComputeBound);
    assert!((report.prefill.mfu_pct - 100.0).abs() < 1e-9);

    // Single-line JSON footer and summary contain zero embedded newlines.
    let model = poet_fit::ModelId::parse(&"a".repeat(64)).expect("valid model id");
    let ctx = SwaRecordContext::new(
        model,
        "poet-fit-calc",
        "0.1.0",
        "apple-m5-pro",
        1_735_800_000_000,
    );
    let footer = report
        .decode_record_json_footer(1, &ctx)
        .expect("valid footer");
    assert!(!footer.contains('\n'));
    assert!(footer.starts_with("{\"model\":\"aaaa"));
    assert!(footer.contains("\"fact\":\"generation_tokens_per_second\""));
    let summary = report.summary_json_line();
    assert!(!summary.contains('\n'));
    assert!(summary.contains("\"pattern\":\"SSSL\""));
}
