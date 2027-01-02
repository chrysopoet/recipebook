//! Consumer-facing contract tests for sliding-window attention (SWA) KV-read accounting,
//! piecewise prefill FLOPs, dual MBU%/MFU% batch-sweep rooflines, and single-line `poet-fit record`
//! JSON footers.

use poet_fit::{CacheType, ModelId};
use poet_fit_calc::kv_decode::{
    estimate_kv_decode, estimate_swa_kv_accounting, estimate_swa_prefill_flops,
    evaluate_swa_batch_sweep, measure_roofline_utilization, DecodeHardware, DecodeShape,
    KvDecodeError, KvPrecision, KvQuantFormat, RooflineHardware, RooflineRegime, SwaAttentionShape,
    SwaRecordContext, WindowPattern,
};

#[test]
fn dense_l_only_matches_decode_and_hybrid_with_zero_byte_drift() {
    let hw = DecodeHardware::apple_m5_pro_calibrated();
    let dense = SwaAttentionShape::new(
        WindowPattern::dense(36).expect("dense pattern"),
        32,
        8,
        128,
        KvQuantFormat::Fp16,
        16_000_000_000,
        16_000_000_000,
    );

    for ctx in [256, 4_096, 65_536] {
        let acct = estimate_swa_kv_accounting(&dense, ctx).expect("accounting");
        let base = estimate_kv_decode(DecodeShape::new(36, 32, 8, 128, ctx), KvPrecision::Fp16, hw)
            .expect("decode baseline");
        assert_eq!(acct.kv_read_bytes, base.total_kv_bytes);
        assert_eq!(acct.dense_kv_read_bytes, base.total_kv_bytes);
        assert_eq!(acct.kv_read_saved_bytes, 0);
        assert!((acct.kv_read_reduction_ratio - 1.0).abs() < 1e-12);
    }
}

#[test]
fn sssl_sl_ssl_patterns_cap_active_reads_and_preserve_mbu_mfu_crossover_at_long_context() {
    let hw = RooflineHardware::apple_m5_pro_calibrated();
    let make = |pat: &str| {
        SwaAttentionShape::new(
            WindowPattern::tiled(32, pat, 1_024).expect("pattern"),
            32,
            8,
            128,
            KvQuantFormat::Fp16,
            4_000_000_000,  // 4 GB weights (e.g. 8B 4-bit)
            16_000_000_000, // 16 GFLOP/tok non-attention
        )
    };

    let dense_shape = make("L");
    let sl_shape = make("SL");
    let ssl_shape = make("SSL");
    let sssl_shape = make("SSSL");

    // At 32K context (32x window=1024), active KV read ratio scales strictly with full-layer share:
    // SSSL (8/32 L) < SSL (11/32 L incl. final L) < SL (16/32 L) < L (32/32 L).
    let r_sssl = evaluate_swa_batch_sweep(&sssl_shape, 32_768, &[1, 8, 32, 64, 128], hw)
        .expect("SSSL sweep");
    let r_ssl =
        evaluate_swa_batch_sweep(&ssl_shape, 32_768, &[1, 8, 32, 64, 128], hw).expect("SSL sweep");
    let r_sl =
        evaluate_swa_batch_sweep(&sl_shape, 32_768, &[1, 8, 32, 64, 128], hw).expect("SL sweep");
    let r_dense = evaluate_swa_batch_sweep(&dense_shape, 32_768, &[1, 8, 32, 64, 128], hw)
        .expect("dense sweep");

    assert!(r_sssl.accounting.kv_read_bytes < r_ssl.accounting.kv_read_bytes);
    assert!(r_ssl.accounting.kv_read_bytes < r_sl.accounting.kv_read_bytes);
    assert!(r_sl.accounting.kv_read_bytes < r_dense.accounting.kv_read_bytes);
    // Stored per-token KV allocation is identical across all four patterns before ring capping.
    assert_eq!(
        r_sssl.accounting.stored_kv_bytes_per_token,
        r_dense.accounting.stored_kv_bytes_per_token
    );

    // At 32K context with FP16 KV (4.29 GB/seq dense vs 1.17 GB/seq SSSL), dense stays permanently
    // memory-bandwidth bound across all batch sizes on M5 Pro, whereas SSSL is closer to compute
    // and achieves higher batch throughput at B=128.
    let sssl_b128 = r_sssl.points.last().expect("b128");
    let dense_b128 = r_dense.points.last().expect("b128");
    assert!(sssl_b128.tokens_per_sec > dense_b128.tokens_per_sec * 3.0);

    // At 8K context with Q4_0 KV, SSSL crosses into compute-bound at a much lower batch size than
    // dense or even when dense cannot cross at all.
    let q4_sssl = SwaAttentionShape::new(
        WindowPattern::tiled(32, "SSSL", 1_024).expect("SSSL"),
        32,
        8,
        128,
        KvQuantFormat::Q4_0,
        4_000_000_000,
        16_000_000_000,
    );
    let q4_dense = SwaAttentionShape::new(
        WindowPattern::dense(32).expect("dense"),
        32,
        8,
        128,
        KvQuantFormat::Q4_0,
        4_000_000_000,
        16_000_000_000,
    );
    let sweep_q4_sssl =
        evaluate_swa_batch_sweep(&q4_sssl, 8_192, &[1, 4, 16, 32, 64], hw).expect("q4 sssl");
    let sweep_q4_dense =
        evaluate_swa_batch_sweep(&q4_dense, 8_192, &[1, 4, 16, 32, 64], hw).expect("q4 dense");
    let x_sssl = sweep_q4_sssl.crossover_batch.expect("sssl crosses");
    let x_dense = sweep_q4_dense.crossover_batch.expect("dense crosses");
    assert!(x_sssl < x_dense);
    assert_eq!(
        sweep_q4_sssl.points[0].regime,
        RooflineRegime::MemoryBandwidthBound
    );
    assert_eq!(
        sweep_q4_sssl.points.last().expect("b64").regime,
        RooflineRegime::ComputeBound
    );
}

#[test]
fn empirical_utilization_and_record_footer_reject_invalid_inputs() {
    let hw = RooflineHardware::apple_m5_pro_calibrated();
    // 245 MB in 1000 us -> 100% MBU; 8 GFLOP in 1000 us -> 50% MFU on 16 TFLOP/s.
    let obs = measure_roofline_utilization(1, 245_000_000, 8_000_000_000, 1_000.0, hw)
        .expect("empirical utilization");
    assert!((obs.mbu_pct - 100.0).abs() < 1e-9);
    assert!((obs.mfu_pct - 50.0).abs() < 1e-9);
    assert!((obs.tokens_per_sec - 1_000.0).abs() < 1e-9);

    // Piecewise prefill rejects zero tokens.
    let shape = SwaAttentionShape::new(
        WindowPattern::tiled(12, "SSSL", 1_024).expect("SSSL"),
        16,
        4,
        128,
        KvQuantFormat::Sub4Bit3BitG64,
        2_000_000_000,
        8_000_000_000,
    );
    assert_eq!(
        estimate_swa_prefill_flops(&shape, 0),
        Err(KvDecodeError::Zero("prefill_tokens"))
    );

    // Sub-4-bit format requires explicit CacheType override to emit a poet-fit record footer.
    let report = evaluate_swa_batch_sweep(&shape, 4_096, &[1, 16], hw).expect("sweep");
    let model = ModelId::parse(&"b".repeat(64)).expect("model id");
    let ctx = SwaRecordContext::new(model, "poet-fit-calc", "0.1.0", "m5-pro", 1_735_800_000_000);
    assert_eq!(
        report.decode_record_json_footer(1, &ctx),
        Err(KvDecodeError::UnsupportedCombination(
            "kv_format_not_in_poet_fit_cache_type"
        ))
    );
    let rendered = report
        .render_with_record_footer(1, &ctx.with_cache_type_override(CacheType::Q4_0))
        .expect("rendered with override");
    let last_line = rendered.lines().last().expect("footer line");
    assert!(last_line.starts_with('{') && last_line.ends_with('}'));
    assert!(last_line.contains("\"cache_type\":\"q4_0\""));
    assert!(last_line.contains("\"context\":\"4096\""));
}
