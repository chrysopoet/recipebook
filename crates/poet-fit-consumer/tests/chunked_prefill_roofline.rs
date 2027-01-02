//! Consumer-crate calibration and directional verification for the Metal 4 chunked-prefill
//! and continuous-batching decode interference roofline (`poet_fit_calc::kv_decode`).
//!
//! Pins all 68 measured cell medians from Materith batch `20270101T183334-fdac`
//! (`materith/gpu/chunked-prefill-decode-interference-metal4@5702a19`, 204/204 interleaved runs
//! on Apple M5 Pro Metal 4).

use poet_fit_calc::kv_decode::{
    compare_chunked_attention_modes, compare_chunked_tile_spill,
    estimate_chunked_attention_layer_us, estimate_chunked_step, estimate_dual_queue_interference,
    estimate_serving_trace, estimate_slc_eviction, evaluate_chunked_pareto_frontier,
    recommend_chunked_attention_mode, select_chunk_budget_for_sla, ChunkedAttentionConfig,
    ChunkedAttentionMode, ChunkedAttentionRecommendation, ChunkedHardware, ChunkedModelSpec,
    ChunkedSchedule, ChunkedStepConfig, DualQueueConfig, KvDecodeError, ServingTraceConfig,
};

fn rel_err_pct(pred: f64, meas: f64) -> f64 {
    ((pred - meas).abs() / meas) * 100.0
}

#[test]
fn geometry_q4_weight_bytes_match_materith_8b_and_32b() {
    let m8 = ChunkedModelSpec::llama3_8b();
    let m32 = ChunkedModelSpec::qwen25_32b();
    assert_eq!(m8.gqa_ratio().unwrap(), 4);
    assert_eq!(m32.gqa_ratio().unwrap(), 5);
    assert_eq!(m8.params_per_layer().unwrap(), 218_103_808);
    assert_eq!(m8.q4_weight_bytes_per_layer().unwrap(), 122_683_392);
    assert_eq!(m8.q4_weight_bytes_total().unwrap(), 3_925_868_544);
    assert_eq!(m32.params_per_layer().unwrap(), 487_587_840);
    assert_eq!(m32.q4_weight_bytes_per_layer().unwrap(), 274_268_160);
    assert_eq!(m32.q4_weight_bytes_total().unwrap(), 17_553_162_240);
    assert_eq!(m8.fp16_kv_bytes_per_token_per_layer().unwrap(), 4096);
    assert_eq!(m32.fp16_kv_bytes_per_token_per_layer().unwrap(), 4096);
}

#[test]
fn h1_all_26_mixed_step_cells_within_calibration_bounds() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();
    let m32 = ChunkedModelSpec::qwen25_32b();

    type H1Cell = (
        &'static str,
        ChunkedModelSpec,
        ChunkedSchedule,
        u64,
        u64,
        u64,
        u64,
        f64,
    );
    let cells: [H1Cell; 26] = [
        (
            "h1__32b_decode_solo_bd4",
            m32,
            ChunkedSchedule::DecodeSolo,
            4,
            0,
            4096,
            64,
            158.1444,
        ),
        (
            "h1__32b_fused_c128_aligned_bm64",
            m32,
            ChunkedSchedule::FusedPiggyback,
            4,
            124,
            4096,
            64,
            489.7658,
        ),
        (
            "h1__32b_fused_c64_aligned_bm64",
            m32,
            ChunkedSchedule::FusedPiggyback,
            4,
            60,
            4096,
            64,
            308.9187,
        ),
        (
            "h1__32b_fused_c64_unaligned_bm64",
            m32,
            ChunkedSchedule::FusedPiggyback,
            4,
            64,
            4096,
            64,
            485.2061,
        ),
        (
            "h1__32b_serial_c64",
            m32,
            ChunkedSchedule::SerialChunked,
            4,
            64,
            4096,
            64,
            458.1375,
        ),
        (
            "h1__8b_decode_solo_bd1",
            m8,
            ChunkedSchedule::DecodeSolo,
            1,
            0,
            4096,
            64,
            19.3709,
        ),
        (
            "h1__8b_decode_solo_bd4",
            m8,
            ChunkedSchedule::DecodeSolo,
            4,
            0,
            4096,
            64,
            37.8839,
        ),
        (
            "h1__8b_decode_solo_bd8",
            m8,
            ChunkedSchedule::DecodeSolo,
            8,
            0,
            4096,
            64,
            68.9345,
        ),
        (
            "h1__8b_fused_c128_aligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            124,
            4096,
            64,
            113.9914,
        ),
        (
            "h1__8b_fused_c128_unaligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            128,
            4096,
            64,
            152.9587,
        ),
        (
            "h1__8b_fused_c256_aligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            252,
            4096,
            64,
            217.4199,
        ),
        (
            "h1__8b_fused_c256_unaligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            256,
            4096,
            64,
            247.2252,
        ),
        (
            "h1__8b_fused_c32_aligned_bm32",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            28,
            4096,
            32,
            54.5573,
        ),
        (
            "h1__8b_fused_c32_unaligned_bm32",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            32,
            4096,
            32,
            73.7064,
        ),
        (
            "h1__8b_fused_c512_aligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            508,
            4096,
            64,
            405.1633,
        ),
        (
            "h1__8b_fused_c64_aligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            60,
            4096,
            64,
            73.8389,
        ),
        (
            "h1__8b_fused_c64_unaligned_bm64",
            m8,
            ChunkedSchedule::FusedPiggyback,
            4,
            64,
            4096,
            64,
            113.9678,
        ),
        (
            "h1__8b_prefill_solo_c128",
            m8,
            ChunkedSchedule::PrefillSolo,
            0,
            128,
            4096,
            64,
            104.8103,
        ),
        (
            "h1__8b_prefill_solo_c256",
            m8,
            ChunkedSchedule::PrefillSolo,
            0,
            256,
            4096,
            64,
            196.0811,
        ),
        (
            "h1__8b_prefill_solo_c32",
            m8,
            ChunkedSchedule::PrefillSolo,
            0,
            32,
            4096,
            32,
            45.0844,
        ),
        (
            "h1__8b_prefill_solo_c512",
            m8,
            ChunkedSchedule::PrefillSolo,
            0,
            512,
            4096,
            64,
            397.4565,
        ),
        (
            "h1__8b_prefill_solo_c64",
            m8,
            ChunkedSchedule::PrefillSolo,
            0,
            64,
            4096,
            64,
            63.9986,
        ),
        (
            "h1__8b_serial_c128",
            m8,
            ChunkedSchedule::SerialChunked,
            4,
            128,
            4096,
            64,
            142.3175,
        ),
        (
            "h1__8b_serial_c256",
            m8,
            ChunkedSchedule::SerialChunked,
            4,
            256,
            4096,
            64,
            233.5440,
        ),
        (
            "h1__8b_serial_c32",
            m8,
            ChunkedSchedule::SerialChunked,
            4,
            32,
            4096,
            32,
            82.4048,
        ),
        (
            "h1__8b_serial_c64",
            m8,
            ChunkedSchedule::SerialChunked,
            4,
            64,
            4096,
            64,
            101.7856,
        ),
    ];

    let mut err_sum = 0.0;
    let mut max_err = 0.0_f64;
    for (name, model, sched, bd, chunk, sd, bm, meas_ms) in cells {
        let est = estimate_chunked_step(
            ChunkedStepConfig::new(model, sched, bd, chunk, 0, sd, bm),
            &hw,
        )
        .unwrap();
        let err = rel_err_pct(est.wall_ms, meas_ms);
        assert!(
            err <= 8.0,
            "H1 cell {name}: pred={:.2} ms vs meas={:.2} ms (err={err:.2}%)",
            est.wall_ms,
            meas_ms
        );
        err_sum += err;
        max_err = max_err.max(err);
    }
    let mape = err_sum / (cells.len() as f64);
    assert!(mape <= 4.0, "H1 MAPE {mape:.2}% exceeded 4.0%");
    assert!(max_err <= 8.0, "H1 max error {max_err:.2}% exceeded 8.0%");

    // Tile-spill cliff directional checks on 8B (C=32/64/128) and 32B (C=64).
    let cmp_8b_64 = compare_chunked_tile_spill(m8, 4, 64, 0, 4096, 64, &hw).unwrap();
    assert_eq!(cmp_8b_64.aligned_chunk, 60);
    assert!(!cmp_8b_64.aligned_fused.has_tile_spill);
    assert!(cmp_8b_64.unaligned_fused.has_tile_spill);
    assert_eq!(cmp_8b_64.aligned_fused.linear_na_tiles, 1);
    assert_eq!(cmp_8b_64.unaligned_fused.linear_na_tiles, 2);
    assert!(cmp_8b_64.aligned_vs_unaligned_speedup > 1.50);
    assert!(cmp_8b_64.unaligned_vs_serial_ratio > 1.05);

    let cmp_32b_64 = compare_chunked_tile_spill(m32, 4, 64, 0, 4096, 64, &hw).unwrap();
    assert!(cmp_32b_64.aligned_vs_unaligned_speedup > 1.50);
    assert!(cmp_32b_64.unaligned_vs_serial_ratio > 1.05);

    let cmp_8b_32 = compare_chunked_tile_spill(m8, 4, 32, 0, 4096, 32, &hw).unwrap();
    assert!(cmp_8b_32.aligned_fused.wall_ms < cmp_8b_32.unaligned_fused.wall_ms);
    assert!(cmp_8b_32.unaligned_fused.wall_ms < cmp_8b_32.serial_chunked.wall_ms);

    let cmp_8b_128 = compare_chunked_tile_spill(m8, 4, 128, 0, 4096, 64, &hw).unwrap();
    assert!(cmp_8b_128.aligned_fused.wall_ms < cmp_8b_128.serial_chunked.wall_ms);
    assert!(cmp_8b_128.serial_chunked.wall_ms < cmp_8b_128.unaligned_fused.wall_ms);
}

#[test]
fn h2_all_14_attention_crossover_cells_within_calibration_bounds() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();

    let cells: [(&str, u64, u64, u64, u64, ChunkedAttentionMode, f64); 14] = [
        (
            "h2__c0_bd4_sd4k_split",
            4,
            0,
            0,
            4096,
            ChunkedAttentionMode::Split,
            309.7500,
        ),
        (
            "h2__c0_bd4_sd4k_unified",
            4,
            0,
            0,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            287.7190,
        ),
        (
            "h2__c252_sp0_bd4_sd4k_split",
            4,
            252,
            0,
            4096,
            ChunkedAttentionMode::Split,
            370.4110,
        ),
        (
            "h2__c252_sp0_bd4_sd4k_unified",
            4,
            252,
            0,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            457.1460,
        ),
        (
            "h2__c28_sp0_bd4_sd4k_split",
            4,
            28,
            0,
            4096,
            ChunkedAttentionMode::Split,
            311.3650,
        ),
        (
            "h2__c28_sp0_bd4_sd4k_unified",
            4,
            28,
            0,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            285.7500,
        ),
        (
            "h2__c56_sp0_bd8_sd8k_split",
            8,
            56,
            0,
            8192,
            ChunkedAttentionMode::Split,
            1274.6040,
        ),
        (
            "h2__c56_sp0_bd8_sd8k_unified",
            8,
            56,
            0,
            8192,
            ChunkedAttentionMode::UnifiedRagged,
            984.6770,
        ),
        (
            "h2__c60_sp0_bd4_sd4k_split",
            4,
            60,
            0,
            4096,
            ChunkedAttentionMode::Split,
            311.7550,
        ),
        (
            "h2__c60_sp0_bd4_sd4k_unified",
            4,
            60,
            0,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            290.0520,
        ),
        (
            "h2__c60_sp2k_bd4_sd4k_split",
            4,
            60,
            2048,
            4096,
            ChunkedAttentionMode::Split,
            474.3800,
        ),
        (
            "h2__c60_sp2k_bd4_sd4k_unified",
            4,
            60,
            2048,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            527.2660,
        ),
        (
            "h2__c63_sp0_bd1_sd4k_split",
            1,
            63,
            0,
            4096,
            ChunkedAttentionMode::Split,
            131.1090,
        ),
        (
            "h2__c63_sp0_bd1_sd4k_unified",
            1,
            63,
            0,
            4096,
            ChunkedAttentionMode::UnifiedRagged,
            213.5830,
        ),
    ];

    let mut err_sum = 0.0;
    for (name, bd, c, sp0, sd, mode, meas_us) in cells {
        let pred_us = estimate_chunked_attention_layer_us(
            ChunkedAttentionConfig {
                model: m8,
                decode_batch: bd,
                prefill_chunk: c,
                prefill_prefix: sp0,
                decode_context: sd,
                mode,
                decode_split_k: 4,
            },
            &hw,
        )
        .unwrap();
        let err = rel_err_pct(pred_us, meas_us);
        assert!(
            err <= 5.0,
            "H2 cell {name}: pred={pred_us:.2} us vs meas={meas_us:.2} us (err={err:.2}%)"
        );
        err_sum += err;
    }
    let mape = err_sum / (cells.len() as f64);
    assert!(mape <= 2.5, "H2 MAPE {mape:.2}% exceeded 2.5%");

    // Verify crossover winners across all 7 split-vs-unified pairs.
    let pairs: [(u64, u64, u64, u64, ChunkedAttentionRecommendation); 7] = [
        (
            4,
            0,
            0,
            4096,
            ChunkedAttentionRecommendation::PreferUnifiedRagged,
        ),
        (
            4,
            28,
            0,
            4096,
            ChunkedAttentionRecommendation::PreferUnifiedRagged,
        ),
        (
            4,
            60,
            0,
            4096,
            ChunkedAttentionRecommendation::PreferUnifiedRagged,
        ),
        (
            8,
            56,
            0,
            8192,
            ChunkedAttentionRecommendation::PreferUnifiedRagged,
        ),
        (1, 63, 0, 4096, ChunkedAttentionRecommendation::PreferSplit),
        (4, 252, 0, 4096, ChunkedAttentionRecommendation::PreferSplit),
        (
            4,
            60,
            2048,
            4096,
            ChunkedAttentionRecommendation::PreferSplit,
        ),
    ];
    for (bd, c, sp0, sd, expected) in pairs {
        let cmp = compare_chunked_attention_modes(m8, bd, c, sp0, sd, 4, &hw).unwrap();
        assert_eq!(cmp.recommendation, expected);
        assert_eq!(recommend_chunked_attention_mode(bd, c, sp0), expected);
    }
}

#[test]
fn h3_all_9_dual_queue_cells_within_calibration_bounds() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();

    type H3Cell = (&'static str, u64, u64, u64, u64, f64, f64, f64);
    let cells: [H3Cell; 9] = [
        (
            "h3__dq_c256_cb4_p0",
            4,
            4096,
            256,
            4,
            0.0,
            349.0506,
            372.0252,
        ),
        ("h3__dq_c32_cb4_p0", 4, 4096, 32, 4, 0.0, 96.0210, 105.0546),
        (
            "h3__dq_c64_cb16_p0",
            4,
            4096,
            64,
            16,
            0.0,
            122.3775,
            133.6755,
        ),
        ("h3__dq_c64_cb1_p0", 4, 4096, 64, 1, 0.0, 103.1846, 105.0429),
        (
            "h3__dq_c64_cb32_p0",
            4,
            4096,
            64,
            32,
            0.0,
            123.1390,
            133.2212,
        ),
        ("h3__dq_c64_cb4_p0", 4, 4096, 64, 4, 0.0, 111.0415, 124.2055),
        (
            "h3__dq_c64_cb4_p10",
            4,
            4096,
            64,
            4,
            10.0,
            119.9137,
            134.0763,
        ),
        (
            "h3__dq_c64_cb4_p25",
            4,
            4096,
            64,
            4,
            25.0,
            71.2521,
            132.5048,
        ),
        ("h3__dq_c64_cb8_p0", 4, 4096, 64, 8, 0.0, 127.1654, 141.1186),
    ];

    let mut err_sum = 0.0;
    for (name, bd, sd, chunk, cb_layers, pace_ms, _meas_p50, meas_p99) in cells {
        let est = estimate_dual_queue_interference(
            DualQueueConfig {
                model: m8,
                decode_batch: bd,
                decode_context: sd,
                bg_prefill_chunk: chunk,
                cb_layers,
                bg_pacing_ms: pace_ms,
            },
            &hw,
        )
        .unwrap();
        let err = rel_err_pct(est.decode_itl_p99_ms, meas_p99);
        assert!(
            err <= 6.5,
            "H3 cell {name}: pred p99={:.2} ms vs meas={meas_p99:.2} ms (err={err:.2}%)",
            est.decode_itl_p99_ms
        );
        err_sum += err;
    }
    let mape = err_sum / (cells.len() as f64);
    assert!(mape <= 4.0, "H3 MAPE {mape:.2}% exceeded 4.0%");

    // Preemption granularity and pacing decoupling checks.
    let cb1 = estimate_dual_queue_interference(
        DualQueueConfig {
            model: m8,
            decode_batch: 4,
            decode_context: 4096,
            bg_prefill_chunk: 64,
            cb_layers: 1,
            bg_pacing_ms: 0.0,
        },
        &hw,
    )
    .unwrap();
    let cb4 = estimate_dual_queue_interference(
        DualQueueConfig {
            model: m8,
            decode_batch: 4,
            decode_context: 4096,
            bg_prefill_chunk: 64,
            cb_layers: 4,
            bg_pacing_ms: 0.0,
        },
        &hw,
    )
    .unwrap();
    let cb8 = estimate_dual_queue_interference(
        DualQueueConfig {
            model: m8,
            decode_batch: 4,
            decode_context: 4096,
            bg_prefill_chunk: 64,
            cb_layers: 8,
            bg_pacing_ms: 0.0,
        },
        &hw,
    )
    .unwrap();
    let p25 = estimate_dual_queue_interference(
        DualQueueConfig {
            model: m8,
            decode_batch: 4,
            decode_context: 4096,
            bg_prefill_chunk: 64,
            cb_layers: 4,
            bg_pacing_ms: 25.0,
        },
        &hw,
    )
    .unwrap();
    assert!(cb1.decode_itl_p99_ms < cb4.decode_itl_p99_ms);
    assert!(cb4.decode_itl_p99_ms < cb8.decode_itl_p99_ms);
    assert!(p25.decode_itl_p50_ms < cb4.decode_itl_p50_ms);
    assert!((p25.decode_itl_p99_ms - cb4.decode_itl_p99_ms).abs() < 1e-9);
}

#[test]
fn h4_all_6_slc_eviction_cells_confirm_no_slc_thrash() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();

    let cells: [(&str, u64, u64, u64, u64, f64); 6] = [
        ("h4__slc_1l_bd1_sd1k_c256", 1, 1, 1024, 256, 1.0125),
        ("h4__slc_1l_bd1_sd1k_c64", 1, 1, 1024, 64, 1.0113),
        ("h4__slc_1l_bd4_sd4k_c256", 1, 4, 4096, 256, 1.0085),
        ("h4__slc_1l_bd4_sd4k_c64", 1, 4, 4096, 64, 1.0080),
        ("h4__slc_32l_bd4_sd4k_c256", 32, 4, 4096, 256, 0.9806),
        ("h4__slc_32l_bd4_sd4k_c64", 32, 4, 4096, 64, 1.0168),
    ];

    let mut err_sum = 0.0;
    for (name, layers, bd, sd, chunk, meas_ratio) in cells {
        let est = estimate_slc_eviction(m8, layers, bd, sd, chunk, &hw).unwrap();
        assert!(est.weights_exceed_slc);
        assert!((0.97..=1.03).contains(&est.post_chunk_slowdown_ratio));
        let err = rel_err_pct(est.post_chunk_slowdown_ratio, meas_ratio);
        assert!(
            err <= 3.0,
            "H4 cell {name}: pred={:.4} vs meas={meas_ratio:.4} (err={err:.2}%)",
            est.post_chunk_slowdown_ratio
        );
        err_sum += err;
    }
    let mape = err_sum / (cells.len() as f64);
    assert!(mape <= 1.5, "H4 MAPE {mape:.2}% exceeded 1.5%");
}

#[test]
fn h5_all_13_serving_trace_cells_pareto_and_sla_selector() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();
    let m32 = ChunkedModelSpec::qwen25_32b();

    let cells: [(&str, ServingTraceConfig, f64, f64); 13] = [
        (
            "h5__8b_baseline_cfg",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 32,
                tile_align: false,
                q4_na_bm: 32,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 1,
                decode_split_k: 1,
                cb_layers: 32,
            },
            123.8334,
            3512.9709,
        ),
        (
            "h5__8b_dual_queue_c64_cb4",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::DualQueueConcurrent,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 64,
                tile_align: false,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 4,
            },
            143.1916,
            2081.3855,
        ),
        (
            "h5__8b_evo_winner_cfg",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 32,
                tile_align: true,
                q4_na_bm: 32,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 4,
                decode_split_k: 2,
                cb_layers: 16,
            },
            71.7558,
            2314.8760,
        ),
        (
            "h5__8b_monolithic_stall",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::MonolithicStall,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 1024,
                tile_align: false,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            864.6531,
            875.9924,
        ),
        (
            "h5__8b_pareto_c128_aligned_unified",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 128,
                tile_align: true,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            146.5812,
            1135.1541,
        ),
        (
            "h5__8b_pareto_c64_aligned_unified",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 64,
                tile_align: true,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            90.8671,
            1450.7379,
        ),
        (
            "h5__8b_pareto_c64_unaligned_split",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 64,
                tile_align: false,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            164.3183,
            2364.7055,
        ),
        (
            "h5__8b_serial_c64",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::SerialChunked,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 1024,
                chunk_budget: 64,
                tile_align: false,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            146.6457,
            2055.4090,
        ),
        (
            "h5__ho_32b_bd4_sd4k_baseline",
            ServingTraceConfig {
                model: m32,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 512,
                chunk_budget: 32,
                tile_align: false,
                q4_na_bm: 32,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 1,
                decode_split_k: 1,
                cb_layers: 64,
            },
            528.5936,
            7174.6919,
        ),
        (
            "h5__ho_32b_bd4_sd4k_c64_aligned",
            ServingTraceConfig {
                model: m32,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 4,
                decode_context: 4096,
                prompt_tokens: 512,
                chunk_budget: 64,
                tile_align: true,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 64,
            },
            390.2589,
            3252.6014,
        ),
        (
            "h5__ho_8b_bd8_sd8k_baseline",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 8,
                decode_context: 8192,
                prompt_tokens: 1024,
                chunk_budget: 32,
                tile_align: false,
                q4_na_bm: 32,
                attention_mode: ChunkedAttentionMode::Split,
                q4_gemv_thresh: 1,
                decode_split_k: 1,
                cb_layers: 32,
            },
            147.1988,
            4147.6867,
        ),
        (
            "h5__ho_8b_bd8_sd8k_c64_aligned",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 8,
                decode_context: 8192,
                prompt_tokens: 1024,
                chunk_budget: 64,
                tile_align: true,
                q4_na_bm: 64,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 8,
                decode_split_k: 4,
                cb_layers: 32,
            },
            111.9587,
            1948.3552,
        ),
        (
            "h5__ho_8b_bd8_sd8k_evo",
            ServingTraceConfig {
                model: m8,
                schedule: ChunkedSchedule::FusedPiggyback,
                decode_batch: 8,
                decode_context: 8192,
                prompt_tokens: 1024,
                chunk_budget: 32,
                tile_align: true,
                q4_na_bm: 32,
                attention_mode: ChunkedAttentionMode::UnifiedRagged,
                q4_gemv_thresh: 4,
                decode_split_k: 2,
                cb_layers: 16,
            },
            105.3179,
            3741.2685,
        ),
    ];

    let mut p99_err_sum = 0.0;
    let mut ttft_err_sum = 0.0;
    let mut ests = Vec::with_capacity(cells.len());
    for (name, cfg, meas_p99, meas_ttft) in cells {
        let est = estimate_serving_trace(cfg, &hw).unwrap();
        let e_p99 = rel_err_pct(est.decode_itl_p99_ms, meas_p99);
        let e_ttft = rel_err_pct(est.ttft_ms, meas_ttft);
        assert!(
            e_p99 <= 8.5,
            "H5 {name} p99: pred={:.2} vs meas={meas_p99:.2} (err={e_p99:.2}%)",
            est.decode_itl_p99_ms
        );
        assert!(
            e_ttft <= 8.5,
            "H5 {name} TTFT: pred={:.2} vs meas={meas_ttft:.2} (err={e_ttft:.2}%)",
            est.ttft_ms
        );
        p99_err_sum += e_p99;
        ttft_err_sum += e_ttft;
        ests.push((name, est));
    }
    assert!(p99_err_sum / 13.0 <= 4.0);
    assert!(ttft_err_sum / 13.0 <= 4.0);

    let find = |k: &str| ests.iter().find(|(n, _)| *n == k).unwrap().1;
    let base = find("h5__8b_baseline_cfg");
    let dq = find("h5__8b_dual_queue_c64_cb4");
    let evo = find("h5__8b_evo_winner_cfg");
    let mono = find("h5__8b_monolithic_stall");
    let c128 = find("h5__8b_pareto_c128_aligned_unified");
    let c64 = find("h5__8b_pareto_c64_aligned_unified");
    let c64_un = find("h5__8b_pareto_c64_unaligned_split");
    let serial = find("h5__8b_serial_c64");

    // Pareto dominance of C=64 aligned unified over dual-queue, serial, and unaligned split.
    for dominated in [dq, serial, c64_un] {
        assert!(c64.decode_itl_p99_ms < dominated.decode_itl_p99_ms);
        assert!(c64.ttft_ms < dominated.ttft_ms);
    }
    // Evo winner strictly dominates baseline on both p99 and TTFT.
    assert!(evo.decode_itl_p99_ms < base.decode_itl_p99_ms);
    assert!(evo.ttft_ms < base.ttft_ms);

    // Unseen holdout wins (8B Bd=8 Sd=8k and 32B Bd=4 Sd=4k).
    let ho8_base = find("h5__ho_8b_bd8_sd8k_baseline");
    let ho8_c64 = find("h5__ho_8b_bd8_sd8k_c64_aligned");
    assert!(ho8_c64.decode_itl_p99_ms < ho8_base.decode_itl_p99_ms);
    assert!(ho8_c64.ttft_ms < ho8_base.ttft_ms);

    let ho32_base = find("h5__ho_32b_bd4_sd4k_baseline");
    let ho32_c64 = find("h5__ho_32b_bd4_sd4k_c64_aligned");
    assert!(ho32_c64.decode_itl_p99_ms < ho32_base.decode_itl_p99_ms);
    assert!(ho32_c64.ttft_ms < ho32_base.ttft_ms);

    // Monotonic Pareto frontier and SLA selection.
    let frontier = evaluate_chunked_pareto_frontier(m8, 4, 4096, 1024, &hw).unwrap();
    assert!(frontier[0].trace.decode_itl_p99_ms < frontier[1].trace.decode_itl_p99_ms);
    assert!(frontier[1].trace.decode_itl_p99_ms < frontier[2].trace.decode_itl_p99_ms);
    assert!(frontier[2].trace.decode_itl_p99_ms < frontier[3].trace.decode_itl_p99_ms);
    assert!(frontier[0].trace.ttft_ms > frontier[1].trace.ttft_ms);
    assert!(frontier[1].trace.ttft_ms > frontier[2].trace.ttft_ms);
    assert!(frontier[2].trace.ttft_ms > frontier[3].trace.ttft_ms);
    assert!((frontier[3].trace.ttft_ms - mono.ttft_ms).abs() < 1e-6);
    assert!((frontier[2].trace.ttft_ms - c128.ttft_ms).abs() < 1e-6);

    // Tight SLA <= 80 ms selects C=32 aligned; <= 105 ms unlocks C=64 aligned; <= 50 ms infeasible.
    let tight = select_chunk_budget_for_sla(m8, 4, 4096, 1024, 80.0, &hw).unwrap();
    assert_eq!(tight.best_feasible.unwrap().chunk_budget, 32);
    let balanced = select_chunk_budget_for_sla(m8, 4, 4096, 1024, 105.0, &hw).unwrap();
    assert_eq!(balanced.best_feasible.unwrap().chunk_budget, 64);
    let infeasible = select_chunk_budget_for_sla(m8, 4, 4096, 1024, 50.0, &hw).unwrap();
    assert!(infeasible.best_feasible.is_none());
}

#[test]
fn fail_closed_negative_controls() {
    let hw = ChunkedHardware::apple_m5_pro_calibrated();
    let m8 = ChunkedModelSpec::llama3_8b();

    assert_eq!(
        ChunkedModelSpec { q_heads: 33, ..m8 }.gqa_ratio(),
        Err(KvDecodeError::Grouping)
    );
    assert_eq!(
        estimate_chunked_step(
            ChunkedStepConfig::new(m8, ChunkedSchedule::FusedPiggyback, 4, 60, 0, 4096, 48),
            &hw
        ),
        Err(KvDecodeError::UnsupportedCombination(
            "q4_na_bm_must_be_32_or_64"
        ))
    );
    assert_eq!(
        estimate_chunked_step(
            ChunkedStepConfig {
                decode_split_k: 0,
                ..ChunkedStepConfig::new(m8, ChunkedSchedule::DecodeSolo, 4, 0, 0, 4096, 64)
            },
            &hw
        ),
        Err(KvDecodeError::UnsupportedCombination(
            "decode_split_k_must_be_1_to_8"
        ))
    );
    assert_eq!(
        compare_chunked_tile_spill(m8, 8, 8, 0, 4096, 64, &hw),
        Err(KvDecodeError::UnsupportedCombination(
            "chunk_budget_must_exceed_decode_batch"
        ))
    );
    assert_eq!(
        estimate_dual_queue_interference(
            DualQueueConfig {
                model: m8,
                decode_batch: 4,
                decode_context: 4096,
                bg_prefill_chunk: 64,
                cb_layers: 4,
                bg_pacing_ms: -1.0,
            },
            &hw
        ),
        Err(KvDecodeError::InvalidHardware("bg_pacing_ms"))
    );
    assert_eq!(
        select_chunk_budget_for_sla(m8, 4, 4096, 1024, f64::NAN, &hw),
        Err(KvDecodeError::InvalidHardware("max_itl_p99_ms"))
    );
    let mut bad_hw = hw;
    bad_hw.gemv_base_bw_gbs = 0.0;
    assert_eq!(
        estimate_chunked_step(
            ChunkedStepConfig::new(m8, ChunkedSchedule::DecodeSolo, 4, 0, 0, 4096, 64),
            &bad_hw
        ),
        Err(KvDecodeError::InvalidHardware("gemv_base_bw_gbs"))
    );
}
