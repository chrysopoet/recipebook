//! Consumer-facing contract tests for sub-4-bit affine and TurboQuant Metal 4 KV-cache rooflines.

use poet_fit_calc::kv_decode::{
    compare_deferred_vs_naive_rotation, compare_turboquant_qjl_overhead,
    compare_turboquant_vs_fp16, estimate_turboquant_attention, evaluate_turboquant_na_crossover,
    AttentionHardware, AttentionShape, DvfsBimodalityRisk, InverseRotationMode, KvDecodeError,
    KvPrecision, LutStorageMode, Pack3BitMode, TurboQuantKernel, TurboQuantOptions,
    TurboQuantRegime, TurboQuantVerdict,
};

#[test]
fn q1_alu_wall_separates_pure_lut_winners_from_qjl_capacity_only_formats() {
    let hw = AttentionHardware::apple_m5_pro_calibrated();
    let opts = TurboQuantOptions::default_optimized();
    let decode_16k = AttentionShape::new(16, 32, 8, 128, 1, 16_384, false);

    // Pure-LUT tq_2b and tq_4b win both KV capacity and decode latency vs FP16 at GQA 4:1.
    for prec in [KvPrecision::Tq2b, KvPrecision::Tq4b, KvPrecision::AffQ2] {
        let cmp =
            compare_turboquant_vs_fp16(decode_16k, prec, TurboQuantKernel::SplitKvSimd, opts, hw)
                .expect("comparison");
        assert_eq!(cmp.verdict, TurboQuantVerdict::LatencyAndCapacityWin);
        assert!(cmp.speedup_vs_fp16 > 1.0);
        assert!(cmp.compression_ratio >= 3.8);
    }

    // QJL-augmented formats shrink KV 4.3-6.0x but hit the inline ALU wall at Q=1.
    for prec in [KvPrecision::Tq2bQjl, KvPrecision::Tq3bQjl] {
        let cmp =
            compare_turboquant_vs_fp16(decode_16k, prec, TurboQuantKernel::SplitKvSimd, opts, hw)
                .expect("comparison");
        assert_eq!(cmp.verdict, TurboQuantVerdict::CapacityWinOnlyAluWall);
        assert!(cmp.speedup_vs_fp16 < 1.0);
        assert_eq!(cmp.candidate.regime, TurboQuantRegime::SimdAluDequantWall);
    }

    // QJL overhead is bounded in the +28-36% range and adds exactly 18 B/tok/h_kv at D=128.
    let qjl_2b =
        compare_turboquant_qjl_overhead(decode_16k, KvPrecision::Tq2b, hw).expect("qjl 2b");
    let qjl_3b =
        compare_turboquant_qjl_overhead(decode_16k, KvPrecision::Tq3b, hw).expect("qjl 3b");
    assert!(qjl_2b.latency_tax_pct > 29.0 && qjl_2b.latency_tax_pct < 36.0);
    assert!(qjl_3b.latency_tax_pct > 28.0 && qjl_3b.latency_tax_pct < 34.0);
    assert_eq!(qjl_2b.extra_bytes_per_token_per_kv_head, 18);
    assert_eq!(qjl_3b.extra_bytes_per_token_per_kv_head, 18);
}

#[test]
fn kernel_ablations_and_metal4_na_crossover_preserve_documented_orderings() {
    let hw = AttentionHardware::apple_m5_pro_calibrated();
    let opts = TurboQuantOptions::default_optimized();
    let s16k = AttentionShape::new(16, 32, 8, 128, 1, 16_384, false);
    let s4k = AttentionShape::new(16, 32, 8, 128, 1, 4_096, false);

    // Deferred output-space R^T beats naive per-token R^T by 1.41-1.55x.
    let rot_2b = compare_deferred_vs_naive_rotation(s16k, KvPrecision::Tq2bQjl, hw).expect("rot");
    let rot_3b = compare_deferred_vs_naive_rotation(s16k, KvPrecision::Tq3bQjl, hw).expect("rot");
    assert!(rot_2b.deferred_speedup > 1.45);
    assert!(rot_3b.deferred_speedup > 1.40);

    // TG-SRAM LUT beats register-select LUT, and planar 2+1-bit beats interleaved 3-bit.
    let base_4k = estimate_turboquant_attention(
        s4k,
        KvPrecision::Tq3bQjl,
        TurboQuantKernel::SplitKvSimd,
        opts,
        hw,
    )
    .expect("base 4k");
    let reg_lut = estimate_turboquant_attention(
        s4k,
        KvPrecision::Tq3bQjl,
        TurboQuantKernel::SplitKvSimd,
        TurboQuantOptions {
            lut_storage: LutStorageMode::RegisterSelect,
            ..opts
        },
        hw,
    )
    .expect("reg lut");
    let inter_3b = estimate_turboquant_attention(
        s4k,
        KvPrecision::Tq3bQjl,
        TurboQuantKernel::SplitKvSimd,
        TurboQuantOptions {
            pack3: Pack3BitMode::Interleaved3Bit,
            ..opts
        },
        hw,
    )
    .expect("inter 3b");
    assert!(reg_lut.estimated_per_layer_us / base_4k.estimated_per_layer_us > 1.15);
    assert!(inter_3b.estimated_per_layer_us / base_4k.estimated_per_layer_us > 1.15);
    assert_eq!(base_4k.dvfs_risk, DvfsBimodalityRisk::ShortBurstBimodalRisk);

    // Metal 4 NA crossover is earlier for ALU-bound tq_3b_qjl (Q*=8) than for FP16 (Q* in (8,32]).
    let s4k_8l = AttentionShape::new(8, 32, 8, 128, 1, 4_096, false);
    let x_tq3 = evaluate_turboquant_na_crossover(
        s4k_8l,
        KvPrecision::Tq3bQjl,
        &[1, 4, 8, 16, 32, 64],
        opts,
        hw,
    )
    .expect("tq3 crossover");
    let x_fp16 =
        evaluate_turboquant_na_crossover(s4k_8l, KvPrecision::Fp16, &[1, 8, 32, 64], opts, hw)
            .expect("fp16 crossover");
    assert_eq!(x_tq3.crossover_q_in_sweep, Some(8));
    assert_eq!(x_fp16.crossover_q_in_sweep, Some(32));
    assert!(x_tq3.analytical_crossover_q < x_fp16.analytical_crossover_q);
    assert_eq!(
        x_tq3.points[2].metal4_na.regime,
        TurboQuantRegime::Metal4NaTileBound
    );
    assert_eq!(
        x_tq3.points[4].metal4_na.regime,
        TurboQuantRegime::Metal4NaComputeRidge
    );
    assert_eq!(
        x_tq3.points[2].metal4_na.dvfs_risk,
        DvfsBimodalityRisk::BoostLocked
    );

    // Invalid hardware and unsupported precision fail closed.
    let mut bad_hw = hw;
    bad_hw.turboquant.na_bm_tokens = 0;
    assert_eq!(
        estimate_turboquant_attention(
            s4k_8l,
            KvPrecision::Tq3bQjl,
            TurboQuantKernel::Metal4Na,
            TurboQuantOptions {
                inverse_rotation: InverseRotationMode::DeferredOutputSpace,
                ..opts
            },
            bad_hw
        ),
        Err(KvDecodeError::InvalidHardware("turboquant.na_bm_tokens"))
    );
}
