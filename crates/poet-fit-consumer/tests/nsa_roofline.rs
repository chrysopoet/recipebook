//! Consumer contract tests for `poet_fit_calc::kv_decode` DeepSeek NSA and MoBA block-sparse
//! Metal 4 roofline modeling grounded in `materith/gpu/nsa-block-sparse-metal4-roofline@7fedca5`
//! (batch `20270101T165610-7a62`, 222/222 runs on Apple M5 Pro Metal 4).

use poet_fit_calc::kv_decode::{
    classify_nsa_slc_access_path, compare_nsa_block_cliff, compare_nsa_fp16_vs_q4,
    compare_nsa_fusion, compare_nsa_vs_dense, compare_nsa_vs_moba, estimate_nsa_attention,
    evaluate_nsa_context_crossover, KvDecodeError, NsaAccessPath, NsaConfig, NsaHardware,
    NsaKernel, NsaKvPrecision, NsaRegime, NsaShape, NsaSlcKernel, NsaStageOptions, NsaTopkMode,
};

struct MaterithNsaCell {
    name: &'static str,
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    kernel: NsaKernel,
    options: NsaStageOptions,
    measured_us: f64,
}

fn shape(layers: u64, context_tokens: u64, query_tokens: u64, gqa_ratio: u64) -> NsaShape {
    NsaShape {
        layers,
        kv_heads: 4,
        gqa_ratio,
        head_dim: 128,
        context_tokens,
        query_tokens,
    }
}

fn cfg_block(block_size: u64, num_blocks: u64) -> NsaConfig {
    NsaConfig {
        compress_block_len: 32,
        compress_stride: 16,
        select_block_size: block_size,
        num_selected_blocks: num_blocks,
        window_tokens: 512,
    }
}

fn opts(
    cmp_use_na: bool,
    slc_splits: u64,
    topk_mode: NsaTopkMode,
    force_tg_kv_staging: bool,
    fuse_slc_win_gate: bool,
) -> NsaStageOptions {
    NsaStageOptions {
        cmp_use_na,
        slc_splits,
        topk_mode,
        force_tg_kv_staging,
        fuse_slc_win_gate,
    }
}

fn cell(
    name: &'static str,
    shape: NsaShape,
    config: NsaConfig,
    precision: NsaKvPrecision,
    kernel: NsaKernel,
    options: NsaStageOptions,
    measured_us: f64,
) -> MaterithNsaCell {
    MaterithNsaCell {
        name,
        shape,
        config,
        precision,
        kernel,
        options,
        measured_us,
    }
}

fn pinned_materith_68_cells() -> Vec<MaterithNsaCell> {
    let def = NsaConfig::deepseek_default();
    let evo = NsaStageOptions::evolved_m5_pro();
    let base = NsaStageOptions::baseline_unoptimized();
    let fp16 = NsaKvPrecision::Fp16;
    let q4 = NsaKvPrecision::Q4_0;
    let dense_na = NsaKernel::DenseMetal4Na;
    let dense_simd = NsaKernel::DenseSimd;
    let full = NsaKernel::NsaFull;
    let slc_na = NsaKernel::NsaSlcOnly(NsaSlcKernel::Metal4Na);
    let slc_simd = NsaKernel::NsaSlcOnly(NsaSlcKernel::SharedSimd);
    let moba = NsaKernel::NsaSlcOnly(NsaSlcKernel::MobaPerHeadSimd);

    vec![
        // H1: Context-length crossover (8L rotating DRAM + 1L SLC controls)
        cell(
            "h1_8l_s4k_dense_mpp_fp16",
            shape(8, 4096, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            43.64,
        ),
        cell(
            "h1_8l_s4k_dense_mpp_q4",
            shape(8, 4096, 1, 16),
            def,
            q4,
            dense_na,
            evo,
            55.84,
        ),
        cell(
            "h1_8l_s4k_dense_simd_fp16",
            shape(8, 4096, 1, 16),
            def,
            fp16,
            dense_simd,
            evo,
            244.16,
        ),
        cell(
            "h1_8l_s4k_nsa_full",
            shape(8, 4096, 1, 16),
            def,
            fp16,
            full,
            evo,
            65.70,
        ),
        cell(
            "h1_8l_s8k_dense_mpp_fp16",
            shape(8, 8192, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            71.72,
        ),
        cell(
            "h1_8l_s8k_dense_mpp_q4",
            shape(8, 8192, 1, 16),
            def,
            q4,
            dense_na,
            evo,
            106.60,
        ),
        cell(
            "h1_8l_s8k_nsa_full",
            shape(8, 8192, 1, 16),
            def,
            fp16,
            full,
            evo,
            71.80,
        ),
        cell(
            "h1_8l_s16k_dense_mpp_fp16",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            132.70,
        ),
        cell(
            "h1_8l_s16k_dense_mpp_q4",
            shape(8, 16384, 1, 16),
            def,
            q4,
            dense_na,
            evo,
            201.85,
        ),
        cell(
            "h1_8l_s16k_dense_simd_fp16",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            dense_simd,
            evo,
            972.68,
        ),
        cell(
            "h1_8l_s16k_nsa_full",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            full,
            evo,
            86.68,
        ),
        cell(
            "h1_8l_s32k_dense_mpp_fp16",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            257.00,
        ),
        cell(
            "h1_8l_s32k_dense_mpp_q4",
            shape(8, 32768, 1, 16),
            def,
            q4,
            dense_na,
            evo,
            393.07,
        ),
        cell(
            "h1_8l_s32k_nsa_full",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            full,
            evo,
            119.44,
        ),
        cell(
            "h1_8l_s64k_dense_mpp_fp16",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            488.31,
        ),
        cell(
            "h1_8l_s64k_dense_mpp_q4",
            shape(8, 65536, 1, 16),
            def,
            q4,
            dense_na,
            evo,
            774.83,
        ),
        cell(
            "h1_8l_s64k_dense_simd_fp16",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            dense_simd,
            evo,
            3926.05,
        ),
        cell(
            "h1_8l_s64k_nsa_full",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            evo,
            181.31,
        ),
        cell(
            "h1_1l_s16k_dense_mpp_fp16",
            shape(1, 16384, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            124.71,
        ),
        cell(
            "h1_1l_s16k_nsa_full",
            shape(1, 16384, 1, 16),
            def,
            fp16,
            full,
            evo,
            76.38,
        ),
        cell(
            "h1_1l_s64k_dense_mpp_fp16",
            shape(1, 65536, 1, 16),
            def,
            fp16,
            dense_na,
            evo,
            497.08,
        ),
        cell(
            "h1_1l_s64k_nsa_full",
            shape(1, 65536, 1, 16),
            def,
            fp16,
            full,
            evo,
            162.21,
        ),
        // H2: GQA-shared NA vs shared SIMD vs per-head MoBA SIMD & split-block starvation
        cell(
            "h2_q1_g4_nsa_slc_mpp",
            shape(8, 32768, 1, 4),
            def,
            fp16,
            slc_na,
            evo,
            17.20,
        ),
        cell(
            "h2_q1_g4_nsa_slc_simd",
            shape(8, 32768, 1, 4),
            def,
            fp16,
            slc_simd,
            evo,
            52.47,
        ),
        cell(
            "h2_q1_g4_moba_simd",
            shape(8, 32768, 1, 4),
            def,
            fp16,
            moba,
            evo,
            88.16,
        ),
        cell(
            "h2_q1_g8_nsa_slc_mpp",
            shape(8, 32768, 1, 8),
            def,
            fp16,
            slc_na,
            evo,
            17.80,
        ),
        cell(
            "h2_q1_g8_nsa_slc_simd",
            shape(8, 32768, 1, 8),
            def,
            fp16,
            slc_simd,
            evo,
            54.79,
        ),
        cell(
            "h2_q1_g8_moba_simd",
            shape(8, 32768, 1, 8),
            def,
            fp16,
            moba,
            evo,
            90.69,
        ),
        cell(
            "h2_q1_g16_nsa_slc_mpp",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            evo,
            19.89,
        ),
        cell(
            "h2_q1_g16_nsa_slc_simd",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_simd,
            evo,
            69.26,
        ),
        cell(
            "h2_q1_g16_moba_simd",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            moba,
            evo,
            109.42,
        ),
        cell(
            "h2_q16_g16_nsa_slc_mpp",
            shape(8, 32768, 16, 16),
            def,
            fp16,
            slc_na,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, false),
            49.78,
        ),
        cell(
            "h2_q16_g16_moba_simd",
            shape(8, 32768, 16, 16),
            def,
            fp16,
            moba,
            opts(true, 2, NsaTopkMode::MultiSimdgroupParallel, false, false),
            536.61,
        ),
        cell(
            "h2_q16_g16_nsa_slc_simd",
            shape(8, 32768, 16, 16),
            def,
            fp16,
            slc_simd,
            evo,
            812.46,
        ),
        cell(
            "h2_split_q1_sp1",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, false),
            51.49,
        ),
        cell(
            "h2_split_q1_sp2",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            opts(true, 2, NsaTopkMode::MultiSimdgroupParallel, false, false),
            27.24,
        ),
        cell(
            "h2_split_q1_sp4",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            evo,
            17.55,
        ),
        cell(
            "h2_split_q1_sp8",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            opts(true, 8, NsaTopkMode::MultiSimdgroupParallel, false, false),
            15.36,
        ),
        // H3: BN=64 zero-tgKV cliff
        cell(
            "h3_slc_b16_mpp",
            shape(8, 32768, 1, 16),
            cfg_block(16, 64),
            fp16,
            slc_na,
            evo,
            54.12,
        ),
        cell(
            "h3_slc_b32_mpp",
            shape(8, 32768, 1, 16),
            cfg_block(32, 32),
            fp16,
            slc_na,
            evo,
            54.34,
        ),
        cell(
            "h3_slc_b64_mpp_staged",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            opts(true, 4, NsaTopkMode::MultiSimdgroupParallel, true, false),
            54.32,
        ),
        cell(
            "h3_slc_b64_mpp",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            slc_na,
            evo,
            18.32,
        ),
        cell(
            "h3_slc_b128_mpp",
            shape(8, 32768, 1, 16),
            cfg_block(128, 8),
            fp16,
            slc_na,
            evo,
            18.01,
        ),
        cell(
            "h3_full_b16",
            shape(8, 32768, 1, 16),
            cfg_block(16, 64),
            fp16,
            full,
            evo,
            268.93,
        ),
        cell(
            "h3_full_b32",
            shape(8, 32768, 1, 16),
            cfg_block(32, 32),
            fp16,
            full,
            evo,
            187.89,
        ),
        cell(
            "h3_full_b64",
            shape(8, 32768, 1, 16),
            def,
            fp16,
            full,
            evo,
            122.09,
        ),
        cell(
            "h3_full_b128",
            shape(8, 32768, 1, 16),
            cfg_block(128, 8),
            fp16,
            full,
            evo,
            105.49,
        ),
        // H4: Sparse FP16 vs Q4_0 inversion
        cell(
            "h4_s16k_nsa_full_fp16",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            full,
            evo,
            88.67,
        ),
        cell(
            "h4_s16k_nsa_full_q4",
            shape(8, 16384, 1, 16),
            def,
            q4,
            full,
            evo,
            176.24,
        ),
        cell(
            "h4_s64k_nsa_full_fp16",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            evo,
            183.39,
        ),
        cell(
            "h4_s64k_nsa_full_q4",
            shape(8, 65536, 1, 16),
            def,
            q4,
            full,
            evo,
            272.40,
        ),
        cell(
            "h4_s64k_slc_mpp_fp16",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            slc_na,
            evo,
            18.98,
        ),
        cell(
            "h4_s64k_slc_mpp_q4",
            shape(8, 65536, 1, 16),
            def,
            q4,
            slc_na,
            evo,
            47.46,
        ),
        cell(
            "h4_s64k_slc_simd_fp16",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            slc_simd,
            evo,
            69.44,
        ),
        cell(
            "h4_s64k_slc_simd_q4",
            shape(8, 65536, 1, 16),
            def,
            q4,
            slc_simd,
            evo,
            71.81,
        ),
        cell(
            "h4_s64k_dense_simd_q4",
            shape(8, 65536, 1, 16),
            def,
            q4,
            dense_simd,
            evo,
            3980.97,
        ),
        // H5: Evolve ablations & fusion negative finding
        cell(
            "h5_base_s16k_q1",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            full,
            base,
            400.72,
        ),
        cell(
            "h5_base_s64k_q1",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            base,
            1320.17,
        ),
        cell(
            "h5_cmp_simd_s64k",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            opts(false, 4, NsaTopkMode::MultiSimdgroupParallel, false, false),
            838.59,
        ),
        cell(
            "h5_topk_mode0_s64k",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            opts(true, 4, NsaTopkMode::SerialScan, false, false),
            634.52,
        ),
        cell(
            "h5_topk_mode1_s64k",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            opts(true, 4, NsaTopkMode::SingleSimdgroupMax, false, false),
            201.02,
        ),
        cell(
            "h5_topk_mode2_s64k",
            shape(8, 65536, 1, 16),
            def,
            fp16,
            full,
            evo,
            183.67,
        ),
        cell(
            "h5_q1_s16k_unfused",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            full,
            evo,
            87.15,
        ),
        cell(
            "h5_q1_s16k_fused",
            shape(8, 16384, 1, 16),
            def,
            fp16,
            full,
            opts(true, 4, NsaTopkMode::MultiSimdgroupParallel, false, true),
            119.12,
        ),
        cell(
            "h5_q16_s16k_unfused",
            shape(8, 16384, 16, 16),
            def,
            fp16,
            full,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, false),
            157.89,
        ),
        cell(
            "h5_q16_s16k_fused",
            shape(8, 16384, 16, 16),
            def,
            fp16,
            full,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, true),
            174.29,
        ),
        cell(
            "h5_q64_s16k_unfused",
            shape(8, 16384, 64, 16),
            def,
            fp16,
            full,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, false),
            602.81,
        ),
        cell(
            "h5_q64_s16k_fused",
            shape(8, 16384, 64, 16),
            def,
            fp16,
            full,
            opts(true, 1, NsaTopkMode::MultiSimdgroupParallel, false, true),
            608.33,
        ),
    ]
}

#[test]
fn pinned_materith_68_cells_accuracy_and_directional_contract() {
    let hw = NsaHardware::apple_m5_pro_calibrated();
    let cells = pinned_materith_68_cells();
    assert_eq!(cells.len(), 68);

    let mut total_abs_pct = 0.0;
    let mut max_abs_pct = 0.0_f64;
    let mut worst_cell = "";
    for c in &cells {
        let est = estimate_nsa_attention(c.shape, c.config, c.precision, c.kernel, c.options, hw)
            .expect("pinned Materith cell should evaluate");
        let abs_pct = (est.latency_us_per_layer - c.measured_us).abs() / c.measured_us * 100.0;
        total_abs_pct += abs_pct;
        if abs_pct > max_abs_pct {
            max_abs_pct = abs_pct;
            worst_cell = c.name;
        }
    }
    let mape = total_abs_pct / (cells.len() as f64);
    assert!(
        mape <= 3.0,
        "expected MAPE <= 3.0% across 68 pinned Materith NSA cells, got {mape:.3}%"
    );
    assert!(
        max_abs_pct <= 10.0,
        "expected max error <= 10.0%, got {max_abs_pct:.3}% on {worst_cell}"
    );
}

#[test]
fn nsa_h1_through_h5_physical_regimes_and_crossovers() {
    let hw = NsaHardware::apple_m5_pro_calibrated();
    let def = NsaConfig::deepseek_default();
    let evo = NsaStageOptions::evolved_m5_pro();

    // H1: Dense NA wins at 4k, parity near S* ~= 8,192, NSA wins 1.53-2.69x at 16k..64k,
    // and routing fraction >= 70% at S = 64k.
    let sweep = evaluate_nsa_context_crossover(
        shape(8, 4096, 1, 16),
        def,
        NsaKvPrecision::Fp16,
        evo,
        hw,
        &[4096, 8192, 16384, 32768, 65536],
    )
    .expect("crossover sweep should succeed");
    assert!(
        matches!(sweep.crossover_context_tokens, Some(8192 | 16384)),
        "expected discrete crossover at 8192 or 16384, got {:?}",
        sweep.crossover_context_tokens
    );
    assert!(
        (0.95..=1.05).contains(&sweep.points[1].speedup_vs_dense_na),
        "expected parity near S=8192, got {:.3}x",
        sweep.points[1].speedup_vs_dense_na
    );
    let s_star = sweep
        .interpolated_crossover_tokens
        .expect("interpolated S* should exist");
    assert!((7000..=9000).contains(&s_star), "unexpected S* = {s_star}");
    assert!(sweep.points[0].speedup_vs_dense_na < 1.0);
    assert!(sweep.points[4].speedup_vs_dense_na > 2.5);
    assert!(sweep.points[4].routing_fraction > 0.70);

    let cmp_64k = compare_nsa_vs_dense(shape(8, 65536, 1, 16), def, NsaKvPrecision::Fp16, evo, hw)
        .expect("64k dense comparison");
    assert_eq!(cmp_64k.nsa.regime, NsaRegime::RoutingBound);
    assert!(cmp_64k.nsa_wins_vs_dense_na);
    assert!(cmp_64k.speedup_vs_dense_simd > 20.0);

    // H2: GQA-shared NA slc beats per-head MoBA SIMD by >4.5x at Q=1 and >10x at Q=16.
    let moba_q1 = compare_nsa_vs_moba(shape(8, 32768, 1, 16), def, NsaKvPrecision::Fp16, 4, hw)
        .expect("Q=1 MoBA comparison");
    assert!(moba_q1.na_speedup_vs_moba > 5.0);
    assert!(moba_q1.na_speedup_vs_shared_simd > 3.0);
    assert_eq!(moba_q1.moba_kv_amplification_factor, 16);

    let moba_q16 = compare_nsa_vs_moba(shape(8, 32768, 16, 16), def, NsaKvPrecision::Fp16, 1, hw)
        .expect("Q=16 MoBA comparison");
    assert!(moba_q16.na_speedup_vs_moba > 10.0);

    // H3: BN=64 zero-tgKV direct device slice cliff (~2.95-2.97x vs B=16/32 and forced staged).
    assert_eq!(
        classify_nsa_slc_access_path(NsaKvPrecision::Fp16, 32, false, 64),
        NsaAccessPath::TgKvStaged
    );
    assert_eq!(
        classify_nsa_slc_access_path(NsaKvPrecision::Fp16, 64, false, 64),
        NsaAccessPath::DirectDeviceZeroTgKv
    );
    assert_eq!(
        classify_nsa_slc_access_path(NsaKvPrecision::Fp16, 64, true, 64),
        NsaAccessPath::TgKvStaged
    );
    assert_eq!(
        classify_nsa_slc_access_path(NsaKvPrecision::Q4_0, 64, false, 64),
        NsaAccessPath::TgKvQ4Dequant
    );
    let cliff = compare_nsa_block_cliff(shape(8, 32768, 1, 16), def, NsaKvPrecision::Fp16, 4, hw)
        .expect("H3 block cliff");
    assert!(cliff.zero_tgkv_cliff_speedup_vs_b16 > 2.7);
    assert!(cliff.zero_tgkv_cliff_speedup_vs_forced_staged > 2.7);
    assert_eq!(cliff.slc_b16_staged.regime, NsaRegime::TgKvStagingCliff);
    assert_eq!(
        cliff.slc_b64_zero_tgkv.access_path,
        NsaAccessPath::DirectDeviceZeroTgKv
    );

    // H4: Q4_0 inside NSA is capacity-only (1.49-1.99x slower full, ~2.5x slower slc, 3.56x smaller).
    let q4_full = compare_nsa_fp16_vs_q4(shape(8, 65536, 1, 16), def, NsaKernel::NsaFull, evo, hw)
        .expect("H4 Q4 full");
    assert!(q4_full.capacity_only_tradeoff);
    assert!(q4_full.q4_slowdown_factor > 1.4);
    assert!((q4_full.kv_footprint_savings_ratio - (512.0 / 144.0)).abs() < 1e-6);

    let q4_slc = compare_nsa_fp16_vs_q4(
        shape(8, 65536, 1, 16),
        def,
        NsaKernel::NsaSlcOnly(NsaSlcKernel::Metal4Na),
        evo,
        hw,
    )
    .expect("H4 Q4 slc");
    assert!(q4_slc.q4_slowdown_factor > 2.3);

    // H5: Unfused split-block beats or matches fusion across Q = 1, 16, 64.
    for (q, sp) in [(1, 4), (16, 1), (64, 1)] {
        let mut o = evo;
        o.slc_splits = sp;
        let fuse = compare_nsa_fusion(shape(8, 16384, q, 16), def, NsaKvPrecision::Fp16, o, hw)
            .expect("H5 fusion comparison");
        assert!(
            fuse.unfused_wins_or_ties,
            "expected unfused to beat/tie fused at Q={q}"
        );
        assert_eq!(fuse.fused.regime, NsaRegime::FusionOccupancyPenalty);
    }
}

#[test]
fn nsa_rejects_invalid_zero_and_misaligned_inputs() {
    let hw = NsaHardware::apple_m5_pro_calibrated();
    let def = NsaConfig::deepseek_default();
    let evo = NsaStageOptions::evolved_m5_pro();

    let mut bad_shape = shape(8, 16384, 1, 16);
    bad_shape.head_dim = 100; // Not multiple of 32 for Q4_0
    let err = estimate_nsa_attention(
        bad_shape,
        def,
        NsaKvPrecision::Q4_0,
        NsaKernel::NsaFull,
        evo,
        hw,
    )
    .expect_err("misaligned Q4_0 head_dim must fail closed");
    assert_eq!(
        err,
        KvDecodeError::UnsupportedCombination("head_dim_not_aligned_to_q32")
    );

    let mut zero_splits = evo;
    zero_splits.slc_splits = 0;
    let err = estimate_nsa_attention(
        shape(8, 16384, 1, 16),
        def,
        NsaKvPrecision::Fp16,
        NsaKernel::NsaFull,
        zero_splits,
        hw,
    )
    .expect_err("zero slc_splits must fail closed");
    assert_eq!(err, KvDecodeError::Zero("slc_splits"));
}
