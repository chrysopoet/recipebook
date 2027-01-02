+++
id = "chrysopoet/fit/nsa-block-sparse-metal4-roofline"
area = "product"
needs = ["chrysopoet/fit/turboquant-kv-metal4-roofline"]

[[claim]]
id = "c1"
text = "poet-fit-calc::kv_decode::nsa predicts DeepSeek NSA vs Dense Metal 4 NA crossover (S* ~= 8,192), routing-bound fraction (~77% cmp+topk at S=64k), GQA-shared NA vs per-head MoBA SIMD advantage (5.09-10.78x), B=64==BN zero-tgKV direct-device cliff (2.95-2.97x), Q4_0 sparse dequantization penalty (1.49-1.99x full, 2.50x slc), and unfused split-block dominance over slc+win+gate fusion across Q=1..64 within <=10% MAPE and 100% directional accuracy across 68 pinned Materith 20270101T165610-7a62 cells."
check = "command cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-consumer --test nsa_roofline"
+++
# DeepSeek NSA and MoBA Block-Sparse Metal 4 Roofline

## Current State

Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/nsa-block-sparse-metal4-roofline`, rev `7fedca5`, batch `20270101T165610-7a62`, 222/222 interleaved runs on Apple M5 Pro Metal 4, `D = 128`, `H_kv = 4`, `g in {4, 8, 16}`, `S in [4k, 64k]`, `Q in {1, 16, 64}`):

- `poet_fit_calc::kv_decode::nsa` (`crates/poet-fit-calc/src/kv_decode/nsa.rs`) adds zero-dependency sparse-attention roofline modeling (`NsaKvPrecision`, `NsaShape`, `NsaConfig`, `NsaTopkMode`, `NsaSlcKernel`, `NsaKernel`, `NsaStageOptions`, `NsaHardware::apple_m5_pro_calibrated()`, `NsaAccessPath`, `NsaRegime`, `NsaStageBreakdown`, `NsaEstimate`, and comparison/sweep APIs `estimate_nsa_attention`, `compare_nsa_vs_dense`, `evaluate_nsa_context_crossover`, `compare_nsa_vs_moba`, `compare_nsa_block_cliff`, `compare_nsa_fp16_vs_q4`, `compare_nsa_fusion`).
- Models `H1` context-length crossover (`S* ~= 8,192`, `0.66x` at `4k` scaling to `1.53x/2.15x/2.69x` at `16k/32k/64k`) and the `S = 64k` routing-bound regime (`cmp + topk ~= 77%`).
- Models `H2` GQA-shared Metal 4 NA `slc` (`BM = 16` tile packing `g in {4, 8, 16}`) vs per-head MoBA SIMD (`5.09–5.50x` at `Q = 1`, `10.78x` at `Q = 16`, capturing `g`-fold MoBA memory amplification) and split-block `slc_splits = 1/2/4/8` core un-starvation on 16 GPU cores (`2.93–3.35x`).
- Models `H3` `B >= BN = 64` (`16 KiB` ARM64 VM page) zero-`tgKV` direct-device cliff (`2.95–2.97x` vs `B = 16/32` and forced-`tgKV` `B = 64` control).
- Models `H4` Q4_0 sparse dequantization latency inversion (`1.49–1.99x` slower full NSA, `2.50x` slower `slc`, capacity-only `3.56x` KV savings) and `H5` unfused split-block dominance over `slc + win + gate` fusion across `Q = 1..64`.

## Verification

- `c1`: verified by `crates/poet-fit-consumer/tests/nsa_roofline.rs` across all 68 pinned Materith `20270101T165610-7a62` cells (`MAPE <= 3%`, max error `<= 10%`, 100% directional accuracy across `H1–H5`).
