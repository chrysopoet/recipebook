+++
id = "chrysopoet/fit/turboquant-kv-metal4-roofline"
area = "product"
needs = ["chrysopoet/fit/sliding-window-kv-read-and-mbu-mfu-roofline"]

[[claim]]
id = "c1"
text = "poet-fit-calc::kv_decode models sub-4-bit affine (aff_q4, aff_q2) and TurboQuant (tq_2b, tq_3b, tq_4b, tq_2b_qjl, tq_3b_qjl) KV-cache bytes, ALU-vs-bandwidth regimes, QJL ALU tax (+29.6-35.3%), deferred vs naive per-token R^T (1.41-1.52x), Metal 4 NA Q* crossover (Q*=8 for tq_3b_qjl vs Q* in (8,32] for FP16), and <3 ms GPU DVFS P-state bimodality risk within <=10% MAPE and 100% directional accuracy across 48 pinned Materith 20270101T162604-ccff cells."
check = "command cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-calc turboquant && cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-consumer --test turboquant_roofline"
+++
# Sub-4-Bit Affine and TurboQuant Metal 4 KV-Cache Roofline

## Current State

Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/turboquant-kv-metal4-roofline`, rev `c62903e`, batch `20270101T162604-ccff`, 267/267 interleaved runs on Apple M5 Pro Metal 4, `H_q = 32`, `H_kv = 8/4`, `D = 128`) and cross-checked against Ordinith (`ordinith/coreml/turboquant-kv-dispatch-and-qjl-gating-policy`, rev `15c2dfc`, batch `20270101T191307-8721`):

- `KvPrecision` (`crates/poet-fit-calc/src/kv_decode/mod.rs`) adds `AffQ4`, `AffQ2`, `Tq2b`, `Tq3b`, `Tq4b`, `Tq2bQjl`, and `Tq3bQjl` with exact asymmetric K/V byte accounting (`bytes_per_key_vector`, `bytes_per_value_vector`, `bytes_per_kv_pair`: `512`, `144`, `80`, `68`, `86`, `100`, `118`, `132` bytes/tok/`h_kv` at `D = 128`, where 1-bit QJL adds `D/8 + 2 = 18 B` to keys only).
- `poet-fit-calc::kv_decode::turboquant` (`crates/poet-fit-calc/src/kv_decode/turboquant.rs`) provides `TurboQuantHardware::apple_m5_pro_calibrated()`, `estimate_turboquant_attention`, `compare_turboquant_vs_fp16`, `compare_deferred_vs_naive_rotation`, `compare_turboquant_qjl_overhead`, and `evaluate_turboquant_na_crossover`, keeping `poet-fit-calc` zero-dependency and backwards compatible on existing `Fp16`/`Int8PerHeadToken` paths.
- Captures the `Q = 1` ALU dequantization wall on Apple M5 Pro (`tq_2b` `1.18x` and `tq_4b` `1.15x` win both capacity and latency at GQA `4:1`, while 1-bit QJL adds `+29.6-35.3%` ALU overhead and GQA `8:1` pushes `FP16` into the compute ridge ahead of `aff_q4` and QJL formats).
- Models kernel schedule ablations: deferred output-space inverse FWHT `R^T` (`1.41-1.52x` faster than naive per-token `R^T`), 32-byte TG-SRAM LUT vs register-select LUT (`1.19x`), and planar `2+1`-bit vs interleaved 3-bit packing (`1.18x`).
- Models `BM = 32` tile-quantized Metal 4 NA (`matmul2d<32,64,64>`) `Q*` crossover (`Q* = 8` for `tq_3b_qjl` scaling to `4.75x` at `Q = 64`, `Q* in (8, 32]` for `FP16`, and `Q* in [9, 16]` for `tq_2b_qjl`) and flags `< 3 ms` bursts as `DvfsBimodalityRisk::ShortBurstBimodalRisk`.

## Verification

- `c1`: verified by `poet-fit-calc` unit tests across all 48 pinned Materith `20270101T162604-ccff` cells (`MAPE <= 3%`, max error `<= 7%`, 100% directional accuracy) and consumer contract tests in `crates/poet-fit-consumer/tests/turboquant_roofline.rs`.
