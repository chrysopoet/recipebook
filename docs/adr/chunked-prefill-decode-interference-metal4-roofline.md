+++
id = "chrysopoet/fit/chunked-prefill-decode-interference-metal4-roofline"
area = "product"
needs = ["chrysopoet/fit/nsa-block-sparse-metal4-roofline"]

[[claim]]
id = "c1"
text = "poet-fit-calc::kv_decode::chunked_prefill predicts the Metal 4 mixed-batch tile-boundary spill cliff (1.54-1.57x speedup from C_eff = C_budget - B_d), split BM=32 vs unified ragged BM=16 attention crossover, non-preemptible dual-queue p99 ITL inflation and host-pacing p50/p99 decoupling, absence of SLC thrash (~1.00 ratio), and single-queue tile-aligned Pareto dominance across 8B and 32B models within <=4% MAPE, <=8.5% max single-cell error, and 100% directional accuracy across all 68 pinned Materith 20270101T183334-fdac cells."
check = "command cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-consumer --test chunked_prefill_roofline"
+++
# Metal 4 Chunked-Prefill and Continuous-Batching Decode Interference Roofline

## Current State

Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/chunked-prefill-decode-interference-metal4`, rev `5702a19`, batch `20270101T183334-fdac`, 204/204 interleaved runs across 68 cells on Apple M5 Pro Metal 4, `8B` `32L D=4096 FFN=14336 H_q=32 H_kv=8 D_h=128` and `32B` `64L D=5120 FFN=27648 H_q=40 H_kv=8 D_h=128` Q4_0 weights + FP16 `B=64` paged KV cache):

- `poet_fit_calc::kv_decode::chunked_prefill` (`crates/poet-fit-calc/src/kv_decode/chunked_prefill.rs`) adds zero-dependency mixed-batch interference roofline modeling (`ChunkedModelSpec`, `ChunkedSchedule`, `ChunkedAttentionMode`, `ChunkedAttentionRecommendation`, `ChunkedHardware::apple_m5_pro_calibrated()`, `ChunkedStepConfig`, `ChunkedStepEstimate`, `ChunkedTileSpillComparison`, `ChunkedAttentionComparison`, `DualQueueConfig`, `DualQueueEstimate`, `SlcEvictionEstimate`, `ServingTraceConfig`, `ServingTraceEstimate`, `ParetoPoint`, `SlaSelection`, and estimators `estimate_chunked_attention_layer_us`, `compare_chunked_attention_modes`, `recommend_chunked_attention_mode`, `estimate_chunked_step`, `compare_chunked_tile_spill`, `estimate_dual_queue_interference`, `estimate_slc_eviction`, `estimate_serving_trace`, `evaluate_chunked_pareto_frontier`, `select_chunk_budget_for_sla`).
- Models `H1` Metal 4 NA `q4_na_gemm_bm{32,64}` tile-boundary spill (`n_tiles = ceil(M_lin / BM)` weight passes): tile-aligned budgeting `C_eff = C_budget - B_d` eliminates the `+1` spill tile (`1.54–1.57x` faster than unaligned and faster than serial chunked on both `8B` and `32B`).
- Models `H2` single-kernel `BM = 16` unified ragged vs split `BM = 32` + Split-K attention crossover: unified wins `1.07–1.29x` at `B_d >= 4` and short prefix (`S_p0 + C <= 1024`, `C <= 128`), while split wins at `B_d = 1` (`1.63x` tile waste), `C = 252` (`1.23x`), and `S_p0 = 2048` (`1.11x`).
- Models `H3` non-preemptible Metal dual-queue contention (`cb_layers = 1` vs `4..32` and host pacing decoupling `p50` from `p99`), `H4` absence of SLC thrash (`post_chunk_slowdown_ratio ~= 1.00`), and `H5` end-to-end serving trace Pareto frontier and SLA chunk-budget selection (`8B` + unseen `8B B_d=8 S_d=8k` and `32B B_d=4 S_d=4k` holdouts).

## Verification

- `c1`: verified by `crates/poet-fit-consumer/tests/chunked_prefill_roofline.rs` across all 68 pinned Materith `20270101T183334-fdac` cells (`MAPE <= 4%`, max single-cell error `<= 8.5%`, 100% directional accuracy across `H1–H5`).
