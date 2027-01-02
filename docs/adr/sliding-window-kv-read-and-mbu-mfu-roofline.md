+++
id = "chrysopoet/fit/sliding-window-kv-read-and-mbu-mfu-roofline"
area = "product"
needs = ["chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv"]

[[claim]]
id = "c1"
text = "poet-fit-calc::kv_decode models tiled sliding-window vs full-context layer patterns (SSSL, SL, SSL, final layer L), separating stored kv_bytes_per_token from active decode-step kv_read_bytes (capped at min(ctx, window) per layer) and piecewise prefill FLOPs, emits dual MBU%/MFU% batch-sweep roofline summaries with a single-line JSON footer compatible with poet-fit record, and preserves 0.000 us / 0-byte cross-crate parity with lab-arch."
check = "command cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-calc swa && cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-consumer --test swa_roofline && cargo test --quiet --locked --manifest-path Cargo.toml -p poet-fit-cli --test swa_record_footer"
+++
# Sliding-Window KV-Read Accounting and Dual MBU/MFU Roofline Modeling

## Current State

Implemented (`2027-01-02`), informed by firsthand inspection of `karpathy/nanochat` (`nanochat/gpt.py` tiled `SSSL` window patterns + `scripts/infer_bench.py` MBU/MFU sweeps):

- `poet-fit-calc::kv_decode` (`crates/poet-fit-calc/src/kv_decode/swa.rs`) models tiled sliding-window (`S`) vs full-context (`L`) layer schedules (`WindowLayerKind`, `WindowPattern::dense`, `WindowPattern::tiled`, `WindowPattern::from_layer_windows`) supporting `SSSL`, `SL`, `SSL`, dense `L`-only, and custom per-layer schedules with the final layer guaranteed `L` under `WindowPattern::tiled`.
- `estimate_swa_kv_accounting` separates stored per-token KV allocation (`stored_kv_bytes_per_token`) from active decode-step KV reads (`kv_read_bytes(context_len) = sum_i(2 * kv_heads * bytes_per_vector * min(context_len, window_i))`), achieving `0`-byte drift against `estimate_kv_decode` on dense `L`-only schedules.
- `estimate_swa_prefill_flops` computes exact piecewise causal prefill attention pairs (`N*(N+1)/2` for `N <= w`, `w*(w+1)/2 + (N-w)*w` for `N > w`) and FLOPs (`4 * q_heads * head_dim * pairs`).
- `evaluate_swa_batch_sweep` and `measure_roofline_utilization` emit dual MBU% (weight + `B * kv_read_bytes` memory bandwidth) and MFU% (prefill and large-batch compute) rooflines, solving the exact analytical MBU-to-MFU batch crossover (`crossover_batch`).
- `format_poet_fit_record_json`, `SwaBatchSweepReport::decode_record_json_footer`, `prefill_record_json_footer`, and `render_with_record_footer` emit validated single-line JSON footers accepted verbatim by `poet-fit record --json` while keeping `poet-fit-calc` free of new external runtime dependencies.

## Verification

- `c1`: verified by `poet-fit-calc` unit tests (`crates/poet-fit-calc/src/kv_decode/tests.rs`), consumer contract tests (`crates/poet-fit-consumer/tests/swa_roofline.rs`), and end-to-end `poet-fit record --json` schema roundtrip tests (`crates/poet-fit-cli/tests/swa_record_footer.rs`); `lab-arch` re-exports `poet_fit_calc::kv_decode` directly for `0.000 us` / `0-byte` cross-crate parity.
