# poet-fit-calc

Predicts the memory a local model needs for a context, cache layout and inference engine before loading it, and finds the largest context that fits a budget.

Part of `poet-fit` under [model-facts](../../docs/adr/model-facts.md):

- **Core (crate root, `device`, `residency`, `units`):** pure memory-estimate algebra, verdicts, binary search for the largest fitting context, multi-device capacity bounds, and phase-overlap residency envelopes.
- **KV decode & rooflines (`kv_decode`):** two-regime scalar Split-K decode, paged-KV and Metal 4 MPP prefill rooflines, hybrid linear/full-attention KV quantization bounds, sliding-window attention (SWA) KV-read accounting with dual MBU%/MFU% batch-sweep rooflines ([sliding-window-kv-read-and-mbu-mfu-roofline](../../docs/adr/sliding-window-kv-read-and-mbu-mfu-roofline.md)), sub-4-bit affine and TurboQuant Metal 4 rooflines ([turboquant-kv-metal4-roofline](../../docs/adr/turboquant-kv-metal4-roofline.md)), and DeepSeek NSA / MoBA block-sparse Metal 4 rooflines ([nsa-block-sparse-metal4-roofline](../../docs/adr/nsa-block-sparse-metal4-roofline.md)).
- **Model facts bridge (`facts`):** `FitFacts` adapts a `poet_fit::FactBook` to the `ModelFacts` port.
- **Engine adapters (`llamacpp`, `mlx`):** engine buffer models and supported cache layouts for `llama.cpp` and MLX (including checked MLX prefill-step buffers).
- **Machine memory adapter (`machine`):** `ThisMachine`, `BudgetSource`, and `budget()` reading total physical RAM on macOS, Linux, and Windows, plus the Metal GPU working-set limit on macOS.
- **Test support (`testkit`, behind `feature = "testkit"`):** fake adapters and port contract suites.
