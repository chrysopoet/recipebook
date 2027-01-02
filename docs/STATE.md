# State: src

Stage: public.

## Goals
- `chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv`: Verify external hardware recipe catalogs under co-execution and model hybrid linear/full-attention KV sizing (1/3 gates)

## Architecture
- `chrysopoet/fit/chunked-prefill-decode-interference-metal4-roofline` [product]: Metal 4 Chunked-Prefill and Continuous-Batching Decode Interference Roofline — Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/chunked-prefill-decode-interference-metal4`, rev `5702a19`, batch `20270101T183334-fdac`...
- `chrysopoet/fit/format-readers` [data]: GGUF and MLX Format Readers, Cache Layouts, and Metadata Extraction — `poet-fit` dispatches paths through `Formats` (an ordered collection of `ModelFile` adapters) using each adapter's cheap `accepts` check (GGUF magic bytes vs MLX folder containi...
- `chrysopoet/fit/model-facts` [product]: Model Facts, Layered Provenance, and File Store — `poet-fit` is a standalone library and CLI (`show`, `check`, `fit`, `record`, `import`, `list`, `schema`) that reports structural, recommended, and measured facts about local mo...
- `chrysopoet/fit/nsa-block-sparse-metal4-roofline` [product]: DeepSeek NSA and MoBA Block-Sparse Metal 4 Roofline — Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/nsa-block-sparse-metal4-roofline`, rev `7fedca5`, batch `20270101T165610-7a62`, 222/222 ...
- `chrysopoet/fit/sliding-window-kv-read-and-mbu-mfu-roofline` [product]: Sliding-Window KV-Read Accounting and Dual MBU/MFU Roofline Modeling — Implemented (`2027-01-02`), informed by firsthand inspection of `karpathy/nanochat` (`nanochat/gpt.py` tiled `SSSL` window patterns + `scripts/infer_bench.py` MBU/MFU sweeps):
- `chrysopoet/fit/turboquant-kv-metal4-roofline` [product]: Sub-4-Bit Affine and TurboQuant Metal 4 KV-Cache Roofline — Implemented (`2027-01-02`), grounded in pinned Materith hardware evidence (`materith/gpu/turboquant-kv-metal4-roofline`, rev `c62903e`, batch `20270101T162604-ccff`, 267/267 int...
- `chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv` [product]: Verified External Recipe Catalogs and Hybrid Linear/Full-Attention KV Sizing — `poet-fit` resolves model facts across file, recommended, and measured layers, and `poet-fit-calc` models dense transformer KV-cache decode rooflines. External hardware catalogs...

## Plan
- Ready: chrysopoet/fit/chunked-prefill-decode-interference-roofline

## Open Questions
- Q1, Q2

