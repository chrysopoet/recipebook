![fit — Measure the space before the model moves in.](docs/banner.png)

# Chrysopoet Fit (`poet-fit`)

Pre-load memory fit and model facts. Reads GGUF files and MLX model folders without loading the model, records measured speeds under their conditions, and checks whether a model and context fit a machine's memory before starting an inference engine.

Track: Start here (standalone CLI & Rust library). Part of the [chrysopoet](https://github.com/chrysopoet) family.

Stage: public.

## Why poet-fit

- **Predicts RAM, KV-cache fit, and decode rooflines before loading.** `poet-fit check` and `poet-fit fit` (via [`poet-fit-calc`](crates/poet-fit-calc/README.md)) size weights, KV cache, recurrent state, and engine buffers for llama.cpp and MLX against your machine or `--budget`—and model dense, hybrid linear/full-attention, sliding-window (SWA with MBU/MFU batch crossovers), sub-4-bit/TurboQuant, and block-sparse (DeepSeek NSA / MoBA) decode rooflines.
- **Facts come directly from the model file.** Size, architecture, trained context, cache bytes per token, and chat-template flags are read from GGUF headers and MLX configs without loading weights.
- **GGUF files and MLX folders share one model.** Both formats emit the same facts and fit breakdown, so callers never special-case the file layout.
- **Measured speeds keep their conditions.** Measurements record engine, version, machine, cache type, and context; lookups return the newest exact match, with recommended profiles importable as an intermediate layer.

### How it works

Format readers for [GGUF](crates/poet-fit-gguf/README.md) and [MLX](crates/poet-fit-mlx/README.md) feed the zero-dependency [core](crates/poet-fit/README.md), and [`poet-fit-calc`](crates/poet-fit-calc/README.md) pairs those facts with engine buffer models and machine memory limits to answer `check` and `fit` questions. Facts resolve across three layers — file, recommended, and measured — where later layers override earlier ones.

Each model is keyed by its content SHA-256 in a plain versioned JSON [store](crates/poet-fit-fs/README.md) (`~/.chrysopoet/poet-fit` by default), so renamed files keep their facts and modified files get new identities. `poet-fit` never loads or runs a model.

## Quick start

### Install

Install the Chrysopoet umbrella CLI or the standalone `poet-fit` binary via Homebrew:

```sh
brew install chrysopoet/tap/poet      # umbrella CLI (`poet fit ...`)
brew install chrysopoet/tap/poet-fit  # standalone binary (`poet-fit ...`)
```

Or build from source with Rust 1.89 or later (macOS, Linux, Windows; macOS is behavior-verified):

```sh
git clone https://github.com/chrysopoet/fit
cd fit && cargo install --locked --path crates/poet-fit-cli
```

### Use

Inspect a GGUF file or MLX folder, check whether a target context fits your memory budget, or find the largest context that fits (also available via the umbrella CLI as `poet fit check ./model.gguf`).

```sh
poet-fit show model.gguf                                                  # read header facts, nothing loaded
poet-fit check model.gguf --engine llama.cpp --context 4096 --budget 8GiB # check target context against budget
poet-fit fit model.gguf --engine llama.cpp --budget 8GiB                  # largest context that fits
```

When a context overflows the budget or leaves tight headroom, `poet-fit` suggests quantized KV caches (`--cache-type q8_0` / `q4_0`) or the maximum context that fits while keeping `--json` output strictly schema-checked.

```sh
ID=$(poet-fit show model.gguf --json | jq -r .model)
cat <<EOF | poet-fit record
{"model": "$ID", "fact": "generation_tokens_per_second", "value": 42.5,
 "conditions": {"engine": "llama.cpp", "engine_version": "b12681", "machine": "m5", "cache_type": "f16", "context": "4096"}}
EOF
poet-fit show model.gguf --engine llama.cpp --machine m5 --context 4096
```

## Explore further

- **Go further:** pair pre-load checks with [ordinith/order](https://github.com/ordinith/order) (`order budget`) for live RAM and disk admission control, and browse runnable recipes in [chrysopoet/examples](https://github.com/chrysopoet/examples).
- **Explain & inspect:** pass `--inspect` to read without touching the store, `--refresh` after in-place edits, or `--explain` on `show`, `check`, and `fit` to trace every input and precedence step.
- **Recommended profiles:** preview and apply signed or publisher profiles safely with `poet-fit import --input profile.json --dry-run --json > preview.json` followed by `poet-fit import --input profile.json --expect preview.json`.
- **Commands, schema & crates:** run `poet-fit --help` and `poet-fit schema`, explore the architecture in [`docs/adr/`](docs/adr/) (starting with [model-facts](docs/adr/model-facts.md)), or read per-crate docs in [`crates/`](crates/).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
