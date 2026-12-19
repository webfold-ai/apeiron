# nous

The neural, count-memory and machine-learning stack built over
[`apeiron`](../README.md).

`nous` depends on `apeiron` for the two-slot algebra, deterministic flat/spill tables and key
addressing. It owns the layers above that substrate:

- `count`: count folds, streams, Kneser-Ney/token bank, document and session caches, class/phase
  reads.
- `engine`: GGUF, quant unpacking and BPE formats, the Q32.32 CPU inference engine, NanoQuant
  quantisation/training and the SPIR-V builders.
- `gpu`: the runtime-loaded Vulkan backend and decode path.

The packages under `nous/` are the serving/external surfaces:

- `nous/serve`: the OpenAI-compatible `nq-serve` listener.
- `nous/wasm`: the wasm-bindgen ABI.
- `nous/fuzz`: the GGUF fuzz targets.

```sh
cargo test --workspace --all-features --locked
cargo run -p nous --release --locked --example generate -- --help
```
