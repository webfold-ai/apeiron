# Run on the GPU

The `gpu` feature adds a Vulkan runtime. It loads `libvulkan.so.1` at run time with `dlopen`. The
feature adds no crates. It is off by default.

```sh
cargo build -p nous --release --locked --features gpu --examples
```

The runtime creates a Vulkan 1.1 instance. Some kernels need device features beyond that, such as
cooperative matrices. The GPU device tests in `nous/tests/gpu_*.rs` need a Vulkan device and skip
when no loader or device is present.

## Decode throughput

```sh
cargo run -p nous --release --locked --features gpu --example gpu_decode_bench -- <model.gguf> --gen 128 --reps 5 --carrier q4
cargo run -p nous --release --locked --features gpu --example gpu_decode_bench -- <model.gguf> --prefill 512 --reps 5 --carrier q4
```

`--gen N` times `N` greedy steps per repetition after a 16-step warm-up. `--prefill N` times a
whole-prompt prefill of `N` pseudo-random tokens. An untimed pass afterwards compares the device
argmax with a host scan of the full logit row.

## Other GPU examples

| example | what it does |
|---|---|
| `gpu_gemv_bench` | times the decode and prefill GEMV on the Qwen2.5-7B `ffn_down` shape and checks it against the integer dot |
| `gpu_gemv_debug` | prints the first outputs of the split-K decode GEMV beside a CPU reference |
| `nq_hostmem_probe` | imports four 4 GiB host mappings and optionally copies them to the device |

## Limits

The GPU path is single-tenant. Buffers run without `robustBufferAccess` and workgroup memory is not
cleared between dispatches. Do not share one device between mutually untrusted users through this
crate. The [trust boundary](../verification/trust.md) states what is and is not covered.

The runtime frees no device object: a buffer, a pipeline, a command buffer or a query pool lives
until the process exits. The device owns one command pool, and `Vk::command_buffers_allocated`
counts every command buffer handed out. A caller on a per-step, per-position or per-layer path
holds one `Vk::reusable_command_buffer`, resets it with `Vk::reset_cb` once its submission has
completed and records again; `Vk::command_buffer` is for construction and one-shot work. The test
`gpu_command_pool_walk` walks some thousand training steps and reads both counters flat.
