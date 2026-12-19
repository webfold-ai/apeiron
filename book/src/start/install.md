# Install

The workspace needs Rust 1.89 or later. `apeiron` owns the algebra, tables, crypto, policy kernels
and proof stack. `nous` depends on `apeiron` and owns the count/LM layer, GGUF and NanoQuant formats,
the Q32.32 inference engine, the quantiser/training path and the Vulkan/SPIR-V GPU stack. The
default `full` build of `apeiron` has zero crate dependencies; `nous`'s `engine` feature adds
`libc` on Linux for thread affinity and `mmap`.

```sh
git clone https://github.com/webfold-ai/apeiron
cd apeiron
cargo build --lib --workspace
```

The default is every module. A consumer that needs one component turns the default off and names
it. A `hashtrinity`-only `apeiron` build has zero crate dependencies:

```toml
[dependencies]
apeiron = { path = "../apeiron", default-features = false, features = ["hashtrinity"] }
```

| feature | modules | dependencies |
|---|---|---|
| `algebra` | `scalar`, `cell` | none |
| `hashtrinity` | `algebra` plus the hashtrinity `freq` face (`Table`, `CoordMap`, `FreqMap`) | none |
| `table` | `algebra` plus the flat/spill `table`, `coord`, `fold`, `keystore`, `merge`, `pepper`, `map::count` | none |
| `hash` | `hashtrinity` and `table` | none |
| `crypto` | `crypto` | none |
| `experiments` | `algebra` plus `attn_cut`, `carrier`, `exchange`, `kepler`, `policy` | none |
| `derive` | the `apeiron-derive` proc-macro crate | `syn`, `quote`, `proc-macro2` (build) |

`nous` is a workspace member at `nous/` and depends on `apeiron` with `hash`:

```toml
[dependencies]
nous = { path = "../apeiron/nous", features = ["count", "engine"] }
```

| `nous` feature | modules | dependencies |
|---|---|---|
| `count` | count folds, streams, token bank, caches and session reads | `apeiron` (`hash`) |
| `engine` | `format`, `engine`, `learn`, `numeric`, the SPIR-V builders | `apeiron`, `libc` on Linux |
| `gpu` | `engine` plus the Vulkan runtime, loaded with `dlopen` at run time | `apeiron` |

Run the tests:

```sh
cargo test --workspace --all-features --locked
```

The Lean development needs the pinned toolchain; see [Extraction](../verification/extraction.md)
and `proof/README.md`.

Next: [A Cell](cell.md).
