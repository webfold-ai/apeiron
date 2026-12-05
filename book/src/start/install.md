# Install

The crate needs Rust 1.89 or later. The default `full` build has no dependencies beyond `libc` on
Linux, which the engine uses for thread affinity and `mmap`.

```sh
git clone https://github.com/webfold-ai/apeiron
cd apeiron
cargo build --lib
```

The default is every module. A consumer that needs one component turns the default off and names
it. A `hashtrinity`-only build has zero crate dependencies; `engine` is the only component that
enables `libc`.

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
| `count` | `hashtrinity` plus the count folds, streams, token bank, caches and session | none |
| `crypto` | `crypto` | none |
| `experiments` | `algebra` plus `attn_cut`, `carrier`, `exchange`, `kepler`, `policy` | none |
| `engine` | `hash` plus `format`, `engine`, `learn`, `numeric`, the SPIR-V builders | `libc` on Linux |
| `gpu` | `engine` plus the Vulkan runtime, loaded with `dlopen` at run time | none |
| `derive` | the `apeiron-derive` proc-macro crate | `syn`, `quote`, `proc-macro2` (build) |

Run the tests:

```sh
cargo test --workspace --all-features --locked
```

The Lean development needs the pinned toolchain; see [Extraction](../verification/extraction.md)
and `proof/README.md`.

Next: [A Cell](cell.md).
