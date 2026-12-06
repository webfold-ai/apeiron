# mlperf_sut

The MLPerf Inference system-under-test: the official LoadGen (C++, via `../shim.cpp`) drives the
apeiron engine on the `llama3.1-8b` CNN/DailyMail task. It was `examples/mlperf_sut.rs` until the
link pulled two libraries outside the repository out of every workspace build; as a sibling crate
excluded from the workspace (the way `fuzz/` is), the ordinary workspace build never links it.

## Build

The link needs `libmlshim` (built from `../shim.cpp`) and the official MLPerf LoadGen
`libmlperf_loadgen` on a library search path, then:

```sh
cd mlperf/sut
RUSTFLAGS=-L<dir-with-the-two-libraries> cargo build --release --locked
```

The first build without a committed `Cargo.lock` in place resolves dependencies and writes one.
