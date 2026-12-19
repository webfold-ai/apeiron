# Item 672: the two named engines installed on the 3060 box

Box `nervous-system-twn`, `~/factory/item672-patterns/tools/`, 2026-12-19. Disk at
install: 50,537 MB free on `/` (floor 8,000 MB). Nothing here was run on the GPU.

Both engines were identified first from the GitHub API, because the pip packages of the
same names are unrelated: `magnitude` on PyPI is a units library and `strata` is a
configuration framework.

## Strata

Repository `Niko1221/Strata` (C++, MIT, 65,957 stars), release `v0.2.34`, engine
`0.1.84`.

| artifact | bytes | sha256 | upstream |
|---|---|---|---|
| `strata-control-0.1.84-linux-x86_64.tar.gz` | 96,857,790 | `31dba1e9187041191e783fcfb5c0c9c1e65d96351fcad913d6f6f0851fc609c7` | matches `SHA256SUMS.txt` |
| `strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda12.tar.gz` | 875,716,206 | `2721617be69dc37159d8b0f6603126d2e87aea475c5521e9f6cdb6787a589e16` | matches `SHA256SUMS.txt` |

Unpacked under `tools/strata/`; `VERSION` reads `0.1.84`; the driver is the Python
`strata_cli/cli.py` with the CUDA 12 engine libraries beside it.

Invocation shape, read from the install: `PYTHONPATH=<install> python3 strata_cli/cli.py`
(exits 0; `--help` prints nothing), with the engine shared libraries (`libcublas.so.12`
and the rest) loaded from the same directory. The model is an argument to the control
CLI, not to the engine.

## Magnitude

Repository `magnitudedev/magnitude` (Rust, Apache-2.0, 22,390 stars), release
`@magnitudedev/cli@0.3.41`. GitHub publishes no checksum file for these assets, so the
sha256 below is what I computed from the download.

| artifact | bytes | sha256 |
|---|---|---|
| `magnitude-cli-only-linux-x64-gnu.tar.gz` | 89,448,257 | `51004206898269baace7049fdf2cf094bebda4ed4b4d46df5768fdf67bdcfa84` |
| `magnitude-icn-base-linux-x64-gnu.tar.gz` | 199,896,976 | `17dade6ce75482bd636b9fba5b117cc157714f3438bfe9483fc2881c72082b35` |

Unpacked under `tools/magnitude/`: `bin/magnitude-inference` (385,129,112 B,
`--version` prints `magnitude-inference 0.1.0`), `magnitude` (85,169,632 B, prints
`0.3.41`), `magnitude-service`, the model-planner catalog and the NVRTC runtime.

Invocation shape: `magnitude-inference {serve, doctor, version}` and
`magnitude {serve, status, hardware, app, ...}`. The model is a `serve` argument; no
model was passed.

## What is not established

- No model was loaded: a model operand is refused by owner floor R-M until the carve-out
  (item 678) lands, so there is no inference row from either engine.
- Their GPU paths were not exercised; the RTX 3060 is shared with live lanes.
