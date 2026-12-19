# The Q2 refit: what the campaign needs, and what is missing

The 1.00 b/w point is refuted for the current upstream factor set and its rank-64 trims, and the
rank allocation was the last lever inside that 1-bit sign-factor family
(`bench/cpu/1796027574-nq8b-trim-alloc.md`). Every lever on that set is measured and closed:

| lever | result | receipt |
|---|---|---|
| uniform rank-64 trim, 0.996410 b/w | 14.171265 PPL, 1.8719× Q4; 0-shot 0.6802× | `1796019241-nq8b-share.md`, `1796026439-nq8b-head-skeleton.md`, `1796027574-nq8b-trim-alloc.md` |
| same bytes, spare the late block | 13.996580 PPL, 1.8489×; 0-shot 0.6937× | `1796027574-nq8b-trim-alloc.md` |
| same bytes, spare the early block | 13.917270 PPL, 1.8384×; 0-shot 0.6959× | same |
| untrimmed 1.018855 b/w control | 12.247327 PPL, 1.6178×; 0-shot 0.7320× | same, `q2-ctrl.out` |
| component order (cut the smallest) | 3.8 % less diagonal energy than the suffix cut; a proxy, not a PPL bound | same, `rank-energy-64.out` |
| residual planes at 1.178785 b/w | 0-shot 0.7534×, refuted | `1794937300-nq8b-q2-rented-host.md` |

The bars are 1.5× Q4 PPL (7.570416) and 0.90× Q4 0-shot (0.740000, the same-binary replay). The
best measured 1.00 point is 1.8384× and 0.6959×. The ratio gap to 0.90 is 0.220; the
early-vs-uniform allocation moves it by 0.0158 (0.0117 mean accuracy; paired flips 18–11, exact
p 0.265) and the late-vs-uniform one by 0.0135 (0.0100; 12–6, p 0.238). A refit is the only path
the receipts leave open; this note pins it.

The 15.7 % truncation cost is not the refit's cost. The upstream factors are fitted at 1.018855 b/w
and the 1.00 packs truncate them; the campaign's dump allocates rank at `APEIRON_NQ_PPM=1000000`
(and the standalone driver at `nq_fit --bits-ppm`), so the refit does not fit above the cap and
cut. The 0-shot is the bar that decides it.

## The pipeline

`tools/nq_campaign.sh` orders the reference stages, each an ignored test:

```
stats  calib_diag_write, calib_onorm_write   tests/learn_calib.rs
dump   nq_dump_write                          tests/learn_calib.rs
block  block_loop                             tests/learn_block_tune.rs
kd     kd_fit                                 tests/learn_kd.rs
ppl    examples/ppl.rs
```

The block loop and KD need a Vulkan device with cooperative matrices; `nq_fit --require-device`
exits 1 without one. The two statistics are the reference preconditioners: the mean input Gram
diagonal `g{l}.{tag}.{gram}.diag.i64` and the mean squared output gradient
`g{l}.{tag}.{kind}.o_norm.i64`. The in-tree `calib_diag_write` / `calib_onorm_write` compute them
with two whole-model CPU backwards per sample; at 128×2048×8B that is **~28 h on the CPU**
(`bench/gpu/campaign/stats.sh:7-9`), so on an 8 vCPU host it is not a campaign stage. The
statistics come from NanoQuant's own `collect_stats(strategy='online')` on the L4
(`bench/gpu/campaign/import_stats.py`), written into the same two cache files; the base's id table
is checked against `get_calib_loader` and rewritten when the draws differ, so the statistics and
`calib_ids.i32` describe the same samples. The two draws do differ: the first stats run prints
`tape matches drawn loader: False` and rewrites the base's dense id table
(`bench/notes/q2-refit-logs/l4-stages.log`). The receipt names the preconditioner's provenance
(imported, not computed by the in-tree pass).

## Prerequisites

| item | state | how it is produced |
|---|---|---|
| teacher `Qwen3-8B-Base` | **present** `823eedf4…` | the checkpoint is pinned by the skeleton's `general.base_model.0.repo_url`; the official `Qwen/Qwen3-8B-Base` safetensors (5 shards, ungated) convert to BF16 GGUF with `~/llama.cpp/convert_hf_to_gguf.py --outtype bf16` at `049326a`; 16,388,043,552 B, converted on the L4 from the 16 GB snapshot (`bench/notes/q2-refit-logs/l4-convert2.out`) |
| calibration base `calib.s128.kld` | **present** `8b1a1674…`, 39,721,601,556 B (`bench/notes/q2-refit-logs/calib.s128.sha256`) | 128 samples × 2048 tokens from wikitext2 **train**, in `_logits_` format: 8-byte magic, `n_ctx`, `n_vocab`, `n_chunk` u32, then `n_ctx·n_chunk` u32 token ids. `KldBase::open` reads only the header and token block; the per-chunk row blocks are never read by the calibration consumers (`src/learn/fold/stats/kldbase.rs`, `tests/learn_calib.rs::base_tokens`) |
| tokenizer | present `9ac67dd6…` (score) and `c0382117…` (base) | `~/models/qwen3-8b/tokenizer.json` on the box scores the packs; `~/models/qwen3-8b-base/tokenizer.json` on the L4 draws the calibration samples (`bench/notes/q2-refit-logs/l4-stages.log`) |
| skeleton | present `4a1978ce…` | `~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf`, the same-precision score skeleton |
| calibration walls | present | `~/models/wiki.test.raw` is the score stream; the calibration stream must be wikitext2 **train**, not this file |
| GPU host | **restored, on-demand** | GCP `infrastructure-499103`; `GPUS_ALL_REGIONS` is 1 (one GPU total). Spot L4 is `STOCKOUT` in `us-central1-a` and `-b`; `nq-fit-l4` runs on the standard provisioning model in `us-central1-b` (g2-standard-8, 8 vCPU, 31 GB, 150 GB disk), driver 580.178.04 for 7.0.0-1018-gcp. An A100 40 GB is the faster host the 24 h cap needs, but `NVIDIA-A100-GPUS-per-project-region` is 0 and the quota preference `a100-us-central1` was denied (`grantedValue 0`). The disk was 96 GB; grown online to 150 GB because the layer checkpoints are 0.73 GB each and the preflight's stream pair is 8.6 GB. The Nov 30 `libnvidia-gl-580` install removed the `linux-modules-nvidia-580-server-open-*` packages, so a recreated instance booted without the kernel module; `linux-modules-nvidia-580-open-gcp` and `nvidia-utils-580` are installed and Vulkan reports the L4 again. vast.ai is at −$4.33 and OVH's MCP API returns 401, so GCP is the only funded host |
| Vulkan | **verified on the L4** | `VK_KHR_cooperative_matrix` revision 2 on the NVIDIA device, apiVersion 1.4.312. The driver's ICD initializes **only with an X display**: `libGLX_nvidia` returns `VK_ERROR_INITIALIZATION_FAILED` from `vk_icdNegotiateLoaderICDInterfaceVersion` headless. `Xvfb :99` runs as a systemd unit; commands run with `DISPLAY=:99` |
| 36-layer block range | **fixed** | `tools/nq_campaign.sh` hardcoded `APEIRON_NQ_BLOCKS=0..28` (half-open, blocks 0–27); it now takes `--blocks`, and the 8B runs `--blocks 0..36` |
| wall gate | **measured, refuses 24 h** | `tools/fit-budget.py --iteration-seconds 418.5 --iters 400 --cap-hours 24` prints `refuse: 46.50 h > 24.00 h` (`bench/notes/q2-refit-logs/l4-fit-budget-24.out`). Block 0's 4650.3 s splits into 1823.0 s of ADMM over 400 iterations (4.56 s per iteration for its seven linears) and 2827.3 s of fixed nonfact/fact tuning. Over 36 layers that is 164.1 s per outer iteration (18.23 h at T=400) plus 28.27 h of tuning = **46.50 h**. The `down` anchor of 2.4 s per 100 iterations did not hold on this host: the measured `down` ADMM is 1.30 s/iteration, 54× the anchor |

## Preflight

Block 0 ran on the L4 at the campaign's T: 128 samples × 2048 tokens, `APEIRON_NQ_BLOCKS=0..1`,
ADMM 400, eight epochs, host streams, `PACK_ONLY=0`. It exits 0 (`== stages done`), writes a
24,011,584 B `pack-l0.nqp` at 0.995619 b/w (`74334122…`), and prints the 8-token smoke.

| linear | recon norm | ADMM s |
|---|---|---|
| `q_proj` | 0.3219 | 131.48 |
| `v_proj` | 0.3384 | 23.63 |
| `o_proj` | 0.2878 | 120.65 |
| `k_proj` | 0.3362 | 22.89 |
| `gate_proj` | 0.2209 | 502.46 |
| `up_proj` | 0.2422 | 503.14 |
| `down_proj` | 0.3310 | 518.71 |

Every norm lies in 0.22–0.35; `gate_proj` at 0.2209 is the low edge, 0.0009 above the floor. The
8-token PPL (`6405.435194` on 7 tokens, the BF16 teacher and the base tokenizer) is an execution
check, not a quality signal: the pack is one layer. The wall is `BT l00 round total 4650.3 s`;
the full log is `bench/notes/q2-refit-logs/l4-preflight.log`.

The wall refuses the 24 h cap (46.50 h), and the campaign is not launched. The faster-host route
is closed: the project's only GPU quota is the L4, and the A100 request was denied. The options
are a cap above 46.50 h on this L4, or a funded non-GCP host at the same T.

## Order

1. Convert and hash the teacher; build `calib.s128.kld`; verify the token block against the
   tokenizer on one sample.
2. Build `--features gpu` on the L4 and confirm `limb device: present` under `DISPLAY=:99`.
3. Import the reference statistics (`import_stats.py`) and run the dump at `APEIRON_NQ_PPM=1000000`.
4. **Preflight**: fit block 0 with `--blocks 0..1` at the campaign's T and score 8 tokens on the
   one-layer pack. Stop on `norm: OutOfRange`, a nonzero exit, a recon `norm` outside 0.22–0.35 on
   any linear (the test's `ADMM weight recon error` line; `nq_fit`'s `admm_loss` is the example
   path's form of the same check), or a CPU-only build.
5. Measure the per-iteration wall on the host, run `fit-budget.py`, then run the block loop
   `0..36` (half-open: blocks 0–35) and the KD stage.
6. Judge on the six-task 100-item screen and the ctx-2048 PPL, both against the named Q4_K_M file
   (`d98cdcbd…`, 7.570416, 0.740000).

## Checkpoints

The block loop is resumable at the unit, not only at the block: each phase saves its parameters and
a `state` file, and a finished layer writes `l{l}/done`. Restarting the same `--blocks 0..36`
command loads the first unfinished unit and re-advances the teacher streams of the finished layers
(9 s each); a preempted spot instance restarts in place because the boot disk persists. The pack is
written only when all 36 `done` markers exist, so a partial run cannot ship a mixed pack.

The L4's service account has no storage scope, so the GCS copy goes through 12 h signed PUT URLs
signed by the laptop. `bench/notes/q2-sign-urls.sh` installs `~/q2-urls.sh` on the host and is run
again every 10 h; `bench/notes/q2-checkpoint.sh` runs on the host and uploads the cache/dump tar,
`pack-l0.nqp`, `pack.nqp`, `q2-stages.log` and `base.sha256` every 5 min, re-sourcing the URL file
each round so a refresh takes effect. The uploader is a backup, not the resume path: the disk holds
the checkpoints.

The preflight (`--blocks 0..1`) leaves layer 0's `done` marker and `pack-l0.nqp`; the campaign
reuses them.
