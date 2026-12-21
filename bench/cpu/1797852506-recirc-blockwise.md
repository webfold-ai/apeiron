# Recirculation: the blockwise two-stack prefill

Criterion: none of GOAL.md's acceptance rows applies. The rows name no inference-time activation dial, and the nearest (quality and turn latency) do not move because the dial is off by default. This receipt advances the Orca item bound to Operately `orca-item-743-fix-round-D50bVeqHVfmp2QkM7XpUHM` [receipt: the Operately task record]. Grade: `measured` for the box timings, `tested` for the pins, `model` for the layer-count model.

Result: the dial now runs the paper's blockwise form [claim paper 2608.17981v3]. For a block of K tokens the first pass over the layers up to the source is one batched pass, the L2 mixture is applied to every column, and the layers from the destination run again over the rewound KV. A block of one is the exact reference form, unchanged.

## The two forms

| form | per token | cost |
| --- | --- | --- |
| sequential (reference, K = 1) | first pass `0..=s`, mixture, rewind, second pass `d..L` | `(s+1) + (L-d)` layer applications at k = 1, every weight byte re-read once per token |
| blockwise (K > 1) | first pass `0..=s` over K columns, mixture per column, rewind to the block base, second pass `d..L` over K columns | the same `(s+1) + (L-d)` layer applications, each amortised over K columns, weight bytes read once per layer per block |

The blockwise result is the paper's approximation [claim paper 2608.17981v3], not a second method: within a block a token's first pass reads an earlier same-block token's first-pass rows at the layers from the destination to the source, where the reference reads its second-pass rows. Blocks stay serial because the next block's first pass must see this block's second-pass rows. The paper's "two stacks in parallel" is the wavefront of the top of one block and the bottom of the next; running it sequentially (bottom, top, next bottom) gives the same rows, because the wavefront only orders the top before the next bottom reads it.

## The rows

Machine: OVH box, 8 vCPU EPYC Milan, `nervous-system-twn` [real host]. A second recirculation lane ran on the same box during these runs, at load average in the teens, so the walls carry contention and the ratios are paired same-run values [real /proc/loadavg]. Kernel `Q8Act`. Fixture `qwen05b-Q8_0.gguf`, Qwen2.5-0.5B Instruct [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]. Command:

```sh
APEIRON_MODELS=<models/gguf> recirc_sweep --fixture qwen05b-Q8_0.gguf --probe
```

Prefill of 256 tokens, one probe run, the internally consistent one [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]:

| pass | wall | tok/s | ratio to dial off |
| --- | ---: | ---: | ---: |
| dial off | 5.814 s | 44.0 | 1.00x |
| dial on, K 1 | 10.810 s | 23.7 | 1.86x |
| dial on, K 32 | 8.778 s | 29.2 | 1.51x |
| dial on, K 64 | 8.911 s | 28.7 | 1.53x |
| dial on, K 128 | 7.508 s | 34.1 | 1.29x |

A second run under heavier load gave the block-of-one pass at 2.47x and a contended dial-off baseline, so the ratios are quoted with their load [real /dev/shm/recirc-w648dfb99/probe.log].

The layer floor is the applied layers over the stack's layers, `((s+1) + (L-d)) / L = 31/24 = 1.29x` [projection: this pair on this fixture's layers]. The widest block is at it within the run's noise; the middle widths are a fifth above it [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e].

The earlier prefill reading in the tens of times is superseded [real the reviewer's Stage C receipt]. It is the sequential form's cost, whose second pass re-reads every weight once per token, so it grows with the weight bytes per token, not with the layer count.

Decode is unchanged from the reference form, because a single-token call is one block of one and the block width cannot reach it [projection: the block loop]. The previously measured decode band stands at 1.25x-1.70x slower, median 1.35x, against the 1.333x layer model [real the Stage C receipt]. This run's decode samples were contention-dominated, spanning several times across runs of the same work, and are not a rate [real /dev/shm/recirc-w648dfb99/probe2.log, probe4.log].

## The pins

- `tested`, `engine_recirculation_prefill_equals_stepwise`: with the block at one, the blockwise pass equals the token-at-a-time step [synthetic: write_synth_gguf].
- `tested`, `engine_recirculation_blockwise_alpha_zero_is_the_baseline`: at alpha zero and block four, the second pass reproduces the first, so the batched pass equals the plain forward bit for bit over eight tokens; this is the pin that the multi-column pass changes no arithmetic by itself [synthetic: write_synth_gguf].
- `tested`, `engine_recirculation_blockwise_is_deterministic`: block four over eight tokens returns the same result across independent loads [synthetic: write_synth_gguf].
- The dial-off pin: the recirculation branch is taken only when `EngineConfig::recirculation` is `Some`, and the existing suite passes unchanged with it `None`.
- The counting pin: activation-only, no weight changed; `engine_recirculation_leaves_the_model_file_unchanged` reads the fixture before and after three dialed steps and asserts it byte-identical [synthetic: write_synth_gguf].

## The divergence from the reference at the wider block

Same fixture, same tokens, outputs of `prefill_tap_cols` at block one and block thirty-two: max column relative L2 `3.755e-2`, max element difference `1.509e10` Q32.32 units, about `3.51` real units [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]. That is the blockwise approximation's measured size on this model and pair, not a bound derived from alpha. It is why the wider-block rows are a cost result and not a quality result: the pre-registered perplexity experiment runs at block one, where the form is exact.

## What this does not cover

- The device rows: the GPU dial is not implemented (`GpuDecode` is a recorded command buffer of fixed nodes), so nothing was measured on the 3060 under the item 523 lease or the 3090 Ti; the identity pin is host-only.
- The 27B and 35B rows: both are refused by the engine, the hybrid stack's softmax-only suffix is one layer and the 35B shard has no split support, recorded on item 743 [other_checkpoint: the Bonsai 27B and Qwen4-35B files].
- Perplexity at a wider block: not a quality claim; the divergence above is the only number.
- Lean extraction: not run in this session; the dial adds engine symbols to an extracted file, so `proof/regen.sh --check` is owed at the maintainer gate, item 725.
