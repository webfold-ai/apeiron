# item 723 kernel receipts

Head: `70b28f63` (branch `yokoszn/item723-pinned-exp`) plus this round's change: the validator
list in `nous/tests/attn_read_spirv_val.rs` no longer feeds the contract probe to `spirv-val` (its
`Invariant` (18) decoration sits on instruction results on purpose — the item 720 pattern, which
the validator refuses and no relaxed rule admits; a legal rewrite would change what the probe
measures, the driver's treatment of that decoration), and the 13 remaining modules are accepted at
this head. The commits before it: `3b16ea52` the pinned exp, the host twin and the device read over the
carriers (the fused form, withdrawn); `ab69de5d` `NoContraction` as Decoration 42, the separate
roundings restored, the one-line adoption; `560e2de0` the receipts at that head; `8c6ddbca`/
`fb5217f1` the merge of main `ef192fb0` (item 719's carriers); `c861fa25` the `(z + M) − M` probe
both ways and the gates' retried hold; `b09a7cbf` the merge of main `a4754ab8`; `70b28f63` the
post-merge check.

The RTX 3060 receipt (`3060/gpu_attn_read_exact.txt`) is `run7` at this round's head: 5 passed, the
exhaustive exp oracle 0 differing over 2^32, binary sha256 `09e04f5f…`. The RTX 3090 Ti's
(`3090ti/gpu_attn_read_exact.txt`) are `run4` at `ab69de5d`'s tree, taken before that host stopped
answering SSH; they are not re-taken and this README does not carry them to this head. The device
receipts' first lines name the host, the device, the driver and the capture; the box and the 3090 Ti
host hold copies without `.git`, so a receipt may say `head: no-git` and this README names the head.
`$HOME` and `$HOME` are the neutral placeholders for the run's home directory (item 663); `$HOST`
for the hosts' names.

The capture is the item 720 capture, `bonsai-capture-v1.bin`, sha256
`9b4490db3a8ac106f7185c70a5c5caa7a7d4266d635675c404092f45d8d646a8`, of the chain's artifact
[real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23], staged on both hosts and
asserted by every test through `ITEM720_CAPTURE` / `ITEM720_CAPTURE_SHA256`. The rows the read is
checked on are the attention layer's post-RoPE query, key and value rows (8 tokens), cycled to 128
and 2,062 positions — the values real, the count the context's.

## The claim → file map

| claim | receipt |
|---|---|
| THE PIN: `exp_pinned` is `engine::exp_f32_scalar`'s arithmetic step for step; over the 2²⁴ sample the two differ on 342 of 16,777,236 inputs, every one the device's flush of a subnormal output [synthetic] | `host-pins.txt` (`exp_pinned_is_the_engine_exp`) |
| the stated accuracy: max 1.19e-7 relative = 1.00 ulp of binary32 against libm over 8.7 M normal outputs [synthetic] | `host-pins.txt` (`accuracy_against_libm`) |
| the device exp module: 145 instructions, 12 products, 8 sums, 2 differences, every one `NoContraction` (Decoration 42), no `OpExtInst` (no `Exp`, no `Fma`), no `Invariant`; the read modules: the one `OpExtInst` is the maxima's `FMax`, every float operation `NoContraction` [synthetic] | `host-pins.txt` (`the_device_exp_is_the_spec_s_operations`, `attn_read_module_walks_with_float64`, `the_read_module_calls_no_library_but_fmax`) |
| every kernel module of the change validates under `spirv-val --target-env vulkan1.1` (SPIRV-Tools v2025.3, built on the box from the tag the pinned glslc reports): 13 modules accepted — 9 carrier pairs at the capture shape, the f32 carrier at the Bonsai 48/16 × 128 shape, the exp oracle kernel, the exp probe, the accumulation probe. The contract probe is deliberately NOT in the validated set: it decorates INSTRUCTION RESULTS with `Invariant` (18), the item 720 pattern, which the validator refuses (Invariant is a variable-only decoration) and which no relaxed rule admits; a legal rewrite would change what the probe measures (the driver's treatment of that decoration), so its invalidity is the measurement and the device receipt, not the validator, is its evidence [synthetic] | `gates/spirv-val.log` |
| THE ORACLE: the device's `exp_pinned` is the host's over every binary32 pattern once — 4,294,967,296 patterns, 0 differing (16,777,214 NaN inputs; 1,020,351,409 zero outputs, 0 subnormal, 1,020,169,705 infinite) on the RTX 3060 (37.6 s, `run7` at this head) and the RTX 3090 Ti (59.5 s) [synthetic] | `3060/gpu_attn_read_exact.txt`, `3090ti/gpu_attn_read_exact.txt` (`VERDICT exp`) |
| the device read is the host twin (the chain's `host_attention` with the one line) bit for bit over the chain's f32 K/V carrier — 0 of 192 / 3,072 / 49,488 f64 exponentials, 0 weights, 0 of 6,144 output words at 8 / 128 / 2,062 positions — on both cards [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`VERDICT f32 K/V n=8 / 128 / 2062`) |
| the device read over apeiron's device planes — the int8 K plane (per-8-block scales) with f32 / f16 / int8 V, the int4 K plane (`i4_nibble_slot`, per-32-code scales) with f16 / int8 / f32 V, packed from the same rows at position stride `tmax = n + 3` — is the host read of the SAME decoded rows bit for bit at every length: 21 BIT-IDENTICAL verdicts a card [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`VERDICT int8 K plane …`, `VERDICT int4 K plane …`) |
| a carrier's own distance from the f32 K read of the same rows is the carrier's quantisation, stated: the int8 K plane `0.001` (f32 / f16 V) to `0.003` (int8 V) relative to max |out|, the int4 K plane `0.025`–`0.026` [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`the carrier's own difference`) |
| the counting pin: 0 f32 expansions through every plane's read (`expand-count`) [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`counting pin`) |
| the host reference's change: the twin with the pin against the chain's libm form on the same rows is 2 / 4 / 100 ulp of max |out| at 8 / 128 / 2,062 on the 3090 Ti host and 1 / 2 / 27 on the box (the two hosts' libms differ by an ulp class; the twin is the same words on both) — the item 720 class, now the same on both sides of the read [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`against the chain's libm form`) |
| THE DEVICE FACTS: `NoContraction` (42) is honored — `a·b + c` with the product and the sum decorated comes back apart on 4,096 of 4,096 inputs where the forms differ, in binary32 and binary64, on both cards; the read's phase C written with separate roundings comes back separate on 261 / 261 and 228 / 228 cells at 8 and 128 positions; a denormal input reads as 0 (DAZ) and a denormal result is 0 (the exhaustive oracle's one differing range under a non-flushing host) [synthetic] | the same two files (`CONTRACT`, `ACCUM`, `DENORMAL INPUT`) |
| THE REDUCTION'S `(z + M) − M`, MEASURED BOTH WAYS IN ONE KERNEL on the RTX 3060, over 4,096 `x` from a ladder over both signs of the admitted range (the receipt's "over the 0 x rows" names the empty fma-differing search; the 4,096 rows each carried a ladder `x`): under `NoContraction` (42) the exact round-to-nearest-even in 4,096, simplified to `z` in 0; under `Invariant` (18, the item 720 constant) exact in 0, simplified to `z` in 4,096 — the measurement behind the reduction's integer detour (`n` from the bits of `t`), and the reason the item 720 kernel's products were contracted [synthetic] | `3060/gpu_attn_read_exact.txt` (`CONTRACT f32 … (z + M) − M`) |
| the read's rows, the device idle under the lease, the mean of three 7-run sets (the spread printed in the receipt): RTX 3090 Ti device f32 K/V 82.2 / 938.2 µs at 128 / 2,062 positions (device-active 58.4 / 914.4), int8 planes 95.8 / 1,107.2, int4 planes 94.5 / 1,094.6; host twin 390 / 7,304 µs sequential, 612 / 1,342 µs heads across 32 threads (the host idle). RTX 3060 (`run7` at this head) device f32 K/V 104.0 / 1,082.6 µs (60.4 / 977.9), int8 planes 95.2 / 1,031.0 (58.4 / 975.9), int4 planes 93.4 / 1,021.8 (57.3 / 961.5); host twin 981.5 / 12,323.1 µs sequential, 629.4 / 2,895.5 µs heads across 8 threads — the box's CPU was shared with other lanes' builds during the hold, so the 3060 host rows are upper bounds and its wall spread reaches 13.5 % on the f32 K/V row [real ededc9fc0a8a, split ededc9fc0a8a, like-for-like on one split] | the same two files (`ROW`) |
| the 2K prefill's reads, projected from the rows (`t = a + b·p` over the three points × 16 attention layers × positions 1..=2048): 3090 Ti device f32 K/V 15.7 s (int8 planes 18.4 s), host twin 31.1 s heads-across-threads, 117.8 s sequential; 3060 (`run7`) device f32 K/V 18.3 s (int8 planes 17.2 s), host twin 55.0 s heads-across-threads, 204.4 s sequential (upper bounds) [projection] | the same two files (`PROJECTION`) |
| the contributor gate on the 3060 box at this head (rustc 1.96.0, the de facto toolchain): check, fmt, clippy (`-D warnings`), check-claims, book-check rc 0; the validator test green: 13 modules accepted (`spirv-val.log`, the contract probe excluded as its own row says). The gpu lib suite UNDER THE LEASE at the head, run from the freshly built COPIED binary (`$HOME/factory/item723-bin/nous-libtests`, sha256 `3036…`, never the shared target's path): 872 passed, 16 failed, 74 ignored (`gates/gpulib.log`); the earlier shared-target run, 866 passed / 22 failed, is kept beside it as `gates/gpulib-stale-binary.log` (the hazard record: the shared target served a stale binary); the 16 are exactly item 717's `gates/base/failing-at-head.txt` gpu list (the box's non-pinned-glslc `*_spirv_is_the_glsl` byte comparisons, `kv_seed_k4_writes_the_cpu_pack`, the attn_kd / attn_bwd / block_mask / kd_head device tests), none in this item's modules. The loader tests 5 passed and the kv4 suite 8 passed, 0 failed from the same copied binary (`loader.log`, `kv4.log`; the gate's earlier shared-target attempt timed out at 900 s, rc 124). On the 3090 Ti host clippy (rustc 1.100.1) flags a pre-existing `as_chunks` lint at `src/crt_complex/gpu_spv.rs:101`, outside this diff (the repo pins no toolchain; item 719's README records the same). The serving crate's identity table and chain pin are owed at the item 710 merge result | `gates/*.log`, `gates/summary.txt` |

## The leases

- RTX 3060 (`3060/lease.log`, `lease-run.sh`): the item 523 bench lock, `flock -w 1800` on fd 9, the
  held fd's inode equal to the path's current inode, the holder pid found in `/proc/locks`, the
  device asserted, the 900 s gap from the last release of ANY lane on the device (the item 7xx lease
  logs), a foreign holder waited out and the gap kept after it, one binary per hold, the binary run
  with fd 9 closed. Every hold of the lane is in the log, the refused and the failed ones included:
  the first two holds ran a kernel whose binding slots collapsed (`F32/F32` bound three buffers to
  one slot — the zeros in `run1`/`run2`, fixed before any receipt was kept); the exp oracle's
  first runs failed on the driver's denormal flush (86,961 patterns) and on the leaked buffers of a
  per-chunk upload, both fixed; the receipts kept are `run5`'s.
- RTX 3090 Ti (`3090ti/lease.log`, `hold-3090.sh`): a per-run `flock` on the host's own lock file,
  the device asserted and idle, one binary per hold, fd 9 closed; the diagnostic holds of the
  session (the taps, the contraction probe under Decoration 18 and under 42) are in the log beside
  the kept `run4`.

## Notes on the receipts

- The item 720 kernel's `DEC_NO_CONTRACTION = 18` is `Invariant`; under it the driver contracted
  every product into a fused multiply-add (`CONTRACT` in the earlier `3090ti/*.txt` of this lane's
  working logs: 4,096 of 4,096 fused). The first commit of the PR adopted the fused form on the
  strength of that measurement; the second restores the chain's separate roundings once the
  decoration is 42 (`CONTRACT … under NoContraction (Decoration 42): device == separate 4096`).
- The 3090 Ti host was idle for its rows (0 % GPU, 13 GiB free); the box shared its CPU with other
  lanes during the 3060 hold (the host-twin rows there are upper bounds; the device rows are
  unaffected).
- The committed glslc SPIR-V (`nous/src/gpu/spirv/*.spv`) is untouched; the gpu lib suite's
  `*_spirv_is_the_glsl` byte comparisons run with the pinned glslc on `PATH` (`env.sh`).

## What this does not cover

- The serving crate's identity table and its chain pin are owed at the item 710 merge result.
- The step: the 709 lane wires the read into the chain (one line on the host, the kernel on the
  device) and measures the 2K prefill; the projection here is from the read's own rows.
- The device's denormal mode (results and inputs flushed) is stated and mirrored, not changed.
- The engine's f32 attention core keeps `exp_f32_scalar`; `exp_pinned` is that function plus the
  flush, and an extracted body changes through the maintainer gate.
