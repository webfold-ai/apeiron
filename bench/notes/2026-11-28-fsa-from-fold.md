# The finite automaton out of the fold: what worked, and the first unit

Criterion: none. This is a design note, not a receipt: it fixes the inventory and the build order
for a trichotomy finite-state model. Grade: `measured` for every fold row it cites; `model` for the
architecture and the projections. It does not claim a language result.

## 1. The 8B pair

Same host (OVH box, 8 vCPU EPYC Milan), same 8 threads, llama.cpp `049326a` `Qwen3-8B-Q4_K_M`
(GGUF file 5,027,783,488 B, tensor payload 5,021,827,072 B) against apeiron `nq8b-late-v4`
(1,023,456,080 B) with `skeleton-q6k-q4kembed.gguf` (867,740,256 B):

| phase | llama | ours | ours / llama |
|---|---:|---:|---:|
| prefill 1,827 | 36.13 s (50.6 tok/s) | 42.48 s (43.0 tok/s) | **1.176** |
| decode 128 | 45.90 ms/token (21.8 tok/s) | 73.72 ms/token (13.6 tok/s) | **1.606** |
| decode, draft 8 | — | 118.14 ms/token | **1.60× the plain path** |

That is the sequential set. The interleaved set gives 1.124 prefill (rounds 1.163 / 1.170 / 1.048)
and 1.608 decode; in round 3 llama is 11% slower on prefill and 4.8% on decode while ours prefill
moves within 0.2% and ours decode rises 1.4%, so the mean carries that spread and the paired median
is 1.16.

The byte advantage is **3.05× on weights** (2.75× accounted, 4.67 GB → 1.701 GB of traffic per
token); the reader runs at 23.2 GB/s against llama's 101.8 GB/s (the model is page-cache resident on
both). The product loses
by the difference. The 0.6B rows are fixture rows; the 8B product pair is this one host, and it is a
loss. The pack is `nq8b-late-v4`, 252 linears, 1.178785 b/w, the same artifact the Q2 0-shot screen
scored. Three runs per arm, interleaved, and the full split are in
`bench/cpu/1795814289-nq8b-pair.md`.

## 2. What worked in `fold`

| mechanism | the number | verdict |
|---|---|---|
| **Carry** — the growing KV read | `(a1)` 12/12 at 99 tok/s; `(j)` 7/12 at 90; `(b)` 8/12; `(g)` 3/12; `(k)` 0/12; `(f)` 0/12 at 78.9 % self-rep | **works**; the one mechanism that does |
| **Cold gather at depth** | `(j)` 124.7 = `(b)` 124.7 = `(a1)` 124.1 tok/s | **free** at this depth |
| **`(B,U)` one-pass fold** | countlm 3.97 vs a fair backprop head 6.48 bits/token at ~400×; byte-LM beats a 1.71M torch Transformer | **works** |
| **Spectral lift, no gradients** | 0.006085 heldout MSE vs Torch-JEPA 0.006249; r = 4 0.4141 vs random 0.0015 | **works** |
| **Spinor read reduction** | commutative monoid, deterministic; 1.36× the f32 form after the fix (1.52× before); `(a4)` 11/12 at 78.6 tok/s | **works** |
| **Address / store** | `AC2` passes; key erank 84–100 of 4096; true site ≤ top-64 on 95 %, median rank 13 | **works** |
| **Fixed-state rotor** (`rotorlm`) | 18 % at six bindings vs chance 17 %, softmax 35 %; unmoved by 200k steps or 16× state; binned | **fails** |
| **TTL weight lane** | 3.9× decode cost (124.7 → 31.9 tok/s) for an unchanged 10/11; capped 0.0915 bits/token | **fails** |
| **Query-independent eviction** | `(k)` 0/12 | **fails** |
| **Every paste / span read** | five variants, all below the no-paste carry | **fails** |
| **Fixed-`d` ridge carrying facts** | a rank argument, not tuning | **fails** |
| **Layerwise fold-trained features** | every depth worse than none; RMS-matched random `W` beats the ridge-fitted one | **fails** |
| **Training the semantic key** | fold-ridge 66 % vs untrained cosine 91 % | **fails** |
| **Count fold as the generalizer** | ~3,200× more state for the same bits/byte as a subsumed 0.5B | **fails** |

The table has one shape. **Accumulate wins; project, paste or rotate loses.** The algebra says why.

## 3. The trichotomy reading

One multiplication, three faces (`lrw.com`, *One multiplication, three geometries*):

```text
(a + bx)(c + dx) = (ac + σbd) + (ad + bc)x        x² = σ ∈ {−1, 0, +1}
N(z) = a² − σb²,        N(zw) = N(z)N(w),        N(flow(σ,t)) = 1
```

The transition of a finite-state model is an affine cell step

```text
h' = A·h + B·x,        A ∈ { I, flow(σ, θ(x)) }
```

and the three faces classify `A`. `A = I` is the accumulation — the `attnStep` of
`AttentionSpinor.lean` (`attnStep_apply`, `attnStep_compose`), the `(B,U)` fold, the carry. `A =
flow(σ, θ)` is the recurrence: for σ = −1 a rotation, for σ = 0 a shear, for σ = +1 a squeeze; with
`N(A) < 1` (elliptic) or the Euclidean operator norm below 1 (σ ≥ 0) it is a contraction, and
Lohmiller–Slotine says it forgets its initial condition exponentially. `rotorlm` was `A = flow(−1,
θ)` with `λ < 1` and no write of the keys: a forgetting state asked to recall. The bin is the
theorem's boundary, not a tuning failure.

Two further facts fix the read:

- **Channels.** For σ > 0, `e± = (1 ± x/√σ)/2` are idempotent, `e+·e− = 0`, `e+ + e− = 1`, and
  multiplication by `e+` keeps one channel and zeroes the other (`the_razor`,
  `proj_keeps_first_channel`). A projection *is* a lost channel; that is why every paste arm loses.
- **No `K` in the algebra.** Bilinearity forbids a discarding combinator (`idem_no_K`,
  `no_K_of_comm_assoc`). Universal computation is a separate term calculus. The model is an FSA by
  construction, and that is the target, not a limitation to work around.

## 4. The FSA and its bound

A finite state `h ∈ (Z/2^w)^k`, a finite alphabet, `h' = δ(h, x)`, `y = λ(h)`. No tape, no growing
KV, no unbounded recursion: the blog's unbounded tape is exactly the classic KV cache, and the 8B
pair above is what it costs.

The price of a bounded read is already a theorem. `bounded_support_gap` (unconditional in the
support `T`):

```text
|att − retained(T)| ≤ 2M · (Σ_all sc − Σ_T sc) / Σ_all sc
```

The error is the dropped mass, with no `n` in the bound; zero tail is exact
(`sparse_exact_on_support`, conditional on vanishing off-support scores). So the FSA design is not
"compress the state and hope": it is a bounded support whose tail is named. `(k)` (evict to a fixed
set) scored 0/12 because it had no tail bound; `(j)` (bounded read over a growing store) scored 7/12
because its tail was the store it did not read. The FSA asks for the version where the store itself
is bounded and the tail is the selection error — which is `(k)` with a *learned* selection, not a
query-independent one.

## 5. The first unit

The parabolic stream, because it is the `A = I` case, exact in integers, and already specified:

```text
num = (S, V),   den = (z, N)                    two cells, four lanes, fixed size
push(k, v):     num += (k·v, v);  den += (k, 1)  ring addition, no mul
read(q):        (1 + q·ε)·num / (1 + q·ε)·den    one ring mul each, then one ratio
```

Lean: `Nous.Model.ParabolicAttention` — `stateStep`, `stateOut`, `parabolic_streaming_exact`,
`linScan_eq`. Rust: a new `stream` module over `Cell<i64>` with checked lanes, `push`/`read`, and
the pairwise equality test.

Step 2's read is in the same module. `Channel::{Upper, Lower}` are the roots `r = ±1` of `σ = 1`,
and `Parabolic::channel` reads both cells at one: `(S + r·V, z + r·N)`, which is
`Cell::upper`/`Cell::lower` at `Sigma::Hyperbolic`. The two reads multiply to the norm form
(`ringNormForm_eq_upper_mul_lower`). Six tests beside the eight push/read tests: the roots square to
the face's sigma, the empty state reads zero, the channel equals the pairwise sums `Σ(k_i + r)·v_i`
over `Σ(k_i + r)` in `i128`, the read agrees with the cell accessors, the two lane reads multiply to
the norm form, and two lane overflows per channel. Grade `tested`; the committed extraction
predates the module move, so the stream has no `proved` grade until `proof/regen.sh` runs. Flipping
the upper channel to subtract (`checked_add` → `checked_sub`) turns four of the six channel tests
red — pairwise sums, cell accessors, norm-form product and the overflow cases; restoring turns them
green (`bench/cpu/1795816041-stream-container-logs/mutation.out`).

Build order, each Rust segment with its Lean spec before the next:

1. **Parabolic** (`A = I`): exact accumulation, one `i64` mul per lane.
2. **Hyperbolic** (`σ = +1`): the two channel reads of the same four lanes, `e±`,
   `attention_channel_form`.
3. **Elliptic** (`σ = −1`): the rotor, `ellipticStateScan`/`Out`; the contraction face.
4. **Dispatch** by σ: one sum type, `face_dispatch_*`.
5. **Bounded table**: `k` streams, a selection read, the `bounded_support_gap` tail.
6. **`(B,U)` read**: the weights solved once from the accumulated Gram; the fold is the training.

Step 1 is the smallest complete FSA: four lanes, one transition, one read, an exact theorem. It is
also the mechanism the fold's winning arms used. Steps 2–3 are the same shape on the other faces;
step 4 is the dial; step 5 is where the tail bound becomes a measurement.

The multi-stream container is `Streams` (`src/streams.rs`): a `u64 -> Parabolic` table over the
in-tree hashtrinity index, with `push_read` as the one-probe decode step. The measurement behind it
(`bench/cpu/1795816041-stream-container.md`) says the dense `Vec<Parabolic>` an automaton addresses
by state id is faster at every stride-1 row, 1.46–1.67× across the twelve rows. Across all random
rows the array wins 8 of 9 on the mean on both hosts (two of the laptop's eight wins are inside its
spread); the table wins the 4,096-key × 512-stride row, where the
direct array is 64 MiB (0.87 box, 0.50 laptop), and three ordered laptop rows. So the state vector
is the cell array, and the table is the container for a sparse key space whose direct array would be
tens of MiB — at the measured cost of 1.03–2.07× on the random rows the array wins.

## 6. What this does not cover

No language model, no 7B run, no Aeneas extraction of the new segment yet. The fold rows are from
the `fold` tree on other hosts; the 8B pair is this box, 8 threads, three runs per arm, interleaved.
The FSA viability number — how much of `(a1)`'s 12/12 a bounded table keeps at a fixed byte budget —
is the first measurement the design owes, and it has not run.
