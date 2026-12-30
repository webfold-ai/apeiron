# MoE cold-tier micro-benchmark (mixed quantization)

| | |
|---|---|
| checkpoint | synthetic, 4 layers x 32 experts, k = 2, n_embd = 512, n_ff = 1024 (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |
| ladder | HOT (top 25 % by access count) Q8_0; WARM (next 35 %) Q4_K; COLD (tail) PQ2_0; mixed-lean: HOT Q4_K, WARM Q2_K, COLD PQ2_0 |
| decode | 64 greedy steps x 3 passes per arm, tier cold per pass, prerouter on unless the arm says carried |
| CPU | AMD Ryzen 9 9950X3D 16-Core Processor |
| git HEAD | polar |

| arm | tok/s mean | min | max | reads/pass | ssd bytes/pass | ppl | ppl delta (ln) | hit rate |
|---|---|---|---|---|---|---|---|---|
| f16-carried | 28.62 | 28.50 | 28.83 | 875 | 2753560576 | 1.488e34 | +0.000 | 20/384 (5.2%) |
| f16-ridge | 31.93 | 31.46 | 32.62 | 789 | 2483027968 | 1.488e34 | +0.000 | 103/384 (26.8%) |
| f16-polar | 27.54 | 27.31 | 27.79 | 875 | 2752512000 | 1.488e34 | +0.000 | 21/384 (5.5%) |
| q8_0-uniform | 53.95 | 52.45 | 54.78 | 775 | 1295155200 | 1.488e34 | -0.000 | 122/384 (31.8%) |
| q4k-uniform | 76.65 | 75.40 | 77.34 | 686 | 606928896 | 1.488e34 | -0.000 | 209/384 (54.4%) |
| mixed | 69.12 | 68.53 | 69.48 | 707 | 720527360 | 1.488e34 | +0.000 | 189/384 (49.2%) |
| mixed-lean | 85.17 | 83.88 | 86.84 | 653 | 396288000 | 1.488e34 | +0.000 | 243/384 (63.3%) |

Determinism (Thinking Machines, Defeating Nondeterminism in LLM Inference): the executing path is fixed-order integer arithmetic — the chunked matvec splits output rows, never the reduction dimension, and the cold records are immutable content-addressed bytes — so the same expert fetched from SSD or staged from RAM yields the same logits bit for bit. Each arm asserts its three passes replayed identical logits; the F16 arms additionally assert identity with the RAM reference. Quantized arms change numerics by design and report the perplexity delta against the F16 reference targets instead.

Footprint: measured payload bytes per expert (gate+up+down) and what a full expert table of the same shape costs at 128 experts x 48 layers, against a 12 GiB RTX 3060 pool and a 64 GiB RAM budget.

| layout | bytes/expert (measured) | table at 128x48 | fits 12 GiB VRAM | fits 64 GiB RAM |
|---|---|---|---|---|
| f16 | 3145728 | 18.00 GiB | no | yes |
| q8_0 | 1671168 | 9.56 GiB | yes | yes |
| q4_k | 884736 | 5.06 GiB | yes | yes |
| pq2_0 | 417792 | 2.39 GiB | yes | yes |
| q2_k | 516096 | 2.95 GiB | yes | yes |

Perplexity over the fixed pseudo-data targets. The F16 arms are asserted bit-identical to the RAM reference; the quantized arms change numerics by design and their perplexity delta is the quality metric. The predictor is a cache hint; the executed routing stays route_topk on the true logits.
