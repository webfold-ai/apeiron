# MoE cold-tier micro-benchmark

| | |
|---|---|
| checkpoint | synthetic, 4 layers x 32 experts, k = 2, n_embd = 512, n_ff = 1024 (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |
| cold bytes | 402653184 expert payload bytes in the store; the RAM layout holds all of them, the tier 12582912 |
| decode | 64 greedy steps x 3 passes per layout, tier cold per pass |
| CPU | AMD Ryzen 9 9950X3D 16-Core Processor |
| git HEAD | 4dd8b43 |
| publish | 128 experts sealed in 0.87 s |

| layout | tok/s mean | min | max |
|---|---|---|---|
| static RAM (all experts resident) | 91.06 | 90.87 | 91.37 |
| tiered SSD (budget, carried-selection prefetch) | 27.38 | 27.15 | 27.51 |

Perplexity over the fixed pseudo-data targets (synthetic checkpoint, last pass): 14877549655556737046511978404642816.0000. The two layouts' logits are asserted bit-identical, so the number is one number: it witnesses that the tier changes no bits, not model quality.

Tier stats, last pass: 875 SSD record reads, 21 cache hits, 384 prefetches enqueued, 384 completed, 0 refused, 871 evictions, 12582912 staged bytes (3.1% of the resident table).
