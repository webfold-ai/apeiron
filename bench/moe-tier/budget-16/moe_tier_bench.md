# MoE cold-tier micro-benchmark

| | |
|---|---|
| checkpoint | synthetic, 4 layers x 32 experts, k = 2, n_embd = 512, n_ff = 1024 (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |
| cold bytes | 402653184 expert payload bytes in the store; the RAM layout holds all of them, the tier 50331648 |
| decode | 64 greedy steps x 3 passes per arm, tier cold per pass |
| CPU | AMD Ryzen 9 9950X3D 16-Core Processor |
| git HEAD | 057b60a |
| publish | 128 experts sealed in 0.84 s |
| prerouter seed | foldtrain-face ridge (λ = 1e-3·tr/d), one pass, 48 train steps of 64, 3 of 3 pairs fitted (0 refused, carried there), fit 67 ms, max f16 quant error 7.648e-2, f16-range clamps 0 |

| layout | tok/s mean | min | max |
|---|---|---|---|
| static RAM (all experts resident) | 88.96 | 88.03 | 90.28 |
| tiered SSD, carried selection | 29.30 | 28.86 | 29.52 |
| tiered SSD, trained prerouter | 33.09 | 32.84 | 33.23 |

Perplexity over the fixed pseudo-data targets (synthetic checkpoint, last pass): 14877549655556737046511978404642816.0000. Every tiered layout's logits are asserted bit-identical to the RAM layout's, so the number is one number: it witnesses that the tier and the predictor change no bits, not model quality. The predictor is a cache hint only; the executed routing stays route_topk on the true logits.

Carried selection (floor): 787 SSD record reads, 109/384 prefetches converted to cache hits (28.4%), 771 evictions, 50331648 staged bytes.
Trained prerouter: 710 SSD record reads, 186/384 prefetches converted to cache hits (48.4%), 654 evictions, 50331648 staged bytes.
