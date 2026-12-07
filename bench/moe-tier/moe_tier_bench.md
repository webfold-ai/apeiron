# MoE cold-tier micro-benchmark

| | |
|---|---|
| checkpoint | synthetic, 4 layers x 32 experts, k = 2, n_embd = 512, n_ff = 1024 (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |
| cold bytes | 402653184 expert payload bytes in the store; the RAM layout holds all of them, the tier 12582912 |
| decode | 64 greedy steps x 3 passes per arm, tier cold per pass |
| CPU | AMD Ryzen 9 9950X3D 16-Core Processor |
| git HEAD | d2c788e |
| publish | 128 experts sealed in 0.86 s |
| prerouter seed | foldtrain-face ridge (λ = 1e-3·tr/d), one pass, 48 train steps of 64, 3 of 3 pairs fitted (0 refused, carried there), fit 68 ms, max f16 quant error 1.000e0, f16-range clamps 0 |

| layout | tok/s mean | min | max |
|---|---|---|---|
| static RAM (all experts resident) | 81.23 | 80.94 | 81.80 |
| tiered SSD, carried selection | 26.90 | 26.71 | 27.03 |
| tiered SSD, trained prerouter | 30.07 | 29.89 | 30.22 |

Perplexity over the fixed pseudo-data targets (synthetic checkpoint, last pass): 14877549655556737046511978404642816.0000. Every tiered layout's logits are asserted bit-identical to the RAM layout's, so the number is one number: it witnesses that the tier and the predictor change no bits, not model quality. The predictor is a cache hint only; the executed routing stays route_topk on the true logits.

Carried selection (floor): 875 SSD record reads, 21/384 prefetches converted to cache hits (5.5%), 871 evictions, 12582912 staged bytes.
Trained prerouter: 784 SSD record reads, 112/384 prefetches converted to cache hits (29.2%), 736 evictions, 12582912 staged bytes.
