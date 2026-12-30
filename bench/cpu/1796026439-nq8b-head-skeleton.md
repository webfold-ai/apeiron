# The Q6_K head is not the PPL confound: the 0.996410 b/w pack scores 14.171265 against 14.165598

Criteria **Q2** (head confound) and **M1** (serving pair). Grade `measured` for the PPL, the peak
RSS, the second-skeleton compatibility and every byte count. Neither criterion is closed: Q2 stays
at **1.8719×** Q4_K_M on the legacy v0 one-window protocol, and the pair still peaks at **2.88 GiB**
RSS.

## 1. Result

The rank-64 pack (`66d63fd2…`, 0.996410 b/w) serves on two skeletons from the same Qwen3-8B source.
The raw skeleton (`3927454c…`, 1,329,625,696 B, `Q8_0` head) scores **14.165598**. The Q6_K/Q4_K
skeleton (`4a1978ce…`, 867,740,256 B, `Q6_K` head, `Q4_K` embeddings) scores **14.171265** on the
same binary, token stream and window. The Q4_K_M denominator is 7.570416 from
`1796019241-nq8b-share-logs/ppl-q4km-2048.out` (`d98cdcbd…`) on the same binary and token stream:

| skeleton | B | PPL ctx 2048 | nll | × Q4_K_M 7.570416 | peak RSS |
|---|---:|---:|---:|---:|---:|
| raw source, Q8_0 head `3927454c…` | 1,329,625,696 | 14.165598 | 2.650816 | 1.8712 | 3097.7 MiB |
| Q6_K head, Q4_K embeds `4a1978ce…` | 867,740,256 | 14.171265 | 2.651216 | 1.8719 | 2949.3 MiB |

The Q6_K/Q4_K skeleton is the Q4_K_M file's own head and embedding precision: its `output.weight`
(`Q6_K`, 510,504,960 B) and `token_embd.weight` (`Q4_K`, 350,060,544 B) are byte-identical to the
bar's (`1794921128-nq8b-tensor-audit.md`), whose 72 differing norms are the AWQ fold undone in the
252 linears. **1.8719× is therefore the same-precision ratio**; the 1.8712× raw row is the heavier
`Q8_0` pair. The head-and-embedding swap moves PPL by **+0.000400 nats**, a factor **1.0004**. The
head and embedding precision is therefore **not** the confound in the PPL half of the Q2 gap: the
loss is in the 252 replaced linears, and the earlier "not a same-head comparison" caveat does not
explain the 1.87×. M1's pair is **1,732,854,704 B** on disk, **1.6138 GiB**, and still peaks at
**2949.3 MiB**, 148.4 MiB below the raw pair and **0.88 GiB** above the 2 GiB bar.

## 2. Command

```sh
scp bench/cpu/1796026439-nq8b-head-skeleton-logs/ppl-q6k.sh ubuntu@139.99.223.161:ppl-q6k.sh
ssh ubuntu@139.99.223.161 '~/bin/adg run -- bash ~/ppl-q6k.sh'
```

The script hashes the binary, skeleton, pack, tokenizer and data before the run, then runs

```text
ppl --model ~/models/qwen3-8b/skeleton-q6k-q4kembed.gguf \
  --pack ~/models/nq8b-v4-r64/model.nqp \
  --tokenizer ~/models/qwen3-8b/tokenizer.json \
  --data ~/models/wiki.test.raw --tokens 2048 --skip 0 --ctx 2048 \
  --head-batch 16 --kernel q8act --second-half
```

The run is 44.9 s at 22.8 tok/s, wall 45.68 s, maxrss 3,018,832 KB. The log is
`1796026439-nq8b-head-skeleton-logs/ppl-r64-q6k-2048.out`; local artifacts are in that directory's
`sha256sums.txt`, and the box-side binary, skeleton, pack, tokenizer, data and Q4_K_M file in
`sha256sums-box.txt`. The raw-skeleton row is `1796019241-nq8b-share-logs/ppl-r64-2048.out` on the
same binary (`5f4f9b5c…`) and the same pack.

## 3. What this does not cover

- One dataset (raw wikitext-2 test), 2,048 tokens, one window at ctx 2048, one binary and one host.
  No 0-shot screen and no ≥8,192-token row.
- The Q6_K skeleton is the one built for the 1.178785 b/w pack (`271fd5a7`); it serves this pack
  because the tensor list and shapes match, not because it was fitted for it.
- Peak RSS is the PPL pass's reported `peak rss`, not a server soak; 200k context is not allocated.
  M1's 2 GiB bar is not met.
- Q2 is not met: 1.8719× Q4_K_M, over the 1.5× bar, and 0-shot is unmeasured on this pack.
