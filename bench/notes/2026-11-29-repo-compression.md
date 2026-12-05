# Fitted on a repo in 1 s, the count stack beats xz by 26%

The web-text number (1.4182 b/B at 200M) understates what the stack does on a codebase, and the
codebase is the consumer-relevant case: the model fits on the same machine that reads the files.

```sh
# 735 .rs files (10.7 MB) split 85/15 by whole file; 164 .md files (1.6 MB) likewise
token_bank pretok --file fit_rs.txt --tokenizer qwen3.json --out fit_rs.tok
token_bank pretok --file val_rs.txt --tokenizer qwen3.json --out val_rs.tok
token_bank convex --fit fit_rs.tok --val val_rs.tok --tokenizer qwen3.json \
  --kn 4 --kn-deep-min-total 12 --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" \
  --doc-discount 0.5 --depth-experts 2 --alpha 0.5 --sample 4 --threads 8
```

| corpus | count | xz -9e | zstd -19 | gzip -9 | fit wall | RSS |
|---|---:|---:|---:|---:|---:|---:|
| `intent/crates` `.rs`, 10.7 MB → 1.89 MB | **1.1617** | 1.5642 | 1.5875 | 2.0535 | **0.85 s** | 159,460 KiB |
| `intent/docs` `.md`, 1.6 MB → 0.28 MB | **1.8597** | 2.4133 | 2.4602 | 2.7411 | **0.30 s** | 89,700 KiB |

The count model is 0.40 b/B (26%) below xz on Rust and 0.55 (23%) below on prose. Score wall is
0.3 s and 0.1 s. Capacity ladder on Rust: 0→1.8688, 1→1.3134, 2→1.1798, 3→1.1617, so the 4-gram
is worth 0.15 and the last order 0.018.

## Reading

`xz` sees 1.89 MB. The count model sees 10.7 MB of the same repo first and pays 1.16. This is
test-time training in the only sense that holds on a CPU: a corpus-specific model in under a
second, on 160 MB of RAM, no gradient step. A 0.6B transformer cannot be adapted to a repo at that
cost; the count stack's advantage is adaptation latency, not capability.

## What this does not establish

- It is a compressor, not a sampler. Order-4 sampling from these tables produces local word salad;
  the number does not transfer to generation quality.
- The split is by file, not by time. A repo where the held-out file shares no identifiers with the
  fit set is harder than this one.
- No comparison to a transformer of equal fit cost. The measured ceiling for a 10.77M model is
  `-2.24 b/t vs counts on unseen trigrams` (`2026-11-29-1b-9bpair.md`), not a repo-local number.
- Retrieval value is a design (`model` grade): bits/token ranks chunks, but ranking quality against
  BM25 or embeddings on the same repo is unmeasured.
