#!/usr/bin/env bash
# T1 with a 4,096-position tune sample instead of 512, on the same 20,000-position score stride.
# This was the variance probe for the bucket fit before the target-key leak was found: the leaked
# 512-row fit gained 0.1845 b/B on tune and 0.1432 b/B on the leaked score row, and that 0.0413
# b/B shrinkage was the first thing to attack. The run is kept as the memory-limit record; its
# tune rows are 4096 x 12 x 151,646 f32 = 29.8 GB, which is above the 16 GiB guard, so it never
# reached the fit. Same twelve count experts, same score sample; no new corpus pass and no new
# expert.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo run --release --locked --example token_bank --features count,engine -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --pool-probe 20000 --pool-tune 4096 --pool-ridge 1
