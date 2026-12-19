#!/usr/bin/env bash
# The T1 arm plus the causal document interaction: the 12 count experts and one candidate feature,
# `1[y in D_t] * log p_doc(y)`, pooled in one normalizer. That gives the document bag a different
# exponent for a repeat and a first occurrence without letting the target choose the weights.
# Same 20,000-position score stride and 512-position tune stride as run-t0-t1.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo run --release --locked --example token_bank --features count,engine -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --pool-probe 20000 --pool-tune 512 --pool-ridge 1 --pool-interact
