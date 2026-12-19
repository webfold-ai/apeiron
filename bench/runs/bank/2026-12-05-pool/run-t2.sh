#!/usr/bin/env bash
# T2 of the closed-form count ladder: T1's per-bucket pool plus the smooth readout `q` as a
# thirteenth expert. The fit is one bigram fold, one PPMI SVD, one statistics pass and a 512 x 512
# solve; the score is the same 20,000-position stride as T1.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo run --release --locked --example token_bank --features count,engine -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --pool-probe 20000 --pool-tune 512 --pool-ridge 1 --smooth
