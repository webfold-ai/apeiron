#!/usr/bin/env bash
# T0/T1 of the closed-form count ladder: the 12-expert convex control and the log-linear pool on
# one 20,000-position stride of the score half of val40, weights fitted on a disjoint 512-position
# stride of the tune half. The probe exits after the measurement.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo run --release --locked --example token_bank --features count,engine -- convex \
  --fit ~/data/tok/train.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
  --kn 4 --kn-deep-min-total 4 --kn-gain-pairs 231203669 --kn-deep-rank count \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --doc-discount 0.5 \
  --depth-experts 2 --alpha 0.5 --sample 4 --threads 8 --mle-unigram --oracle \
  --pool-probe 20000 --pool-tune 512 --pool-ridge 1
