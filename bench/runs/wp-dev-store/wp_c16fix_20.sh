#!/bin/bash
set -e
cd ~/Workspace/apeiron-nq
B=target/release/examples/token_bank
TOK=$HOME/models/qwen3-0.6b-base-e8/tokenizer.json
PROMPTS=$HOME/corpus/wp20dev_fixed.txt
RSS=$HOME/Workspace/apeiron-nq/bench/tools/rss_after.py
COMMON="convex --fit $HOME/corpus/wp_train_fixed.tok --val $HOME/corpus/wp_val_fixed.tok \
  --tokenizer $TOK --kn 4 --kn-deep-min-total 2 --decay 64,512 --doc-discount 0.5 --alpha 0.5 \
  --sample 4 --threads 8 --exact-base --gen 200 --top-k 50 --no-abstain --block-role --temp 0.7 \
  --drop 1,2,3 --retrieval-sparse --retrieval-k 1 --prompt-file $PROMPTS \
  --exact-depth 4 --story --story-span 800 --story-alpha 0.05 --story-weight 1.0 \
  --ledger --ledger-interval 40 --story-content 1.0 --story-content-gate --story-content-depth 3 \
  --story-force-open --story-bag-force --story-lead 32 --story-opener 8 \
  --story-clause 16 --story-run-cap 15"
cargo build --release --example token_bank --locked > /tmp/c16_build.log 2>&1
for seed in 1 2 3; do
  OUT=$HOME/corpus/wp_c16fix_20_s${seed}.jsonl
  LOG=${OUT%.jsonl}.log
  python3 $RSS $LOG $B $COMMON --seed $seed --out $OUT
done
echo ALLDONE
