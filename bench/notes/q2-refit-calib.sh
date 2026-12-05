#!/bin/bash
set -euo pipefail
cd ~/Workspace/apeiron-nq
mkdir -p ~/kld08
{
  echo "== calibration base 128x2048 from wikitext2 train, seed 0 $(date -u)"
  sha256sum tests/learn_nanoquant.rs src/format/bpe.rs ~/models/wiki.train.raw \
    ~/models/qwen3-8b-base/tokenizer.json
  APEIRON_NQ_TEXT=$HOME/models/wiki.train.raw \
    APEIRON_NQ_TOKENIZER=$HOME/models/qwen3-8b-base/tokenizer.json \
    APEIRON_NQ_BASE=$HOME/kld08/calib.s128.kld \
    APEIRON_NQ_SAMPLES=128 APEIRON_NQ_NCTX=2048 APEIRON_NQ_SEED=0 \
    cargo test --release --locked --test learn_nanoquant -- \
      --ignored --exact nq_calib_base --nocapture
  echo "-- file $(ls -l $HOME/kld08/calib.s128.kld | awk '{print $5" B logical"}')"
  du -h ~/kld08/calib.s128.kld
  sha256sum ~/kld08/calib.s128.kld
  python3 - <<'PY'
import os
import struct
p = os.path.expanduser("~/kld08/calib.s128.kld")
with open(p, "rb") as h:
    raw = h.read(20)
magic = raw[:8]
n_ctx, n_vocab, n_chunk = struct.unpack("<3I", raw[8:20])
print("header", magic, "n_ctx", n_ctx, "n_vocab", n_vocab, "n_chunk", n_chunk)
ids = struct.unpack(f"<{n_ctx * n_chunk}I", open(p, "rb").read(20 + 4 * n_ctx * n_chunk)[20:])
print("tokens", len(ids), "min", min(ids), "max", max(ids), "first", ids[:8])
PY
  echo "== done $(date -u)"
} > ~/calib.out 2>&1
