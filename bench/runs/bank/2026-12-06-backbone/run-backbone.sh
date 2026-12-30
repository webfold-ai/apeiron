#!/usr/bin/env bash
# The frozen-backbone row on one 8 vCPU box.
#
# The text is two 2 MB chunks of `val.bin`, each starting at the first document boundary after
# 30 MiB / 34 MiB. `val40` is the first ~40 MB of the same file, so both chunks are inside the
# score half of the ladder's sample. `ppl` re-tokenizes with the full Qwen3 vocabulary (4.80
# B/token); the ladder's streams are the 32,768-merge cap (4.32 B/token).
set -euo pipefail
cd "$(dirname "$0")/../../.."
ppl=target/release/examples/ppl
model=$HOME/models/qwen3-0.6b-base-f16/Qwen3-0.6B-Base.q8_0.gguf
tok=$HOME/models/qwen3-0.6b-base-e8/tokenizer.json
bytes=bench/runs/bank/2026-12-06-backbone/bytes-per-token.py

python3 - "$HOME/data/climbmix/val.bin" <<'PY'
import sys

raw = open(sys.argv[1], "rb").read(38 * 1024 * 1024)
for offset, out in ((30, "/tmp/val_score_30m.txt"), (34, "/tmp/val_score_34m.txt")):
    start = raw.find(b"\x00", offset * 1024 * 1024) + 1
    chunk = raw[start : start + 2 * 1024 * 1024]
    chunk = chunk[: chunk.rfind(b"\x00") + 1]
    open(out, "wb").write(chunk)
    print(out, start, len(chunk), chunk.count(b"\x00"), "docs")
PY

for ctx in 512 1024 2048; do
  "$ppl" --model "$model" --tokenizer "$tok" --data /tmp/val_score_30m.txt \
    --tokens 20000 --ctx "$ctx" --head-batch 16 --ids-out /tmp/ids20k.u32
done
"$ppl" --model "$model" --tokenizer "$tok" --data /tmp/val_score_34m.txt \
  --tokens 20000 --ctx 2048 --head-batch 16 --ids-out /tmp/ids20k_34m.u32

python3 "$bytes" /tmp/ids20k.u32 "$tok" 20000 512 1024 2048
python3 "$bytes" /tmp/ids20k_34m.u32 "$tok" 20000 2048

# The count control, refused: `bench_bpb --kn 4` (or 5) at `min_total 1` is killed at the 16 GiB
# guard before its first table completes. The ladder's table fits only with
# `--kn-deep-min-total 4`, which `bench_bpb` does not expose (`set_min_total(1)` is hardcoded).
# Kept as the command that failed: `kn4-chunk.log`.
#
#   target/release/examples/token_bank pretok --file /tmp/val_score_30m.txt --tokenizer "$tok" \
#     --bytes 40000000 --cap 4294967295 --out /tmp/val_score_30m_full.tok
#   target/release/examples/bench_bpb --fit "$HOME/data/tok/train.tok" \
#     --val /tmp/val_score_30m_full.tok --tokenizer "$tok" --kn 4 --threads 8
