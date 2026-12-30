#!/usr/bin/env bash
HOME_ROOT=${HOME_ROOT:-$HOME}
# Re-run the TokenKn b/B and argmax arms from the final binary, two held-out streams each.
set -u
cd $HOME_ROOT/Workspace/apeiron
B=target/release/examples/count_accept.kn
M=$HOME/models/arelath/nq8b/skeleton-q6k-q4kembed.gguf
P=$HOME/models/arelath/nq8b-v4-s0/model.nqp
T=$HOME/models/arelath/nq8b/tokenizer.json
W=$HOME/models/wikitext2/wikitext-2-raw/wiki.train.raw
L=bench/cpu/2026-12-01-20tps-logs

for s in a b; do
  echo "== text $s"
  /usr/bin/time -v "$B" --tokenizer "$T" --train "$W" --replay-file "/tmp/opencode/replay-$s.txt" \
    --n 512 --order 4 --kn-order 3 --kn-drafter --draft 8 > "$L/count-kn-text-$s.log" 2>&1
done

for s in p1 p2; do
  echo "== 8B $s, mode table + b/B"
  /usr/bin/time -v "$B" --model "$M" --pack "$P" --tokenizer "$T" --train "$W" \
    --prompt-file "/tmp/opencode/count-$s.txt" --n 512 --order 4 --kn-order 3 --draft 8 \
    > "$L/count-kn-$s.log" 2>&1
  echo "== 8B $s, fold argmax"
  /usr/bin/time -v "$B" --model "$M" --pack "$P" --tokenizer "$T" --train "$W" \
    --prompt-file "/tmp/opencode/count-$s.txt" --n 512 --order 4 --kn-order 3 --kn-drafter --draft 8 \
    > "$L/count-kn-drafter-$s.log" 2>&1
done
echo KN_DONE
