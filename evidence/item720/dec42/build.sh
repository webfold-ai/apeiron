#!/usr/bin/env bash
# item 720 (the Decoration-42 round): build this clone's release test binaries in the target
# directory and copy them OUT at once under names, with their sha256. The shared target directory
# gives every lane's clone of nous the same metadata hash, so a lane building the same unit from
# another tree overwrites the file and a later link may take ITS nous (seen on this item: clippy
# read main's library for this diff's test crates). So: touch both lib.rs (forces the crates to
# recompile from THIS tree), build each feature set in one invocation, copy at once, and verify
# each copied binary carries this diff's symbols. CPU-only: VK_ICD_FILENAMES is a file that does
# not exist. Usage (through sync.sh / sync-3090.sh): build.sh <env-file>
set -u
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/$1
export TMPDIR=$PWD/.tmp; mkdir -p "$TMPDIR" "$BIN"
head=$(cat .head 2>/dev/null || echo no-head)
exe() {  # <json> <target name>: the executable path of that target from a cargo json log
  python3 - "$1" "$2" <<'PY'
import sys, json
fn, name = sys.argv[1], sys.argv[2]
last = None
for line in open(fn):
    try: d = json.loads(line)
    except Exception: continue
    if d.get("reason") == "compiler-artifact" and d.get("executable") and d["target"]["name"] == name:
        last = d["executable"]
print(last or "")
PY
}
touch nous/src/lib.rs src/lib.rs
echo "== BUILD1 (gpu: the lib harness and three device suites) $(date -u +%FT%TZ) head $head"
if [ -n "${ONLY2:-}" ]; then echo "ONLY2: BUILD1 skipped (its binaries are copied out already)"; fi
if [ -z "${ONLY2:-}" ]; then
VK_ICD_FILENAMES="$NOICD" timeout 3000 cargo test --no-run --release --locked -p nous --features gpu --lib \
  --test gpu_attn_read_exact --test gpu_fold_batch --test gpu_gdn_tail_batch --message-format json \
  > .tmp/b1.json 2> .tmp/b1.err || { echo "BUILD1 rc=$?"; tail -5 .tmp/b1.err; }
for t in nous gpu_attn_read_exact gpu_fold_batch gpu_gdn_tail_batch; do
  b=$(exe .tmp/b1.json "$t"); [ -n "$b" ] || { echo "$t: no executable in BUILD1"; continue; }
  cp -f "$b" "$BIN/$t-$head" && echo "copied $t -> $BIN/$t-$head ($(stat -c %s "$BIN/$t-$head") B)"
done
fi
echo "== BUILD2 (gpu,expand-count: the PQ2 suite with the counting pin) $(date -u +%FT%TZ)"
VK_ICD_FILENAMES="$NOICD" timeout 3000 cargo test --no-run --release --locked -p nous --features gpu,expand-count \
  --test gpu_pq2_coopmat --message-format json > .tmp/b2.json 2> .tmp/b2.err || { echo "BUILD2 rc=$?"; tail -5 .tmp/b2.err; }
b=$(exe .tmp/b2.json gpu_pq2_coopmat); [ -n "$b" ] && cp -f "$b" "$BIN/gpu_pq2_coopmat-$head" && echo "copied gpu_pq2_coopmat -> $BIN/gpu_pq2_coopmat-$head ($(stat -c %s "$BIN/gpu_pq2_coopmat-$head") B)"
echo "== VERIFY: this diff's symbols in each copied binary (nm -C), and the nous harness's .d names this clone"
for f in "$BIN"/*-"$head"; do
  [ "${ONLY2:-}" ] && case "$f" in *gpu_pq2_coopmat-*) ;; *) continue ;; esac
  n=$(basename "$f")
  case "$n" in
    gpu_fold_batch-*)          syms="FoldBatch pack_signs_rows" ;;
    gpu_gdn_tail_batch-*)      syms="deltanet_rule_rows_module deltanet_conv_silu_rows_module" ;;
    gpu_attn_read_exact-*)     syms="attn_read_exact_module fed_parts" ;;
    gpu_pq2_coopmat-*)         syms="coopmat_gemm_pq2_tail_module" ;;
    nous-*)                    syms="fold_batch deltanet_rows attn_read_exact_module carries_no_contraction_as_42 coopmat_gemm_pq2_tail_module" ;;
  esac
  for s in $syms; do printf '  %s: %s -> %s symbol hits\n' "$n" "$s" "$(nm -C "$f" 2>/dev/null | grep -c "$s")"; done
  case "$n" in gpu_attn_read_exact-*) echo "  $n: the test's own FED line in its data -> $(grep -a -c 'FED the device' "$f") hits (this diff's test, inlined or not)";; esac
done
d=$(ls -t "$CARGO_TARGET_DIR"/release/deps/nous-*.d 2>/dev/null | head -1)
[ -n "$d" ] && echo "  the nous harness .d ($d) names this clone's nous/src: $(grep -c "$(pwd)/nous/src/" "$d") files; any other clone's: $(grep -oE '/factory/[A-Za-z0-9_.-]+/nous/src/|/[A-Za-z0-9_.-]+/item[0-9]+[A-Za-z0-9_.-]*/nous/src/' "$d" | grep -v "$(basename "$PWD")" | sort -u | head -3 | tr '\n' ' ')"
sha256sum "$BIN"/*-"$head" | sed "s#$BIN/##"
df -m / | tail -1
