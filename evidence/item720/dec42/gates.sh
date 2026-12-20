#!/usr/bin/env bash
# item 720 (the Decoration-42 round): the contributor gate on the 3060 box at this head. The CPU
# and documentation steps (check, fmt, clippy -D warnings, claims, book-check, the SPIR-V freshness
# and the module pins with the pinned glslc on PATH) run unleased with VK_ICD_FILENAMES on a file
# that does not exist — no loader, no device; the steps that reach the device (the loader tests,
# the kv4 suite each test alone, the gpu lib suite) run ONE copied binary each under the lease
# (hold.sh: the 900 s gap, the FLOCK verified, the binary with fd 9 closed) — a gpu lib suite is a
# device run. Usage (through sync.sh): nohup bash evidence/item720/dec42/gates.sh [cpu|leased] &
#   (no argument: both, in order)
set -u
: "${CHECKPOINT:?set CHECKPOINT to the directory holding the chain artifact}"
cd "$(dirname "$0")/../../.." || exit 1
. ./evidence/item720/dec42/env.sh
G=evidence/item720/dec42/gates; mkdir -p "$G"
head=$(cat .head 2>/dev/null || echo no-head)
H=$BIN/nous-$head
MODE=${1:-all}
[ "$MODE" = leased ] || : > "$G/summary.txt"
[ "$MODE" = leased ] || echo "head: $head; harness $H sha256 $(sha256sum "$H" | cut -d' ' -f1)" >> "$G/summary.txt"
step() { local name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; ( "$@" ) > "$G/$name.log" 2>&1; local rc=$?; echo "   rc=$rc $(grep -E 'test result' "$G/$name.log" | tail -1)"; echo "$name rc=$rc" >> "$G/summary.txt"; }
leased() {  # one binary under the lease; a NOT RUN (the flock not granted in 900 s, a busy device) is retried, the refusal kept in the log
  local name=$1; shift; local tries=0 rc
  while :; do
    tries=$((tries + 1))
    echo "== $name (leased, try $tries) $(date -u +%FT%TZ)"
    ( LABEL="item720-dec42-$name" bash evidence/item720/dec42/hold.sh "$@" ) > "$G/$name.log" 2>&1
    rc=$?
    if grep -q "lease: NOT RUN" "$G/$name.log"; then
      echo "   the lease refused $name (try $tries): $(grep -m1 'lease: NOT RUN' "$G/$name.log" | cut -c1-120)"
      echo "$name NOT RUN (try $tries) $(date -u +%FT%TZ)" >> "$G/summary.txt"
      sleep 60
      continue
    fi
    break
  done
  echo "   rc=$rc $(grep -E 'test result' "$G/$name.log" | tail -1)"
  echo "$name rc=$rc tries=$tries $(date -u +%FT%TZ)" >> "$G/summary.txt"
}
CPU="env VK_ICD_FILENAMES=$NOICD"
# the dev-profile fingerprints in the shared target directory name whichever clone checked last;
# a `cargo check` that compiles nothing (Finished in 0.0x s) read another tree. So: touch both
# lib.rs (this tree's sources newer than any recorded fingerprint) and, unless the log shows nous
# being checked from this tree, run the step again in a target directory this tree owns (a few minutes, a few GB).
OWN=${OWN:-$HOME/factory/.target/item720-dec42-check}
honest() {  # <name> <cargo args...>: run in the shared dir; if nous did not compile, in OWN
  local name=$1; shift
  touch src/lib.rs nous/src/lib.rs
  step "$name" $CPU "$@"
  if ! grep -qE "(Compiling|Checking) nous " "$G/$name.log"; then
    echo "   $name: nous did not compile in $CARGO_TARGET_DIR (another clone's fingerprint): re-running in $OWN"
    ( $CPU env CARGO_TARGET_DIR="$OWN" timeout 3000 "$@" ) > "$G/$name.log" 2>&1
    local rc=$?
    echo "   rc=$rc (nous checked from this tree: $(grep -cE '(Compiling|Checking) nous ' "$G/$name.log") line; in a target directory this tree owns)"
    echo "$name rc=$rc (in $OWN)" >> "$G/summary.txt"
  fi
  df -m / | tail -1
}
if [ "$MODE" != leased ]; then
honest check  cargo check --workspace --all-features --locked
step fmt       cargo fmt --all -- --check
honest clippy  cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
step claims    python3 tools/check-claims.py
step bookcheck python3 tools/book-check.py
step pins      $CPU timeout 900 "$H" --test-threads=1 --exact gpu::nn::coopmat_gemm::tests::coopmat_spirv_is_the_glsl gpu::nn::attn_read_exact::tests::attn_read_exact_module_carries_no_contraction_as_42 gpu::nn::attn_read_exact::tests::attn_read_exact_module_walks_with_float64 gpu::nn::attn_read_exact::tests::attn_read_exact_refuses_a_strange_workgroup gpu::nn::attn_read_exact::tests::attn_read_exact_module_dump
fi
if [ "$MODE" = cpu ]; then echo "end (cpu) $(date -u +%FT%TZ)" >> "$G/summary.txt"; cat "$G/summary.txt"; exit 0; fi
leased loader-kv4 timeout 1200 env -u VK_ICD_FILENAMES DEC_PDL=0 bash evidence/item720/dec42/loader-kv4.sh "$H"
leased gpulib  timeout 2400 env -u VK_ICD_FILENAMES DEC_PDL=0 "$H"
echo "end $(date -u +%FT%TZ)" >> "$G/summary.txt"
cat "$G/summary.txt"
