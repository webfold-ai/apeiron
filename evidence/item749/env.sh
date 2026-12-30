# item 749: the build environment on the 3060 box (sourced by evidence/item749/sync.sh there).
# The shared target directory is the box's; a build there re-checks `nous` (the `Checking nous`
# line) after a touch, and every device run uses a COPIED binary, never the target's own.
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/factory/.target/apeiron-shared}
export DEC_PDL=0
# a CPU-only run (a gate, a check) has no device: a nonexistent ICD
export ITEM749_NO_ICD=$HOME/item749-apeiron/evidence/item749/no-icd.json
