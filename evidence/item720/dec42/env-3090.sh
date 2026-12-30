# item 720 (the Decoration-42 round): the build environment on the 3090 Ti host (sourced by
# sync-3090.sh). No glslc on PATH there. NOICD: see env.sh.
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/item720-dec42-target}
export DEC_PDL=0
export NOICD=${NOICD:-$HOME/.no-icd-$$.json}
export BIN=${BIN:-$HOME/item720-dec42-bin}
export DATA=${DATA:-$HOME/item720-data}
