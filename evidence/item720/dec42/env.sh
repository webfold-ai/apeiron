# item 720 (the Decoration-42 round): the build environment on the 3060 box (sourced by sync.sh
# and the scripts it runs). GLSLC_BIN is the pinned glslc's directory (the one
# `coopmat_spirv_is_the_glsl` reproduces the committed image with). A CPU-only step sets
# VK_ICD_FILENAMES to NOICD (a file that does not exist): no loader, no device; a device run
# unsets it (env -u VK_ICD_FILENAMES).
export GLSLC_BIN="${GLSLC_BIN:-$HOME/factory/review-110-glslc}"
export PATH="$GLSLC_BIN:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/factory/.target/apeiron-shared}
export DEC_PDL=0
export NOICD=${NOICD:-$HOME/factory/.no-icd-$$.json}
export BIN=${BIN:-$HOME/factory/item720-dec42-bin}
export DATA=${DATA:-$HOME/item720-data}
