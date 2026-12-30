# item 720: the build environment on the 3060 box (copied to the clone root as env.sh there).
# GLSLC_BIN is the pinned glslc's directory (the one `coopmat_spirv_is_the_glsl` reproduces the committed image with).
export GLSLC_BIN="${GLSLC_BIN:-$HOME/factory/review-110-glslc}"
export PATH="$GLSLC_BIN:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/factory/.target/apeiron-shared}
export DEC_PDL=0
