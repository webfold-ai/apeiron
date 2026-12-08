#!/usr/bin/env bash
# Fetch the one pinned glslc the SPIR-V freshness tests compare against.
#
# The tests recompile every committed `.comp` with the `glslc` on PATH and require byte identity
# with the committed `.spv`, so the compiler itself has to be one fixed build everywhere the tests
# run: Ubuntu's `glslc` package floats with the runner image (24.04 shipped shaderc 2023.8 /
# glslang 14.0.0, 26.04 ships shaderc 2026.1), and the committed bytes change with the compiler.
#
# The pin is LunarG's Vulkan SDK 1.4.321.1 Linux tarball, verified against the SHA-256 LunarG
# publishes for it, from which only `x86_64/bin/glslc` is extracted; the SDK's glslang is 15.4.0.
# The committed coopmat kernels (attn_coopmat.comp, coopmat_gemm.comp) use GL_EXT_integer_dot_product,
# which Ubuntu's glslc (shaderc 2023.8, glslang 14.0.0) refuses with "extension not supported", so
# the distro package cannot compile those faces. The build box runs this script too, so CI and the
# box compile with byte-identical compilers.
#
# Usage: fetch-glslc.sh [destination]
#   destination defaults to "$HOME/.cache/apeiron/glslc"; the compiler lands at
#   <destination>/bin/glslc and the tarball is kept beside it so a re-run needs no network.
set -euo pipefail

GLSLC_VERSION=1.4.321.1
GLSLC_SHA256=f22a3625bd4d7a32e7a0d926ace16d5278c149e938dac63cecc00537626cbf73
TARBALL_NAME="vulkansdk-linux-x86_64-${GLSLC_VERSION}.tar.xz"
TARBALL_URL="https://sdk.lunarg.com/sdk/download/${GLSLC_VERSION}/linux/${TARBALL_NAME}"

DEST="${1:-${HOME}/.cache/apeiron/glslc}"
TARBALL="${DEST}/${TARBALL_NAME}"
BIN_DIR="${DEST}/bin"

mkdir -p "${DEST}"

# The tarball is the download this script pins: refuse to extract anything whose bytes drift.
if [ -f "${TARBALL}" ]; then
    echo "${GLSLC_SHA256}  ${TARBALL}" | sha256sum -c - > /dev/null
else
    tmp="${TARBALL}.partial"
    curl --fail --location --silent --show-error --output "${tmp}" "${TARBALL_URL}"
    echo "${GLSLC_SHA256}  ${tmp}" | sha256sum -c - > /dev/null
    mv "${tmp}" "${TARBALL}"
fi

# Extract only the compiler out of the SDK tarball (the member is `1.4.321.1/x86_64/bin/glslc`;
# stripping its first three components leaves `glslc` at <destination>/bin/glslc). tar overwrites
# a previous copy in place, so a re-run just replaces the binary.
mkdir -p "${BIN_DIR}"
tar -xJf "${TARBALL}" -C "${BIN_DIR}" --strip-components=3 --wildcards '*/x86_64/bin/glslc'
chmod +x "${BIN_DIR}/glslc"

"${BIN_DIR}/glslc" --version

echo "${BIN_DIR}"
