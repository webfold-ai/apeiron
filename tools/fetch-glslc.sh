#!/usr/bin/env bash
# Fetch the one pinned glslc the SPIR-V freshness tests compare against.
#
# The tests recompile every committed `.comp` with the `glslc` on PATH and require byte identity
# with the committed `.spv`, so the compiler itself has to be one fixed build everywhere the tests
# run: Ubuntu's `glslc` package floats with the runner image (24.04 shipped shaderc 2023.8 /
# glslang 14.0.0, 26.04 ships shaderc 2026.1), and the committed bytes change with the compiler.
#
# SDK 1.4.363.1 ships shaderc v2026.4, SPIRV-Tools ef96ed76 and glslang
# e1b562a8. The shader freshness tests require this combination. Verify the
# Linux archive against its SHA-256 in https://vulkan.lunarg.com/sdk/files.json.
# Extract only the compiler and validator with one decompression thread.
#
# The same tarball pins the validator (Orca item 909 defect 6): `x86_64/bin/spirv-val` is extracted
# beside the compiler, and the validator tests (`tests/simt_spirv_val.rs`,
# `tests/attn_read_spirv_val.rs`, `gpu_pq2_gemv`'s dial validation) print its version line, so a
# receipt names the validator every emitted module was accepted by. A newer validator found two
# emitted constructs the drivers never check (a duplicate `uvec4` type declaration in a PQ2 dial
# module, a 64-bit type without the `Int64` capability in `q32_to_f32`); both are fixed in the
# emitter, and this is the validator that keeps them fixed.
#
# Usage: fetch-glslc.sh [destination]
#   destination defaults to "$HOME/.cache/apeiron/glslc"; the compiler lands at
#   <destination>/bin/glslc, the validator at <destination>/bin/spirv-val, and the tarball is kept
#   beside them so a re-run needs no network.
set -euo pipefail

GLSLC_VERSION=1.4.363.1
GLSLC_SHA256=b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8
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

# Extract only the compiler and the validator out of the SDK tarball (the members are
# `1.4.363.1/x86_64/bin/glslc` and `1.4.363.1/x86_64/bin/spirv-val`; stripping the first three
# components leaves them at <destination>/bin/). tar overwrites a previous copy in place, so a
# re-run just replaces the binaries.
mkdir -p "${BIN_DIR}"
XZ_DEFAULTS=-T1 tar -xJf "${TARBALL}" -C "${BIN_DIR}" --strip-components=3 --wildcards '*/x86_64/bin/glslc' '*/x86_64/bin/spirv-val'
chmod +x "${BIN_DIR}/glslc" "${BIN_DIR}/spirv-val"

"${BIN_DIR}/glslc" --version
"${BIN_DIR}/spirv-val" --version

echo "${BIN_DIR}"
