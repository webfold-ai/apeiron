#!/usr/bin/env bash
# Recompile every committed SPIR-V file from its GLSL source with the `glslc` on PATH.
#
# Run this when a `.comp` changes or when the pinned glslc changes (tools/fetch-glslc.sh pins one
# glslc for CI and the build box; the freshness tests require each committed `.spv` to be exactly
# what that glslc makes of the committed source). The command per file is the one its test runs:
# `glslc` with the args of the face that includes it, `<source> -o <committed .spv>`.
set -euo pipefail

command -v glslc > /dev/null || {
    echo "glslc is not on PATH: run tools/fetch-glslc.sh and put its bin directory first" >&2
    exit 1
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# crate::gpu::nn::GLSLC_ARGS (the face arguments follow the constants in coopmat_gemm.rs and
# attn/kd.rs: GLSLC_ARGS, GLSLC_ARGS_KD (-DKDF=1), GLSLC_ARGS_KDB (-DKDB=1), GLSLC_BF16_ARGS
# (-DOPF=1), GLSLC_BF16_EXACT_ARGS (-DOPF=1 -DGUARD=0 -DEPIMASK=0), and the wide tile adds -DBN=128).
A=(--target-env=vulkan1.1 --target-spv=spv1.3 -O -fshader-stage=compute)

S=src/gpu/spirv
T=src/gpu/spirv/train

# src/gpu/spirv: the limb, map and split faces.
glslc "${A[@]}" "${S}/limb_gemm.comp"        -o "${S}/limb_gemm.spv"
glslc "${A[@]}" "${S}/limb_plane.comp"       -o "${S}/limb_plane.spv"
glslc "${A[@]}" "${S}/limb_place.comp"       -o "${S}/limb_place.spv"
glslc "${A[@]}" "${S}/limb_finish.comp"      -o "${S}/limb_finish.spv"
glslc "${A[@]}" "${S}/admm_map.comp"         -o "${S}/admm_map.spv"
glslc "${A[@]}" "${S}/inv_map.comp"          -o "${S}/inv_map.spv"
glslc "${A[@]}" "${S}/rank1_map.comp"        -o "${S}/rank1_map.spv"
glslc "${A[@]}" "${S}/splitk_reduce.comp"    -o "${S}/splitk_reduce.spv"
glslc "${A[@]}" "${S}/crt_i8_coopmat.comp"   -o "${S}/crt_i8_coopmat.spv"

# src/gpu/spirv: the coopmat faces (attn_coopmat.comp is one file, three faces).
glslc "${A[@]}" "${S}/attn_coopmat.comp"                    -o "${S}/attn_coopmat.spv"
glslc "${A[@]}" -DKDF=1 "${S}/attn_coopmat.comp"            -o "${S}/attn_coopmat_kd.spv"
glslc "${A[@]}" -DKDB=1 "${S}/attn_coopmat.comp"            -o "${S}/attn_coopmat_kd_bwd.spv"
glslc "${A[@]}" "${S}/coopmat_gemm.comp"                    -o "${S}/coopmat_gemm.spv"
glslc "${A[@]}" -DOPF=1 "${S}/coopmat_gemm.comp"            -o "${S}/coopmat_gemm_bf16_guarded.spv"
glslc "${A[@]}" -DOPF=1 -DGUARD=0 -DEPIMASK=0 "${S}/coopmat_gemm.comp"             -o "${S}/coopmat_gemm_bf16.spv"
glslc "${A[@]}" -DOPF=1 -DGUARD=0 -DEPIMASK=0 -DBN=128 "${S}/coopmat_gemm.comp"    -o "${S}/coopmat_gemm_bf16_bn128.spv"

# src/gpu/spirv/train: the train faces.
glslc "${A[@]}" "${T}/attn_map.comp"         -o "${T}/attn_map.spv"
glslc "${A[@]}" "${T}/attn_map_bwd.comp"     -o "${T}/attn_map_bwd.spv"
glslc "${A[@]}" "${T}/block_map.comp"        -o "${T}/block_map.spv"
glslc "${A[@]}" "${T}/delta_bwd.comp"        -o "${T}/delta_bwd.spv"
glslc "${A[@]}" "${T}/delta_scan.comp"       -o "${T}/delta_scan.spv"

git status --short -- '*.spv'
