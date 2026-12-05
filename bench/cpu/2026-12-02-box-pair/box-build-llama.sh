#!/usr/bin/env bash
# Build llama.cpp at the pinned commit on the box, Release, native, LTO off.
set -euo pipefail
cd "$HOME"
rm -rf llama-src
mkdir llama-src
cd llama-src
curl -sSL --fail --retry 3 \
  https://github.com/ggml-org/llama.cpp/archive/049326a00025d00b08cc188ed716b681e984a3f8.tar.gz \
  -o src.tar.gz
tar xzf src.tar.gz --strip-components=1
rm src.tar.gz
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_LTO=OFF \
  -DLLAMA_CURL=OFF > cmake.log 2>&1
cmake --build build -j8 --target llama-completion > build.log 2>&1
build/bin/llama-completion --version
cat build/CMakeCache.txt | grep -E 'GGML_NATIVE|GGML_LTO|GGML_CPU_REPACK|CMAKE_BUILD_TYPE'
