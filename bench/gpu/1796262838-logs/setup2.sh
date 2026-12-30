#!/bin/bash
# Host setup for the 7B two-level-scale campaign on a driver-580 Vast 4090.
# Base binary: 12bb96cd's four files. New binary: f267c662 (stage + patch).
set -x
exec >>/root/setup.log 2>&1
date

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends build-essential cmake git curl ca-certificates \
    libvulkan1 vulkan-tools libvulkan-dev pkg-config ninja-build unzip

vulkaninfo --summary 2>&1 | sed -n '1,12p'
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv

mkdir -p /root/models
cd /root/models || exit 1
curl -L --fail -o Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
curl -L --fail -o qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
curl -L --fail -o qwen25-7b-tokenizer.json \
  https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/tokenizer.json
cp qwen25-7b-tokenizer.json qwen25-05b-tokenizer.json
sha256sum Qwen2.5-7B-Instruct-Q4_K_M.gguf qwen2.5-0.5b-instruct-q4_k_m.gguf qwen25-7b-tokenizer.json
test "$(sha256sum Qwen2.5-7B-Instruct-Q4_K_M.gguf | cut -d' ' -f1)" = 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423 || exit 11
test "$(sha256sum qwen2.5-0.5b-instruct-q4_k_m.gguf | cut -d' ' -f1)" = 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db || exit 12
test "$(sha256sum qwen25-7b-tokenizer.json | cut -d' ' -f1)" = c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 || exit 13
ls -l /root/models

cd /root || exit 1
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp llama.cpp
cd llama.cpp || exit 1
git checkout 049326a00025d00b08cc188ed716b681e984a3f8
cmake -B build-cuda -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_LTO=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-cuda -j 12 --target llama-bench llama-cli
cmake -B build-vk -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_LTO=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-vk -j 12 --target llama-bench llama-cli
./build-cuda/bin/llama-bench --version
./build-vk/bin/llama-bench --version

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.89.0
. /root/.cargo/env
rustc --version

cd /root || exit 1
tar -xzf /root/stage.tar.gz
cp -a new apeiron-new
mkdir -p apeiron-new/tools/gpu-bench/src
cp gpu-bench-Cargo.toml apeiron-new/tools/gpu-bench/Cargo.toml
cp gpu-bench-main.rs apeiron-new/tools/gpu-bench/src/main.rs
export CARGO_TARGET_DIR=/root/target-shared

# base: the four files from 12bb96cd.
cd /root/apeiron-new || exit 1
for f in src/gpu/decode/layer.rs src/gpu/decode/pack.rs src/gpu/decode/state.rs src/gpu/nn/norm.rs; do
  cp "/root/base/$f" "$f" || exit 23
done
touch src/lib.rs
cargo build --release --features gpu --locked || exit 21
cd tools/gpu-bench || exit 1
touch src/main.rs
cargo build --release || exit 22
cp "$CARGO_TARGET_DIR/release/gpu-bench" /root/gpu-bench-base

# new: f267c662 = stage + patch.
cd /root/apeiron-new || exit 1
tar -xzf /root/patch.tar.gz || exit 24
bad=0
while read h p; do a=$(git hash-object "$p" 2>/dev/null); [ "$a" = "$h" ] || { echo "DIFF $p"; bad=$((bad+1)); }; done < /root/head-manifest.txt
echo "tree diffs=$bad"
[ "$bad" = 0 ] || exit 25
touch src/lib.rs src/gpu/decode/pack.rs src/gpu/decode/state.rs
cargo build --release --features gpu --locked || exit 26
cd tools/gpu-bench || exit 1
touch src/main.rs
cargo build --release || exit 27
cp "$CARGO_TARGET_DIR/release/gpu-bench" /root/gpu-bench-new
sha256sum /root/gpu-bench-base /root/gpu-bench-new

date
echo SETUP_DONE
