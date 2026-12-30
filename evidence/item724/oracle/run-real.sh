#!/bin/sh
# the real-shard oracle: every tensor of the three types, llama.cpp af6528e own dequantizers
cd /home/user/factory/item724-oracle
LIB=/home/user/llama.cpp/build/bin/libggml-base.so
G=/home/user/.cache/item523-models/qwen-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
for t in 18 29 21; do timeout 2400 ./oracle $LIB $G $t; done
echo done
