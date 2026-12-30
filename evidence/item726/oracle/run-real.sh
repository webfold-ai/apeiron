#!/bin/sh
# the real-shard oracle: every Q5_K tensor of the GSQ-RCO shard (24 tensors, 3,264,512 blocks, q5_k weights / no KV / gguf rows [receipt: directory/whole-file-fact.out]),
# llama.cpp af6528e's own dequantize_row_q5_K through the box's libggml-base.so [receipt: real-oracle.out]
cd /home/user/factory/item726-oracle
cc -O2 -Wall -o oracle /home/user/factory/item726-q5k/tools/item719-llama-oracle.c -ldl -lm
LIB=/home/user/llama.cpp/build/bin/libggml-base.so
G=/home/user/.cache/item523-models/qwen-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf  # q5_k weights / no KV / gguf rows [receipt: real-oracle.out]
timeout 2400 ./oracle $LIB $G 13
echo done
