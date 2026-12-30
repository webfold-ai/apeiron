#!/bin/sh
cd ~/factory/item719-oracle
LIB=~/llama.cpp/build/bin/libggml-base.so
G=~/.cache/item523-models/qwen-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
for t in 19 16 17 22; do timeout 1500 ./oracle $LIB $G $t; done
echo done
