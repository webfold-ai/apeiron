#!/bin/sh
# the synthetic-stream oracle: llama.cpp af6528e's dequantize_row_q5_K over the 65,536-block Q5_K stream [synthetic] [receipt: synth-oracle.out]
cd /home/user/factory/item726-oracle
python3 /home/user/factory/item726-q5k/tools/item726-q5k-synth.py synth 65536
LIB=/home/user/llama.cpp/build/bin/libggml-base.so
timeout 600 ./oracle $LIB synth/Q5_K.synth.bin 13 --stream
echo done
