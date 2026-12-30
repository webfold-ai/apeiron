#!/bin/bash
# The item 727 CPU legs on the box at the merged head (no Vulkan device: a nonexistent ICD), the
# binaries copied out of the shared target dir by the gate script first; then the chain identity
# table (the item 726 whole-file fact on the GSQ shard) and the chain pin (the item 676 IQ4
# counting pin on the UD shard) re-run at the same head. HEAD is passed in (the box tree is a copy).
cd ~/factory/item727-q8
export CARGO_TARGET_DIR=$HOME/factory/.target/apeiron-shared VK_ICD_FILENAMES=/nonexistent VK_DRIVER_FILES=/nonexistent
E=evidence/item727/cpu; B=$HOME/factory/item727-bin
H="head ${ITEM727_HEAD:?} $(date -u +%FT%TZ) host: the box (8 threads), toolchain: $(rustc --version), no Vulkan device (VK_ICD_FILENAMES nonexistent), binaries $(sha256sum $B/q8_0_chain_pin $B/nous_lib_all | cut -c1-16 | tr '\n' ' ')"
UD=/home/user/.cache/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
GSQ=/home/user/.cache/item523-models/qwen-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
UDS=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
GSQS=d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11
{ echo "$H"; $B/nous_lib_all q8_0_pack_tests all_q8_0 2>&1 | grep -E "^test |test result|panicked"; echo "rc=${PIPESTATUS[0]}"; } > $E/unit.out 2>&1
{ echo "$H"; Q8_0_RAW=$PWD/evidence/item727/oracle/Q8_0.synth.bin Q8_0_GGUF=$UD Q8_0_GGUF_SHA256=$UDS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_blocks_agree_with_llama_cpp 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/oracle-ud.out 2>&1
{ echo "$H"; Q8_0_GGUF=$GSQ Q8_0_GGUF_SHA256=$GSQS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_blocks_agree_with_llama_cpp 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/oracle-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$GSQ Q8_0_GGUF_SHA256=$GSQS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_through_the_chain_loader_expands_nothing 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/pin-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$UD Q8_0_GGUF_SHA256=$UDS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_through_the_chain_loader_expands_nothing 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/pin-ud.out 2>&1
{ echo "$H"; Q8_0_GGUF=$UD Q8_0_GGUF_SHA256=$UDS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q5_k_through_pack_group_is_refused_not_expanded 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/q5k-ud.out 2>&1
{ echo "$H"; Q8_0_GGUF=$GSQ Q8_0_GGUF_SHA256=$GSQS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q5_k_through_pack_group_is_refused_not_expanded 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/q5k-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$GSQ Q8_0_GGUF_SHA256=$GSQS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_dp4a_row_against_the_cpu_carrier 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/device-cpu-leg-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$UD Q8_0_GGUF_SHA256=$UDS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture q8_0_dp4a_row_against_the_cpu_carrier 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/device-cpu-leg-ud.out 2>&1
{ echo "$H"; Q8_0_GGUF=$GSQ Q8_0_GGUF_SHA256=$GSQS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture the_previous_f32_chart 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/identity-gsq.out 2>&1
{ echo "$H"; Q8_0_GGUF=$UD Q8_0_GGUF_SHA256=$UDS timeout 3000 $B/q8_0_chain_pin --ignored --nocapture the_previous_f32_chart 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/identity-ud.out 2>&1
# the chain identity table (item 726's whole-file fact, both served tables) and the chain pin (item 676)
for try in 1 2 3 4 5 6; do
  touch nous/src/lib.rs
  out=$(timeout 3000 cargo test --release --locked -j 4 -p nous --features gpu,expand-count --no-run --test q5_k_whole_file_fact --test iq4_xs_chain_pin 2>&1); rc=$?
  if [ $rc -eq 0 ] && echo "$out" | grep -q "Compiling nous"; then
    wf=$(echo "$out" | sed -n 's/.*Executable tests\/q5_k_whole_file_fact.rs (\(.*\))/\1/p' | tail -1)
    cp=$(echo "$out" | sed -n 's/.*Executable tests\/iq4_xs_chain_pin.rs (\(.*\))/\1/p' | tail -1)
    [ -n "$wf" ] && [ -n "$cp" ] && cp "$wf" $B/q5_k_whole_file_fact && cp "$cp" $B/iq4_xs_chain_pin && echo "built try $try" && break
  fi
  echo "build try $try failed: $(echo "$out" | grep -E '^error' | head -2 | tr '\n' ' ')"; sleep 90
done
{ echo "$H"; GSQ_IQ_GGUF=$GSQ timeout 3000 $B/q5_k_whole_file_fact --ignored --nocapture --test-threads 1 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/chain-identity-table-gsq.out 2>&1
{ echo "$H"; IQ4_35B_SHARD1=$UD timeout 3000 $B/iq4_xs_chain_pin --ignored --nocapture --test-threads 1 2>&1; echo "rc=${PIPESTATUS[0]}"; } > $E/chain-pin-ud.out 2>&1
df -m / | tail -1 > $E/df-after.txt
echo CPU-DONE >> $E/chain-pin-ud.out
