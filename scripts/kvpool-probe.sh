#!/usr/bin/env bash
# Box probe for the KV-pool arms run: disk, checkpoint, tokenizer options, toolchain.
set -u
df -h /home/ctown-admin/factory | tail -1
ls -la ~/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf 2>&1
sha256sum ~/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf 2>/dev/null | head -1
python3 --version 2>&1
python3 -c "import tokenizers; print('tokenizers', tokenizers.__version__)" 2>&1 | tail -1
python3 -c "import transformers; print('transformers', transformers.__version__)" 2>&1 | tail -1
rustc --version
cargo --version
echo "--- factory/.target:"
ls /home/ctown-admin/factory/.target 2>/dev/null | head -5
echo "--- probe done"
