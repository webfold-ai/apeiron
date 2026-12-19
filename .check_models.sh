#!/usr/bin/env bash
for d in /home/user/models/roundtrip /home/user/w7-fixtures /home/user/models; do
  echo "== $d"
  ls -la "$d"/*.gguf 2>/dev/null | head -4
  find "$d" -maxdepth 2 -name '*.gguf' 2>/dev/null | head -4
done
