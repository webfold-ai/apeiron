#!/usr/bin/env bash
HOME_ROOT=${HOME_ROOT:-$HOME}
for d in $HOME_ROOT/models/roundtrip $HOME_ROOT/w7-fixtures $HOME_ROOT/models; do
  echo "== $d"
  ls -la "$d"/*.gguf 2>/dev/null | head -4
  find "$d" -maxdepth 2 -name '*.gguf' 2>/dev/null | head -4
done
