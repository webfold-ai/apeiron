#!/bin/bash
# Item 672: install the two named low-precision engines on the 3060 box and record
# their receipts. Disk floor 8,000 MB on /; nothing is run on the GPU here.
set -u
cd "$HOME/factory/item672-patterns" || exit 1
mkdir -p tools/strata tools/magnitude .item-672/installs
R=.item-672/installs/receipt.txt
: > "$R"
floor_ok() { f=$(df -m / | awk 'NR==2{print $4}'); echo "df / $f MB" >> "$R"; [ "$f" -ge 8000 ]; }

echo "== Strata" >> "$R"
SB=https://github.com/Niko1221/Strata/releases/download/v0.2.34
curl -fsSL -o tools/strata/SHA256SUMS.txt "$SB/SHA256SUMS.txt" || { echo "strata sums download FAILED" >> "$R"; exit 1; }
for f in strata-control-0.1.84-linux-x86_64.tar.gz strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda12.tar.gz; do
  floor_ok || { echo "disk floor: stop before $f" >> "$R"; exit 2; }
  curl -fsSL -o "tools/strata/$f" "$SB/$f" || { echo "download FAILED $f" >> "$R"; exit 1; }
  got=$(sha256sum "tools/strata/$f" | awk '{print $1}')
  want=$(grep -F " $f" tools/strata/SHA256SUMS.txt | awk '{print $1}' | head -1)
  echo "$f sha256=$got upstream=${want:-absent} match=$([ "$got" = "$want" ] && echo yes || echo NO)" >> "$R"
done

echo "== Magnitude" >> "$R"
MB="https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.41"
for f in magnitude-cli-only-linux-x64-gnu.tar.gz magnitude-icn-base-linux-x64-gnu.tar.gz; do
  floor_ok || { echo "disk floor: stop before $f" >> "$R"; exit 2; }
  curl -fsSL -o "tools/magnitude/$f" "$MB/$f" || { echo "download FAILED $f" >> "$R"; exit 1; }
  echo "$f sha256=$(sha256sum "tools/magnitude/$f" | awk '{print $1}')" >> "$R"
done

echo "== unpack" >> "$R"
tar -xzf tools/strata/strata-control-0.1.84-linux-x86_64.tar.gz -C tools/strata
tar -xzf tools/strata/strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda12.tar.gz -C tools/strata
tar -xzf tools/magnitude/magnitude-cli-only-linux-x64-gnu.tar.gz -C tools/magnitude
tar -xzf tools/magnitude/magnitude-icn-base-linux-x64-gnu.tar.gz -C tools/magnitude
echo "-- installed files" >> "$R"
find tools/strata tools/magnitude -maxdepth 2 -type f ! -name '*.tar.gz' ! -name '*.txt' -printf '%p %s\n' >> "$R" 2>/dev/null
echo "-- versions" >> "$R"
for b in $(find tools/strata tools/magnitude -maxdepth 2 -type f -executable ! -name '*.tar.gz' 2>/dev/null | head -8); do
  echo "### $b" >> "$R"
  timeout 20 "$b" --version >> "$R" 2>&1 || true
done
floor_ok
echo DONE >> "$R"
