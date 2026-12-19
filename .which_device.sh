#!/usr/bin/env bash
HOME_ROOT=${HOME_ROOT:-$HOME}
echo "== the receipt's identity block"
grep -iE 'device|vulkan|gpu|pool' $HOME_ROOT/results/paired/new-engine-gpu/*.md 2>/dev/null | head -8
echo "== vulkan devices the loader reports"
(vulkaninfo --summary 2>/dev/null || true) | grep -iE 'deviceName|driverName|apiVersion' | head -8
echo "== nvidia ICD present?"
ls -la /usr/share/vulkan/icd.d/ 2>/dev/null | grep -i nvidia || echo 'no nvidia ICD json'
