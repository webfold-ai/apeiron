#!/usr/bin/env bash
# Authorised box cleanup: the owner-approved stale cache plus this lane's own target directory.
# Deletes nothing else. Prints before/after disk state for the receipt.
set -u
echo "=== before"
df -h / | tail -1
du -sh /home/ctown-admin/factory/review267-cxr/.target 2>/dev/null || echo "review267-cxr/.target absent"
du -sh /home/ctown-admin/factory/.target/gurnard-kvpool 2>/dev/null || echo "gurnard-kvpool absent"
du -sh /home/ctown-admin/kvpool-tmp 2>/dev/null || echo "kvpool-tmp absent"
echo "=== delete the owner-approved stale cache (review267-cxr/.target, regenerable)"
rm -rf /home/ctown-admin/factory/review267-cxr/.target
echo "=== delete this lane's own target dir (factory/.target/gurnard-kvpool, two release builds)"
rm -rf /home/ctown-admin/factory/.target/gurnard-kvpool
echo "=== after"
df -h / | tail -1
echo CLEANUP_DONE
