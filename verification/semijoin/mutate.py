#!/usr/bin/env python3
"""Apply one named mutation to the production source in a throwaway copy.

The mutation is an exact string replacement in a file under the copy's root.
The script refuses to continue unless the pattern is found exactly once, so a
drifted source turns into a loud failure instead of a silent no-op.

    mutate.py <copy-root> <mutation-name>
"""
import sys
from pathlib import Path

# name -> (file under the root, old text, new text)
MUTATIONS = {
    # The run's end is exclusive; an inclusive end names one key too many.
    "run-end-off-by-one": (
        "src/map/hashtrinity/join_kernel.rs",
        "key.wrapping_sub(first) < len",
        "key.wrapping_sub(first) <= len",
    ),
    # The bitmap's word is 64 bits wide; a wider divisor puts two keys in one
    # bit and the bitmap stops being exact.
    "word-divisor": (
        "src/map/hashtrinity/join_kernel.rs",
        "key.wrapping_sub(first) / 64",
        "key.wrapping_sub(first) / 128",
    ),
    # The bitmap read is bounded by the word count; an inclusive bound reads
    # one word past the end.
    "bitmap-word-bound": (
        "src/map/hashtrinity/freq.rs",
        "j < words.len() as u64 && words[j as usize] & (1 << (d % 64)) != 0",
        "j <= words.len() as u64 && words[j as usize] & (1 << (d % 64)) != 0",
    ),
    # The run's validation reads every offset; trusting the endpoints accepts a
    # build with an interior hole.
    "endpoint-only-run": (
        "src/map/hashtrinity/freq.rs",
        """        if first.checked_add(len.saturating_sub(1)).is_some()
            && keys
                .iter()
                .enumerate()
                .all(|(i, &k)| k == first.wrapping_add(i as u64))
        {""",
        """        if true {""",
    ),
    # The bitmap's bit position is the offset inside the word.
    "bitmap-bit-shift": (
        "src/map/hashtrinity/freq.rs",
        "words[join_kernel::word_index(k, lo) as usize] |= 1 << (d % 64);",
        "words[join_kernel::word_index(k, lo) as usize] |= 1 << ((d + 1) % 64);",
    ),
    # The hit count over a run counts the probes the run holds.
    "run-count-end": (
        "src/map/hashtrinity/freq.rs",
        ".filter(|&&k| join_kernel::in_run(k, *first, *len))",
        ".filter(|&&k| join_kernel::in_run(k, *first, *len + 1))",
    ),
    # The run's validation reads every offset; a validation that reads only the
    # first key accepts a build of repeated keys and then holds a key the build
    # does not carry.
    "run-first-key-only": (
        "src/map/hashtrinity/freq.rs",
        ".all(|(i, &k)| k == first.wrapping_add(i as u64))",
        ".all(|(_i, &k)| k == first)",
    ),
}


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: mutate.py <copy-root> <mutation-name>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    name = sys.argv[2]
    if name not in MUTATIONS:
        print(f"unknown mutation {name}", file=sys.stderr)
        return 2
    rel, old, new = MUTATIONS[name]
    path = root / rel
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        print(f"{name}: the pattern occurs {count} times in {rel}, expected 1", file=sys.stderr)
        return 1
    path.write_text(text.replace(old, new))
    print(f"{name}: {rel}: {old.strip()!r} -> {new.strip()!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
