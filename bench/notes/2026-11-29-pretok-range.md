# The 12 GB pretokenizer started every chunk at its end

The document-range path in `pretok` validated `--start` and `--end` by seeking and reading one byte
through `File::try_clone`. A duplicated descriptor shares the file offset, so the last check left
the reader at `--end`; `BufReader` then read the *next* chunk's range. The first 12 GB stream
(Nov 28 15:46) was built from shifted ranges: it dropped the first 1.598 GB of `train.bin` and the
first 1.462 GB of `train2.bin`, and duplicated the second half of each.

## Evidence

| artifact | value |
|---|---|
| `pretok --start 0 --end 1052` before the fix | first doc was raw offset 1052 ("Relatively new techniques"), 2 docs, 258 tokens |
| the same range after the fix | 1 doc, 232 tokens, `cmp` against `train.tok` doc 0 exits 0 |
| corrected `train12.tok` | 11,218,548,764 B, 2,800,571,911 tokens, 4,065,280 docs |
| corrected chunks 0+1+2 | 1,109,029,017 tokens, 1,609,728 docs, byte-identical to `train.tok` (`cmp` exit 0) |
| added-token ids in 2.8B | 13 (`151643`×2, `151644`×6, `151645`×5); max id 151645 |

The 1.109B baselines stand: the corrected prefix reproduces `train.tok` exactly, and the old
`train.tok` was not produced through the range path. The "control" run of 1.5388 was not a control;
it trained on the shifted, duplicated range against the unrelated val split.

The 13 added tokens keep `vocab = 151646`, so order 4 uses `Keying::Hashed` (4×18 > 64 bits).
Remapping them into `33024..33036` would restore packed keys; at 13 tokens the bits effect is noise.

## Falsifier

```sh
TOK=~/Workspace/apeiron-nq-count/target/release/examples/token_bank
$TOK pretok --file ~/data/climbmix/train.bin --start 0 --end 1052 \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --cap 32768 --out /tmp/t0.tok
cmp /tmp/t0.tok <(head -c "$(stat -c%s /tmp/t0.tok)" ~/data/tok/train.tok)
```

Exit 0 is the fixed state. Before the fix the same command emitted the document at byte 1052.

## Not covered

The first 12 GB run (1.9353 b/B) is invalid on both counts: it mixed a 151k-tokenized stream with
the 32k val, and its ranges were shifted. No data-scaling number from 12 GB exists until the
corrected stream is fitted. The range path has no committed test; the byte-identical 4.79 GB prefix
is the check that can fail.
