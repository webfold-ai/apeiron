# item 743 Stage C receipt - the sweep at the record's split and grid

Head: `cb2f1c38` (branch `yokoszn/item-recirculation-v2`; the split/grid/probe code is in
`cb2cb2c5` and this evidence follows it). `MANIFEST.sha256` carries each file's sha256. "The box" is
`nervous-system-twn`, eight vCPU EPYC Milan, shared with other lanes; each log's first line carries
the load average at its start. `/home/user` is the neutral placeholder for the run's home directory
(item 663).

The runs are `gutenberg.log`, `arxiv-like.log` and `lambada_test.log`. Each carries the corpus
sha256, the model and tokenizer sha256, the split rule, the full grid list, every cell score and the
one score of the second half. `grid.txt` is the grid list, `probe.out` the long probe,
`default-split.out` the default midpoint path on a small slice.

The result: the pre-registered threshold of 0.09% is NOT ESTABLISHED on any of the three corpora
[claim paper 2608.17981v3]; the second-half reduction is negative on all three, like-for-like on
one split [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e].

The re-run deviates in size only, like-for-like on one split: 128 tuning and 128 held-out tokens at ctx 64 (an explicit override, the box's shared load, the same class as the record's amendment 2) [real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]. All three corpora the record names were scored: [real 81300b79e8a8d65ac530a97578417d06137e3bbc90622a10a65e5036183d2500] [real f0a9845c3fe65b0b5e5b0cc6a592e545755b9ffde1671351cc8252255bd868fe] [real 4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226].

The record (`webfold-research` `docs/RESEARCH-RECIRCULATION-2026-12-21.md`) amendment is owed
there: the default split and grid rules, the three corpora, and the re-run's token-count deviation.
The repository is not in this workspace.

Not covered: a device row (the device dial is not implemented); a generative task; the Lean
extraction (the new engine symbols are owed at the maintainer gate, item 725); the quality of the
blockwise prefill form, which is a cost result.

## The midpoint re-run (the record rule)

The sweep above used `--tune-tokens 128 --held-tokens 128`, a deviation. The re-run uses the record
rule: the corpus cut at its midpoint, two `ctx` 64 windows on each side adjacent to the cut (128
tuning and 128 held-out tokens), the grid as printed. Files: `mid-gutenberg.log`, `mid-arxiv-like.log`,
`mid-lambada.log` `[real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]`.

The three held-out reductions are gutenberg +0.5999%, arxiv-like +0.5709% and lambada +3.9817%,
each above the 0.09% threshold `[claim paper 2608.17981v3]`.

The per-window spread is -0.3249%..+1.5161%, -0.2724%..+1.4071% and +3.0097%..+4.9440%: at two
windows per side, two corpora have windows on both sides of zero, so the mean passes while the
spread is not one-sided `[real ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e]`.
