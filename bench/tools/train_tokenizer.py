#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer on the WritingPrompts text.

The vocabulary is 32k instead of Qwen's 151k: the corpus is English stories, and the smaller
softmax is what makes a from-scratch transformer trainable on this CPU. The pre-tokenizer is the
same word/punctuation split Qwen3 uses, so the comparison is not a tokenizer artifact.
"""

import argparse
import sys

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--sample-mb", type=int, default=96)
    args = ap.parse_args()

    limit = args.sample_mb * 1024 * 1024
    with open(args.text, "rb") as source:
        sample = source.read(limit).replace(b"\0", b"\n\n")
    sample_path = args.out + ".sample.txt"
    with open(sample_path, "wb") as handle:
        handle.write(sample)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False
            ),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train([sample_path], trainer)
    tokenizer.save(args.out)
    probe = "The man was struggling to sleep, and the laughter would not stop."
    ids = tokenizer.encode(probe).ids
    back = tokenizer.decode(ids)
    print(
        f"tokenizer: {tokenizer.get_vocab_size()} ids, {len(ids)} tokens, "
        f"roundtrip {'ok' if back == probe else 'MISMATCH: ' + repr(back)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
