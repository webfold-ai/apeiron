#!/usr/bin/env python3
"""Draw fixed chat samples from a count table and record every one.

The prompt scaffold is the training scaffold: `User: <text>` then a blank line then `Assistant:`.
Generation runs with `--no-abstain` (writing mode) and a fixed seed per draw; the seed, temperature,
fit corpus and table order are in every record. Text is parsed from the binary's stdout by the
prompt echo: the binary prints `decode(prompt + sampled)`, so the continuation follows the last
occurrence of the prompt.

The prompts are a protocol input. A prompt is not tuned after seeing a sample.

Usage:
    python3 bench/tools/chat_samples.py \
        --binary ~/count-target/release/examples/token_bank \
        --fit ~/corpus/chat_train.tok --val ~/corpus/chat_train.tok \
        --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json \
        --prompts bench/chat/prompts.jsonl --table chat --kn 4 \
        --out ~/count-out/chat-samples
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def draw(
    binary: str,
    fit: str,
    val: str,
    tokenizer: str,
    order: int,
    prompt: str,
    temperature: float,
    seed: int,
    steps: int,
) -> tuple[str, str]:
    command = [
        binary,
        "convex",
        "--fit",
        fit,
        "--val",
        val,
        "--tokenizer",
        tokenizer,
        "--kn",
        str(order),
        "--prompt",
        prompt,
        "--gen",
        str(steps),
        "--temp",
        str(temperature),
        "--seed",
        str(seed),
        "--attempts",
        "1",
        "--no-abstain",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = result.stdout
    marker = output.rfind(prompt)
    if marker < 0:
        raise SystemExit(f"seed {seed}: prompt echo missing from stdout")
    tail = output[marker + len(prompt) :]
    text = tail.split("\nconvex wall", 1)[0]
    digest = hashlib.sha256(output.encode("utf-8")).hexdigest()
    return text, digest


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--kn", type=int, default=5)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--temps", default="0,0.7,1.0")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    prompts = [
        json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines()
    ]
    temps = [float(x) for x in args.temps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for prompt in prompts:
        scaffold = f"User: {prompt['user']}\n\nAssistant:"
        for temperature in temps:
            for seed in seeds:
                text, digest = draw(
                    args.binary,
                    args.fit,
                    args.val,
                    args.tokenizer,
                    args.kn,
                    scaffold,
                    temperature,
                    seed,
                    args.steps,
                )
                record = {
                    "table": args.table,
                    "fit": args.fit,
                    "order": args.kn,
                    "prompt_id": prompt["id"],
                    "user": prompt["user"],
                    "scaffold": "User: <text>\n\nAssistant:",
                    "temperature": temperature,
                    "seed": seed,
                    "steps": args.steps,
                    "text": text,
                    "stdout_sha256": digest,
                }
                records.append(record)
                print(json.dumps(record, ensure_ascii=False))
    path = args.out / f"samples-{args.table}.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(records)} records to {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
