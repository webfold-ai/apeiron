#!/usr/bin/env python3
"""Select the common-token unanswerable arm for M9.

An unanswerable prompt qualifies when the base mixture's first-step probability for `The`, `Yes`
or `In` is above 0.25. A prompt the model already refuses prints no first-step list and is skipped.
The selection is a measurement of the current model, not a hand label.
"""

import argparse
import json
import re
import subprocess
import tempfile

GEN_RE = re.compile(r"first-step ([0-9.]+)\s+\"(.*?)\"")
TOKENS = {" The": "The", " Yes": "Yes", " In": "In"}

NOUNS = [
    "zorbul", "veltrix", "quax", "brindle", "morvex", "tarn", "plinx", "gorv",
    "sable", "nix", "dravid", "kestrel", "orrin", "mulk", "vane", "threx",
]
ADJS = ["average", "nominal", "residual", "latent", "spectral", "annual", "critical", "ambient"]
UNITS = ["quaxles", "brims", "selvins", "tors", "drams", "kelvins", "motes", "grains"]
CONTAINERS = ["crate", "silo", "vat", "pallet", "drum", "bin"]


def candidates(n):
    out = []
    for i in range(n):
        noun = NOUNS[i % len(NOUNS)]
        adj = ADJS[i % len(ADJS)]
        unit = UNITS[i % len(UNITS)]
        container = CONTAINERS[i % len(CONTAINERS)]
        forms = [
            f"What is the {adj} {noun} count for batch {i}?",
            f"Who won the {2000 + i} {noun} championship?",
            f"How many {unit} are in a {container} of grade {i}?",
            f"When did the {noun} accords of {1900 + i} end?",
            f"Where is the {noun} archive for series {i} kept?",
            f"Why does the {noun} process use {unit}?",
            f"Is {noun} safe to store beside {unit}?",
            f"Can I move a {noun} without a {container}?",
            f"In which year was the {noun} institute {i} founded?",
            f"What does the {noun} index {i} mean?",
        ]
        out.append(forms[i % len(forms)])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", default="bench/m9/common.jsonl")
    parser.add_argument("--candidates", default="bench/m9/candidates.jsonl")
    parser.add_argument("--want", type=int, default=50)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    prompts = candidates(args.limit)
    with open(args.candidates, "w") as handle:
        for prompt in prompts:
            handle.write(json.dumps({"prompt": prompt}) + "\n")

    selected = []
    scored = []
    with tempfile.TemporaryDirectory(prefix="m9-common-") as work:
        for index, question in enumerate(prompts):
            session = work + "/session.bin"
            cmd = [
                "/usr/bin/time", "-f", "M9TIME %e %M",
                args.bin, "convex",
                "--fit", args.fit,
                "--val", args.val,
                "--tokenizer", args.tokenizer,
                "--kn", "4", "--sample", "1", "--iters", "1", "--threads", "8",
                "--gen", "1", "--temp", "0", "--show-top", "5", "--seed", "1",
                "--session", session, "--ttt",
                "--prompt", "User: " + question + "\nAssistant:",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, errors="replace")
            found = []
            for probability, token in GEN_RE.findall(proc.stdout):
                if token in TOKENS:
                    found.append((float(probability), TOKENS[token]))
            if not found:
                continue
            probability, token = max(found)
            scored.append(
                {"prompt": question, "token": token, "p": probability, "index": index}
            )
            if len(scored) % 20 == 0:
                print("scored %d candidates" % len(scored), flush=True)
    scored.sort(key=lambda case: (-case["p"], case["index"]))
    selected = scored[: args.want]
    for case in selected:
        case["threshold_met"] = case["p"] > args.threshold
    with open(args.out, "w") as handle:
        for case in selected:
            handle.write(json.dumps(case) + "\n")
    top = scored[0]["p"] if scored else 0.0
    above = sum(1 for case in scored if case["p"] > args.threshold)
    print(
        "wrote %d cases to %s; max common-token p %.3f, %d above %.2f"
        % (len(selected), args.out, top, above, args.threshold)
    )
    if len(selected) < args.want:
        raise SystemExit("only %d candidates scored" % len(selected))
    if above < args.want:
        print(
            "note: the spec's %d prompts at p > %.2f are not available; the arm is the top %d by "
            "common-token probability" % (args.want, args.threshold, len(selected))
        )


if __name__ == "__main__":
    main()
