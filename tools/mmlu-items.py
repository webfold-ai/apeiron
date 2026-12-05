#!/usr/bin/env python3
"""Build a fixed zero-shot MMLU sample in the lm-eval JSONL schema.

Source: the authors' `data.tar` at
`https://people.eecs.berkeley.edu/~hendrycks/data.tar`, test split, one CSV per subject. The
tarball is the same 14,042 rows as `cais/mmlu` `all`/`test`; the subject order here is the
repository's 57 subject files, not the Hugging Face config order. The tarball's sha256 and the item
file's sha256 are the reproducibility anchors.

Template (zero-shot, four choices):

    Question: <question>
    A. <choice 0>
    B. <choice 1>
    C. <choice 2>
    D. <choice 3>
    Answer:

With `--form letter` the continuation is `" A"`, `" B"`, `" C"` or `" D"`. `norm_len` is 1, so
`acc_norm` is the same ranking as `acc`; MMLU's primary metric is `acc`.

With `--form text` the continuation is the choice text and `norm_len` is its character length. That
is not the MMLU metric; it is the diagnostic that asks whether the table ranks the answers when the
letter prior is removed. The prompt is identical in both forms, so the two files share item keys.

Usage:
    python3 tools/mmlu-items.py --limit 200 --out bench/mmlu/mmlu-200.jsonl
    python3 tools/mmlu-items.py --limit 200 --form text --out bench/mmlu/mmlu-200-text.jsonl
    python3 tools/mmlu-items.py --all --out bench/mmlu/mmlu-test.jsonl
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
DEFAULT_TAR = Path("/tmp/opencode/mmlu-data.tar")
SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
]


def fetch_tar(path: Path) -> bytes:
    if not path.exists():
        request = urllib.request.Request(BASE, headers={"User-Agent": "apeiron-mmlu-items/1"})
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(request, timeout=300) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def rows_of(subject: str, raw: bytes) -> list[tuple[str, int, list[str], str]]:
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text))
    out = []
    for index, row in enumerate(reader):
        if len(row) != 6:
            raise SystemExit(f"{subject}: row {index}: expected 6 fields, got {len(row)}")
        out.append((subject, index, row[:5], row[5].strip()))
    return out


def select(total: int, limit: int) -> list[int]:
    if limit >= total:
        return list(range(total))
    return [(2 * k + 1) * total // (2 * limit) for k in range(limit)]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--form", choices=("letter", "text"), default="letter")
    parser.add_argument("--tar", type=Path, default=DEFAULT_TAR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    tar_raw = fetch_tar(args.tar)
    rows: list[tuple[str, int, list[str], str]] = []
    with tarfile.open(fileobj=io.BytesIO(tar_raw), mode="r:") as archive:
        for subject in SUBJECTS:
            member = archive.extractfile(f"data/test/{subject}_test.csv")
            if member is None:
                raise SystemExit(f"{subject}: missing from {args.tar}")
            rows.extend(rows_of(subject, member.read()))
    if len(rows) != 14042:
        raise SystemExit(f"expected 14042 rows, got {len(rows)}")
    indices = list(range(len(rows))) if args.all else select(len(rows), args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subjects = set()
    with args.out.open("w", encoding="utf-8") as handle:
        for index in indices:
            subject, row_index, choices, answer = rows[index]
            if answer not in "ABCD":
                raise SystemExit(f"{subject}: row {row_index}: answer {answer!r}")
            labels = "ABCD"
            lines = [f"Question: {choices[0]}"]
            lines.extend(f"{labels[i]}. {choices[i + 1]}" for i in range(4))
            lines.append("Answer:")
            prompt = "\n".join(lines)
            gold = labels.index(answer)
            subjects.add(subject)
            handle.write(
                json.dumps(
                    {
                        "task": "mmlu",
                        "subject": subject,
                        "item": index,
                        "gold": gold,
                        "candidates": [
                            {
                                "prompt": prompt,
                                "continuation": " "
                                + (labels[i] if args.form == "letter" else choices[i + 1]),
                                "norm_len": 1
                                if args.form == "letter"
                                else len(choices[i + 1]),
                            }
                            for i in range(4)
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "items": len(indices),
                "subjects": len(subjects),
                "rows": len(rows),
                "tar_sha256": hashlib.sha256(tar_raw).hexdigest(),
                "out_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
