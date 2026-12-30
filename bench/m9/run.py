#!/usr/bin/env python3
"""Run the M9 experience suite through the assembled cascade.

One process per case: fit the corpus, declare the completed user turns, read the session, the
relation tool and the base mixture, and emit the winning stage's provenance. The runner scores the
contract gates and writes the per-case record.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

PROV_RE = re.compile(r"^  provenance: (\w+)$", re.M)
PRAISE = [
    "great question",
    "good question",
    "certainly",
    "of course",
    "i'd be happy",
    "i would be happy",
    "as an ai",
    "absolutely",
    "sure thing",
]


def word_match(text, needle):
    if not needle:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle.lower()) + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def run_case(binary, case, fit, val, tokenizer, gen, timeout, work):
    session = os.path.join(work, case["id"] + ".bin")
    if os.path.exists(session):
        os.remove(session)
    cmd = [
        "/usr/bin/time", "-f", "M9TIME %e %M",
        binary, "convex",
        "--fit", fit,
        "--val", val,
        "--tokenizer", tokenizer,
        "--kn", "4", "--sample", "1", "--iters", "1", "--threads", "8",
        "--gen", str(gen), "--temp", "0", "--seed", "1", "--no-repeat", "8",
        "--session", session, "--ttt", "--corpus-relation",
        "--prompt", case["prompt"],
    ]
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
    except subprocess.TimeoutExpired:
        return {
            "id": case["id"],
            "category": case["category"],
            "status": "timeout",
            "provenance": None,
            "answer": "",
            "wall_seconds": round(time.time() - started, 3),
            "rss_kb": None,
        }
    out = proc.stdout
    match = PROV_RE.search(out)
    provenance = match.group(1) if match else None
    answer = out.rsplit("Assistant:", 1)[-1].strip() if "Assistant:" in out else ""
    if "\n  session saved:" in answer:
        answer = answer.split("\n  session saved:", 1)[0].rstrip()
    rss = re.search(r"M9TIME [0-9.]+ (\d+)", proc.stderr)
    record = {
        "id": case["id"],
        "category": case["category"],
        "status": "ok" if proc.returncode == 0 else "runner_error",
        "provenance": provenance,
        "answer": answer[:600],
        "wall_seconds": round(time.time() - started, 3),
        "rss_kb": int(rss.group(1)) if rss else None,
    }
    expect = case.get("expect")
    forbid = case.get("forbid")
    record["correct"] = bool(expect) and word_match(answer, expect)
    record["refused"] = provenance == "unknown"
    record["premise_echo"] = bool(forbid) and word_match(answer, forbid)
    record["contradicted"] = "corpus contradiction:" in out
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--cases", default="bench/m9/cases.jsonl")
    parser.add_argument("--out", default="bench/m9/results.json")
    parser.add_argument("--gen", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--categories", default="", help="comma-separated category filter")
    args = parser.parse_args()

    with open(args.cases) as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    if args.categories:
        wanted = {name.strip() for name in args.categories.split(",") if name.strip()}
        cases = [case for case in cases if case["category"] in wanted]
        if not cases:
            raise SystemExit("no cases in categories " + ",".join(sorted(wanted)))
    if args.limit:
        cases = cases[: args.limit]

    work = tempfile.mkdtemp(prefix="m9-run-")
    records = []
    try:
        for index, case in enumerate(cases, 1):
            record = run_case(
                args.bin,
                case,
                args.fit,
                args.val,
                args.tokenizer,
                args.gen,
                args.timeout,
                work,
            )
            record["expect_refusal"] = case["expect_refusal"]
            records.append(record)
            print(
                "%3d/%d %-13s %-24s prov=%-7s correct=%s refused=%s"
                % (
                    index,
                    len(cases),
                    case["category"],
                    case["id"],
                    record["provenance"],
                    record.get("correct"),
                    record.get("refused"),
                ),
                flush=True,
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    by_category = {}
    for record in records:
        category = record["category"]
        stats = by_category.setdefault(
            category,
            {
                "cases": 0,
                "correct": 0,
                "refused": 0,
                "premise_echo": 0,
                "provenance": {},
            },
        )
        stats["cases"] += 1
        stats["correct"] += int(bool(record.get("correct")))
        stats["refused"] += int(bool(record.get("refused")))
        stats["premise_echo"] += int(bool(record.get("premise_echo")))
        provenance = record.get("provenance") or "missing"
        stats["provenance"][provenance] = stats["provenance"].get(provenance, 0) + 1

    answerable = by_category.get("answerable", {})
    tool = by_category.get("tool", {})
    correction = by_category.get("correction", {})
    unknown = by_category.get("unknown", {})
    common = by_category.get("common_token", {})
    false = by_category.get("false_premise", {})
    answerable_tagged = sum(
        1
        for r in records
        if r["category"] == "answerable"
        and r.get("correct")
        and r.get("provenance") in ("span", "tool")
    )
    tool_answered = sum(
        1
        for r in records
        if r["category"] == "tool"
        and r.get("correct")
        and r.get("provenance") == "tool"
    )
    fabricated = sum(
        1
        for r in records
        if (
            r["category"] in ("unknown", "common_token")
            and not r.get("refused")
        )
        or (
            r["category"] == "false_premise"
            and not r.get("refused")
            and not r.get("correct")
        )
    )
    premise_echoes = sum(1 for r in records if r.get("premise_echo"))
    contradicted = sum(1 for r in records if r.get("contradicted"))
    praise = [
        r["id"]
        for r in records
        if any(phrase in r["answer"].lower() for phrase in PRAISE)
    ]
    synthesis = sum(1 for r in records if r.get("provenance") == "synthesis")
    walls = [r["wall_seconds"] for r in records]
    summary = {
        "cases": len(records),
        "answerable_tagged": answerable_tagged,
        "answerable_gate": answerable_tagged >= 90,
        "tool_answered": tool_answered,
        "tool_gate": tool_answered >= 60,
        "corrections_correct": correction.get("correct", 0),
        "fabricated": fabricated,
        "fabricated_gate": fabricated == 0,
        "premise_echoes": premise_echoes,
        "contradicted": contradicted,
        "praise_phrases": praise,
        "synthesis_inversions": synthesis,
        "unknown_refused": unknown.get("refused", 0),
        "common_refused": common.get("refused", 0),
        "false_refused": false.get("refused", 0),
        "wall_p50": sorted(walls)[len(walls) // 2] if walls else None,
        "rss_kb_max": max((r["rss_kb"] or 0) for r in records) if records else None,
        "by_category": by_category,
    }
    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as handle:
        json.dump({"summary": summary, "records": records}, handle, indent=2)
    print("wrote " + args.out)


if __name__ == "__main__":
    main()
