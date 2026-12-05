#!/usr/bin/env python3
"""Run the M8 20-task coding suite against the local count-model provider.

A task is complete when the function extracted from the model's answer compiles
together with the task's check and the check exits zero. The DeepSeek baseline is
read from an optional outcomes file; absent, the comparison is reported as
missing rather than assumed.
"""

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time

GEN_RE = re.compile(r"gen: prompt (\d+) tokens, (\d+) sampled in ([0-9.]+) s")
RSS_RE = re.compile(r"M8TIME wall=([0-9.]+) rss_kb=(\d+)")


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(p * len(ordered)) - 1)
    return ordered[rank]


def strip_fences(text):
    blocks = re.findall(r"```(?:rust|rs)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[0]
    return text


def extract_function(text):
    """Take one balanced Rust function from the first `fn` in the text."""
    start = text.find("fn ")
    if start < 0:
        return ""
    depth = 0
    opened = False
    i = start
    in_string = False
    in_char = False
    escaped = False
    while i < len(text):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_char = False
            i += 1
            continue
        if ch == '"':
            in_string = True
        elif ch == "'":
            # A lifetime such as 'a is not a char literal; treat a quote followed
            # by an identifier character and no closing quote soon as a lifetime.
            close = text.find("'", i + 1, i + 4)
            if close > i + 1:
                in_char = True
        elif ch == "{":
            depth += 1
            opened = True
        elif ch == "}":
            depth -= 1
            if opened and depth == 0:
                return text[start : i + 1]
        i += 1
    return text[start:]


def run_task(binary, task, fit, val, tokenizer, gen, seed, timeout, extra):
    prompt = "User: " + task["instruction"].replace("\n", " ") + "\nAssistant:"
    cmd = [
        "/usr/bin/time",
        "-f",
        "M8TIME wall=%e rss_kb=%M",
        binary,
        "convex",
        "--fit",
        fit,
        "--val",
        val,
        "--tokenizer",
        tokenizer,
        "--kn",
        "4",
        "--sample",
        "1",
        "--iters",
        "1",
        "--threads",
        "8",
        "--prompt",
        prompt,
        "--gen",
        str(gen),
        "--temp",
        "0",
        "--seed",
        str(seed),
        "--no-repeat",
        "8",
    ] + extra
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, errors="replace"
        )
    except subprocess.TimeoutExpired:
        return {
            "id": task["id"],
            "status": "timeout",
            "complete": False,
            "gen_seconds": None,
            "wall_seconds": round(time.time() - started, 3),
            "rss_kb": None,
        }
    wall = time.time() - started
    out = proc.stdout
    err = proc.stderr
    gen_match = GEN_RE.search(out)
    rss_match = RSS_RE.search(err)
    answer = out.rsplit("Assistant:", 1)[-1] if "Assistant:" in out else ""
    code = extract_function(strip_fences(answer))
    record = {
        "id": task["id"],
        "status": "ok" if proc.returncode == 0 else "runner_error",
        "gen_seconds": float(gen_match.group(3)) if gen_match else None,
        "wall_seconds": round(wall, 3),
        "rss_kb": int(rss_match.group(2)) if rss_match else None,
        "has_function": bool(code),
        "compiles": False,
        "complete": False,
        "code": code[:2000],
        "answer_tail": answer.strip()[-400:],
    }
    if not code:
        return record
    work = tempfile.mkdtemp(prefix="m8-")
    try:
        source = os.path.join(work, "main.rs")
        with open(source, "w") as handle:
            handle.write(code)
            handle.write("\n\n")
            handle.write(task["check"])
            handle.write("\n")
        binary_path = os.path.join(work, "check")
        compile_proc = subprocess.run(
            ["rustc", "--edition", "2021", "-o", binary_path, source],
            capture_output=True,
            text=True,
            timeout=60,
        )
        record["compiles"] = compile_proc.returncode == 0
        if compile_proc.returncode != 0:
            record["compile_error"] = compile_proc.stderr.strip().splitlines()[:4]
            return record
        check_proc = subprocess.run(
            [binary_path], capture_output=True, text=True, timeout=10
        )
        record["complete"] = check_proc.returncode == 0
        if check_proc.returncode != 0:
            record["check_error"] = (check_proc.stderr or check_proc.stdout).strip()[:400]
        return record
    finally:
        shutil.rmtree(work, ignore_errors=True)


def self_test():
    assert extract_function("prose fn f() { 1 } tail") == "fn f() { 1 }"
    assert extract_function("fn g() -> u8 {\n 2\n}\nprose") == "fn g() -> u8 {\n 2\n}"
    assert extract_function("no code here") == ""
    assert strip_fences("```rust\nfn h() { 3 }\n```") == "fn h() { 3 }\n"
    print("self-test: extractor and fence stripping pass")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-bank", default="target/release/examples/token_bank")
    parser.add_argument("--suite", default="bench/m8/suite.json")
    parser.add_argument("--fit", default=None)
    parser.add_argument("--val", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out", default="bench/m8/results.json")
    parser.add_argument("--gen", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--extra",
        default="",
        help="extra token_bank flags, for example the five-level table configuration",
    )
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.fit and args.val and args.tokenizer):
        parser.error("--fit, --val and --tokenizer are required")
    extra = shlex.split(args.extra)

    with open(args.suite) as handle:
        suite = json.load(handle)
    tasks = suite["tasks"]
    if len(tasks) != 20:
        raise SystemExit("the M8 suite must hold 20 tasks, found %d" % len(tasks))

    baseline = None
    if args.baseline and os.path.exists(args.baseline):
        with open(args.baseline) as handle:
            baseline = json.load(handle)

    records = []
    for index, task in enumerate(tasks, 1):
        record = run_task(
            args.token_bank,
            task,
            args.fit,
            args.val,
            args.tokenizer,
            args.gen,
            args.seed,
            args.timeout,
            extra,
        )
        records.append(record)
        print(
            "%2d/20 %-14s gen=%s compile=%s complete=%s"
            % (
                index,
                task["id"],
                "%.3fs" % record["gen_seconds"] if record.get("gen_seconds") is not None else "-",
                record.get("compiles"),
                record.get("complete"),
            ),
            flush=True,
        )

    completed = sum(1 for r in records if r.get("complete"))
    compiled = sum(1 for r in records if r.get("compiles"))
    produced = sum(1 for r in records if r.get("has_function"))
    gens = [r["gen_seconds"] for r in records if r.get("gen_seconds") is not None]
    rss = [r["rss_kb"] for r in records if r.get("rss_kb") is not None]
    baseline_completed = None
    if baseline is not None:
        baseline_completed = sum(1 for t in tasks if baseline.get(t["id"], False))
    summary = {
        "tasks": len(tasks),
        "produced_function": produced,
        "compiled": compiled,
        "completed": completed,
        "completion_rate": completed / len(tasks),
        "local_attempted": len(tasks),
        "local_share": 1.0,
        "gen_seconds_p50": percentile(gens, 0.50),
        "gen_seconds_p95": percentile(gens, 0.95),
        "gen_seconds_min": min(gens) if gens else None,
        "gen_seconds_max": max(gens) if gens else None,
        "wall_seconds_p50": percentile([r["wall_seconds"] for r in records], 0.50),
        "rss_kb_max": max(rss) if rss else None,
        "baseline_completed": baseline_completed,
        "baseline_ratio": (completed / baseline_completed) if baseline_completed else None,
    }
    print(json.dumps(summary, indent=2))
    payload = {"suite": suite.get("name"), "summary": summary, "records": records}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote " + args.out)


if __name__ == "__main__":
    main()
