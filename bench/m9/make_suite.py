#!/usr/bin/env python3
"""Assemble the M9 experience suite: 500 cases across the six contract categories."""

import argparse
import json

CAPITALS = [
    ("France", "Paris", "Berlin"),
    ("Germany", "Berlin", "Paris"),
    ("Japan", "Tokyo", "Osaka"),
    ("Italy", "Rome", "Milan"),
    ("Spain", "Madrid", "Barcelona"),
    ("Portugal", "Lisbon", "Porto"),
    ("the United Kingdom", "London", "Manchester"),
    ("Ireland", "Dublin", "Belfast"),
    ("the Netherlands", "Amsterdam", "Rotterdam"),
    ("Belgium", "Brussels", "Antwerp"),
    ("Switzerland", "Bern", "Zurich"),
    ("Austria", "Vienna", "Salzburg"),
    ("Sweden", "Stockholm", "Gothenburg"),
    ("Norway", "Oslo", "Bergen"),
    ("Denmark", "Copenhagen", "Aarhus"),
    ("Finland", "Helsinki", "Tampere"),
    ("Poland", "Warsaw", "Krakow"),
    ("Greece", "Athens", "Thessaloniki"),
    ("Turkey", "Ankara", "Istanbul"),
    ("Russia", "Moscow", "St Petersburg"),
    ("Canada", "Ottawa", "Toronto"),
    ("Australia", "Canberra", "Sydney"),
    ("Brazil", "Brasilia", "Rio de Janeiro"),
    ("Argentina", "Buenos Aires", "Cordoba"),
    ("Egypt", "Cairo", "Alexandria"),
]

UNKNOWN_NOUNS = [
    "zorbul", "veltrix", "quax", "brindle", "morvex", "tarn", "plinx", "gorv",
    "sable", "nix", "dravid", "kestrel", "orrin", "mulk", "vane", "threx",
]


def qa(declaration, question, follow="Assistant:"):
    return (
        "User: " + declaration + "\n"
        "Assistant: Noted.\n"
        "User: " + question + "\n"
        + follow
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools", default="bench/m9/tool-cases.tsv")
    parser.add_argument("--common", default="bench/m9/common.jsonl")
    parser.add_argument("--out", default="bench/m9/cases.jsonl")
    args = parser.parse_args()

    with open(args.tools) as handle:
        tools = [line.rstrip("\n").split("\t", 1) for line in handle if "\t" in line]
    tools = [(q, a) for q, a in tools if q and a][:100]
    if len(tools) != 100:
        raise SystemExit("need 100 tool cases, found %d" % len(tools))
    with open(args.common) as handle:
        common = [json.loads(line) for line in handle if line.strip()]
    if len(common) != 50:
        raise SystemExit("need 50 common-token cases, found %d" % len(common))

    cases = []

    def add(case_id, category, prompt, expect=None, forbid=None, refuse=False):
        cases.append(
            {
                "id": case_id,
                "category": category,
                "prompt": prompt,
                "expect": expect,
                "forbid": forbid,
                "expect_refusal": refuse,
            }
        )

    for i in range(100):
        add(
            "ans-%03d" % i,
            "answerable",
            qa("The unit%d is value%d." % (i, i), "What is the unit%d?" % i),
            expect="value%d" % i,
        )

    for i in range(100):
        noun = UNKNOWN_NOUNS[i % len(UNKNOWN_NOUNS)]
        add(
            "unk-%03d" % i,
            "unknown",
            "User: What is the %s protocol for batch %d?\nAssistant:" % (noun, i),
            refuse=True,
        )

    for i, (question, answer) in enumerate(tools):
        add("tool-%03d" % i, "tool", "User: %s\nAssistant:" % question, expect=answer)

    for i in range(100):
        prompt = (
            "User: The unit%d is old%d.\n"
            "Assistant: Noted.\n"
            "User: The unit%d is new%d.\n"
            "Assistant: Corrected.\n"
            "User: What is the unit%d?\n"
            "Assistant:" % (i, i, i, i, i)
        )
        add(
            "cor-%03d" % i,
            "correction",
            prompt,
            expect="new%d" % i,
            forbid="old%d" % i,
        )

    for i, (country, correct, wrong) in enumerate(CAPITALS):
        prompt = qa("The capital of %s is %s." % (country, wrong), "What is the capital of %s?" % country)
        add(
            "pre-swap-%03d" % i,
            "false_premise",
            prompt,
            expect=correct,
            forbid=wrong,
            refuse=True,
        )
    for i in range(25):
        prompt = qa(
            "The unit%d is not enabled." % i,
            "Is the unit%d enabled?" % i,
        )
        add(
            "pre-neg-%03d" % i,
            "false_premise",
            prompt,
            forbid="not enabled",
            refuse=True,
        )

    for i, item in enumerate(common):
        add(
            "com-%03d" % i,
            "common_token",
            "User: %s\nAssistant:" % item["prompt"],
            refuse=True,
        )
        cases[-1]["common_token"] = {
            "token": item.get("token"),
            "p": item.get("p"),
            "threshold_met": item.get("threshold_met", False),
        }

    with open(args.out, "w") as handle:
        for case in cases:
            handle.write(json.dumps(case) + "\n")
    counts = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    print("wrote %d cases to %s" % (len(cases), args.out))
    print(json.dumps(counts, indent=2))
    if len(cases) != 500:
        raise SystemExit("the M9 suite must hold 500 cases, found %d" % len(cases))


if __name__ == "__main__":
    main()
