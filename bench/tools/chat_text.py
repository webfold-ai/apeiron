#!/usr/bin/env python3
"""Render the extracted chat turns as NUL-delimited documents for `token_bank pretok`.

One document is one session, so the KN table never counts across a conversation boundary. Turns
are separated by a blank line and prefixed with the role tag:

    User: <text>

    Assistant: <text>

The tags are protocol, not content: they are the only markup the model is trained to expect, and
the serving prompt uses the same two strings. `turn_bank` can change them, but a checkpoint trained
with one pair is scored and sampled with that pair.

The scored streams (`chat_train.txt`, `chat_val.txt`) contain active messages only. `--aux` writes
`chat_aux_train.txt` with the other prose the extractor found in the same train sessions: swipe
alternates, story canon and model-written chronicle summaries. Val aux is counted but never written
to the training stream.

Usage:
    python3 bench/tools/chat_text.py --dir bench/data/chat --aux
    python3 bench/tools/chat_text.py --dir bench/data/chat --role user=U --role assistant=A
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


# The Qwen control literals are added tokens with ids above the 33,024-id fit alphabet. A chat log
# can quote them (the sample does, in a note about tokenizers); left literal, `pretok` emits an id
# the count table cannot score. The bracketed forms are ordinary text and keep the quotation.
CONTROL = {
    "<|im_start|>": "[im_start]",
    "<|im_end|>": "[im_end]",
    "<|endoftext|>": "[endoftext]",
}


def sanitize(text: str) -> tuple[str, int]:
    replaced = 0
    for literal, safe in CONTROL.items():
        replaced += text.count(literal)
        text = text.replace(literal, safe)
    return text, replaced


def render(turns: list[dict], tags: dict[str, str]) -> tuple[str, int]:
    parts = []
    replaced = 0
    for turn in turns:
        text, count = sanitize(turn["text"].strip())
        replaced += count
        parts.append(f"{tags[turn['role']]}: {text}")
    return "\n\n".join(parts), replaced


def render_aux(session: str, group: list[dict], tags: dict[str, str]) -> tuple[list[str], int]:
    """Render the non-message prose of one train session as standalone documents.

    A swipe is conditioned on the immediate user turn before its parent assistant turn, then
    `Assistant (alternate):`. Canon and chronicle summaries are documents of their own; they carry
    their own tag so a model trained on them can tell the register apart.
    """
    messages = [t for t in group if t.get("kind", "message") == "message"]
    docs: list[str] = []
    replaced = 0
    for turn in group:
        kind = turn.get("kind", "message")
        if kind == "canon":
            text, count = sanitize(turn["text"].strip())
            replaced += count
            docs.append(f"Canon: {text}")
        elif kind == "chronicle":
            text, count = sanitize(turn["text"].strip())
            replaced += count
            docs.append(f"Chronicle: {text}")
        elif kind == "swipe":
            parent = turn.get("parent_seq", turn["seq"])
            prior = [m for m in messages if m["seq"] < parent]
            # The full prefix is the same for every swipe and would duplicate the conversation
            # once per alternate. The immediate user turn is the condition that changes the reply,
            # so the aux stream keeps that and drops the repeated history.
            prefix = [prior[-1]] if prior and prior[-1]["role"] == "user" else []
            context, count = render(prefix, tags)
            replaced += count
            text, count = sanitize(turn["text"].strip())
            replaced += count
            if context:
                docs.append(f"{context}\n\nAssistant (alternate): {text}")
            else:
                docs.append(f"Assistant (alternate): {text}")
    return docs, replaced


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dir", type=Path, default=Path("bench/data/chat"))
    parser.add_argument("--role", action="append", default=[])
    parser.add_argument(
        "--aux",
        action="store_true",
        help="also write chat_aux_train.txt from swipes, canon and chronicle",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="restrict sessions to a source id (repeatable), e.g. sillytavern",
    )
    parser.add_argument("--prefix", default="chat_", help="output filename prefix")
    args = parser.parse_args(argv)
    tags = {"user": "User", "assistant": "Assistant"}
    for pair in args.role:
        role, tag = pair.split("=", 1)
        if role not in tags:
            raise SystemExit(f"unknown role {role!r}")
        tags[role] = tag

    turns = [json.loads(line) for line in (args.dir / "turns.jsonl").read_text().splitlines()]
    split = json.loads((args.dir / "split.json").read_text())
    sides = {session: side for side in ("train", "val") for session in split[side]}
    by_session: dict[str, list[dict]] = defaultdict(list)
    for turn in turns:
        by_session[f"{turn['source']}:{turn['session']}"].append(turn)
    unseen = set(by_session) - set(sides)
    if unseen:
        raise SystemExit(f"{len(unseen)} sessions missing from split.json")
    if args.source:
        wanted = set(args.source)
        by_session = {
            session: group
            for session, group in by_session.items()
            if session.split(":", 1)[0] in wanted
        }
        if not by_session:
            raise SystemExit(f"no sessions for sources {sorted(wanted)}")

    def messages(group: list[dict]) -> list[dict]:
        return [t for t in group if t.get("kind", "message") == "message"]

    # A session without both roles is a prompt or a greeting, not a conversation. The subagent
    # banners are one-turn user sessions and would otherwise make a whole val document a verbatim
    # training string; the one-message SillyTavern greeting is not an exchange either.
    unpaired = [
        s for s, group in by_session.items()
        if not any(t["role"] == "assistant" for t in messages(group))
        or not any(t["role"] == "user" for t in messages(group))
    ]
    dropped_turns = sum(len(messages(by_session[s])) for s in unpaired)
    dropped_bytes = sum(t["bytes"] for s in unpaired for t in messages(by_session[s]))
    for session in unpaired:
        del by_session[session]

    # A val turn that appears verbatim in a train turn is decontaminated: the count fit has seen
    # it and its b/B is copying, not prediction. Drop it from the val render only.
    train_hashes = {
        t["sha256"]
        for s in by_session
        if sides[s] == "train"
        for t in messages(by_session[s])
    }
    removed_dup_turns = 0
    removed_dup_bytes = 0

    summary = {
        "tags": tags,
        "control_replacements": 0,
        "dropped_unpaired_sessions": len(unpaired),
        "dropped_unpaired_turns": dropped_turns,
        "dropped_unpaired_bytes": dropped_bytes,
        "removed_val_duplicate_turns": 0,
        "removed_val_duplicate_bytes": 0,
        "sides": {},
        "aux": {},
    }
    for side in ("train", "val"):
        sessions = [s for s in sorted(by_session) if sides[s] == side]
        docs = []
        side_turns = 0
        for session in sessions:
            group = messages(by_session[session])
            if side == "val":
                kept = [t for t in group if t["sha256"] not in train_hashes]
                removed_dup_turns += len(group) - len(kept)
                removed_dup_bytes += sum(
                    t["bytes"] for t in group if t["sha256"] in train_hashes
                )
                group = kept
                if not group:
                    continue
            document, replaced = render(group, tags)
            summary["control_replacements"] += replaced
            docs.append(document)
            side_turns += len(group)
        text = "\0".join(docs) + "\0"
        path = args.dir / f"{args.prefix}{side}.txt"
        path.write_text(text, encoding="utf-8")
        summary["sides"][side] = {
            "sessions": len(docs),
            "documents": text.count("\0"),
            "bytes": len(text.encode("utf-8")),
            "turns": side_turns,
            "path": str(path),
        }

    if args.aux:
        aux_docs = []
        aux_sessions = 0
        for session in sorted(by_session):
            if sides[session] != "train":
                continue
            docs, replaced = render_aux(session, by_session[session], tags)
            if not docs:
                continue
            summary["control_replacements"] += replaced
            aux_docs.extend(docs)
            aux_sessions += 1
        text = "\0".join(aux_docs) + ("\0" if aux_docs else "")
        path = args.dir / f"{args.prefix}aux_train.txt"
        path.write_text(text, encoding="utf-8")
        summary["aux"]["train"] = {
            "sessions": aux_sessions,
            "documents": len(aux_docs),
            "bytes": len(text.encode("utf-8")),
            "path": str(path),
        }
        summary["aux"]["val_bytes"] = sum(
            t["bytes"]
            for s in by_session
            if sides[s] == "val"
            for t in by_session[s]
            if t.get("kind", "message") != "message"
        )

    summary["removed_val_duplicate_turns"] = removed_dup_turns
    summary["removed_val_duplicate_bytes"] = removed_dup_bytes
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
