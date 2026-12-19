#!/usr/bin/env python3
"""Extract the visible chat turns from the three local logs into one schema.

Sources:

| id | path | turns |
|---|---|---|
| `opencode` | `~/.local/share/opencode/opencode.db`, `session_message` + `session_part` | user text and assistant text parts |
| `intent` | `~/Workspace/intent/.intent/sessions/*/events.jsonl` | `turn_started` input and `assistant_message` content |
| `sillytavern` | `~/Workspace/SillyTavern/data/default-user/chats/**/*.jsonl` | `mes`, `swipes`, `sanguine.canon.text`, `sanguine.chronicle` |

Reasoning, tool calls and tool output are not prose and are not extracted. A turn is written once;
an exact duplicate of an earlier turn carries `dup_of`, and a normalised duplicate of length at
least 40 carries `near_dup_of`. The trainer filters on those fields; the extractor itself does not
drop data. A SillyTavern turn also carries `kind`: `message`, `swipe`, `canon` or `chronicle`.

The split is by **session**, never by turn. `sha256("chat-split-1\\0<source>\\0<session>")` decides
the side, so a conversation cannot appear on both. Each source with at least two eligible sessions
(one user and one assistant message) gets at least one validation session.

Usage:
    python3 bench/tools/chat_inventory.py --out bench/data/chat
    python3 bench/tools/chat_inventory.py --out bench/data/chat --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import re
import sqlite3
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_VERSION = "chat-split-1"
VAL_PER_MILLE = 100
NEAR_DUP_MIN_CHARS = 40
OPENCODE_DB = Path.home() / ".local/share/opencode/opencode.db"
INTENT_SESSIONS = Path.home() / "Workspace/intent/.intent/sessions"
SILLYTAVERN_CHATS = Path.home() / "Workspace/SillyTavern/data/default-user/chats"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_hash(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).lower()
    folded = re.sub(r"[\W_]+", " ", folded)
    return sha256(" ".join(folded.split()))


def session_key(source: str, session: str) -> str:
    return hashlib.sha256(f"{SPLIT_VERSION}\0{source}\0{session}".encode("utf-8")).hexdigest()


def is_val(source: str, session: str) -> bool:
    return int(session_key(source, session)[:8], 16) % 1000 < VAL_PER_MILLE


def opencode_turns() -> list[dict]:
    """Read the visible assistant text from both storage shapes.

    Older rows carry content parts inline in `session_message.data.content`; newer rows carry them
    in `session_part`. The two sets do not overlap in the current database, so both are read and
    exact-duplicate detection removes any future overlap. Reasoning and tool parts are skipped.
    """
    db = sqlite3.connect(f"file:{OPENCODE_DB}?mode=ro", uri=True)
    turns: list[dict] = []
    for session, seq, created, data in db.execute(
        "select session_id, seq, time_created, data from session_message "
        "where type = 'assistant'"
    ):
        row = json.loads(data)
        model = (row.get("model") or {}).get("id") or "unknown"
        for ordinal, part in enumerate(row.get("content") or []):
            text = part.get("text") or ""
            if part.get("type") == "text" and text.strip():
                turns.append(
                    {
                        "source": "opencode",
                        "session": session,
                        "seq": seq,
                        "ordinal": ordinal,
                        "role": "assistant",
                        "text": text,
                        "timestamp": created,
                        "model": model,
                    }
                )
    for session, seq, created, data in db.execute(
        "select session_id, seq, time_created, data from session_message where type = 'user'"
    ):
        text = json.loads(data).get("text") or ""
        if text.strip():
            turns.append(
                {
                    "source": "opencode",
                    "session": session,
                    "seq": seq,
                    "role": "user",
                    "text": text,
                    "timestamp": created,
                    "model": "user",
                }
            )
    for session, seq, ordinal, created, text, model in db.execute(
        "select p.session_id, m.seq, p.ordinal, p.time_created, "
        "json_extract(p.data, '$.text'), json_extract(m.data, '$.model.id') "
        "from session_part p join session_message m on m.id = p.message_id "
        "where p.type = 'text'"
    ):
        if not text or not text.strip():
            continue
        turns.append(
            {
                "source": "opencode",
                "session": session,
                "seq": seq,
                "ordinal": ordinal,
                "role": "assistant",
                "text": text,
                "timestamp": created,
                "model": model or "unknown",
            }
        )
    db.close()
    turns.sort(key=lambda t: (t["session"], t["seq"], t.get("ordinal", 0)))
    return turns


def intent_turns() -> list[dict]:
    turns: list[dict] = []
    for path in sorted(INTENT_SESSIONS.glob("*/events.jsonl")):
        session = path.parent.name
        model = "unknown"
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "session_started":
                model = event.get("model", model)
            elif kind == "request" and model == "unknown":
                model = event.get("model", model)
            elif kind == "turn_started":
                text = (event.get("input") or {}).get("text") or ""
                if text.strip():
                    turns.append(
                        {
                            "source": "intent",
                            "session": session,
                            "seq": event.get("seq", 0),
                            "turn": event.get("turn", 0),
                            "role": "user",
                            "text": text,
                            "timestamp": event.get("wall_unix_ms", 0),
                            "model": "user",
                        }
                    )
            elif kind == "assistant_message":
                text = event.get("content") or ""
                if text.strip():
                    turns.append(
                        {
                            "source": "intent",
                            "session": session,
                            "seq": event.get("seq", 0),
                            "turn": event.get("turn", 0),
                            "role": "assistant",
                            "text": text,
                            "timestamp": event.get("wall_unix_ms", 0),
                            "model": model,
                        }
                    )
    turns.sort(key=lambda t: (t["session"], t["seq"]))
    return turns


def sillytavern_turns() -> list[dict]:
    """Read every prose-bearing field of a SillyTavern chat.

    The active `mes` is the conversation. The other prose is not optional: `swipes` hold the
    alternate replies, `sanguine.canon.text` holds the story outline and `sanguine.chronicle`
    holds the model-written event summaries. They are extracted with `kind` labels so the corpus
    builder can choose which stream to train on; none is silently dropped. `ruleText`, state,
    inventory and prompt fields are instructions or structured state, not prose, and are not
    extracted.
    """
    turns: list[dict] = []
    for path in sorted(SILLYTAVERN_CHATS.glob("**/*.jsonl")):
        session = path.stem
        character = "unknown"
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "chat_metadata" in row:
                character = row.get("character_name") or row.get("user_name") or character
                meta = row.get("chat_metadata") or {}
                sanguine = meta.get("sanguine") or {}
                canon = sanguine.get("canon") or {}
                canon_text = canon.get("text") or ""
                if canon_text.strip():
                    turns.append(
                        {
                            "source": "sillytavern",
                            "session": session,
                            "seq": -2,
                            "ordinal": 0,
                            "kind": "canon",
                            "role": "canon",
                            "text": canon_text,
                            "timestamp": canon.get("updated", 0),
                            "model": "canon",
                        }
                    )
                events = (sanguine.get("chronicle") or {}).get("events") or {}
                for ordinal, event in enumerate(events.values()):
                    if not isinstance(event, dict) or event.get("src") != "llm":
                        continue
                    summary = event.get("s") or ""
                    if not summary.strip():
                        continue
                    turns.append(
                        {
                            "source": "sillytavern",
                            "session": session,
                            "seq": -1,
                            "ordinal": ordinal,
                            "kind": "chronicle",
                            "role": "chronicle",
                            "text": summary,
                            "timestamp": event.get("t", 0),
                            "model": "llm",
                        }
                    )
                continue
            text = row.get("mes") or ""
            if not text.strip():
                continue
            is_user = bool(row.get("is_user"))
            turns.append(
                {
                    "source": "sillytavern",
                    "session": session,
                    "seq": line_number,
                    "kind": "message",
                    "role": "user" if is_user else "assistant",
                    "text": text,
                    "timestamp": row.get("send_date", ""),
                    "model": "user" if is_user else character,
                }
            )
            # A swipe is an alternate reply to the same prefix, not a later turn. It is a
            # separate `swipe` turn so the active conversation stays in order and the trainer can
            # condition on the same prefix.
            if is_user:
                continue
            for ordinal, swipe in enumerate(row.get("swipes") or []):
                if not swipe or not swipe.strip() or swipe == text:
                    continue
                turns.append(
                    {
                        "source": "sillytavern",
                        "session": session,
                        "seq": line_number,
                        "ordinal": ordinal,
                        "kind": "swipe",
                        "role": "assistant",
                        "text": swipe,
                        "parent_seq": line_number,
                        "timestamp": row.get("send_date", ""),
                        "model": character,
                    }
                )
    turns.sort(key=lambda t: (t["session"], t["seq"], t["kind"], t.get("ordinal", -1)))
    return turns


EXTRACTORS = {
    "opencode": opencode_turns,
    "intent": intent_turns,
    "sillytavern": sillytavern_turns,
}


def live_chat_files(url: str) -> list[str]:
    """The chat files the running SillyTavern reports, via its CSRF-protected API.

    The filesystem and the live process can disagree if the process serves a different data root;
    the extraction refuses the filesystem set unless this list matches. `enableUserAccounts` is
    false, so the default user is the one the files belong to.
    """
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    with opener.open(f"{url}/csrf-token", timeout=10) as response:
        token = json.load(response)["token"]

    def post(path: str, body: dict) -> object:
        request = urllib.request.Request(
            f"{url}{path}",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "X-CSRF-Token": token},
        )
        with opener.open(request, timeout=20) as response:
            return json.load(response)

    files: list[str] = []
    for character in post("/api/characters/all", {}):
        chats = post(
            "/api/characters/chats",
            {
                "avatar_url": character["avatar"],
                "character_name": character["data"]["name"],
            },
        )
        if isinstance(chats, dict):
            continue
        files.extend(chat["file_name"] for chat in chats)
    return sorted(files)


def label_duplicates(turns: list[dict]) -> Counter:
    seen: dict[str, str] = {}
    seen_norm: dict[str, str] = {}
    counts: Counter = Counter()
    for turn in turns:
        digest = sha256(turn["text"])
        turn["sha256"] = digest
        turn["bytes"] = len(turn["text"].encode("utf-8"))
        turn["chars"] = len(turn["text"])
        if digest in seen:
            turn["dup_of"] = seen[digest]
            counts["exact"] += 1
            turn["near_dup_of"] = turn["dup_of"]
            counts["near"] += 1
            continue
        seen[digest] = turn["id"]
        turn["dup_of"] = None
        if turn["chars"] >= NEAR_DUP_MIN_CHARS:
            normal = norm_hash(turn["text"])
            if normal in seen_norm:
                turn["near_dup_of"] = seen_norm[normal]
                counts["near"] += 1
            else:
                seen_norm[normal] = turn["id"]
                turn["near_dup_of"] = None
        else:
            turn["near_dup_of"] = None
    return counts


def build(turns: list[dict]) -> tuple[list[dict], list[dict], dict]:
    by_session: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for turn in turns:
        turn.setdefault("kind", "message")
        ordinal = f":{turn['ordinal']}" if "ordinal" in turn else ""
        kind = f":{turn['kind']}" if turn["kind"] != "message" else ""
        turn["id"] = (
            f"{turn['source']}:{turn['session']}:{turn['seq']}:{turn['role']}{kind}{ordinal}"
        )
        by_session[(turn["source"], turn["session"])].append(turn)
    duplicates = label_duplicates(turns)
    sessions: list[dict] = []
    for (source, session), group in sorted(by_session.items()):
        messages = [t for t in group if t["kind"] == "message"]
        aux = [t for t in group if t["kind"] != "message"]
        text_bytes = sum(t["bytes"] for t in messages)
        aux_bytes = sum(t["bytes"] for t in aux)
        timestamps = [t["timestamp"] for t in group if isinstance(t["timestamp"], int)]
        user_turns = sum(t["role"] == "user" for t in messages)
        assistant_turns = sum(t["role"] == "assistant" for t in messages)
        sessions.append(
            {
                "id": f"{source}:{session}",
                "source": source,
                "session": session,
                "turns": len(messages),
                "user_turns": user_turns,
                "assistant_turns": assistant_turns,
                "has_user": user_turns > 0,
                "has_assistant": assistant_turns > 0,
                "bytes": text_bytes,
                "aux_bytes": aux_bytes,
                "all_bytes": text_bytes + aux_bytes,
                "chars": sum(t["chars"] for t in messages),
                "kinds": dict(Counter(t["kind"] for t in group)),
                "first": min(timestamps) if timestamps else None,
                "last": max(timestamps) if timestamps else None,
                "models": sorted({t["model"] for t in group}),
                "sha256": sha256("\n".join(t["sha256"] for t in messages)),
            }
        )
    sources = sorted({s["source"] for s in sessions})
    val: list[str] = []
    train: list[str] = []
    for source in sources:
        group = [s for s in sessions if s["source"] == source]
        # Only a session with both roles is a conversation a held-out score can use. The split
        # rule still hashes every eligible session independently, but a source with at least two
        # eligible sessions keeps one on the val side so the source is not unmeasured.
        eligible = [s for s in group if s["has_user"] and s["has_assistant"]]
        chosen = [s["id"] for s in eligible if is_val(source, s["session"])]
        if len(eligible) >= 2 and not chosen:
            chosen = [max(eligible, key=lambda s: s["id"])["id"]]
        for session in group:
            (val if session["id"] in chosen else train).append(session["id"])
    split = {
        "version": SPLIT_VERSION,
        "seed": SPLIT_VERSION,
        "val_per_mille": VAL_PER_MILLE,
        "train": sorted(train),
        "val": sorted(val),
    }
    message_turns = [t for t in turns if t["kind"] == "message"]
    aux_turns = [t for t in turns if t["kind"] != "message"]
    kind_bytes = Counter()
    kind_turns = Counter()
    for turn in turns:
        kind_turns[turn["kind"]] += 1
        kind_bytes[turn["kind"]] += turn["bytes"]
    manifest = {
        "version": 1,
        "sources": {
            "opencode": str(OPENCODE_DB),
            "intent": str(INTENT_SESSIONS),
            "sillytavern": str(SILLYTAVERN_CHATS),
        },
        "turns": len(message_turns),
        "sessions": len(sessions),
        "bytes": sum(t["bytes"] for t in message_turns),
        "chars": sum(t["chars"] for t in message_turns),
        "aux_turns": len(aux_turns),
        "aux_bytes": sum(t["bytes"] for t in aux_turns),
        "kinds": {
            kind: {"turns": kind_turns[kind], "bytes": kind_bytes[kind]}
            for kind in sorted(kind_turns)
        },
        "duplicates": dict(duplicates),
        "by_source": {
            source: {
                "sessions": sum(s["source"] == source for s in sessions),
                "turns": sum(
                    t["source"] == source and t["kind"] == "message" for t in turns
                ),
                "user_turns": sum(
                    t["source"] == source
                    and t["kind"] == "message"
                    and t["role"] == "user"
                    for t in turns
                ),
                "assistant_turns": sum(
                    t["source"] == source
                    and t["kind"] == "message"
                    and t["role"] == "assistant"
                    for t in turns
                ),
                "bytes": sum(
                    t["bytes"]
                    for t in turns
                    if t["source"] == source and t["kind"] == "message"
                ),
                "aux_turns": sum(
                    t["source"] == source and t["kind"] != "message" for t in turns
                ),
                "aux_bytes": sum(
                    t["bytes"]
                    for t in turns
                    if t["source"] == source and t["kind"] != "message"
                ),
                "kinds": {
                    kind: {
                        "turns": sum(
                            t["source"] == source and t["kind"] == kind for t in turns
                        ),
                        "bytes": sum(
                            t["bytes"]
                            for t in turns
                            if t["source"] == source and t["kind"] == kind
                        ),
                    }
                    for kind in sorted({t["kind"] for t in turns if t["source"] == source})
                },
            }
            for source in sources
        },
        "split": {
            "train_sessions": len(split["train"]),
            "val_sessions": len(split["val"]),
            "train_bytes": sum(
                s["bytes"] for s in sessions if s["id"] in set(split["train"])
            ),
            "val_bytes": sum(s["bytes"] for s in sessions if s["id"] in set(split["val"])),
            "train_aux_bytes": sum(
                s["aux_bytes"] for s in sessions if s["id"] in set(split["train"])
            ),
            "val_aux_bytes": sum(
                s["aux_bytes"] for s in sessions if s["id"] in set(split["val"])
            ),
            "by_source": {
                source: {
                    "train_sessions": sum(
                        s["source"] == source and s["id"] in set(split["train"])
                        for s in sessions
                    ),
                    "val_sessions": sum(
                        s["source"] == source and s["id"] in set(split["val"])
                        for s in sessions
                    ),
                    "val_bytes": sum(
                        s["bytes"]
                        for s in sessions
                        if s["source"] == source and s["id"] in set(split["val"])
                    ),
                    "val_aux_bytes": sum(
                        s["aux_bytes"]
                        for s in sessions
                        if s["source"] == source and s["id"] in set(split["val"])
                    ),
                }
                for source in sources
            },
        },
        "roles": dict(Counter(t["role"] for t in message_turns)),
        "note": (
            "dup_of and near_dup_of mark repeats of an earlier turn; the trainer filters them. "
            "Near duplicates are normalised (NFKC, lowercase, non-word to space) and only tested "
            f"at length >= {NEAR_DUP_MIN_CHARS}; the near count includes exact duplicates. "
            "`turns` and `bytes` count active messages only; `aux_turns` and `aux_bytes` count "
            "swipes, canon and chronicle text, which the b/B score does not read."
        ),
    }
    return turns, sessions, {"split": split, "manifest": manifest}


def verify_export(path: Path) -> dict:
    """Check an exported chat against the file the live data root serves.

    The export is the artifact a reader can inspect; the data root is what the running server
    writes. They must be byte-identical, or the corpus would be built from a stale copy.
    """
    matches = sorted(SILLYTAVERN_CHATS.glob(f"**/{path.name}"))
    if len(matches) != 1:
        raise SystemExit(f"export {path} matches {len(matches)} data-root chats")
    root = matches[0]
    export_digest = sha256(path.read_text(encoding="utf-8"))
    root_digest = sha256(root.read_text(encoding="utf-8"))
    if export_digest != root_digest:
        raise SystemExit(f"export {path} differs from data root {root}")
    return {
        "path": str(path),
        "data_root": str(root),
        "sha256": export_digest,
        "bytes": path.stat().st_size,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--sillytavern-url",
        default="",
        help="check the running server, e.g. http://127.0.0.1:8420",
    )
    parser.add_argument(
        "--sillytavern-export",
        type=Path,
        action="append",
        default=[],
        help="verify an exported chat against the data root (repeatable)",
    )
    args = parser.parse_args(argv)

    export_checks = []
    for path in args.sillytavern_export:
        check = verify_export(path)
        export_checks.append(check)
        print(
            f"sillytavern: export {path.name} matches {check['data_root']} "
            f"({check['bytes']} bytes, {check['sha256'][:12]})",
            file=sys.stderr,
        )

    if args.sillytavern_url:
        live = live_chat_files(args.sillytavern_url)
        disk = sorted(path.name for path in SILLYTAVERN_CHATS.glob("**/*.jsonl"))
        if live != disk:
            raise SystemExit(
                f"sillytavern live/disk mismatch: live {live}, disk {disk}"
            )
        print(
            f"sillytavern: live check {len(live)} chats match {SILLYTAVERN_CHATS}",
            file=sys.stderr,
        )

    turns: list[dict] = []
    for source, extract in EXTRACTORS.items():
        extracted = extract()
        print(f"{source}: {len(extracted)} turns", file=sys.stderr)
        turns.extend(extracted)
    turns, sessions, extra = build(turns)
    manifest = extra["manifest"]
    manifest["sillytavern_exports"] = export_checks
    split = extra["split"]

    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "turns.jsonl").open("w", encoding="utf-8") as handle:
        for turn in turns:
            handle.write(json.dumps(turn, ensure_ascii=False, sort_keys=True) + "\n")
    with (args.out / "sessions.jsonl").open("w", encoding="utf-8") as handle:
        for session in sessions:
            handle.write(json.dumps(session, ensure_ascii=False, sort_keys=True) + "\n")
    (args.out / "split.json").write_text(
        json.dumps(split, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
