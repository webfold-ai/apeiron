#!/usr/bin/env python3
"""Check and record the pinned proof-toolchain identity.

The portable identity is the source pin in `proof/patches/PINS`: the Aeneas and Charon
commits and trees, the patch digests and base-file digests, the release archive digest and
the pinned opam switch export. The stripped binaries also embed bytes from the host C
toolchain, libc and Rust startup objects, so exact binary digests differ between hosts. A
fresh `proof/bootstrap.sh` build records those binary digests together with the source pin
it verified in `tool-identity.txt` inside the install directory; a binary is accepted when
its digest matches a known PINS set or a receipt whose source fields match the current pin.
"""
import argparse
import hashlib
import os
import re
import sys
import tempfile

MANIFEST_NAME = "tool-identity.txt"
MANIFEST_FORMAT = "apeiron-tool-identity-v1"

TOOLS = {
    "aeneas": (
        "aeneas",
        "aeneas_sha256",
        (
            "AENEAS_TRANSLATOR_SHA256",
            "AENEAS_TRANSLATOR_CANON_SHA256",
            "AENEAS_TRANSLATOR_HOST_SHA256",
        ),
    ),
    "charon": (
        "charon",
        "charon_sha256",
        ("CHARON_SHA256", "CHARON_CANON_SHA256", "CHARON_HOST_SHA256"),
    ),
    "charon-driver": (
        "charon-driver",
        "charon_driver_sha256",
        (
            "CHARON_DRIVER_SHA256",
            "CHARON_DRIVER_CANON_SHA256",
            "CHARON_DRIVER_HOST_SHA256",
        ),
    ),
}

BINARY_FIELDS = tuple(spec[1] for spec in TOOLS.values())


class IdentityError(Exception):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_pins(proof_dir):
    path = os.path.join(proof_dir, "patches", "PINS")
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        raise IdentityError(f"cannot read {path}: {exc}") from exc
    values = {}
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        i += 1
        if not raw or raw.startswith("#"):
            continue
        match = re.match(r"^([A-Z0-9_]+)=(.*)$", raw)
        if not match:
            raise IdentityError(f"{path}:{i}: malformed PINS line")
        key, value = match.groups()
        if value.startswith('"'):
            body = value[1:]
            while True:
                end = body.find('"')
                if end != -1:
                    if body[end + 1 :].strip():
                        raise IdentityError(f"{path}:{i}: trailing text after quoted {key}")
                    value = body[:end]
                    break
                if i >= len(lines):
                    raise IdentityError(f"{path}: unterminated quoted value for {key}")
                body += "\n" + lines[i]
                i += 1
        if key in values:
            raise IdentityError(f"{path}:{i}: duplicate pin {key}")
        values[key] = value
    return values


def expected_source(proof_dir):
    pins = parse_pins(proof_dir)

    def pin(key):
        value = pins.get(key)
        if not value:
            raise IdentityError(f"proof/patches/PINS has no {key}")
        return value

    def digest_pin(key):
        value = pin(key).split()[0]
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise IdentityError(f"proof/patches/PINS {key} is not a sha256 digest: {value!r}")
        return value

    def git_pin(key):
        value = pin(key)
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            raise IdentityError(f"proof/patches/PINS {key} is not a git object id: {value!r}")
        return value

    def base_pins_digest(key):
        return hashlib.sha256(pin(key).encode("utf-8")).hexdigest()

    export = os.path.join(proof_dir, "opam-switch.export")
    try:
        export_digest = sha256_file(export)
    except OSError as exc:
        raise IdentityError(f"cannot read {export}: {exc}") from exc
    return pins, {
        "aeneas_commit": git_pin("AENEAS_COMMIT"),
        "aeneas_tree": git_pin("AENEAS_TREE"),
        "charon_commit": git_pin("CHARON_COMMIT"),
        "charon_tree": git_pin("CHARON_TREE"),
        "aeneas_patch_sha256": digest_pin("AENEAS_PATCH_SHA256"),
        "charon_patch_sha256": digest_pin("CHARON_PATCH_SHA256"),
        "aeneas_base_pins_sha256": base_pins_digest("AENEAS_BASE_SHA256"),
        "charon_base_pins_sha256": base_pins_digest("CHARON_BASE_SHA256"),
        "archive_sha256": digest_pin("AENEAS_ARCHIVE_SHA256"),
        "opam_export_sha256": export_digest,
    }


def read_manifest(home):
    path = os.path.join(home, MANIFEST_NAME)
    if not os.path.exists(path):
        return None, f"no bootstrap receipt {path}"
    fields = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.rstrip("\n")
                if not line:
                    continue
                if "=" not in line:
                    return None, f"{path}:{lineno}: malformed receipt line"
                key, value = line.split("=", 1)
                if not re.fullmatch(r"[a-z0-9_]+", key):
                    return None, f"{path}:{lineno}: invalid receipt key"
                if key in fields:
                    return None, f"{path}:{lineno}: duplicate receipt field {key}"
                fields[key] = value
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    if fields.get("format") != MANIFEST_FORMAT:
        return None, f"{path}: format is not {MANIFEST_FORMAT}"
    return fields, None


def validate_manifest(home, expected):
    fields, err = read_manifest(home)
    if fields is None:
        return None, err
    allowed = {"format", *BINARY_FIELDS, *expected}
    missing = sorted(allowed - set(fields))
    extra = sorted(set(fields) - allowed)
    if missing:
        return None, f"receipt missing field(s): {', '.join(missing)}"
    if extra:
        return None, f"receipt has unexpected field(s): {', '.join(extra)}"
    for key, want in expected.items():
        if fields[key] != want:
            return None, f"receipt {key}={fields[key]} != current {want}"
    for key in BINARY_FIELDS:
        if not re.fullmatch(r"[0-9a-f]{64}", fields[key]):
            return None, f"receipt {key} is not a sha256 digest"
    return fields, None


def known_label(key):
    if key.endswith("_CANON_SHA256"):
        return "canonical"
    if key.endswith("_HOST_SHA256"):
        return "host"
    return "original"


def write_identity(proof_dir, home):
    _, expected = expected_source(proof_dir)
    fields = {"format": MANIFEST_FORMAT}
    for filename, manifest_key, _ in TOOLS.values():
        path = os.path.join(home, filename)
        if not os.path.isfile(path):
            raise IdentityError(f"missing {path}")
        if not os.access(path, os.X_OK):
            raise IdentityError(f"not executable: {path}")
        fields[manifest_key] = sha256_file(path)
    fields.update(expected)
    body = "".join(f"{key}={value}\n" for key, value in fields.items())
    path = os.path.join(home, MANIFEST_NAME)
    fd, tmp = tempfile.mkstemp(prefix=".tool-identity.", dir=home)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path, fields


def check_identity(proof_dir, home, tools, quiet=False):
    pins, expected = expected_source(proof_dir)
    fields, receipt_err = validate_manifest(home, expected)
    failed = False
    for tool in tools:
        filename, manifest_key, known_keys = TOOLS[tool]
        path = os.path.join(home, filename)
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            print(f"tool-identity: missing executable {path}", file=sys.stderr)
            failed = True
            continue
        digest = sha256_file(path)
        matched = None
        for key in known_keys:
            value = pins.get(key)
            if value and digest == value:
                matched = f"PINS {known_label(key)}"
                break
        if matched is None and fields is not None and fields[manifest_key] == digest:
            matched = f"bootstrap receipt {os.path.join(home, MANIFEST_NAME)}"
        if matched is None:
            if fields is None:
                reason = receipt_err
            else:
                reason = f"receipt {manifest_key}={fields[manifest_key]}"
            print(
                f"tool-identity: {tool} sha256={digest} matches no PINS set and no valid "
                f"bootstrap receipt ({reason})",
                file=sys.stderr,
            )
            failed = True
            continue
        if not quiet:
            print(f"tool-identity: {tool} {digest} == {matched}")
    return 1 if failed else 0


def parse_tools(spec):
    tools = [part.strip() for part in spec.split(",") if part.strip()]
    if not tools:
        raise IdentityError("--tools selects no tool")
    unknown = [tool for tool in tools if tool not in TOOLS]
    if unknown:
        raise IdentityError(f"unknown tool(s): {', '.join(unknown)}")
    return tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    write = sub.add_parser("write", help="record the installed binaries and source pins")
    write.add_argument("--proof", required=True)
    write.add_argument("--home", required=True)
    write.add_argument("--quiet", action="store_true")

    check = sub.add_parser("check", help="accept a PINS binary set or a matching bootstrap receipt")
    check.add_argument("--proof", required=True)
    check.add_argument("--home", required=True)
    check.add_argument("--tools", default="aeneas,charon,charon-driver")
    check.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "write":
            path, _ = write_identity(args.proof, args.home)
            if not args.quiet:
                print(f"tool-identity: wrote {path}")
            return 0
        tools = parse_tools(args.tools)
        return check_identity(args.proof, args.home, tools, quiet=args.quiet)
    except IdentityError as exc:
        print(f"tool-identity: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
