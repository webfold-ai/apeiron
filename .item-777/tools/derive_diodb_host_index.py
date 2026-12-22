#!/usr/bin/env python3
"""Derive `data/diodb-snapshot.json` from disclose/diodb's `program-list.json` (CC0-1.0).

    derive_snapshot.py <program-list.json> > ../data/diodb-snapshot.json

Provenance of the input goes in through the environment and is copied into the file unchanged:
`DIO_COMMIT` (full sha), `DIO_COMMIT_DATE` (ISO 8601), `DIO_URL` (the repository URL).

diodb records no hostnames. This script derives the host index from the three fields that name
the program operator's own domain: the host of `policy_url`, the host of `securitytxt_url`, and
the domain of `contact_email`. A leading `www.` is dropped. A host claimed by more than one program
(a shared policy page, a bug-bounty platform, a shortener) is dropped rather than guessed. The
result is a fallback: literal host matching, with none of the attribution the lookup service does.

O(records) time, O(hosts) space; the unit is one diodb record.
"""
import json
import os
import sys
from collections import defaultdict
from urllib.parse import urlsplit

SCHEMA = "talon-dio-lookup.snapshot/1"
FIELDS = ("program_name", "policy_url", "contact_url", "contact_email", "offers_bounty",
          "safe_harbor", "public_disclosure", "disclosure_timeline_days", "securitytxt_url",
          "preferred_languages")


def host_of(url):
    if not isinstance(url, str) or not url:
        return None
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return None
    if not host:
        return None
    host = host.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def domain_of_email(email):
    if not isinstance(email, str) or "@" not in email:
        return None
    host = email.rsplit("@", 1)[1].lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def main(argv):
    if len(argv) != 2:
        sys.stderr.write(__doc__)
        return 2
    with open(argv[1], "r", encoding="utf-8") as fh:
        programs = json.load(fh)

    claims = defaultdict(list)  # host -> [(program index, via)]
    for index, program in enumerate(programs):
        derived = {
            "policy_url": host_of(program.get("policy_url")),
            "securitytxt_url": host_of(program.get("securitytxt_url")),
            "contact_email": domain_of_email(program.get("contact_email")),
        }
        per_host = defaultdict(list)
        for field, host in derived.items():
            if host:
                per_host[host].append(field)
        for host, via in per_host.items():
            claims[host].append((index, sorted(via)))

    hosts = {}
    dropped = 0
    for host in sorted(claims):
        owners = sorted({index for index, _ in claims[host]})
        if len(owners) != 1:
            dropped += 1
            continue
        index = owners[0]
        program = programs[index]
        entry = {field: program.get(field) for field in FIELDS}
        entry["via"] = sorted({field for _, via in claims[host] for field in via})
        hosts[host] = entry

    meta = {
        "schema": SCHEMA,
        "source": {
            "dataset": "disclose/diodb",
            "url": os.environ.get("DIO_URL", "https://github.com/disclose/diodb"),
            "commit": os.environ.get("DIO_COMMIT", ""),
            "commit_date": os.environ.get("DIO_COMMIT_DATE", ""),
            "licence": "CC0-1.0",
        },
        "derivation": (
            "hosts of policy_url and securitytxt_url plus the domain of contact_email, "
            "lower-cased, leading www. dropped; a host claimed by more than one program is dropped"
        ),
        "programs_total": len(programs),
        "hosts_indexed": len(hosts),
        "hosts_dropped_ambiguous": dropped,
    }

    out = sys.stdout
    out.write("{\n")
    for key in ("schema", "source", "derivation", "programs_total", "hosts_indexed",
                "hosts_dropped_ambiguous"):
        out.write("  %s: %s,\n" % (json.dumps(key), json.dumps(meta[key], sort_keys=True)))
    out.write('  "hosts": {\n')
    lines = []
    for host in sorted(hosts):
        lines.append("    %s: %s" % (json.dumps(host), json.dumps(hosts[host], sort_keys=True)))
    out.write(",\n".join(lines))
    out.write("\n  }\n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
