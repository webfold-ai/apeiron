#!/usr/bin/env python3
"""Build the held-out play text from Open Source Shakespeare.

Source (fetched 2026-11-28):
  https://www.opensourceshakespeare.org/views/plays/play_view.php?WorkID=kingjohn&Act=&Scene=&Scope=&displaytype=print

The HTML page is parsed structurally: `p.scenetitle` becomes a heading, `p.stagedir` a
stage direction, `li.playtext` a speech with the speaker in `<strong>`.  Line-number spans
and anchors are dropped.  The result is mapped onto the 65-byte alphabet of Tiny
Shakespeare: curly quotes and the em dash become ASCII, square brackets are removed, and
the act/scene headings and locations are dropped (the training corpus has none).  Every
remaining byte is in the training vocabulary.

Usage: kingjohn.py [--html PATH] [--out PATH]
"""
import html
import re
import sys
import urllib.request

URL = ("https://www.opensourceshakespeare.org/views/plays/play_view.php"
       "?WorkID=kingjohn&Act=&Scene=&Scope=&displaytype=print")


def fetch(path=None):
    if path:
        return open(path, encoding="utf-8", errors="replace").read()
    return urllib.request.urlopen(URL, timeout=60).read().decode("utf-8", "replace")


def clean(x):
    x = re.sub(r"<span class='playlinenum'>.*?</span>", "", x, flags=re.S)
    x = re.sub(r"<a name='[^']*'></a>", "", x)
    x = x.replace("[p]", "")
    x = re.sub(r"<br\s*/?>", "\n", x)
    x = re.sub(r"<[^>]+>", "", x)
    x = html.unescape(x)
    return [re.sub(r"[ \t]+", " ", line).strip() for line in x.split("\n")]


def extract(page):
    body = page[page.find("<p class='scenetitle'"):]
    pat = re.compile(r"<p class='scenetitle'>(.*?)</p>"
                     r"|<p class='stagedir'>(.*?)</li></ul>"
                     r"|<li class='playtext'>(.*?)</li></ul>", re.S)
    out = []
    for m in pat.finditer(body):
        if m.group(1) is not None:
            out.extend([" ".join(clean(m.group(1))).strip(), ""])
        elif m.group(2) is not None:
            out.append(" ".join(clean(m.group(2))).strip())
        else:
            sp = re.match(r"\s*<strong>(.*?)</strong>(.*)", m.group(3), re.S)
            if not sp:
                continue
            speaker = html.unescape(re.sub(r"<[^>]+>", "", sp.group(1))).strip().rstrip(".")
            lines = [line for line in clean(sp.group(2)) if line]
            out.append(speaker + ":")
            out.extend(lines)
            out.append("")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"

    # Drop scene headings and locations; the training corpus has no act/scene markers.
    kept, drop_next = [], False
    for line in text.split("\n"):
        if re.fullmatch(r"Act [IVX]+, Scene \d+", line.strip()):
            drop_next = True
            continue
        if drop_next:
            if not line.strip():
                continue
            drop_next = False
            continue
        kept.append(line)
    text = "\n".join(kept)

    text = text.replace("[", "").replace("]", "")
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2014", "--").replace("\u2013", "-"))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    page = fetch(args.get("--html"))
    text = extract(page)
    out = args.get("--out", "/tmp/opencode/kingjohn.txt")
    open(out, "w", encoding="utf-8").write(text)
    print(f"{out}: {len(text.encode())} B, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
