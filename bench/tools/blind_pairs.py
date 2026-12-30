#!/usr/bin/env python3
"""Build a blind pairwise page from two generation JSONL files.

Each prompt is one pair. The order of the two continuations is chosen by a seeded RNG and kept in
a separate key file. The page shows the prompt, both continuations, and three buttons; the tally
and the hidden mapping are revealed only after every pair has a choice. The page is static: no
server, no network, no external script.
"""

import argparse
import html
import json
import random


def load(path):
    records = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["i"]] = record
    return records


def prompt_text(prompt):
    body = prompt
    if body.startswith("User:"):
        body = body[5:].strip()
    marker = "\n\nAssistant:"
    if marker in body:
        body = body.split(marker, 1)[0]
    return body.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    base = load(args.base)
    cand = load(args.cand)
    common = sorted(set(base) & set(cand))
    rng = random.Random(args.seed)
    key = {}
    pairs = []
    for index in common:
        flip = rng.random() < 0.5
        key[index] = {"A": "cand" if flip else "base", "B": "base" if flip else "cand"}
        first, second = (cand[index], base[index]) if flip else (base[index], cand[index])
        pairs.append(
            {
                "i": index,
                "prompt": prompt_text(first["prompt"]),
                "a": "".join(first["pieces"]).strip(),
                "b": "".join(second["pieces"]).strip(),
            }
        )

    with open(args.key, "w", encoding="utf-8") as handle:
        json.dump(key, handle, indent=1, sort_keys=True)

    rows = []
    for pair in pairs:
        rows.append(
            f"""
<section class="pair" data-i="{pair['i']}">
  <h2>Pair {pair['i']}</h2>
  <p class="prompt">{html.escape(pair['prompt'])}</p>
  <div class="text"><b>A</b><p>{html.escape(pair['a'])}</p></div>
  <div class="text"><b>B</b><p>{html.escape(pair['b'])}</p></div>
  <div class="pick">
    <button data-pick="A">A is better</button>
    <button data-pick="B">B is better</button>
    <button data-pick="tie">tie</button>
  </div>
</section>"""
        )

    page = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Blind pairs: {html.escape(args.label)}</title>
<style>
  body {{ font: 16px/1.45 system-ui, sans-serif; max-width: 72rem; margin: 2rem auto; padding: 0 1rem; color: #111; }}
  h1 {{ font-size: 1.3rem; }} h2 {{ font-size: 1rem; margin: 1.5rem 0 .4rem; }}
  .prompt {{ background: #f3f3f3; padding: .6rem .8rem; border-left: 3px solid #888; white-space: pre-wrap; }}
  .text {{ margin: .5rem 0; }} .text b {{ display: inline-block; width: 1.2rem; }}
  .text p {{ margin: .1rem 0 .4rem 1.2rem; white-space: pre-wrap; }}
  .pick button {{ margin-right: .5rem; padding: .25rem .7rem; }}
  .pick button.chosen {{ background: #111; color: #fff; }}
  #tally {{ position: sticky; bottom: 0; background: #fff; border-top: 2px solid #111; padding: .6rem 0; }}
  #key {{ display: none; white-space: pre-wrap; background: #f7f7f7; padding: .8rem; }}
</style>
<h1>Blind pairs: {html.escape(args.label)}</h1>
<p>Pick the continuation that reads better. The labels stay hidden until every pair has a choice.
The prompt is shown as the model saw it.</p>
{''.join(rows)}
<div id="tally">
  <span id="count">0 of {len(pairs)} chosen</span>
  <button id="reveal">Reveal tally and key</button>
  <div id="key"></div>
</div>
<script>
const key = {json.dumps(key, sort_keys=True)};
const picks = JSON.parse(localStorage.getItem("blind-picks") || "{{}}");
const buttons = document.querySelectorAll("button[data-pick]");
function refresh() {{
  let done = 0;
  for (const section of document.querySelectorAll("section.pair")) {{
    const i = section.dataset.i;
    if (picks[i]) {{
      done += 1;
      for (const button of section.querySelectorAll("button[data-pick]")) {{
        button.classList.toggle("chosen", button.dataset.pick === picks[i]);
      }}
    }}
  }}
  document.getElementById("count").textContent = done + " of {len(pairs)} chosen";
  localStorage.setItem("blind-picks", JSON.stringify(picks));
}}
for (const button of buttons) {{
  button.addEventListener("click", () => {{
    const section = button.closest("section.pair");
    picks[section.dataset.i] = button.dataset.pick;
    refresh();
  }});
}}
document.getElementById("reveal").addEventListener("click", () => {{
  let cand = 0, base = 0, tie = 0;
  const lines = [];
  for (const i of Object.keys(picks).sort((a, b) => a - b)) {{
    const pick = picks[i];
    const mapping = key[i];
    if (pick === "tie") {{ tie += 1; lines.push(i + ": tie"); continue; }}
    const winner = mapping[pick];
    if (winner === "cand") cand += 1; else base += 1;
    lines.push(i + ": " + pick + " = " + winner);
  }}
  const total = cand + base + tie;
  const share = total ? (100 * cand / total).toFixed(1) : "0.0";
  document.getElementById("key").style.display = "block";
  document.getElementById("key").textContent =
    "candidate wins " + cand + ", base wins " + base + ", ties " + tie +
    " (" + share + "% candidate of " + total + ")\\n" + lines.join("\\n");
}});
refresh();
</script>
</html>
"""
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(page)
    print(f"blind: {len(pairs)} pairs -> {args.out}; key {args.key}")


if __name__ == "__main__":
    main()
