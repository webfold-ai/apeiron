# Count attention binds: 0.34 / 0.64 bits where the mixture pays 1.99 / 1.86

The mixture has no term that depends on the referent: asking about three different names returned
bit-identical distributions (`2026-11-29-chat-read.md`). A count attention head supplies the missing
read, and it is fitted by counting — no gradient step.

## Mechanism

A cell is `(key length, query offset rho, read offset delta)`. At position `t` the cell takes the
key ending at `t - rho`, finds its most recent earlier occurrence `i` in the document, and predicts
the token at `i + key_length - 1 + delta`. The grid is 2 key lengths × rho 1..12 × delta 1..6.

Two counts decide everything:

1. **Precision**, per `(cell, rarity bucket)`: hits / fires on the train corpus. A cell that reads
   the wrong token after a common n-gram gets a low precision.
2. **Rarity**, `-log2 p(key)`: a repeated key that is common is noise, a repeated key that is rare
   is a pointer. Attention takes the single firing cell maximising `rarity + log2 precision`.

Rarity is a corpus count already in the KN table; precision is a count over the tune pass. The fit
is 100k train positions and **8.2 s** of Python.

## Result

Corpus: 20k train docs / 400 test, 24 names × 8 colours, every (name, colour) pair ~300 times.
Answer token is the last one before the document terminator.

| model | near | far | top-1 |
|---|---:|---:|---:|
| count mixture | 1.9856 | 1.8582 | 0/200 |
| **count attention** | **0.3380** | **0.6442** | **200/200 / 192/200** |

Fitted slots that win: `k2 rho 7 delta 4` precision **0.949** (3,777 fires), `k1 rho 7 delta 4`
**0.954** (2,205). Those are the name key and the read past `badge is`.

## The two dead ends on the way

- **Recency masquerading as binding.** A probe keyed on the token at `t-6` hit 200/200 on `near` and
  nothing on `far`. `t-6` is `'s`, not the name, so it was copying the *last* statement — the same
  recency trap as replaying the previous turn. The `far` control is what exposed it; a single
  positive set would have passed it as binding.
- **Soft attention over all cells.** With 144 cells firing, common local copies drowned the pointer:
  1.88 bits on `near` despite top-1 200/200. Conditioning precision on rarity and taking the argmax
  fixed it. The selector is the mechanism, not a detail.

## Cost, if integrated

Per token: 2 key lengths × 6 query offsets = 12 hash lookups into a per-document key index, plus one
array read per `delta` on a hit. The current read is ~3.5 µs/token; 12 lookups is a fraction of a
microsecond. Rarity is already available as the KN count of the key.

## What this does not establish

- **Generalisation beyond the template.** The grid is a design and the precision table is fitted per
  corpus. This shows the mechanism has the information and that counts can select it; it does not
  show that the same grid answers `What is my name?` on Dolly, where the read distance is ~15 tokens
  rather than 4.
- **A mixture gain.** The head is scored alone on the answer token. Its contribution to the full
  mixture — and to the 1.4182 b/B — is unmeasured.
- **Speed.** The lookup count is an estimate; no timed run.
