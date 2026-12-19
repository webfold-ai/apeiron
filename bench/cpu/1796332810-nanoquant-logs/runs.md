# Run commands

Host: laptop i5-10210U, 6.7 GiB RAM, three threads pinned to CPUs 0–2 at `nice 10`. Every server
was a fresh process:

```sh
APEIRON_THREADS=3 taskset -c 0-2 nice -n 10 nq-serve \
  --model <model.gguf> --pack <model.nqp> --bind 127.0.0.1:<port> \
  --model-name lin --max-tokens <cap> --prefix-mb 0 --no-warmup
```

The `rN-*` rows used the serve binary `93d941ef…` (`binaries.log`) and one request per server,
except the round-1 servers, which also took the factual probe:

| log | model | request | port | max tokens |
| --- | --- | --- | ---: | ---: |
| `r1-qwen06` | Qwen3-0.6B | `lin-nq06.json`, then `cap-qwen06.json` | 8160 | 64 |
| `r1-llama` | Llama-3.2-1B | `lin-llama1b.json`, then `llama-cap.json` | 8161 | 64 |
| `r1-qwen8b` | Qwen3-8B | `lin-nq8b.json`, then `cap-qwen06.json` | 8162 | 64 |
| `r2-qwen06` | Qwen3-0.6B | `lin-nq06.json` | 8163 | 64 |
| `r2-llama` | Llama-3.2-1B | `lin-llama1b.json` | 8164 | 64 |
| `r3-qwen06` | Qwen3-0.6B | `lin-nq06.json` | 8165 | 64 |
| `r3-llama` | Llama-3.2-1B | `lin-llama1b.json` | 8166 | 64 |

The requests were sent with:

```sh
curl -sS --max-time 1800 http://127.0.0.1:<port>/v1/chat/completions \
  -H 'Content-Type: application/json' -d @<request>.json > <log>.http
```

The pre-run logs:

| log | model | request | server |
| --- | --- | --- | --- |
| `qwen8b-lin-clean` | Qwen3-8B | `lin-nq8b.json` (32 tokens) | port 8129, max 32 |
| `qwen8b-turn2-clean` | Qwen3-8B | `lin-nq8b-turn2.json` (64 tokens) | port 8130, max 64 |
| `llama1b-lin-before-unpermute` | Llama-3.2-1B, pre-unpermute pack | `lin-llama1b.json` | port 8145, max 48 |
| `llama1b-lin-norm-rope` | Llama-3.2-1B, pre-unpermute pack with the NORM-rope experiment | `lin-llama1b.json` | port 8135, max 48 |
| `llama1b-tools-array` | Llama-3.2-1B, the `tools: []` template | `lin-llama1b.json` | port 8132, max 48 |

`r1-qwen8b.rss` samples the server through both requests; the Lin-only peak is the first 50
samples, the two-request peak is the whole file.

## I8 gameplay runs

All servers used `/tmp/opencode/nq-serve-i8`
(`b1a2bb5404a8d8f0b87bf6633665d7df0127015ce59bea05678b2a93e346fc2b`, `binaries.log`) with three
threads and `--prefix-mb 64 --prefix-ctx 512 --context 512`. The three `i8-warm-round` servers ran
at `nice 10`; the single-pair servers ran without `nice` or CPU pinning.

| log | model | carrier | request | port |
| --- | --- | --- | --- | ---: |
| `i8-llama1b-system-warm.log` | Llama-3.2-1B | i8 | `warm-llama1b-system.json`, then `lin-llama1b.json` | 8178 |
| `i8-warm-round-{1,2,3}.log` | Llama-3.2-1B | i8 | `warm-llama1b-system.json`, then `lin-llama1b.json` | 8184 |
| `i8-llama1b-512.log` | Llama-3.2-1B | i8 | `lin-llama1b.json`, then `i8-llama1b-turn2.json` | 8174 |
| `f32-llama1b-512.log` | Llama-3.2-1B | f32 | `lin-llama1b.json`, then `f32-llama1b-turn2.json` | 8175 |
| `i8-nq8b-skeleton.log` | Qwen3-8B skeleton + pack | i8 | `i8-nq8b-1tok.json` (1 token) | 8179 |

The 8B server ran

```sh
/tmp/opencode/nq-serve-i8 \
  --model /home/lucas/models/arelath/nq8b-nq/skeleton.gguf \
  --pack /home/lucas/models/arelath/nq8b-nq/qwen3-8b-nanoquant.nqp \
  --bind 127.0.0.1:8179 --model-name lin --max-tokens 32 --threads 3 \
  --prefix-mb 64 --prefix-ctx 512 --context 512 --kv-carrier i8 --no-warmup
```

so its 19.624 s prefill also paid the first `f16_tiles` build and cold page faults. The 1B turn 2
requests embed the turn-1 assistant text from the matching `*-turn1.stream.json`;
`warm-llama1b-fresh-turn1.stream.json` is the `lin-llama1b.json` turn from the port-8178 server.
The 8B request is the Lin turn with `max_tokens: 1`. Every streamed request used
`python3 stream_turn.py 127.0.0.1 <port> <request>.json`, including `i8-nq8b-1tok.json`; the 1B
system warm used the non-streaming `http.client` snippet in the receipt. `skeleton-start.log` is
the startup-only run of the 8B skeleton pair on port 8176 with `--prefix-mb 0 --max-tokens 1
--no-warmup`, stopped once `listening` printed.
