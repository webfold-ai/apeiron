"""Send one streaming chat request and timestamp the first token and first sentence."""

import http.client
import json
import sys
import time

host, port, request_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(request_path) as f:
    body = json.load(f)
body["stream"] = True
payload = json.dumps(body)

conn = http.client.HTTPConnection(host, port, timeout=1800)
t0 = time.monotonic()
conn.request(
    "POST",
    "/v1/chat/completions",
    payload,
    {"Content-Type": "application/json"},
)
resp = conn.getresponse()
if resp.status != 200:
    print(json.dumps({"status": resp.status, "body": resp.read().decode()[:500]}))
    sys.exit(1)

first = None
sentence = None
text = ""
finish = None
usage = None
for raw in resp:
    line = raw.decode().strip()
    if not line.startswith("data: "):
        continue
    data = line[6:]
    if data == "[DONE]":
        break
    obj = json.loads(data)
    choice = obj["choices"][0]
    piece = choice.get("delta", {}).get("content")
    if piece:
        now = time.monotonic() - t0
        if first is None:
            first = now
        text += piece
        if sentence is None and any(p in text for p in ".!?"):
            sentence = now
    if choice.get("finish_reason"):
        finish = choice["finish_reason"]
    if obj.get("usage"):
        usage = obj["usage"]
end = time.monotonic() - t0
print(
    json.dumps(
        {
            "wall_s": round(end, 3),
            "ttft_s": None if first is None else round(first, 3),
            "first_sentence_s": None if sentence is None else round(sentence, 3),
            "chars": len(text),
            "finish_reason": finish,
            "usage": usage,
            "text": text,
        }
    )
)
