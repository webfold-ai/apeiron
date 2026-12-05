#!/usr/bin/env python3
"""Sample a published TinyStories checkpoint on the paper's held-out beginnings.

The output matches the count model's JSONL shape so the same metrics and blind page read it.
`pieces` are per-token decoded strings (not GPT-2's `Ġ` surface), so `"".join(pieces)` is the
continuation text. `bits` is the total negative log2 probability of the sampled ids under the
model's full distribution, the same quantity the count model reports per token.
"""

import argparse
import json
import math

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor


class NoEos(LogitsProcessor):
    def __init__(self, eos):
        self.eos = eos

    def __call__(self, input_ids, scores):
        scores[:, self.eos] = -float("inf")
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    with open(args.prompts, encoding="utf-8") as handle:
        prompts = yaml.safe_load(handle)
    prompts = prompts[args.start : args.start + args.count]
    out = open(args.out, "w", encoding="utf-8")
    for index, prompt in enumerate(prompts):
        prompt = prompt.strip()
        ids = tokenizer.encode(prompt)
        with torch.no_grad():
            generated = model.generate(
                torch.tensor([ids]),
                max_new_tokens=args.gen,
                min_new_tokens=args.gen,
                do_sample=True,
                temperature=args.temp,
                top_k=args.top_k,
                pad_token_id=tokenizer.eos_token_id,
                logits_processor=[NoEos(tokenizer.eos_token_id)],
            )
        gen_ids = generated[0, len(ids) :].tolist()
        with torch.no_grad():
            logits = model(torch.tensor([ids + gen_ids])).logits[0]
            logp = torch.log_softmax(logits[len(ids) - 1 : -1], dim=-1)
            picked = logp.gather(
                -1, torch.tensor(gen_ids, dtype=torch.long)[:, None]
            ).squeeze(-1)
        bits = -float(picked.sum()) / math.log(2.0)
        cont = tokenizer.decode(gen_ids)
        pieces = [tokenizer.decode([token]) for token in gen_ids]
        record = {
            "i": args.start + index,
            "seed": args.seed,
            "prompt": prompt,
            "cont": cont,
            "text": prompt + cont,
            "pieces": pieces,
            "bits": bits,
            "sum_error": 0,
            "seconds": 0,
            "provenance": "tinystories-33m",
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"gen {index}/{len(prompts)} bits {bits:.1f}", flush=True)
    out.close()


if __name__ == "__main__":
    main()
