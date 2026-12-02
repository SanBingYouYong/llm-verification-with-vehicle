"""Discrete synonym robustness over the WHOLE test split (not only sampled correct sentences): a test sentence
counts as robustly correct if constrained greedy decoding returns the gold formula for every combination of
curated synonym substitutions (random subset of --cap combinations if more). Independent of embedding geometry,
so it compares models whose synonym boxes differ in size (e.g. --tie).

    uv run python scripts/acc_discrete_all.py runs/acc/X/model.pt [...] --out runs/acc/discrete_all.json
"""
import argparse
import itertools
import json
import os
import random

import torch

from certltl.common import EOS, PAD, load_model, build_trie, write_json
from certltl.data import load_domain, split_golden
from certltl.regions import class_ids

@torch.no_grad()
def greedy(model, trie, encoder_ids, device, batch_size=1024, max_steps=64):
    """Same decoding as certltl.common.constrained_greedy_ids, but one host transfer per step (much faster)."""
    model.eval()
    outs = []
    for i in range(0, len(encoder_ids), batch_size):
        enc = encoder_ids[i : i + batch_size]
        L = max(map(len, enc))
        ids = torch.tensor([e + [PAD] * (L - len(e)) for e in enc], device=device)
        pad_mask = ids != PAD
        prefixes, done = [[] for _ in enc], [False] * len(enc)
        for _ in range(max_steps):
            dec = torch.tensor([[PAD] + q for q in prefixes], device=device)
            logits = model(ids, dec, pad_mask)[:, -1, :].float().cpu()
            for j, q in enumerate(prefixes):
                allowed = None if done[j] else trie.get(tuple(q))
                if not allowed:
                    done[j] = True
                    q.append(PAD)
                    continue
                tok = allowed[int(logits[j, allowed].argmax())]
                q.append(tok)
                done[j] = tok == EOS
            if all(done):
                break
        outs += [q[: q.index(EOS) + 1] if EOS in q else q for q in prefixes]
    return outs


p = argparse.ArgumentParser()
p.add_argument("models", nargs="+")
p.add_argument("--domain", default="clean-up")
p.add_argument("--cap", type=int, default=64)
p.add_argument("--out")
a = p.parse_args()
_, golden, canonical = load_domain(a.domain)
_, test = split_golden(golden, 0.2, 0)
res = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
for path in a.models:
    model, codec = load_model("mini", path, "cuda")
    trie, classes = build_trie(codec, list(canonical)), class_ids(codec, a.domain)
    enc, owner, golds = [], [], []
    for i, e in enumerate(test):
        pre, cmd, suf = codec.src(e["natural"])
        combos = list(itertools.islice(itertools.product(*[classes.get(t, [t]) for t in cmd]), 100000))
        others = [c for c in combos if c != tuple(cmd)]
        if len(others) > a.cap - 1:
            others = random.Random(i).sample(others, a.cap - 1)
        combos = [tuple(cmd)] + others  # the original sentence first
        enc += [pre + list(c) + suf for c in combos]
        owner += [i] * len(combos)
        golds.append(codec.tgt(e["canonical"]))
    preds = greedy(model, trie, enc, "cuda")
    ok = [True] * len(test)
    clean = [False] * len(test)
    for k, (i, pr) in enumerate(zip(owner, preds)):
        if pr != golds[i]:
            ok[i] = False
        if k == 0 or owner[k - 1] != i:
            clean[i] = pr == golds[i]
    r = {"accuracy": sum(clean) / len(test), "robust_accuracy": sum(ok) / len(test),
         "n_test": len(test), "n_inputs": len(enc), "cap": a.cap}
    res[path] = r
    print(f"{path}: accuracy {r['accuracy']:.3f}, all-paraphrases-correct {r['robust_accuracy']:.3f} ({len(enc)} inputs)")
if a.out:
    write_json(a.out, res)
