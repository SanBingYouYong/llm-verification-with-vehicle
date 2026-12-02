"""Prepare verification problems for scripts/e1_bounds.py.

Loads a model, decodes the held-out golden test split with trie-constrained greedy decoding,
samples correctly translated sentences and writes one .pt file holding the MiniT5 weights, the
formula trie and, per sentence, the encoder ids split into (prefix | command | EOS) plus the gold
output path.

    uv run python -m certltl.prep --kind t5 --model runs/t5/t5_clean-up_f1.0/model \
        --domain clean-up --n 8 --out runs/e1/problems/t5_clean-up.pt
"""

import argparse
import random
from pathlib import Path

import torch

from certltl.data import DOMAINS, load_domain, split_golden
from certltl.common import PAD, build_trie, constrained_greedy, load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["t5", "mini"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--sentences", help="file with one test sentence per line: use these (if decoded correctly) "
                   "instead of a random sample")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, codec = load_model(args.kind, args.model, device)
    _, golden, canonical = load_domain(args.domain)
    _, test = split_golden(golden, args.test_frac, args.split_seed)
    trie = build_trie(codec, list(canonical))

    preds = constrained_greedy(model, codec, trie, [e["natural"] for e in test], device)
    gold = [codec.tgt(e["canonical"]) for e in test]
    correct = [i for i, (pr, g) in enumerate(zip(preds, gold)) if pr == g]
    acc = len(correct) / len(test)
    print(f"{args.kind} {args.domain}: constrained-greedy accuracy {acc:.4f} ({len(correct)}/{len(test)})")

    # One problem per distinct sentence, sampled from the correct ones.
    seen, pool = set(), []
    for i in correct:
        key = test[i]["natural"].strip().lower()
        if key not in seen:
            seen.add(key)
            pool.append(i)
    if args.sentences:
        want = [l.strip().lower() for l in open(args.sentences) if l.strip()]
        by_key = {test[i]["natural"].strip().lower(): i for i in pool}
        missing = [w for w in want if w not in by_key]
        if missing:
            print("not in the test split or decoded incorrectly (skipped):", missing)
        chosen = [by_key[w] for w in want if w in by_key]
    else:
        chosen = random.Random(args.sample_seed).sample(pool, min(args.n, len(pool)))
    problems = []
    for i in chosen:
        pre, cmd, suf = codec.src(test[i]["natural"])
        g = gold[i]
        steps = []
        for t in range(len(g)):
            kids = trie[tuple(g[:t])]
            steps.append({"t": t, "dec_prefix": [PAD] + g[:t], "target": g[t],
                          "competitors": [c for c in kids if c != g[t]]})
        problems.append({"natural": test[i]["natural"], "canonical": test[i]["canonical"],
                         "prefix": pre, "cmd": cmd, "suffix": suf, "gold": g, "steps": steps})

    n_steps = sum(len(pr["steps"]) for pr in problems)
    n_branching = sum(1 for pr in problems for s in pr["steps"] if s["competitors"])
    print(f"{len(problems)} problems, {n_steps} decoding steps, {n_branching} with competitors "
          f"(the rest are forced by the trie)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "trie": trie, "problems": problems, "accuracy_constrained": acc, "n_test": len(test),
                "kind": args.kind, "model_path": args.model, "domain": args.domain}, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
