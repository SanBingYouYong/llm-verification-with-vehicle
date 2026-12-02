"""Train a tiny MiniT5 from scratch for English -> canonical LTL (a verification-friendly baseline).

Same data split as train_t5.py --split (seeds + --golden-frac of the golden train split, test on
the held-out golden test split). Evaluated with trie-constrained greedy decoding.

    uv run python -m certltl.train_tiny --domain clean-up --golden-frac 0.05
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from certltl.data import DOMAINS, load_domain, normalize_formula, split_golden
from certltl.minit5 import MiniT5, MiniT5Config
from certltl.common import EOS, PAD, CompactCodec, build_trie, constrained_greedy, write_json


def batches(examples, codec, batch_size, device, rng, classes=None):
    """classes ({token id: ids of its synonym class}): replace every class token by a uniformly random member
    of its class, fresh for every batch (synonym data augmentation, the baseline for certified training)."""
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            exs = [examples[j] for j in order[i : i + batch_size]]
            src = [sum(codec.src(e["natural"]), []) for e in exs]
            if classes:
                src = [[rng.choice(classes[t]) if t in classes else t for t in s] for s in src]
            tgt = [codec.tgt(e["canonical"]) for e in exs]
            Ls, Lt = max(map(len, src)), max(map(len, tgt))
            ids = torch.tensor([s + [PAD] * (Ls - len(s)) for s in src], device=device)
            mask = ids != PAD
            dec = torch.tensor([[PAD] + t[:-1] + [PAD] * (Lt - len(t)) for t in tgt], device=device)
            lab = torch.tensor([t + [-100] * (Lt - len(t)) for t in tgt], device=device)
            yield ids, mask, dec, lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--golden-frac", type=float, default=0.05)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--norm", choices=["rms", "novar"], default="rms")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tokenizer", default="google-t5/t5-small")
    p.add_argument("--out-dir", default="runs/tiny")
    p.add_argument("--run-name")
    p.add_argument("--augment-synonyms", action="store_true",
                   help="resample each curated synonym-class word from its class on the fly (data augmentation)")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seeds, golden, canonical = load_domain(args.domain)
    golden_train, test = split_golden(golden, args.test_frac, args.split_seed)
    random.Random(args.split_seed).shuffle(golden_train)
    golden_train = golden_train[: round(len(golden_train) * args.golden_frac)]
    train = seeds + golden_train

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    codec = CompactCodec.build(tok, [e["natural"] for e in train], list(canonical))
    cfg = MiniT5Config(vocab_size=codec.size, d_model=args.d_model, d_kv=args.d_model // args.heads,
                       d_ff=args.d_ff, num_heads=args.heads, num_layers=args.layers,
                       num_decoder_layers=args.layers, norm=args.norm)
    model = MiniT5(cfg).to(device)
    with torch.no_grad():  # T5-like init scale for the shared embedding
        model.shared.weight.normal_(0, 1.0)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"{args.domain}: {len(train)} train, {len(test)} test, vocab {codec.size}, {n_params:,} params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    classes = None
    if args.augment_synonyms:
        from certltl.regions import class_ids
        classes = class_ids(codec, args.domain)
    gen = batches(train, codec, min(args.batch_size, len(train)), device, random.Random(args.seed), classes)
    start = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        ids, mask, dec, lab = next(gen)
        logits = model(ids, dec, mask)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step}/{args.steps} loss {loss.item():.4f}")
    train_time = time.time() - start

    trie = build_trie(codec, list(canonical))
    preds = constrained_greedy(model, codec, trie, [e["natural"] for e in test], device)
    gold = [codec.tgt(e["canonical"]) for e in test]
    acc = float(np.mean([p == g for p, g in zip(preds, gold)]))
    unk_rate = float(np.mean([2 in codec.src(e["natural"])[1] for e in test]))
    print(f"constrained-greedy test accuracy {acc:.4f} (n={len(test)}), "
          f"test sentences with an unknown token {unk_rate:.3f}, {train_time:.0f}s")

    out = Path(args.out_dir) / (args.run_name or f"{args.domain}_f{args.golden_frac}")
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.pt", extra={"vocab": codec.vocab, "tokenizer": args.tokenizer})
    write_json(out / "metrics.json", {"accuracy_constrained": acc, "n_test": len(test), "n_train": len(train),
                                      "n_params": n_params, "vocab": codec.size, "unk_rate_test": unk_rate,
                                      "train_time_s": train_time, "args": vars(args)})
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
