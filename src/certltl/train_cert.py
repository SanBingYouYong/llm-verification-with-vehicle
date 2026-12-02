"""E5: trie-aware certified training (IBP) of a tiny MiniT5 for English -> canonical LTL.

Loss = (1 - k) * CE(clean) + k * CE(worst-case logits), where the worst case comes from interval bounds
over an input region and, at each teacher-forced step, only covers the tokens the formula trie allows
there (the competitors constrained decoding can actually pick). The region is either an eps-box
(--region eps: half-width eps * ||e|| / sqrt(d) at command tokens, as in E1) or the semantic box
(--region semantic: hull of the curated synonym class embeddings at each command position, E3), or both.
eps / region scale and k ramp up over --ramp of the steps (Gowal et al. 2018).

    uv run python -m certltl.train_cert --domain clean-up --region eps --eps 0.01
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from certltl import ibp
from certltl.common import EOS, PAD, CompactCodec, build_trie, constrained_greedy, write_json
from certltl.data import DOMAINS, load_domain, split_golden
from certltl.minit5 import MiniT5, MiniT5Config
from certltl.regions import class_ids


class Batcher:
    def __init__(self, examples, codec, trie, classes, device):
        self.codec, self.trie, self.classes, self.device = codec, trie, classes, device
        self.items = []
        for e in examples:
            pre, cmd, suf = codec.src(e["natural"])
            self.items.append((pre + cmd + suf, len(pre), len(cmd), codec.tgt(e["canonical"])))

    def make(self, idx, V):
        items = [self.items[i] for i in idx]
        Le = max(len(s) for s, *_ in items)
        Ld = max(len(t) for *_, t in items)
        B, dev = len(items), self.device
        ids = torch.full((B, Le), PAD, dtype=torch.long)
        cmd_mask = torch.zeros(B, Le, dtype=torch.bool)
        dec = torch.full((B, Ld), PAD, dtype=torch.long)
        lab = torch.full((B, Ld), -100, dtype=torch.long)
        allowed = torch.zeros(B, Ld, V, dtype=torch.bool)
        for b, (s, npre, ncmd, t) in enumerate(items):
            ids[b, : len(s)] = torch.tensor(s)
            cmd_mask[b, npre : npre + ncmd] = True
            dec[b, 1 : len(t)] = torch.tensor(t[:-1])
            lab[b, : len(t)] = torch.tensor(t)
            for k in range(len(t)):
                allowed[b, k, self.trie[tuple(t[:k])]] = True
        return ids.to(dev), cmd_mask.to(dev), dec.to(dev), lab.to(dev), allowed.to(dev)

    def batches(self, batch_size, rng, V):
        order = list(range(len(self.items)))
        while True:
            rng.shuffle(order)
            for i in range(0, len(order) - batch_size + 1, batch_size):
                yield self.make(order[i : i + batch_size], V)


def region(model, ids, cmd_mask, mode, eps, sem_scale, classes, detach=False):
    """Center and radius of the input region [B, Le, D]. detach: no gradient into the synonym-class embeddings
    that span the semantic box (so the certified loss cannot shrink the box by moving synonyms together)."""
    emb = model.shared.weight
    xc = emb[ids]
    xr = torch.zeros_like(xc)
    if mode in ("eps", "both") and eps > 0:
        xr = xr + eps * xc.norm(dim=-1, keepdim=True) / math.sqrt(xc.shape[-1]) * cmd_mask[..., None]
    if mode in ("semantic", "both") and sem_scale > 0:
        # box hull of the class embeddings, scaled about the actual token embedding
        lo, hi = xc.clone(), xc.clone()
        for tok, members in classes.items():
            where = (ids == tok) & cmd_mask
            if where.any():
                e = emb[members].detach() if detach else emb[members]
                lo = torch.where(where[..., None], torch.minimum(lo, xc + sem_scale * (e.min(0).values - xc)), lo)
                hi = torch.where(where[..., None], torch.maximum(hi, xc + sem_scale * (e.max(0).values - xc)), hi)
        c2, r2 = (lo + hi) / 2, (hi - lo) / 2
        # union of the two boxes' extents (sound over-approximation of both)
        lo2, hi2 = torch.minimum(xc - xr, c2 - r2), torch.maximum(xc + xr, c2 + r2)
        xc, xr = (lo2 + hi2) / 2, (hi2 - lo2) / 2
    return xc, xr


def certified_loss(model, ids, cmd_mask, dec, lab, allowed, xc, xr):
    B, Le = ids.shape
    Ld = dec.shape[1]
    pad = (ids == PAD)[:, None, None, :] * -1e9
    enc_bias = model.encoder_bias(Le, ids.device) + pad
    dec_bias = model.decoder_bias(Ld, ids.device, mask_value=-1e9)
    yc, yr = ibp.bounds(model, xc, xr, enc_bias, dec, dec_bias, pad)
    target = lab.clamp(min=0)
    lb = ibp.margin_lower(model, yc, yr, target, allowed)          # [B, Ld, V], inf where not allowed
    worst = (-lb).masked_fill(~allowed, float("-inf"))              # competitors get -lb
    worst = worst.scatter(-1, target[..., None], 0.0)               # gold gets 0
    loss = F.cross_entropy(worst.reshape(-1, worst.shape[-1]), lab.reshape(-1), ignore_index=-100)
    valid = lab != -100
    has_comp = (allowed.sum(-1) > 1) & valid
    cert = (lb.min(-1).values > 0) | ~has_comp
    sent_cert = cert.all(-1).float().mean()
    return loss, sent_cert


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--region", choices=["eps", "semantic", "both"], default="eps")
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--sem-scale", type=float, default=1.0, help="final scale of the semantic box (1 = full hull)")
    p.add_argument("--kappa", type=float, default=0.5, help="final weight of the certified loss")
    p.add_argument("--ramp", type=float, default=0.5, help="fraction of steps over which eps/scale/kappa ramp up")
    p.add_argument("--warmup", type=float, default=0.1, help="fraction of steps of clean training first")
    p.add_argument("--norm", choices=["rms", "novar"], default="novar")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--golden-frac", type=float, default=1.0)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", default="google-t5/t5-small")
    p.add_argument("--out-dir", default="runs/cert")
    p.add_argument("--run-name")
    p.add_argument("--init", help="start from this MiniT5 checkpoint (model.pt from train_tiny/train_cert); its "
                                  "config overrides --d-model/--d-ff/--heads/--layers/--norm, vocab must match")
    p.add_argument("--sabr", type=float, default=1.0,
                   help="SABR-style training (Mueller et al. 2023): propagate a box of this fraction of the region's "
                        "radius around a random point of the region (1 = the whole region, the old behaviour)")
    p.add_argument("--detach-box", action="store_true",
                   help="stop the certified-loss gradient into the synonym embeddings that span the box")
    p.add_argument("--tie", type=float, default=0.0,
                   help="weight of a regulariser pulling each synonym class's embeddings to their mean (shrinks the "
                        "semantic box itself; 0 = off, the old behaviour)")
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
    trie = build_trie(codec, list(canonical))
    classes = class_ids(codec, args.domain)
    cfg = MiniT5Config(vocab_size=codec.size, d_model=args.d_model, d_kv=args.d_model // args.heads,
                       d_ff=args.d_ff, num_heads=args.heads, num_layers=args.layers,
                       num_decoder_layers=args.layers, norm=args.norm)
    if args.init:
        model, blob = MiniT5.load(args.init)
        assert blob["vocab"] == codec.vocab, "vocab/codec of --init checkpoint does not match this data split"
        cfg = model.cfg
        model = model.to(device)
        print(f"initialised from {args.init} ({cfg.to_dict()})")
    else:
        model = MiniT5(cfg).to(device)
        with torch.no_grad():
            model.shared.weight.normal_(0, 1.0)
    print(f"{args.domain}: {len(train)} train, {len(test)} test, vocab {codec.size}, region {args.region}, "
          f"eps {args.eps}, sem-scale {args.sem_scale}, kappa {args.kappa}")

    batcher = Batcher(train, codec, trie, classes, device)
    gen = batcher.batches(min(args.batch_size, len(train)), random.Random(args.seed), codec.size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    warm, ramp = int(args.warmup * args.steps), max(1, int(args.ramp * args.steps))
    log, start = [], time.time()
    model.train()
    for step in range(1, args.steps + 1):
        ids, cmd_mask, dec, lab, allowed = next(gen)
        logits = model(ids, dec, ids != PAD)
        clean = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100)
        frac = min(1.0, max(0.0, (step - warm) / ramp))
        loss, cert = clean, torch.tensor(0.0)
        if frac > 0:
            xc, xr = region(model, ids, cmd_mask, args.region, frac * args.eps, frac * args.sem_scale, classes,
                            detach=args.detach_box)
            if args.sabr < 1:  # small box at a random point of the region, kept inside it
                xc = xc + (1 - args.sabr) * xr * (2 * torch.rand_like(xr) - 1)
                xr = args.sabr * xr
            closs, cert = certified_loss(model, ids, cmd_mask, dec, lab, allowed, xc, xr)
            k = frac * args.kappa
            loss = (1 - k) * clean + k * closs
        if args.tie > 0:
            emb = model.shared.weight
            groups = {tuple(v) for v in classes.values()}
            spread = sum(((emb[list(g)] - emb[list(g)].mean(0)) ** 2).mean() for g in groups) / len(groups)
            loss = loss + args.tie * spread
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            log.append({"step": step, "clean": clean.item(), "loss": loss.item(), "ibp_cert": cert.item(), "frac": frac})
            print(f"step {step}/{args.steps} clean {clean.item():.4f} loss {loss.item():.4f} "
                  f"IBP-certified sentences in batch {cert.item():.2f} (ramp {frac:.2f})", flush=True)
    train_time = time.time() - start

    model.eval()
    preds = constrained_greedy(model, codec, trie, [e["natural"] for e in test], device)
    gold = [codec.tgt(e["canonical"]) for e in test]
    acc = float(np.mean([pr == g for pr, g in zip(preds, gold)]))
    # IBP-certified rate on the test set at the final region
    tb = Batcher(test, codec, trie, classes, device)
    certs = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            ids, cmd_mask, dec, lab, allowed = tb.make(range(i, min(i + 64, len(test))), codec.size)
            xc, xr = region(model, ids, cmd_mask, args.region, args.eps, args.sem_scale, classes)
            _, c = certified_loss(model, ids, cmd_mask, dec, lab, allowed, xc, xr)
            certs.append(c.item() * ids.shape[0])
    ibp_cert = sum(certs) / len(test)
    extra = {}
    if args.region == "semantic" and args.sem_scale != 1.0:  # also report the whole synonym box
        certs = []
        with torch.no_grad():
            for i in range(0, len(test), 64):
                ids, cmd_mask, dec, lab, allowed = tb.make(range(i, min(i + 64, len(test))), codec.size)
                xc, xr = region(model, ids, cmd_mask, "semantic", 0.0, 1.0, classes)
                _, c = certified_loss(model, ids, cmd_mask, dec, lab, allowed, xc, xr)
                certs.append(c.item() * ids.shape[0])
        extra["ibp_certified_test_full_box"] = sum(certs) / len(test)
        print(f"IBP-certified on the whole synonym box {extra['ibp_certified_test_full_box']:.4f}")
    print(f"constrained-greedy test accuracy {acc:.4f}; IBP-certified (teacher-forced) {ibp_cert:.4f}; {train_time:.0f}s")

    out = Path(args.out_dir) / (args.run_name or f"{args.domain}_{args.region}")
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.pt", extra={"vocab": codec.vocab, "tokenizer": args.tokenizer})
    write_json(out / "metrics.json", {"accuracy_constrained": acc, "ibp_certified_test": ibp_cert, **extra, "n_test": len(test),
                                      "train_time_s": train_time, "log": log, "args": vars(args)})
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
