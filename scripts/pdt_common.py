"""Shared pieces for the Vehicle PDT scripts (train_pdt.py, pdt_*.py).

Batcher, region() and certified_loss() are verbatim copies of certltl.train_cert (snapshot of 30 Nov 2026,
copied because train_cert.py is being edited by another workstream), so the IBP-certified test rate is
computed exactly as for the train_cert models.
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from certltl import ibp  # noqa: E402
from certltl.common import PAD, CompactCodec, build_trie, constrained_greedy  # noqa: E402
from certltl.data import load_domain, split_golden  # noqa: E402
from certltl.minit5 import MiniT5  # noqa: E402
from certltl.regions import class_ids  # noqa: E402

VEHICLE_SPEC = Path(__file__).resolve().parents[1] / "vehicle" / "ltl_train.vcl"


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
    """Center and radius of the input region [B, Le, D]. detach: as train_cert.region (no gradient into the
    synonym-class embeddings that span the box)."""
    emb = model.shared.weight
    xc = emb[ids]
    xr = torch.zeros_like(xc)
    if mode in ("eps", "both") and eps > 0:
        xr = xr + eps * xc.norm(dim=-1, keepdim=True) / math.sqrt(xc.shape[-1]) * cmd_mask[..., None]
    if mode in ("semantic", "both") and sem_scale > 0:
        lo, hi = xc.clone(), xc.clone()
        for tok, members in classes.items():
            where = (ids == tok) & cmd_mask
            if where.any():
                e = emb[members].detach() if detach else emb[members]
                lo = torch.where(where[..., None], torch.minimum(lo, xc + sem_scale * (e.min(0).values - xc)), lo)
                hi = torch.where(where[..., None], torch.maximum(hi, xc + sem_scale * (e.max(0).values - xc)), hi)
        c2, r2 = (lo + hi) / 2, (hi - lo) / 2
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
    lb = ibp.margin_lower(model, yc, yr, target, allowed)
    worst = (-lb).masked_fill(~allowed, float("-inf"))
    worst = worst.scatter(-1, target[..., None], 0.0)
    loss = F.cross_entropy(worst.reshape(-1, worst.shape[-1]), lab.reshape(-1), ignore_index=-100)
    valid = lab != -100
    has_comp = (allowed.sum(-1) > 1) & valid
    cert = (lb.min(-1).values > 0) | ~has_comp
    sent_cert = cert.all(-1).float().mean()
    return loss, sent_cert


def setup(domain="clean-up", test_frac=0.2, split_seed=0, tokenizer="google-t5/t5-small"):
    """Same data, split and codec as train_cert.py / train_tiny.py."""
    seeds, golden, canonical = load_domain(domain)
    golden_train, test = split_golden(golden, test_frac, split_seed)
    random.Random(split_seed).shuffle(golden_train)
    train = seeds + golden_train
    tok = AutoTokenizer.from_pretrained(tokenizer)
    codec = CompactCodec.build(tok, [e["natural"] for e in train], list(canonical))
    trie = build_trie(codec, list(canonical))
    classes = class_ids(codec, domain)
    return train, test, codec, trie, classes, canonical


def vehicle_datasets(model, ids, cmd_mask, lab, allowed, classes, sem_scale=1.0, detach=False):
    """The datasets of vehicle/ltl_train.vcl for one batch: synonym box bounds, competitor mask, slack."""
    xc, xr = region(model, ids, cmd_mask, "semantic", 0.0, sem_scale, classes, detach)
    target = lab.clamp(min=0)
    comp = allowed & (lab != -100)[..., None]
    comp = comp.scatter(-1, target[..., None], False)
    comp = comp.float()
    return {"lower": xc - xr, "upper": xc + xr, "competitor": comp, "slack": 1.0 - comp}


@torch.no_grad()
def evaluate(model, codec, trie, classes, test, device, sem_scale=1.0):
    """Constrained-greedy test accuracy and IBP-certified (teacher-forced) test rate on the synonym box,
    exactly as at the end of train_cert.main()."""
    model.eval()
    preds = constrained_greedy(model, codec, trie, [e["natural"] for e in test], device)
    gold = [codec.tgt(e["canonical"]) for e in test]
    acc = float(np.mean([pr == g for pr, g in zip(preds, gold)]))
    tb = Batcher(test, codec, trie, classes, device)
    certs = []
    for i in range(0, len(test), 64):
        ids, cmd_mask, dec, lab, allowed = tb.make(range(i, min(i + 64, len(test))), codec.size)
        xc, xr = region(model, ids, cmd_mask, "semantic", 0.0, sem_scale, classes)
        _, c = certified_loss(model, ids, cmd_mask, dec, lab, allowed, xc, xr)
        certs.append(c.item() * ids.shape[0])
    return acc, sum(certs) / len(test)


def load_mini(path, device):
    model, blob = MiniT5.load(path)
    return model.to(device), blob
