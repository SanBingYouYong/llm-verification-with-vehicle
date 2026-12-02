"""Empirical soundness check of the training-time IBP (src/certltl/ibp.py).

For the test sentences of a certified-training run, compute the IBP lower bounds on every trie-allowed
margin over the training region, then sample points of the region (random corners and uniform points)
and check that no actual teacher-forced margin falls below its bound. A violation means ibp.py is
unsound. Also reports how often IBP certifies a sentence vs. how often sampling finds a counterexample.

    uv run python scripts/ibp_soundness.py runs/cert/clean-up_sem1.0_k0.25
"""

import argparse
import json
import random
from pathlib import Path

import torch
from certltl.common import PAD, build_trie, load_model
from certltl.data import load_domain, split_golden
from certltl.regions import class_ids
from certltl.train_cert import Batcher, region
from certltl import ibp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--limit", type=int, default=128)
    args = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run = Path(args.run)
    a = json.loads((run / "metrics.json").read_text())["args"]
    model, codec = load_model("mini", run / "model.pt", device)
    seeds, golden, canonical = load_domain(a["domain"])
    _, test = split_golden(golden, a["test_frac"], a["split_seed"])
    test = test[: args.limit]
    trie = build_trie(codec, list(canonical))
    classes = class_ids(codec, a["domain"])
    tb = Batcher(test, codec, trie, classes, device)

    worst_gap, n_cert, n_cex, n_bad = float("inf"), 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(test), 16):
            ids, cmd_mask, dec, lab, allowed = tb.make(range(i, min(i + 16, len(test))), codec.size)
            B, Le = ids.shape
            xc, xr = region(model, ids, cmd_mask, a["region"], a["eps"], a["sem_scale"], classes)
            pad = (ids == PAD)[:, None, None, :] * -1e9
            enc_bias = model.encoder_bias(Le, device) + pad
            dec_bias = model.decoder_bias(dec.shape[1], device, mask_value=-1e9)
            yc, yr = ibp.bounds(model, xc, xr, enc_bias, dec, dec_bias, pad)
            target = lab.clamp(min=0)
            lb = ibp.margin_lower(model, yc, yr, target, allowed)        # inf where not a competitor
            valid = lab != -100
            has_comp = (allowed.sum(-1) > 1) & valid
            cert = ((lb.min(-1).values > 0) | ~has_comp).all(-1)
            n_cert += cert.sum().item()
            cex = torch.zeros(B, dtype=torch.bool, device=device)
            for s in range(args.samples):
                if s % 2 == 0:   # random corner
                    u = torch.randint(0, 2, xc.shape, device=device).float() * 2 - 1
                else:
                    u = torch.rand_like(xc) * 2 - 1
                x = xc + u * xr
                enc = model.encode(x, enc_bias)
                y = model.target_embedding()(dec)
                for layer in model.decoder:
                    h = layer.ln1(y)
                    y = y + layer.self_attn(h, h, dec_bias)
                    y = y + layer.cross_attn(layer.ln2(y), enc, pad)
                    y = y + layer.ff(layer.ln3(y))
                y = model.dec_ln(y)
                logits = y @ (model.shared.weight.t() * model.cfg.d_model ** -0.5) if model.cfg.tie_embeddings \
                    else model.lm_head(y)
                margin = logits.gather(-1, target[..., None]) - logits              # [B, Ld, V]
                gap = (margin - lb).masked_fill(~torch.isfinite(lb), float("inf"))
                g = gap.amin(dim=(1, 2))
                worst_gap = min(worst_gap, g.min().item())
                n_bad += (g < -1e-3).sum().item()
                m = margin.masked_fill(~torch.isfinite(lb), float("inf")).masked_fill(~valid[..., None], float("inf"))
                cex |= (m.amin(dim=(1, 2)) <= 0)
            n_cex += cex.sum().item()
            assert not (cert & cex).any(), "IBP certified a sentence that sampling breaks"
    n = len(test)
    print(f"{run.name}: {n} test sentences, {args.samples} samples each")
    print(f"  IBP-certified (teacher-forced) {n_cert}/{n}; sampled counterexample found {n_cex}/{n}")
    print(f"  min over samples of (actual margin - IBP lower bound) = {worst_gap:.4g}; "
          f"violations (< -1e-3): {n_bad}")


if __name__ == "__main__":
    main()
