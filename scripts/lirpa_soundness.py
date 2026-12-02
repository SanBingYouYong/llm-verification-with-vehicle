"""Empirical soundness check of the auto_LiRPA bounds used for certificates (scripts/e1_bounds.py).

For each problem and branching step, compute the lower bound on every margin over a region with each
configuration (softmax relaxation x method), then evaluate the actual margins at sampled points of the
region (random corners and uniform points) and at the centre. A sampled margin below its lower bound
means the bound is unsound. Found this way (2026-11-30): auto_LiRPA's CROWN with softmax="lse" was
unsound on MiniT5 because of a constant-first matmul (fixed by computing scores as (k q^T)^T in
minit5.Attention) and a cancelling chord of exp (fixed in certltl.lirpa_patches).

    uv run python scripts/lirpa_soundness.py runs/cert/clean-up_sem1.0_k0.25/problems.pt --region semantic \\
        --scales 0.1,1.0 --out runs/e6/soundness_sem_semantic.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_bounds import load, unit_halfwidth  # noqa: E402  (also applies certltl.lirpa_patches)

from auto_LiRPA import BoundedModule, BoundedTensor  # noqa: E402
from auto_LiRPA.perturbations import PerturbationLpNorm  # noqa: E402

from certltl.minit5 import StepMargins  # noqa: E402

CONFIGS = [("complex", "CROWN"), ("lse", "CROWN"), ("lse", "IBP"), ("complex", "IBP")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("problems")
    p.add_argument("--region", choices=["eps", "semantic"], default="eps")
    p.add_argument("--scales", default="0.001,0.01", help="eps (eps region) or alpha (semantic) values")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, blob = load(args.problems, device)
    for q in model.parameters():
        q.requires_grad_(False)
    emb = model.shared.weight
    probs = blob["problems"]
    classes = None
    if args.region == "semantic":
        from certltl.common import load_model
        from certltl.regions import class_ids, semantic_box
        _, codec = load_model("mini", blob["model_path"], "cpu")
        classes = class_ids(codec, blob["domain"])
        probs = [pr for pr in probs if any(t in classes for t in pr["cmd"])]
    probs = probs[: args.limit]
    scales = [float(s) for s in args.scales.split(",")]
    rows = []
    worst = {f"{o}/{m}": float("-inf") for o, m in CONFIGS}
    t0 = time.time()
    for k, prob in enumerate(probs):
        z0 = emb[prob["prefix"] + prob["cmd"] + prob["suffix"]].unsqueeze(0).clone()
        if classes is None:
            w = unit_halfwidth(model, prob)
            lo_off, hi_off = -w.expand_as(z0), w.expand_as(z0)
        else:
            lo, hi, _ = semantic_box(emb, prob["cmd"], classes)
            npre, nsuf = len(prob["prefix"]), len(prob["suffix"])
            pad = lambda t: torch.cat([torch.zeros(npre, t.shape[1], device=device), t,
                                       torch.zeros(nsuf, t.shape[1], device=device)]).unsqueeze(0)
            e = emb[prob["cmd"]]
            lo_off, hi_off = pad(lo - e), pad(hi - e)
        for s in prob["steps"]:
            if not s["competitors"]:
                continue
            sm = StepMargins(model, z0.shape[1], s["dec_prefix"], s["target"], s["competitors"]).to(device).eval()
            for scale in scales:
                xL, xU = z0 + scale * lo_off, z0 + scale * hi_off
                with torch.no_grad():
                    pts = [z0]
                    for i in range(args.samples):
                        u = torch.randint(0, 2, z0.shape, device=device).float() if i % 2 == 0 else torch.rand_like(z0)
                        pts.append(xL + u * (xU - xL))
                    actual = torch.stack([sm(x)[0] for x in pts]).min(0).values       # [K] smallest sampled margin
                for opt, method in CONFIGS:
                    bm = BoundedModule(sm, (z0,), device=device, verbose=False,
                                       bound_opts={"exp": "no-max-input", "softmax": opt, "fixed_reducemax_index": True})
                    try:
                        with torch.no_grad():
                            lb, _ = bm.compute_bounds(x=(BoundedTensor(z0, PerturbationLpNorm(norm=float("inf"), x_L=xL, x_U=xU)),),
                                                      method=method, bound_upper=False)
                        lb = lb[0]
                        gap = (lb - actual).max().item()       # > 0: bound above a real margin (unsound)
                        status = "nan" if torch.isnan(lb).any() else ("UNSOUND" if gap > 1e-3 else "ok")
                        bound = lb.min().item()
                    except AssertionError:
                        gap, status, bound = None, "assert", None
                    if gap is not None and gap == gap:
                        worst[f"{opt}/{method}"] = max(worst[f"{opt}/{method}"], gap)
                    rows.append({"problem": k, "t": s["t"], "scale": scale, "softmax": opt, "method": method,
                                 "status": status, "bound": bound, "min_sampled": actual.min().item(), "gap": gap})
                    del bm
        print(f"[{k + 1}/{len(probs)}] done ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    for opt, method in CONFIGS:
        sel = [r for r in rows if r["softmax"] == opt and r["method"] == method]
        summary[f"{opt}/{method}"] = {st: sum(r["status"] == st for r in sel) for st in ["ok", "UNSOUND", "nan", "assert"]}
        summary[f"{opt}/{method}"]["worst_gap"] = worst[f"{opt}/{method}"]
        summary[f"{opt}/{method}"]["certified"] = sum((r["bound"] or -1) > 0 for r in sel)
    for key, v in summary.items():
        print(f"  {key:12s} {v}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"problems": args.problems, "region": args.region, "scales": scales,
                                          "samples": args.samples, "summary": summary, "rows": rows}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
