"""E1: how large an input box can bound propagation certify, per sentence, under constrained greedy decoding?

    uv run python scripts/e1_bounds.py runs/e1/problems/novar_clean-up.pt --out runs/e1/bounds/novar_clean-up_crown.json

Region: a per-token L-infinity box around the command-token embeddings, half-width
eps * ||e_token|| / sqrt(d) per coordinate, i.e. the largest box inside the per-token L2 ball
of radius eps * ||e_token|| that the PGD experiments used. Prefix and EOS embeddings are fixed.

Property per sentence: at every decoding step on the gold path, the gold token beats every other
token the formula trie allows. By induction this proves that constrained greedy decoding outputs the
gold formula for every input in the box. Steps with a single allowed token are forced and skipped.

For each branching step we search for the largest eps whose CROWN lower bound on all margins is
positive; the sentence's certified eps is the minimum over its steps. An empirical upper bound comes
from PGD on the same box, with each candidate counterexample confirmed by actually decoding it.
"""

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")

from auto_LiRPA import BoundedModule, BoundedTensor  # noqa: E402
from auto_LiRPA.perturbations import PerturbationLpNorm  # noqa: E402

from certltl.minit5 import MiniT5, MiniT5Config, StepMargins  # noqa: E402
import certltl.lirpa_patches  # noqa: E402,F401  (overflow fix in auto_LiRPA's LSE softmax bound)

PAD, EOS = 0, 1
OOM_COUNT = [0]


def load(path, device):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = MiniT5(MiniT5Config(**blob["config"]))
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval(), blob


def unit_halfwidth(model, prob):
    """Per-coordinate half-width for eps = 1 over the encoder input, shape [1, n_enc, 1]:
    ||e_token|| / sqrt(d) at command tokens, 0 at the fixed prefix and EOS."""
    e = model.shared.weight[prob["cmd"]]
    cmd = e.norm(dim=-1) / math.sqrt(e.shape[-1])
    zeros = lambda n: torch.zeros(n, device=e.device)
    return torch.cat([zeros(len(prob["prefix"])), cmd, zeros(len(prob["suffix"]))]).view(1, -1, 1)


def crown_min_margin(bm, z0, w, eps, method):
    """Lower bound on the smallest margin over the box z0 + eps * [lo, hi] (w = (lo, hi) offsets, or one
    tensor for the symmetric box [-w, w]); -inf when the bounds blow up (overflow/NaN)."""
    lo, hi = w if isinstance(w, tuple) else (-w, w)
    ptb = PerturbationLpNorm(norm=float("inf"), x_L=z0 + eps * lo, x_U=z0 + eps * hi)
    try:
        # no_grad matters: without it auto_LiRPA keeps an autograd graph of the whole backward pass
        # (17 GB instead of 0.8 GB for the tiny encoder). alpha-CROWN needs gradients, so not there.
        with torch.no_grad() if method in ("CROWN", "IBP", "CROWN-IBP") else torch.enable_grad():
            lb, _ = bm.compute_bounds(x=(BoundedTensor(z0, ptb),), method=method, bound_upper=False)
    except AssertionError:  # e.g. BoundReciprocal on a non-positive interval after an overflow
        return float("-inf")
    except RuntimeError as err:  # OOM (also raised from TorchScript): "not certified", sound
        if "out of memory" not in str(err):
            raise
        OOM_COUNT[0] += 1
        torch.cuda.empty_cache()
        return float("-inf")
    v = lb.min().item()
    return v if math.isfinite(v) else float("-inf")


def search_eps(check, lo_start=1e-3, eps_min=1e-6, eps_max=4.0, iters=8):
    """Largest eps with check(eps) True (monotone), by doubling/halving then bisection in log space."""
    eps = lo_start
    if check(eps):
        lo = eps
        while lo * 2 <= eps_max and check(lo * 2):
            lo *= 2
        if lo * 2 > eps_max:
            if lo < eps_max and check(eps_max):
                return eps_max
            hi = eps_max
        else:
            hi = lo * 2
    else:
        hi = eps
        lo = eps / 2
        while lo >= eps_min and not check(lo):
            hi, lo = lo, lo / 2
        if lo < eps_min:
            return 0.0
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if check(mid) else (lo, mid)
    return lo


# ---- empirical upper bound: PGD + exact decoding check -------------------------------------
def encode(model, prob, x):
    return model.encode(x, model.encoder_bias(x.shape[1], x.device))


def decoder_logits(model, enc, dec_ids):
    y = model.target_embedding()(dec_ids)
    bias = model.decoder_bias(dec_ids.shape[1], dec_ids.device)
    for layer in model.decoder:
        y = layer(y, enc, bias)
    y = model.dec_ln(y)
    if model.cfg.tie_embeddings:
        return torch.matmul(y * model.cfg.d_model ** -0.5, model.shared.weight.t())
    return model.lm_head(y)


@torch.no_grad()
def decode(model, trie, prob, z, max_steps=64):
    enc = encode(model, prob, z)
    out = []
    for _ in range(max_steps):
        allowed = trie.get(tuple(out))
        if not allowed:
            break
        logits = decoder_logits(model, enc, torch.tensor([[PAD] + out], device=z.device))[0, -1]
        tok = allowed[int(logits[allowed].argmax())]
        out.append(tok)
        if tok == EOS:
            break
    return out


def pgd_breaks(model, trie, prob, z0, w, eps, iters=40):
    """Search the box for an input whose constrained greedy decoding differs from the gold formula."""
    gold = prob["gold"]
    branching = [s for s in prob["steps"] if s["competitors"]]
    dec = torch.tensor([[PAD] + gold[:-1]], device=z0.device)
    delta = torch.zeros_like(z0, requires_grad=True)
    step = 0.25 * eps * w
    for _ in range(iters):
        logits = decoder_logits(model, encode(model, prob, z0 + delta), dec)[0]
        margins = torch.cat([logits[s["t"], s["target"]] - logits[s["t"], s["competitors"]] for s in branching])
        loss = -torch.logsumexp(-margins * 5.0, 0) / 5.0  # soft minimum of all margins
        (g,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta -= step * g.sign()
            delta.copy_(torch.max(torch.min(delta, eps * w), -eps * w))
        if margins.min().item() < 0 and decode(model, trie, prob, z0 + delta.detach()) != gold:
            return True
    return decode(model, trie, prob, z0 + delta.detach()) != gold


def dump(args, blob, results, t_all):
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"kind": blob["kind"], "domain": blob["domain"], "model_path": blob["model_path"],
                   "method": args.method, "softmax": args.softmax, "configs": args.configs, "accuracy_constrained": blob["accuracy_constrained"],
                   "results": results, "time_s": time.time() - t_all}, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("problems")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default="CROWN",
                   help="auto_LiRPA bound method(s): CROWN, IBP, CROWN-IBP, alpha-CROWN; comma-separated = certified "
                        "if any of them proves the margin (each is a sound bound)")
    p.add_argument("--configs", help="portfolio of softmax:method pairs, e.g. complex:CROWN,lse:IBP; a step is "
                   "certified if any of them proves it (each is sound). Overrides --method/--softmax. "
                   "complex:CROWN is tightest on small eps-boxes, lse:IBP on wide (synonym) boxes")
    p.add_argument("--softmax", choices=["complex", "lse"], default="complex",
                   help="auto_LiRPA softmax relaxation. complex: decomposed exp / sum / reciprocal (Shi et al. 2020), "
                        "tighter on tiny boxes. lse: exact interval softmax for IBP and the convex LSE linear bounds of "
                        "Wei et al. (AISTATS 2023) for CROWN, much tighter on wide boxes")
    p.add_argument("--limit", type=int, help="only the first N problems")
    p.add_argument("--no-attack", action="store_true")
    p.add_argument("--region", choices=["eps", "semantic"], default="eps",
                   help="semantic: certify the largest fraction alpha of each synonym box (E3); eps is then alpha")
    p.add_argument("--eps-grid", help="comma-separated eps values to try in increasing order instead of the "
                   "search (stops at the first failure); for slow models such as T5-small")
    p.add_argument("--crown-batch", type=float, default=float("inf"),
                   help="compute intermediate CROWN bounds in batches of this many neurons (saves memory)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, blob = load(args.problems, device)
    for q in model.parameters():
        q.requires_grad_(False)
    probs = blob["problems"][: args.limit]
    print(f"{blob['kind']} {blob['domain']}: {len(probs)} problems, method {args.method}, device {device}")

    emb = model.shared.weight
    classes = None
    if args.region == "semantic":
        from certltl.common import load_model
        from certltl.regions import class_ids
        _, codec = load_model("mini", blob["model_path"], "cpu")
        classes = class_ids(codec, blob["domain"])
        probs = [pr for pr in probs if any(t in classes for t in pr["cmd"])]
    results = []
    t_all = time.time()
    for k, prob in enumerate(probs):
        t0 = time.time()
        z0 = emb[prob["prefix"] + prob["cmd"] + prob["suffix"]].unsqueeze(0).clone()
        w = unit_halfwidth(model, prob)
        if classes is not None:  # offsets of the synonym box hull from the actual embeddings
            from certltl.regions import semantic_box
            lo, hi, _ = semantic_box(emb, prob["cmd"], classes)
            npre, nsuf = len(prob["prefix"]), len(prob["suffix"])
            pad = lambda t: torch.cat([torch.zeros(npre, t.shape[1], device=device), t,
                                       torch.zeros(nsuf, t.shape[1], device=device)]).unsqueeze(0)
            e = emb[prob["cmd"]]
            w = (pad(lo - e), pad(hi - e))
        step_eps = []
        for s in prob["steps"]:
            if not s["competitors"]:
                continue
            sm = StepMargins(model, z0.shape[1], s["dec_prefix"], s["target"], s["competitors"]).to(device).eval()
            with torch.no_grad():
                clean = sm(z0).min().item()
            oom_before = OOM_COUNT[0]
            torch.cuda.reset_peak_memory_stats()
            t_step = time.time()
            # finite --crown-batch also needs AUTOLIRPA_USE_FULL_C=1 (batched sparse C indexes past the
            # weight rows for [B, L, D] linear layers: a device-side assert in onehot_mult)
            configs = ([tuple(c.split(":")) for c in args.configs.split(",")] if args.configs
                       else [(args.softmax, m) for m in args.method.split(",")])
            bms = {opt: BoundedModule(sm, (z0,), device=device, verbose=False,
                                      bound_opts={"crown_batch_size": int(args.crown_batch) if math.isfinite(args.crown_batch) else args.crown_batch,
                                                  "batched_crown_max_vram_ratio": 0.8,
                                                  # as in auto_LiRPA's transformer example (Shi et al. 2020)
                                                  "exp": "no-max-input", "softmax": opt,
                                                  "fixed_reducemax_index": True})
                   for opt in {o for o, _ in configs}}
            # cheapest first: IBP before CROWN, so a step IBP proves never pays for CROWN
            configs.sort(key=lambda c: c[1] != "IBP")
            check = lambda eps: any(crown_min_margin(bms[o], z0, w, eps, m) > 0 for o, m in configs)
            if classes is not None and not args.eps_grid:
                e = search_eps(check, lo_start=0.01, eps_min=1e-5, eps_max=1.0)
            elif args.eps_grid:
                e = 0.0
                for g in sorted(float(v) for v in args.eps_grid.split(",")):
                    if not check(g):
                        break
                    e = g
            else:
                e = search_eps(check)
            step_eps.append({"t": s["t"], "n_competitors": len(s["competitors"]), "clean_margin": clean, "eps": e,
                             "oom_probes": OOM_COUNT[0] - oom_before, "time_s": time.time() - t_step,
                             "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None})
            del bms
            torch.cuda.empty_cache()
        cert = min((s["eps"] for s in step_eps), default=float("inf"))
        attack = None
        if not args.no_attack and step_eps and classes is None:
            # smallest eps (on a grid) at which PGD finds a real decoding change
            grid = [0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0]
            attack = next((g for g in grid if pgd_breaks(model, blob["trie"], prob, z0, w, g)), None)
        r = {"region": args.region, "natural": prob["natural"], "canonical": prob["canonical"], "n_cmd_tokens": len(prob["cmd"]),
             "n_steps": len(prob["steps"]), "n_branching": len(step_eps), "certified_eps": cert,
             "attack_eps": attack, "steps": step_eps, "time_s": time.time() - t0}
        results.append(r)
        dump(args, blob, results, t_all)  # after every sentence, so partial results are usable
        print(f"[{k + 1}/{len(probs)}] certified eps {cert:.2e}  attack eps {attack}  "
              f"({len(step_eps)} branching steps, {r['time_s']:.0f}s)  {prob['natural'][:60]}", flush=True)

    dump(args, blob, results, t_all)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
