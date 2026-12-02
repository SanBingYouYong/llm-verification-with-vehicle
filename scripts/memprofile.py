"""Peak GPU memory of auto_LiRPA CROWN on the tiny encoder, pass by pass, with and without torch.no_grad().

    uv run python scripts/memprofile.py runs/e1/problems/novar_clean-up.pt --out runs/e1/memprofile.json
"""
import argparse
import json
import math
import warnings

import torch
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from certltl.minit5 import MiniT5, MiniT5Config, StepMargins

warnings.filterwarnings("ignore")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("problems")
    p.add_argument("--out", required=True)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--only", help="run one config (e.g. step_nograd) and merge it into --out; each config "
                   "should run in its own process, or memory from an earlier run inflates the next peak")
    args = p.parse_args()
    blob = torch.load(args.problems, map_location="cpu", weights_only=False)
    m = MiniT5(MiniT5Config(**blob["config"]))
    m.load_state_dict(blob["state_dict"])
    m = m.cuda().eval()
    for q in m.parameters():
        q.requires_grad_(False)
    prob = blob["problems"][0]
    ids = prob["prefix"] + prob["cmd"] + prob["suffix"]
    z0 = m.shared.weight[ids].unsqueeze(0).clone()
    e = m.shared.weight[prob["cmd"]]
    w = torch.cat([torch.zeros(len(prob["prefix"]), device="cuda"), e.norm(dim=-1) / math.sqrt(e.shape[-1]),
                   torch.zeros(len(prob["suffix"]), device="cuda")]).view(1, -1, 1)
    step = [s for s in prob["steps"] if s["competitors"]][0]
    opts = {"exp": "no-max-input", "softmax": "complex", "fixed_reducemax_index": True}
    trace = []
    orig = BoundedModule.backward_general

    def wrapped(self, bound_node, C, *a, **k):
        r = orig(self, bound_node, C, *a, **k)
        trace.append({"node": bound_node.name, "op": type(bound_node).__name__,
                      "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                      "alloc_gb": torch.cuda.memory_allocated() / 1e9})
        return r
    BoundedModule.backward_general = wrapped

    class Enc(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.m = m
            s.register_buffer("b", m.encoder_bias(z0.shape[1], "cuda").clone())

        def forward(s, x):
            return s.m.encode(x, s.b)

    out = {"natural": prob["natural"], "n_enc": len(ids), "eps": args.eps, "runs": {}}
    for target in ["encoder", "step"]:
        mod = Enc().cuda() if target == "encoder" else \
            StepMargins(m, z0.shape[1], step["dec_prefix"], step["target"], step["competitors"]).cuda().eval()
        for grad in [True, False]:
            if args.only and f"{target}_{'grad' if grad else 'nograd'}" != args.only:
                continue
            bm = BoundedModule(mod, (z0,), device="cuda", verbose=False, bound_opts=opts)
            ptb = PerturbationLpNorm(norm=float("inf"), x_L=z0 - args.eps * w, x_U=z0 + args.eps * w)
            trace.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            status = "ok"
            try:
                with torch.enable_grad() if grad else torch.no_grad():
                    bm.compute_bounds(x=(BoundedTensor(z0, ptb),), method="CROWN", bound_upper=target == "encoder")
            except (RuntimeError, torch.OutOfMemoryError) as err:
                status = "oom" if "out of memory" in str(err) else str(err)[:80]
            key = f"{target}_{'grad' if grad else 'nograd'}"
            if args.only and key != args.only:
                continue
            out["runs"][key] = {"status": status, "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                                "trace": list(trace)}
            print(key, status, f"{out['runs'][key]['peak_gb']:.2f} GB, {len(trace)} passes", flush=True)
            del bm
    try:
        with open(args.out) as f:
            old = json.load(f)
        old["runs"].update(out["runs"])
        out = old if args.only else out
    except FileNotFoundError:
        pass
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
