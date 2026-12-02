"""Independent check of the VNN-LIB 2.0 queries Vehicle compiles from vehicle/ltl_robust.vcl, with our own patched
auto_LiRPA (no vnnlib-abcrown, no alpha-beta-CROWN, no ONNX conversion).

    uv run python scripts/vehicle_lirpa_check.py runs/vehicle/verify/sem --out runs/vehicle/verify/sem_lirpa.json

For each exported problem: `vehicle compile queries` -> parse every query (input box from its `==` / `<=` input
assertions, the output assertion `expr <= c` over translator_Y, i.e. the negated property) -> lower bound of `expr`
over the box with auto_LiRPA IBP + softmax "lse" (certltl.lirpa_patches) on the PyTorch teacher-forced network
(the network the ONNX file was exported from). A query is UNSAT (property holds) if that lower bound > c.
"""

import argparse
import json
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from auto_LiRPA import BoundedModule, BoundedTensor  # noqa: E402
from auto_LiRPA.perturbations import PerturbationLpNorm  # noqa: E402

import certltl.lirpa_patches  # noqa: E402,F401
from e1_bounds import load  # noqa: E402
from vehicle_export import TeacherForcedLogits  # noqa: E402


def sexp(text):
    toks = re.findall(r"\(|\)|[^\s()]+", text)
    pos = 0

    def parse():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t != "(":
            return t
        out = []
        while toks[pos] != ")":
            out.append(parse())
        pos += 1
        return out

    out = []
    while pos < len(toks):
        out.append(parse())
    return out


def linear(e, T, V):
    """A linear expression over translator_Y -> ({flat index: coeff}, constant)."""
    if isinstance(e, str):
        m = re.fullmatch(r"translator_Y\[(\d+),(\d+)\]", e)
        if m:
            return {int(m.group(1)) * V + int(m.group(2)): 1.0}, 0.0
        return {}, float(e)
    op, args = e[0], [linear(a, T, V) for a in e[1:]]
    if op == "+" or (op == "-" and len(args) > 1):
        sign = [1.0] + [1.0 if op == "+" else -1.0] * (len(args) - 1)
    elif op == "-":
        sign = [-1.0]
    elif op == "*":
        (c1, k1), (c2, k2) = args
        assert not c1 or not c2, "non-linear"
        (c, k), s = ((c2, k2), k1) if not c1 else ((c1, k1), k2)
        return {i: s * v for i, v in c.items()}, s * k
    else:
        raise ValueError(op)
    coeff, const = {}, 0.0
    for s, (c, k) in zip(sign, args):
        for i, v in c.items():
            coeff[i] = coeff.get(i, 0.0) + s * v
        const += s * k
    return coeff, const


def read_query(path, n, d, T, V):
    text = re.sub(r";[^\n]*", "", Path(path).read_text())
    text = re.sub(r"\[(\d+),\s*(\d+)\]", r"[\1,\2]", text)
    lo = torch.full((n, d), float("-inf"), dtype=torch.float64)
    hi = torch.full((n, d), float("inf"), dtype=torch.float64)
    out = []
    xref = re.compile(r"translator_X\[(\d+),(\d+)\]")

    def bound(op, a, b):
        if isinstance(a, str) and (m := xref.fullmatch(a)):  # x op c
            i, k, c = int(m.group(1)), int(m.group(2)), float(b)
            if op in ("<=", "=="):
                hi[i, k] = min(hi[i, k], c)
            if op in (">=", "=="):
                lo[i, k] = max(lo[i, k], c)
            return True
        if isinstance(b, str) and (m := xref.fullmatch(b)):  # c op x
            return bound({"<=": ">=", ">=": "<=", "==": "=="}[op], b, a)
        return False

    for form in sexp(text):
        if form[0] != "assert":
            continue
        body = form[1]
        parts = body[1:] if body[0] == "and" else [body]
        for p in parts:
            op, a, b = p
            if bound(op, a, b):
                continue
            assert op == "<=", p  # output assertion: expr <= c (Vehicle's negated property)
            (ca, ka), (cb, kb) = linear(a, T, V), linear(b, T, V)
            coeff = dict(ca)
            for i, v in cb.items():
                coeff[i] = coeff.get(i, 0.0) - v
            out.append((coeff, kb - ka))
    assert torch.isfinite(lo).all() and torch.isfinite(hi).all() and len(out) == 1, "expected a box and one row"
    return lo, hi, out[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("export_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--only")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vehicle = str(Path(sys.executable).parent / "vehicle")
    dirs = sorted(Path(args.export_dir).glob("p[0-9][0-9]"))
    if args.only:
        dirs = [x for x in dirs if int(x.name[1:]) in {int(i) for i in args.only.split(",")}]
    models = {}
    results = []
    for dd in dirs:
        meta = json.loads((dd / "meta.json").read_text())
        n, d, T, V = meta["n_enc"], meta["d_model"], meta["T"], meta["V"]
        qdir = dd / "queries"
        t0 = time.time()
        subprocess.run([vehicle, "compile", "queries", "-f", "VNNLibQueries", "-s", str(ROOT / "vehicle/ltl_robust.vcl"),
                        "-n", f"translator:{dd}/translator.onnx", "-d", f"lower:{dd}/lower.idx",
                        "-d", f"upper:{dd}/upper.idx", "-d", f"gold:{dd}/gold.idx",
                        "-d", f"competitor:{dd}/competitor.idx", "-p", f"inputLength:{n}", "-p", f"outputLength:{T}",
                        "-o", str(qdir)], check=True, capture_output=True)
        t_compile = time.time() - t0
        if meta["problems_pt"] not in models:
            models[meta["problems_pt"]] = load(meta["problems_pt"], device)
        model, blob = models[meta["problems_pt"]]
        prob = blob["problems"][meta["problem"]]
        net = TeacherForcedLogits(model, n, [0] + prob["gold"][:-1]).to(device).eval()
        z0 = model.shared.weight[prob["prefix"] + prob["cmd"] + prob["suffix"]].unsqueeze(0)
        bm = BoundedModule(net, (z0,), device=device, verbose=False,
                           bound_opts={"softmax": "lse", "exp": "no-max-input", "fixed_reducemax_index": True})
        queries = []
        for q in sorted(qdir.glob("*-query*.txt"), key=lambda f: int(re.search(r"query(\d+)", f.name).group(1))):
            lo, hi, (coeff, c) = read_query(q, n, d, T, V)
            x = BoundedTensor(z0, PerturbationLpNorm(norm=float("inf"), x_L=lo.float().to(device)[None],
                                                     x_U=hi.float().to(device)[None]))
            with torch.no_grad():
                l, u = bm.compute_bounds(x=(x,), method="IBP")
            l, u = l.flatten().double(), u.flatten().double()
            lb = sum(v * (l[i] if v > 0 else u[i]) for i, v in coeff.items()).item()
            queries.append({"query": q.name, "expr": {f"Y[{i // V},{i % V}]": v for i, v in coeff.items()},
                            "rhs": c, "ibp_lower_bound": lb, "unsat": lb > c,
                            "box_width_max": float((hi - lo).max())})
        r = {"problem": meta["problem"], "natural": meta["natural"], "n_queries": len(queries),
             "verified": all(q["unsat"] for q in queries), "min_ibp_lower_bound": min(q["ibp_lower_bound"] for q in queries),
             "compile_s": t_compile, "time_s": time.time() - t0, "queries": queries}
        results.append(r)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"p{meta['problem']:02d} {'verified' if r['verified'] else 'NOT verified':12s} {len(queries)} queries  "
              f"min lb {r['min_ibp_lower_bound']:.4f}  compile {t_compile:.0f}s total {r['time_s']:.0f}s", flush=True)
    print(f"{sum(r['verified'] for r in results)}/{len(results)} verified; wrote {args.out}")


if __name__ == "__main__":
    main()
