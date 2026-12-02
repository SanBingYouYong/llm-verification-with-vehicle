"""Soundness tests of certltl.vehicle_sampler (interval rules + the whole compiled Vehicle loss).

1. Every interval rule against points of random boxes: all 2^k corners of small boxes (exhaustive),
   random corners and uniform points of larger ones, sign-crossing and zero-endpoint cases.
2. End to end on real models and test batches: the interval of every margin entry (MarginNetwork) and of
   Vehicle's search_lambda (both logics, delta 0 and 1) against the values at
   uniform points, random box corners, the discrete synonym substitutions (the vertices that matter),
   and PGD points that minimise (resp. maximise) the lambda and every sentence's smallest margin.
A violation is a value outside [lo - tol, hi + tol], tol = 1e-4 * (1 + |value|).

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/pdt_soundness.py [model.pt ...]
"""

import itertools
import json
import sys

import torch
import vehicle_lang as vcl
from vehicle_lang.loss import pytorch as lp

from pdt_common import VEHICLE_SPEC, Batcher, load_mini, region, setup, vehicle_datasets
from certltl.vehicle_sampler import Interval, IntervalSampler, MarginNetwork, PointSampler

torch.manual_seed(0)
dev = "cuda"
TOL = 1e-4


def check(name, iv, values, report):
    """values [S, *shape] must lie in [iv.lo, iv.hi]."""
    lo, hi = iv.lo.detach(), iv.hi.detach()
    v = values.detach()
    tol = TOL * (1 + v.abs())
    below = (v < lo - tol) & torch.isfinite(v)
    above = (v > hi + tol) & torch.isfinite(v)
    nbad = int((below | above).sum())
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    width = (hi - lo)[finite].mean().item() if finite.any() else float("inf")
    report.append({"test": name, "n_values": v.numel(), "violations": nbad,
                   "min_slack_lo": (v - lo).min().item(), "min_slack_hi": (hi - v).min().item(), "mean_width": width})
    flag = "OK " if nbad == 0 else "BAD"
    print(f"[{flag}] {name}: {v.numel()} values, {nbad} violations, min slack lo {(v - lo).min().item():.3g} "
          f"hi {(hi - v).min().item():.3g}", flush=True)
    return nbad


def box_points(lo, hi, n_uniform, n_corner, exhaustive=False):
    pts = [lo + torch.rand(n_uniform, *lo.shape, device=lo.device) * (hi - lo)]
    if exhaustive:
        k = lo.numel()
        bits = torch.tensor(list(itertools.product([0.0, 1.0], repeat=k)), device=lo.device).reshape(-1, *lo.shape)
        pts.append(lo + bits * (hi - lo))
    else:
        bits = (torch.rand(n_corner, *lo.shape, device=lo.device) < 0.5).float()
        pts.append(lo + bits * (hi - lo))
    return torch.cat(pts)


UDEV = "cpu"  # unit tests: tiny tensors, CPU is faster


def rand_box(shape, kind):
    c = torch.randn(shape, device=UDEV) * 2
    r = torch.rand(shape, device=UDEV) * 2
    if kind == "pos":
        c = c.abs() + r + 0.01
    if kind == "neg":
        c = -(c.abs() + r + 0.01)
    if kind == "zero_lo":
        c = r  # [0, 2r]
    if kind == "zero_hi":
        c = -r
    return c - r, c + r


def unit_tests(report):
    bad = 0
    unary = {"neg": torch.neg, "exp": torch.exp, "max": torch.max, "min": torch.min, "sum": torch.sum,
             "getitem": lambda a: a[1], "permute": lambda a: a.permute(1, 0), "reshape": lambda a: a.reshape(-1),
             "as_tensor": torch.as_tensor, "neg_op": lambda a: -a}
    binary = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "maximum": torch.maximum,
              "minimum": torch.minimum, "add_op": lambda a, b: a + b, "sub_op": lambda a, b: a - b,
              "mul_op": lambda a, b: a * b, "stack": lambda a, b: torch.stack([a, b]),
              "where": lambda a, b: torch.where(torch.tensor([[True, False, True]] * 2, device=UDEV), a, b)}
    for trial in range(10):
        shape = (2, 3)
        for kind in ["any", "pos", "neg"]:
            alo, ahi = rand_box(shape, kind)
            blo, bhi = rand_box(shape, "any" if trial % 2 else kind)
            A, B = Interval(alo, ahi), Interval(blo, bhi)
            pa = box_points(alo, ahi, 64, 0, exhaustive=True)
            pb = box_points(blo, bhi, 64, 0, exhaustive=True)
            for nm, f in unary.items():
                bad += _quiet(f"unit {nm} {kind}", f(A), torch.stack([f(p) for p in pa]), report)
            # binary ops: all pairs of corners of both boxes (+ uniform), and constant operands both sides
            ia = torch.randint(len(pa), (4096,))
            ib = torch.randint(len(pb), (4096,))
            for nm, f in binary.items():
                vals = torch.stack([f(pa[i], pb[j]) for i, j in zip(ia[:512].tolist(), ib[:512].tolist())])
                bad += _quiet(f"unit {nm} {kind}", f(A, B), vals, report)
                const = pb[0]
                bad += _quiet(f"unit {nm} {kind} const-right", f(A, const), torch.stack([f(p, const) for p in pa]), report)
                bad += _quiet(f"unit {nm} {kind} const-left", f(const, A), torch.stack([f(const, p) for p in pa]), report)
            if kind == "pos":
                bad += _quiet("unit log pos", torch.log(A), torch.stack([torch.log(p) for p in pa]), report)
    # division: denominators strictly positive/negative, and with an endpoint at 0 (DL2's 1/x on x >= 0)
    for trial in range(10):
        for kind in ["pos", "neg", "zero_lo", "zero_hi"]:
            alo, ahi = rand_box((2, 3), "any")
            blo, bhi = rand_box((2, 3), kind)
            A, B = Interval(alo, ahi), Interval(blo, bhi)
            pa = box_points(alo, ahi, 64, 0, exhaustive=True)
            pb = box_points(blo, bhi, 64, 0, exhaustive=True)
            vals = torch.stack([pa[i] / pb[j] for i, j in zip(torch.randint(len(pa), (512,)).tolist(),
                                                               torch.randint(len(pb), (512,)).tolist())])
            bad += _quiet(f"unit div {kind}", torch.div(A, B), vals, report)
            one = torch.ones(2, 3, device=UDEV)
            bad += _quiet(f"unit 1/x {kind}", torch.div(one, B), torch.stack([one / p for p in pb]), report)
            bad += _quiet(f"unit rtruediv {kind}", 1.0 / B, torch.stack([1.0 / p for p in pb]), report)
    # reductions over larger random boxes, random corners
    for trial in range(20):
        lo, hi = rand_box((4, 5, 6), "any")
        A, pts = Interval(lo, hi), box_points(lo, hi, 256, 256)
        for nm, f in {"max": torch.max, "min": torch.min, "sum": torch.sum}.items():
            bad += _quiet(f"unit {nm} big", f(A), torch.stack([f(p) for p in pts]), report)
    # unsupported ops must raise
    A = Interval(*rand_box((2, 3), "any"))
    for nm, f in {"pow": lambda a: torch.pow(a, 2.0), "prod": torch.prod, "gt": lambda a: torch.gt(a, 0.0),
                  "matmul": lambda a: a @ torch.ones(3, 3, device=UDEV), "relu": torch.relu,
                  "div straddling 0": lambda a: 1.0 / Interval(-torch.ones(2, 3, device=UDEV), torch.ones(2, 3, device=UDEV))}.items():
        try:
            f(A)
            print(f"[BAD] unsupported {nm} did not raise")
            bad += 1
        except NotImplementedError:
            pass
    agg = {}
    for r in report:
        k = r["test"].split(" ")[1]
        agg.setdefault(k, [0, 0])
        agg[k][0] += r["violations"]
        agg[k][1] += r["n_values"]
    print("unit tests per op (violations / values):", {k: f"{v[0]}/{v[1]}" for k, v in agg.items()})
    return bad


def _quiet(name, iv, values, report):
    rep = []
    n = _check_silent(name, iv, values, rep)
    report.extend(rep)
    return n


def _check_silent(name, iv, values, rep):
    lo, hi, v = iv.lo.detach(), iv.hi.detach(), values.detach()
    tol = TOL * (1 + v.abs())
    bad = ((v < lo - tol) | (v > hi + tol)) & torch.isfinite(v)
    nb = int(bad.sum())
    rep.append({"test": name, "n_values": v.numel(), "violations": nb})
    if nb:
        print(f"[BAD] {name}: {nb} violations")
    return nb


def synonym_points(model, ids, cmd_mask, classes, n):
    """Embedding inputs with every class token replaced by random members of its class (in the box)."""
    emb = model.shared.weight
    out = []
    for _ in range(n):
        new = ids.clone()
        for tok, members in classes.items():
            where = (ids == tok) & cmd_mask
            if where.any():
                choice = torch.tensor(members, device=ids.device)[torch.randint(len(members), ids.shape, device=ids.device)]
                new = torch.where(where, choice, new)
        out.append(emb[new])
    return torch.stack(out)


def pgd_points(f, lo, hi, restarts, steps, sign):
    """Points found by sign-gradient descent (sign=+1) / ascent (-1) of the scalar f inside [lo, hi]."""
    pts = []
    for _ in range(restarts):
        x = lo + torch.rand_like(lo) * (hi - lo)
        for _ in range(steps):
            xv = x.detach().requires_grad_(True)
            g, = torch.autograd.grad(f(xv), xv)
            x = torch.minimum(torch.maximum(x - sign * (hi - lo) / steps * 2 * g.sign(), lo), hi).detach()
        pts.append(x)
    return torch.stack(pts)


def end_to_end(path, scales, report):
    train, test, codec, trie, classes, _ = setup()
    model, _ = load_mini(path, dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tb = Batcher(test, codec, trie, classes, dev)
    bad = 0
    for start in [0, 256]:
        ids, cmd_mask, dec, lab, allowed = tb.make(range(start, start + 16), codec.size)
        net = MarginNetwork(model, ids, dec, lab)
        for scale in scales:
            data = vehicle_datasets(model, ids, cmd_mask, lab, allowed, classes, scale)
            lo, hi = data["lower"], data["upper"]
            comp = data["competitor"].bool()
            tag = f"{path.split('/')[-2]} batch{start} scale {scale}"
            pts = {"uniform": box_points(lo, hi, 48, 0)[:48], "corner": box_points(lo, hi, 0, 48)}
            if scale == 1.0:
                pts["synonyms"] = synonym_points(model, ids, cmd_mask, classes, 48)
            sent_min = lambda x: net(x).masked_fill(~comp, 1e9).flatten(1).min(-1).values.clamp(max=1e4).sum()
            pts["pgd-min-margin"] = pgd_points(sent_min, lo, hi, 4, 20, +1)
            pts["pgd-max-margin"] = pgd_points(lambda x: net(x).masked_fill(~comp, 0).sum(), lo, hi, 4, 20, -1)
            M = net(Interval(lo, hi))
            for kind, P in pts.items():
                vals = torch.stack([net(x) for x in P])
                # every margin entry of every sentence and step (competitors and non-competitors)
                bad += check(f"e2e margins {tag} {kind}", M, vals, report)
            allpts = torch.cat(list(pts.values()))
            for lname, logic in {"vehicle": vcl.VehicleDifferentiableLogic(), "dl2": vcl.DL2DifferentiableLogic()}.items():
                for delta in [0.0, 1.0]:
                    isamp = IntervalSampler()
                    kw = dict(translator=net, lower=lo, upper=hi, delta=torch.tensor(delta), n=lo.shape[0],
                              le=lo.shape[1], d=lo.shape[2], ld=lab.shape[1], v=allowed.shape[2],
                              competitor=data["competitor"], slack=data["slack"])
                    with torch.device(dev):
                        spec = lp.load_specification(str(VEHICLE_SPEC), logic=logic, samplers={"x": isamp})
                        L_int = spec["synonymRobust"](**kw)
                        lam_iv = isamp.last
                        # the lambda at the points, and PGD on the lambda itself (what the default sampler does)
                        psamp = PointSampler(allpts)
                        spec_p = lp.load_specification(str(VEHICLE_SPEC), logic=logic, samplers={"x": psamp})
                        lam_vals = []
                        cap = {}

                        class Cap(PointSampler):
                            def _get_loss_and_input(self, dims, lower, upper, lam):
                                cap["lam"] = lam
                                return super()._get_loss_and_input(dims, lower, upper, lam)
                        spec_c = lp.load_specification(str(VEHICLE_SPEC), logic=logic, samplers={"x": Cap(allpts)})
                        L_pts = spec_c["synonymRobust"](**kw)
                        lam = cap["lam"]
                        lam_vals = torch.stack([torch.as_tensor(lam(x)) for x in allpts])
                        pg = pgd_points(lambda x: torch.as_tensor(lam(x)).clamp(max=1e30), lo, hi, 4, 20, +1)
                        lam_vals = torch.cat([lam_vals, torch.stack([torch.as_tensor(lam(x)) for x in pg])])
                    bad += check(f"e2e lambda {tag} {lname} delta {delta}", lam_iv, lam_vals.reshape(-1), report)
                    ok = L_int.item() >= L_pts.item() - TOL * (1 + abs(L_pts.item()))
                    bad += 0 if ok else 1
                    print(f"     loss {lname} delta {delta}: interval {L_int.item():.4g} >= at points {L_pts.item():.4g}: {ok}")
                    report.append({"test": f"e2e loss {tag} {lname} {delta}", "interval_loss": L_int.item(),
                                   "point_loss": L_pts.item(), "violations": 0 if ok else 1})
    return bad


def main():
    report = []
    bad = unit_tests(report)
    models = sys.argv[1:] or ["runs/tiny/clean-up_novar/model.pt", "runs/cert/clean-up_sem1.0_k0.25/model.pt"]
    for m in models:
        scales = [0.001, 0.01, 0.1, 1.0] if "tiny" in m else [0.1, 1.0]
        bad += end_to_end(m, scales, report)
    print(f"TOTAL violations: {bad}")
    with open("runs/vehicle/pdt/soundness.json", "w") as f:
        json.dump({"total_violations": bad, "models": models, "tests": report}, f, indent=1)


if __name__ == "__main__":
    main()
