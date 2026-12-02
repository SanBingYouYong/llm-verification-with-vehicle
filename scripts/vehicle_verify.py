"""Verify vehicle/ltl_robust.vcl for exported problems (scripts/vehicle_export.py) with Vehicle + vnnlib-abcrown.

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/vehicle_verify.py runs/vehicle/verify/sem --out runs/vehicle/verify/sem_results.json

Chain: vehicle verify (compiles the .vcl to VNN-LIB 2.0 queries, one per (step, competitor) pair) -> vnnlib-abcrown
(../vnnlib-abcrown/bin/vnnlib-abcrown, unmodified) -> alpha-beta-CROWN (../alpha-beta-CROWN, unmodified) running in
vehicle/verify/abcrown-python, which applies certltl.lirpa_patches on import, with vehicle/verify/abcrown_ibp_lse.yaml.

Per problem: Vehicle's verdict and wall time, and from the kept alpha-beta-CROWN logs, per query: the IBP lower bound
on the margin, the PGD margin and the result. A counterexample (sat) is decoded with the PyTorch model to confirm that
constrained greedy decoding really changes.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "vehicle/ltl_robust.vcl"
SOLVER = Path(os.environ.get("VNNLIB_ABCROWN", ROOT.parent / "vnnlib-abcrown/bin/vnnlib-abcrown"))
CONFIG = ROOT / "vehicle/verify/abcrown_ibp_lse.yaml"


def query_logs(work_root):
    out = []
    for w in sorted(Path(work_root).glob("vnnlib-abcrown-*"), key=lambda p: p.stat().st_mtime):
        log = w / "abcrown.log"
        if not log.exists():
            continue
        text = log.read_text(errors="replace")
        g = lambda pat: (m.group(1) if (m := re.search(pat, text)) else None)
        res = (w / "result.txt").read_text().split("\n")[0].strip() if (w / "result.txt").exists() else None
        out.append({"dir": str(w), "patched": "certltl.lirpa_patches applied" in text,
                    "lower_bound": float(v) if (v := g(r"initial (?:ibp|crown) bounds \(first 10 items\): \[([-\d.eE+na]+)")) not in (None, "nan") else None,
                    "pgd_margin": float(v[-1]) if (v := re.findall(r"PGD attack margin.*\n\s*tensor\(\[\[\s*([-\d.eE+]+)", text)) else None,
                    "abcrown_result": res, "abcrown_time_s": float(v) if (v := g(r"\nTime: ([\d.]+)")) else None,
                    "cex": (w / "cex.txt").exists()})
    return out


def decode_cex(problems_pt, k, cex_file, n_enc, d):
    """Decode the counterexample input with constrained greedy decoding (PyTorch, CPU)."""
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from e1_bounds import decode, load
    model, blob = load(problems_pt, "cpu")
    xs = {int(m.group(1)): float(m.group(2))
          for m in re.finditer(r"\(X_(\d+)\s+([-+eE0-9.]+)\)", Path(cex_file).read_text())}
    z = torch.tensor([xs[i] for i in range(n_enc * d)]).view(1, n_enc, d)
    out = decode(model, blob["trie"], blob["problems"][k], z)
    return out, out == blob["problems"][k]["gold"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("export_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--only", help="comma-separated problem indices")
    p.add_argument("--timeout", type=float, default=300, help="per query (vnnlib-abcrown --timeout)")
    p.add_argument("--config", default=str(CONFIG))
    args = p.parse_args()

    env = dict(os.environ)
    env.setdefault("ABCROWN_ROOT", str(ROOT.parent / "alpha-beta-CROWN"))
    env["ABCROWN_PYTHON"] = str(ROOT / "vehicle/verify/abcrown-python")
    env["VNNLIB_ABCROWN_KEEP"] = "1"
    vehicle = shutil.which("vehicle", path=str(Path(sys.executable).parent)) or "vehicle"
    dirs = sorted(Path(args.export_dir).glob("p[0-9][0-9]"))
    if args.only:
        keep = {int(i) for i in args.only.split(",")}
        dirs = [d for d in dirs if int(d.name[1:]) in keep]
    results = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        work = d / "abcrown_work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        env["TMPDIR"] = str(work.resolve())  # vnnlib-abcrown's mkdtemp -> kept logs land here
        cmd = [vehicle, "verify", "-s", str(SPEC), "-n", f"translator:{d}/translator.onnx",
               "-d", f"lower:{d}/lower.idx", "-d", f"upper:{d}/upper.idx", "-d", f"gold:{d}/gold.idx",
               "-d", f"competitor:{d}/competitor.idx",
               "-p", f"inputLength:{meta['n_enc']}", "-p", f"outputLength:{meta['T']}",
               "-v", str(SOLVER), "-a", f"--timeout {args.timeout} --config {args.config}", "--no-sat-print"]
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        wall = time.time() - t0
        (d / "vehicle.log").write_text(" ".join(cmd) + "\n\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        text = proc.stdout + proc.stderr
        if "proved no counterexample exists" in text:
            verdict = "verified"
        elif re.search(r"result: .*✗|counterexample found|found a counterexample", text):
            verdict = "falsified"
        elif "errored" in text or proc.returncode != 0:
            verdict = "error"
        else:
            verdict = "unknown"
        queries = query_logs(work)
        r = {"problem": meta["problem"], "natural": meta["natural"], "verdict": verdict, "wall_s": wall,
             "n_queries": len(queries), "region": meta["region"], "scale": meta["scale"],
             "min_lower_bound": min((q["lower_bound"] for q in queries if q["lower_bound"] is not None),
                                        default=None),
             "all_patched": all(q["patched"] for q in queries) if queries else None, "queries": queries,
             "vehicle_tail": "\n".join(text.strip().splitlines()[-3:])}
        cex = [q for q in queries if q["cex"] and q["abcrown_result"] in ("sat", "unsafe")]
        if cex:
            out, same = decode_cex(meta["problems_pt"], meta["problem"], Path(cex[0]["dir"]) / "cex.txt",
                                   meta["n_enc"], meta["d_model"]) if "problems_pt" in meta else (None, None)
            r["cex_decoding"] = out
            r["cex_decodes_gold"] = same
        results.append(r)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"p{meta['problem']:02d} {verdict:9s} {wall:6.1f}s  {len(queries)} queries  min lb "
              f"{r['min_lower_bound']}  patched {r['all_patched']}  {meta['natural'][:55]}", flush=True)
    n = sum(r["verdict"] == "verified" for r in results)
    print(f"{n}/{len(results)} verified; wrote {args.out}")


if __name__ == "__main__":
    main()
