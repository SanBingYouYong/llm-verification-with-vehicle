"""Tables of the Vehicle -> vnnlib-abcrown -> alpha-beta-CROWN runs (re-parses the kept alpha-beta-CROWN logs).

    python3 scripts/vehicle_summary.py   (stdlib only)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from vehicle_verify import query_logs  # noqa: E402

R = ROOT / "runs/vehicle/verify"


def load(*names):
    out = {}
    for n in names:
        f = R / n
        if f.exists():
            for r in json.loads(f.read_text()):
                out[r["problem"]] = r
    return out


def table(title, export, results, ref=None, lirpa=None):
    print(f"\n### {title}\n")
    head = "| problem | sentence | verdict | queries | min lower bound (α,β-CROWN) | min margin, PGD | wall s | α,β-CROWN s/query |"
    if ref:
        head += " reference α | reference s |"
    if lirpa:
        head += " own auto_LiRPA on Vehicle's queries |"
    print(head)
    print("|" + "---|" * head.count("|")[:-1] if False else "|" + "---|" * (head.count("|") - 1))
    for k, r in sorted(results.items()):
        qs = query_logs(R / export / f"p{k:02d}" / "abcrown_work")
        lbs = [q["lower_bound"] for q in qs if q["lower_bound"] is not None]
        pgd = [q["pgd_margin"] for q in qs if q["pgd_margin"] is not None]
        ts = [q["abcrown_time_s"] for q in qs if q["abcrown_time_s"] is not None]
        verdict = r["verdict"] + (" (cex decodes to a different formula)" if r.get("cex_decodes_gold") is False else "")
        row = (f"| {k} | {r['natural'][:45]} | {verdict} | {len(qs)} | {min(lbs) if lbs else '-':.4} | "
               f"{min(pgd):.4f} | {r['wall_s']:.0f} | {sum(ts) / len(ts):.1f} |" if lbs else
               f"| {k} | {r['natural'][:45]} | {verdict} | {len(qs)} | - | {min(pgd) if pgd else float('nan'):.4f} | "
               f"{r['wall_s']:.0f} | {sum(ts) / len(ts) if ts else float('nan'):.1f} |")
        if ref:
            rr = ref[k]
            row += f" {rr['certified_eps']:.4g} | {rr['time_s']:.1f} |"
        if lirpa:
            lr = lirpa.get(k)
            row += (f" {'verified' if lr['verified'] else 'NOT verified'}, min lb {lr['min_ibp_lower_bound']:.4f} |"
                    if lr else " - |")
        print(row)


def main():
    ref_sem = {i: r for i, r in enumerate(json.loads(
        (ROOT / "runs/cert/clean-up_sem1.0_k0.25/lirpa_lse_ibp_semantic.json").read_text())["results"])}
    ref_van = {i: r for i, r in enumerate(json.loads(
        (ROOT / "runs/e3/portfolio_semantic_novar_clean-up.json").read_text())["results"])}
    lirpa = load("sem_lirpa.json")
    table("Synonym-trained model, full synonym box (reference: e1_bounds --region semantic --configs lse:IBP)",
          "sem", load("sem_results.json", "sem_results_b.json", "sem_results_c.json"), ref_sem, lirpa)
    table("Synonym-trained model, synonym box x3", "sem_x3", load("sem_x3_results.json", "sem_x3_p03_rerun.json"))
    table("Synonym-trained model, eps = 1 box on all command tokens", "sem_eps1", load("sem_eps1_results.json"))
    table("Vanilla model (runs/tiny/clean-up_novar), full synonym box (reference certified α in column)",
          "vanilla_sem", load("vanilla_sem_results.json"), ref_van)
    table("Vanilla model, 0.002 x synonym box, CROWN + softmax complex", "vanilla_sem_a0.002",
          load("vanilla_sem_a0.002_results.json"), ref_van)


if __name__ == "__main__":
    main()
