"""Figures (vector PDFs, 4.8 in wide) -> figs/: gap (vanilla models), methods and training (training methods).

    uv run python scripts/figures.py                 # gap, methods, training
    uv run python scripts/figures.py methods         # one figure
    uv run python scripts/figures.py --refresh       # recompute runs/figure_data.json from checkpoints

Most inputs are the result JSONs under runs/. Three quantities need model checkpoints (.pt), which are not
distributed: the epsilon each sentence needs to contain its synonym box (gap), the synonym-box size of each model
and the IBP radius per layer (training). They are cached in runs/figure_data.json; --refresh recomputes them
after the checkpoints have been regenerated (see README).
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "figs"
CACHE = ROOT / "runs" / "figure_data.json"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
WHITE = "#ffffff"
DOMAINS = ["clean-up", "drone-planning", "pick-and-place"]
W = 4.8  # LNCS text width in inches

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2, "lines.markersize": 4,
    "legend.handletextpad": 0.3, "legend.columnspacing": 1.0,
})
PCT = matplotlib.ticker.PercentFormatter(1.0)


def load(path):
    with open(ROOT / path) as f:
        return json.load(f)


_cache = None
REFRESH = False


def cached(kind, key, compute):
    """Value from runs/figure_data.json, or computed from checkpoints with --refresh."""
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE.read_text()) if CACHE.exists() and not REFRESH else {}
    key = str(key)
    if key not in _cache.setdefault(kind, {}):
        _cache[kind][key] = compute()
        CACHE.write_text(json.dumps(_cache, indent=1, sort_keys=True))
    return _cache[kind][key]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / name)

def _semantic_eps(norm, domain):
    """eps-equivalent of each semantic position box (see certltl.regions), per problem: max over positions."""
    from certltl.common import load_model
    from certltl.regions import class_ids, semantic_box
    try:
        m, codec = load_model("mini", str(ROOT / f"runs/tiny/{domain}_{norm}/model.pt"), "cpu")
        blob = torch.load(ROOT / f"runs/e1/problems/{norm}_{domain}.pt", weights_only=False)
    except FileNotFoundError:
        return {}
    emb = m.shared.weight.detach()
    cls = class_ids(codec, domain)
    out = {}
    for prob in blob["problems"]:
        lo, hi, varies = semantic_box(emb, prob["cmd"], cls)
        if not any(varies):
            continue
        e = emb[prob["cmd"]]
        u = e.norm(dim=-1, keepdim=True) / math.sqrt(e.shape[-1])
        need = (torch.maximum(hi - e, e - lo) / u).max(-1).values
        out[prob["natural"]] = max(v for v, f in zip(need.tolist(), varies) if f)
    return out

def _box_size(model_path):
    """Mean per-coordinate half-width of the curated synonym-class hulls, relative to ||e||/sqrt(d).
    The synonym box is built from the model's own embeddings, so training can move it."""
    from certltl.common import load_model
    from certltl.regions import class_ids
    m, codec = load_model("mini", model_path, "cpu")
    E = m.shared.weight.detach()
    rels, seen = [], set()
    for mem in class_ids(codec, "clean-up").values():
        if tuple(mem) in seen:
            continue
        seen.add(tuple(mem))
        e = E[mem]
        hw = (e.max(0).values - e.min(0).values).mean() / 2
        rels.append((hw / (e.norm(dim=-1).mean() / E.shape[1] ** 0.5)).item())
    return float(np.mean(rels))


def semantic_eps(norm, domain):
    return cached("semantic_eps", f"{norm}_{domain}", lambda: _semantic_eps(norm, domain))


def box_size(model_path):
    rel = str(Path(model_path).relative_to(ROOT))
    return cached("box_size", rel, lambda: _box_size(model_path))


def synonym_box_radii(model_path, blob_path):
    def compute():
        blob = torch.load(ROOT / blob_path, weights_only=False)
        return [float(v) for v in _synonym_box_radii(model_path, blob)]
    return np.array(cached("ibp_radius", model_path, compute))



def gap():
    """Per sentence: certified eps (CROWN) vs smallest attack eps vs eps needed to cover the synonym box."""
    runs = {d: load(f"runs/e1/bounds/novar_{d}_crown.json") for d in DOMAINS}
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.05), sharex=True, gridspec_kw={"wspace": 0.08})
    for ax, d in zip(axes, DOMAINS):
        r = runs[d]
        sem = semantic_eps("novar", d)
        rows = sorted([x for x in r["results"] if x["n_branching"] > 0], key=lambda x: x["certified_eps"])
        for i, x in enumerate(rows):
            c, a, s = x["certified_eps"], x["attack_eps"], sem.get(x["natural"])
            ax.plot([c, max(v for v in [c, a, s] if v)], [i, i], color=GRID, linewidth=0.6, zorder=1)
            ax.scatter([c], [i], color=BLUE, s=5, zorder=3, linewidth=0)
            if a:
                ax.scatter([a], [i], color=ORANGE, s=5, zorder=3, linewidth=0)
            if s:
                ax.scatter([s], [i], color=AQUA, s=6, marker="D", zorder=3, linewidth=0)
        med = lambda v: float(np.median(v))
        for v, color in [(med([x["certified_eps"] for x in rows]), BLUE),
                         (med([x["attack_eps"] for x in rows if x["attack_eps"]]), ORANGE),
                         (med([sem[x["natural"]] for x in rows if x["natural"] in sem]), AQUA)]:
            ax.axvline(v, color=color, linewidth=0.7, alpha=0.6, zorder=0)
            ax.text(v, 1.0, f"{v:.2g}", color=INK2, fontsize=6.5, ha="center", va="bottom",
                    transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlim(2e-4, 15)
        ax.set_ylim(-1, len(rows))
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{d} ($n$ = {len(rows)})", pad=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
    axes[1].set_xlabel(r"$\varepsilon$ (per-coordinate half-width, units of $\|e\|/\sqrt{d}$)")
    handles = [plt.Line2D([], [], color=BLUE, marker="o", linestyle="", label="certified (CROWN)"),
               plt.Line2D([], [], color=ORANGE, marker="o", linestyle="", label="smallest $\\varepsilon$ where PGD changes the output"),
               plt.Line2D([], [], color=AQUA, marker="D", linestyle="", label="$\\varepsilon$ needed to contain the synonym box")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1), markerscale=0.8)
    save(fig, "gap.pdf")


def methods_data():
    """(label, [(accuracy, all-paraphrases-correct, IBP-certified whole box) per seed/run])."""
    disc = {**load("runs/acc/discrete_all.json"), **load("runs/aug/discrete_all.json")}
    robust = lambda model: disc[model]["robust_accuracy"]

    def certified_runs(dirs):
        out = []
        for d in dirs:
            m = load(f"{d}/metrics.json")
            acc, cert = m["accuracy_constrained"], m["ibp_certified_test"]
            key = f"{d}/model.pt"
            # certified on the box implies correct on every paraphrase in it: cert <= robust <= acc
            rob = robust(key) if key in disc else (acc if acc - cert < 1e-6 else float("nan"))
            out.append((acc, rob, cert))
        return out

    van = load("runs/vehicle/pdt/eval_clean-up_novar.json")
    rows = [
        ("vanilla", [(van["accuracy_constrained"], robust("runs/tiny/clean-up_novar/model.pt"),
                      van["ibp_certified_test"])]),
        ("synonym augmentation", [(load(f"runs/aug/aug_s{s}/eval.json")["accuracy_constrained"],
                                   robust(f"runs/aug/aug_s{s}/model.pt"),
                                   load(f"runs/aug/aug_s{s}/eval.json")["ibp_certified_test"]) for s in (42, 1, 2)]),
        ("Vehicle, attack sampler", certified_runs([f"runs/vehicle/pdt/scratch_default{k}_dl2_lam1" for k in (3, 10)])),
        ("Vehicle, interval sampler, 10k", certified_runs([f"runs/fair/pdt_lam3_detachcls_s{s}" for s in (42, 1, 2)])),
        ("hand-written IBP, 10k", certified_runs([f"runs/fair/tc_k0.25_detach_s{s}" for s in (42, 1, 2)])),
        ("hand-written IBP, 20k", certified_runs(["runs/acc/sem_k0.1_20k_detach", "runs/acc/sem_k0.1_20k_detach_seed1",
                                                  "runs/acc/sem_k0.1_20k_detach_seed2"])),
    ]
    return rows


def methods():
    rows = methods_data()
    metrics = [("accuracy", BLUE), ("correct on every checked paraphrase", AQUA),
               ("certified on the whole synonym box", ORANGE)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    h = 0.24
    n = len(rows)
    for i, (label, runs) in enumerate(rows):
        y0 = n - 1 - i
        for k, (name, color) in enumerate(metrics):
            vals = np.array([r[k] for r in runs], dtype=float)
            y = y0 + (1 - k) * (h + 0.03)
            if np.isnan(vals).all():
                ax.text(0.005, y, "not measured", va="center", fontsize=6.5, color=MUTED)
                continue
            mean = float(np.nanmean(vals))
            ax.barh(y, mean, h, color=color, zorder=2, linewidth=0, label=name if i == 0 else None)
            ax.text(mean + 0.012, y, f"{mean:.0%}" if mean >= 0.01 else f"{mean:.1%}",
                    va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(n), [label for label, _ in rows][::-1])
    ax.set_xlim(0, 1.06)
    ax.set_ylim(-0.55, n - 0.45)
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(axis="y", visible=False)
    ax.axhline(2.5, color=MUTED, linewidth=0.5, linestyle=":")
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2)
    save(fig, "methods.pdf")


def _synonym_box_radii(model_path, blob, n=20):
    """Median (over sentences with a class word) of the max IBP interval radius on the synonym box,
    after the input and each encoder/decoder layer."""
    from certltl import ibp
    from certltl.common import PAD, load_model
    from certltl.regions import class_ids
    from certltl.train_cert import Batcher, region
    model, codec = load_model("mini", str(ROOT / model_path), "cpu")
    model.eval()
    classes = class_ids(codec, "clean-up")
    curves = []
    for q in blob["problems"][:n]:
        tb = Batcher([{"natural": q["natural"], "canonical": q["canonical"]}], codec, blob["trie"], {}, "cpu")
        ids, cm, dec, lab, allowed = tb.make([0], codec.size)
        if not any(int(t) in classes for t in ids[0][cm[0]]):
            continue
        with torch.no_grad():
            c, r = region(model, ids, cm, "semantic", 0.0, 1.0, classes)
            pad = (ids == PAD)[:, None, None, :] * -1e9
            eb = model.encoder_bias(ids.shape[1]) + pad
            db = model.decoder_bias(dec.shape[1], mask_value=-1e9)
            trace = [r.max().item()]
            for L in model.encoder:
                c, r = ibp.encoder_layer(L, c, r, eb)
                trace.append(r.max().item())
            ec, er = ibp.norm(model.enc_ln, c, r)
            yc = model.target_embedding()(dec)
            yr = torch.zeros_like(yc)
            for L in model.decoder:
                yc, yr = ibp.decoder_layer(L, yc, yr, ec, er, db, pad)
                trace.append(yr.max().item())
        curves.append(trace)
    return np.median(np.array(curves), 0)


def training():
    """§4.2 support. (a) Synonym-box size after training, per method and training length.
    (b) IBP interval radius on the synonym box through the layers."""
    P = "runs/vehicle/pdt"
    van = "runs/tiny/clean-up_novar"
    aug = [f"runs/aug/aug_s{s}" for s in (42, 1, 2)]
    attack = [f"{P}/scratch_default{k}_dl2_lam1" for k in (3, 10)]
    hw_free = ["runs/acc/sem_k0.05", "runs/acc/sem_k0.1", "runs/acc/sem_k0.1_seed1", "runs/acc/sem_k0.25_seed1",
               "runs/acc/sem_k0.25_seed2", "runs/cert/clean-up_sem1.0_k0.25",
               "runs/acc/sem_k0.1_20k", "runs/acc/sem_k0.1_20k_seed1", "runs/acc/sem_k0.1_20k_seed2",
               "runs/acc/sem_k0.25_20k",
               "runs/acc/sem_k0.1_40k", "runs/acc/sem_k0.1_40k_seed1", "runs/acc/sem_k0.1_40k_seed2"]
    hw_held = [f"runs/fair/tc_k0.25_detach_s{s}" for s in (42, 1, 2)] \
        + ["runs/acc/sem_k0.1_20k_detach", "runs/acc/sem_k0.1_20k_detach_seed1", "runs/acc/sem_k0.1_20k_detach_seed2",
           "runs/acc/sem_k0.1_40k_detach"]
    veh_free = [f"{P}/int_dl2_lam{l}" for l in ("0.3", "1", "1_s1", "1_s2", "3", "3_s1", "3_s2",
                                                  "10", "10_s1", "10_s2", "30")]
    veh_held = [f"runs/fair/pdt_lam3_detachcls_s{s}" for s in (42, 1, 2)]
    steps = lambda d: load(f"{d}/metrics.json")["args"]["steps"]
    xpos = {4000: 0, 10000: 1, 20000: 2, 40000: 3}

    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.38})
    rng = np.random.default_rng(0)
    ax = axes[0]
    vbox = box_size(ROOT / van / "model.pt")
    ax.axhline(vbox, color=MUTED, linewidth=0.6, linestyle="--", zorder=1)
    groups = [([van], INK2, "D", False, -0.27), (aug, INK2, "^", False, -0.09), (attack, INK2, "s", False, 0.09),
              (hw_free, BLUE, "o", False, -0.12), (hw_held, BLUE, "o", True, -0.12),
              (veh_free, ORANGE, "o", False, 0.12), (veh_held, ORANGE, "o", True, 0.12)]
    for dirs, color, marker, held, dx in groups:
        xs = [xpos[steps(d)] + dx + rng.uniform(-0.05, 0.05) for d in dirs]
        ys = [box_size(ROOT / d / "model.pt") for d in dirs]
        ax.scatter(xs, ys, s=11 if held else 14, marker=marker, zorder=3, linewidths=0.9 if held else 0,
                   facecolors=WHITE if held else color, edgecolors=color)
    ax.set_xticks(range(4), ["4k", "10k", "20k", "40k"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("training steps", labelpad=1)
    ax.set_ylabel("synonym-box size")
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) synonym-box sizes", pad=2)

    ax = axes[1]
    series = [(van, INK2, "D", False), (aug[0], INK2, "^", False), (attack[0], INK2, "s", False),
              ("runs/cert/clean-up_sem1.0_k0.25", BLUE, "o", False), ("runs/acc/sem_k0.1_20k_detach", BLUE, "o", True)]
    names = ["input", "enc 1", "enc 2", "dec 1", "dec 2"]
    for d, color, marker, held in series:
        med = synonym_box_radii(f"{d}/model.pt", "runs/e1/problems/novar_clean-up.pt")
        ax.plot(range(len(med)), np.maximum(med, 1e-3), color=color, linewidth=0.9, marker=marker, markersize=3,
                markerfacecolor=WHITE if held else color, markeredgecolor=color, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e19)
    ax.set_xticks(range(len(names)), names)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=6))
    ax.set_ylabel("interval radius (max)")
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) IBP interval radius by layer", pad=2)

    L = lambda **k: plt.Line2D([], [], linestyle="", markersize=4, **k)
    handles = [L(marker="D", color=INK2, label="vanilla"), L(marker="^", color=INK2, label="synonym augmentation"),
               L(marker="s", color=INK2, label="Vehicle, attack sampler"),
               L(marker="o", color=BLUE, label="hand-written IBP"),
               L(marker="o", color=ORANGE, label="Vehicle, interval sampler"),
               L(marker="o", color=INK2, label="certified, box-free"),
               L(marker="o", color=INK2, markerfacecolor=WHITE, label="certified, box-held")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    save(fig, "training.pdf")


ALL = {"gap": gap, "methods": methods, "training": training}

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--refresh" in args:
        args.remove("--refresh")
        REFRESH = True
    for name in args or ALL:
        ALL[name]()
