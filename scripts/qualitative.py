"""Qualitative examples (clean-up test split, 550 sentences).

1. paraphrase breaks: the vanilla model translates a sentence correctly, but some combination of curated
   synonym substitutions changes its formula; the certified model is right on every combination.
2. certified-model errors: sentences the vanilla model gets right and the certified model gets wrong,
   classified as role swaps (same atoms, different structure) or other.
3. ignore probe: replace / delete the verb of a short sentence and see which models still output the gold formula.
4. Vehicle counterexamples (E7a): the formula decoded from alpha,beta-CROWN's counterexample embeddings.

The certified model is the held-box one (sem_k0.1_20k_detach: 72.4%, box not shrunk, trusted alpha = 1 on 19/20).

    uv run python scripts/qualitative.py --out runs/qual/examples.json
"""

import argparse
import collections
import itertools
import json
import math
import random

import torch

from certltl.common import EOS, build_trie, constrained_greedy_ids, load_model, write_json
from certltl.data import load_domain, split_golden
from certltl.regions import class_ids

MODELS = {
    "vanilla": "runs/tiny/clean-up_novar/model.pt",
    "certified": "runs/acc/sem_k0.1_20k_detach/model.pt",
    "old_cert": "runs/cert/clean-up_sem1.0_k0.25/model.pt",
}
# trusted portfolio (complex:CROWN, lse:IBP) on the synonym box: the random 20-sentence sample, and the sentences
# picked examples (runs/qual/sentences.txt -> prep --sentences -> e1_bounds --region semantic)
CERT_PROBLEMS = ["runs/acc/sem_k0.1_20k_detach/portfolio_semantic.json", "runs/qual/portfolio_semantic.json"]


def ltl(formula):
    """Canonical clean-up formula -> compact LTL, e.g. 'and ( finally ( go to the green room ) , ...' -> F green ∧ ..."""
    toks = formula.replace("(", " ( ").replace(")", " ) ").replace(",", " , ").split()
    pos = 0

    def atom():
        nonlocal pos
        words = []
        while pos < len(toks) and toks[pos] not in "(),":
            words.append(toks[pos])
            pos += 1
        w = [x for x in words if x not in ("go", "to", "the", "room")]
        return "_".join(w)

    def expr():
        nonlocal pos
        op = toks[pos]
        if op in ("finally", "globally", "not", "and", "or") and pos + 1 < len(toks) and toks[pos + 1] == "(":
            pos += 2
            args = [expr()]
            while toks[pos] == ",":
                pos += 1
                args.append(expr())
            assert toks[pos] == ")"
            pos += 1
            if op in ("and", "or"):
                sym = " ∧ " if op == "and" else " ∨ "
                return "(" + sym.join(args) + ")"
            return {"finally": "F ", "globally": "G ", "not": "¬"}[op] + args[0]
        if op in ("finally", "globally", "not"):          # 'finally go to the blue room' (no parentheses)
            pos += 1
            return {"finally": "F ", "globally": "G ", "not": "¬"}[op] + expr()
        if op == "(":
            pos += 1
            e = expr()
            pos += 1
            return e
        return atom()

    out = expr()
    return out[1:-1] if out.startswith("(") and out.endswith(")") else out


def atoms(formula):
    return sorted(w for w in formula.split() if w in ("red", "blue", "green", "yellow", "chair"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--out", default="runs/qual/examples.json")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, codec = {}, None
    for k, path in MODELS.items():
        m, c = load_model("mini", path, dev)
        assert codec is None or c.vocab == codec.vocab, f"{k}: vocabulary differs"
        models[k], codec = m, c
    inv = {v: k for k, v in codec.vocab.items()}
    text = lambda ids: codec.tok.decode([inv[i] for i in ids if i in inv and i != EOS]).strip()
    _, golden, canonical = load_domain("clean-up")
    _, test = split_golden(golden, 0.2, 0)
    trie = build_trie(codec, list(canonical))
    by_ids = {tuple(codec.tgt(f)): f for f in canonical}
    fml = lambda ids: by_ids.get(tuple(ids), "?")
    classes = class_ids(codec, "clean-up")
    decode = lambda name, encs: constrained_greedy_ids(models[name], trie, encs, dev)

    srcs = [sum(codec.src(e["natural"]), []) for e in test]
    golds = [codec.tgt(e["canonical"]) for e in test]
    base = {k: decode(k, srcs) for k in models}
    acc = {k: sum(a == g for a, g in zip(v, golds)) / len(test) for k, v in base.items()}
    print("accuracy:", {k: round(v, 3) for k, v in acc.items()})

    # 1. paraphrase breaks (same enumeration as acc_discrete_all.py: original + Random(i) sample, cap per sentence)
    breaks, robust = [], collections.Counter()
    for i, e in enumerate(test):
        cmd = srcs[i][:-1]
        options = [classes.get(t, [t]) for t in cmd]
        n_all = math.prod(len(o) for o in options)
        combos = list(itertools.islice(itertools.product(*options), 100000))
        others = [c for c in combos if c != tuple(cmd)]
        if len(others) > args.cap - 1:
            others = random.Random(i).sample(others, args.cap - 1)
        combos = [tuple(cmd)] + others
        encs = [list(c) + [EOS] for c in combos]
        outs = {k: decode(k, encs) for k in ("vanilla", "certified")}
        for k in outs:
            robust[k] += all(o == golds[i] for o in outs[k])
        if base["vanilla"][i] == golds[i] and any(o != golds[i] for o in outs["vanilla"]) \
                and all(o == golds[i] for o in outs["certified"]):
            fails = [{"paraphrase": text(c), "vanilla_output": fml(o), "vanilla_ltl": ltl(fml(o))}
                     for c, o in zip(combos, outs["vanilla"]) if o != golds[i]]
            breaks.append({"natural": e["natural"], "gold": e["canonical"], "gold_ltl": ltl(e["canonical"]),
                           "n_paraphrases": n_all, "n_checked": len(combos),
                           "n_vanilla_wrong": len(fails), "has_unk": 2 in cmd,
                           "class_words": [text([t]) for t in cmd if t in classes], "fails": fails[:5]})
    print("robust accuracy:", {k: round(v / len(test), 3) for k, v in robust.items()},
          "| sentences where vanilla breaks and certified holds:", len(breaks))

    # which of these are in the certified model's trusted-verified sample (alpha = 1 on the whole box)?
    verified = {r["natural"]: r["certified_eps"] for f in CERT_PROBLEMS
                for r in json.load(open(f))["results"]}
    for b in breaks:
        b["trusted_alpha"] = verified.get(b["natural"])

    # 2. certified-model errors
    errs = []
    for i, e in enumerate(test):
        if base["vanilla"][i] == golds[i] and base["certified"][i] != golds[i]:
            out = fml(base["certified"][i])
            errs.append({"natural": e["natural"], "gold_ltl": ltl(e["canonical"]), "certified_ltl": ltl(out),
                         "role_swap": atoms(out) == atoms(e["canonical"])})
    n_swap = sum(r["role_swap"] for r in errs)
    print(f"certified-model errors on sentences vanilla gets right: {len(errs)}, role swaps {n_swap}")

    # 3. ignore probe on short sentences: verb -> unrelated word / deleted
    probe_words = {"avoid": codec.vocab.get(codec.tok.convert_tokens_to_ids("▁avoid")),
                   "not": codec.vocab.get(codec.tok.convert_tokens_to_ids("▁not"))}
    probes = []
    shorts = sorted({e["natural"] for e in test if len(e["natural"].split()) <= 8})
    for s in shorts:
        i = next(j for j, e in enumerate(test) if e["natural"] == s)
        cmd = srcs[i][:-1]
        pos = [j for j, t in enumerate(cmd) if t in classes]
        if not pos or any(t == 2 for t in cmd):
            continue
        j = pos[0]
        variants = {"original": cmd}
        for w, wid in probe_words.items():
            if wid is not None:
                variants[f"{text([cmd[j]])} -> {w}"] = cmd[:j] + [wid] + cmd[j + 1:]
        variants[f"{text([cmd[j]])} deleted"] = cmd[:j] + cmd[j + 1:]
        row = {"natural": s, "gold_ltl": ltl(test[i]["canonical"]), "variants": {}}
        for name, v in variants.items():
            row["variants"][name] = {"text": text(v),
                                     **{k: ltl(fml(decode(k, [v + [EOS]])[0])) for k in models}}
        probes.append(row)
        if len(probes) >= 12:
            break

    # 4. Vehicle counterexamples
    cex = []
    for f, label in [("runs/vehicle/verify/vanilla_sem_results.json", "vanilla, synonym box"),
                     ("runs/vehicle/verify/sem_x3_results.json", "old synonym-trained, 3x synonym box"),
                     ("runs/vehicle/verify/sem_eps1_results.json", "old synonym-trained, eps = 1 box")]:
        for r in json.load(open(f)):
            if r.get("cex_decoding"):
                gold = next(e["canonical"] for e in test if e["natural"] == r["natural"])
                out = fml(r["cex_decoding"])
                cex.append({"setting": label, "natural": r["natural"], "gold_ltl": ltl(gold),
                            "cex_ltl": ltl(out), "role_swap": atoms(out) == atoms(gold)})

    write_json(args.out, {"models": MODELS, "accuracy": acc,
                          "robust_accuracy": {k: v / len(test) for k, v in robust.items()},
                          "paraphrase_breaks": breaks, "certified_errors": errs,
                          "certified_errors_role_swaps": n_swap, "ignore_probe": probes, "vehicle_cex": cex})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
