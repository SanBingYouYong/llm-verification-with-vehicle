"""E3: data-derived semantic regions.

A substitution (a -> b) is meaning-preserving in this dataset if two training sentences with the same
canonical formula and the same token length differ only by a at one position and b at the same
position. We keep pairs seen at least --min-count times. For a sentence, the semantic region at a
command position holding token a is the box hull of the embeddings of a and its substitutes
(Casadio et al.'s hyper-rectangles, but in the model's own input space and derived from the data
rather than from an external paraphraser).

    uv run python -m certltl.regions --domain clean-up --model runs/tiny/clean-up_novar/model.pt
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch

from certltl.common import load_model
from certltl.data import DOMAINS, load_domain, split_golden


# Curated from the mined pairs (top of the list, run with --min-count 2): only substitutions that are
# meaning-preserving in every context. Mined pairs such as and/or, red/pink, to/the and go/then are
# context-dependent or annotation quirks and are left out. Pick-and-place has no mined pairs (its 5
# formulas only depend on the colour), so its classes are object/container nouns that the formula ignores.
CLASSES = {
    "clean-up": [["▁go", "▁move", "▁travel", "▁navigate"], ["▁to", "▁into", "▁towards"],
                 ["▁reach", "▁enter"], ["▁through", "▁via"]],
    "drone-planning": [["▁go", "▁navigate", "▁travel", "▁move", "▁proceed", "▁head"], ["▁through", "▁via"],
                       ["▁stay", "▁remain"], ["▁and", "▁but"]],
    "pick-and-place": [["▁bin", "▁basket", "▁crate", "▁box"], ["▁block", "▁cube"], ["▁blocks", "▁cubes"],
                       ["▁pick", "▁grab"]],
}


def class_ids(codec, domain):
    """{compact id: sorted list of compact ids in its class} for the curated classes (tokens in the vocab)."""
    out = {}
    for cls in CLASSES[domain]:
        ids = sorted({codec.vocab[t] for t in codec.tok.convert_tokens_to_ids(cls) if t in codec.vocab})
        for i in ids:
            if len(ids) > 1:
                out[i] = ids
    return out


def semantic_box(emb, cmd, classes):
    """Per-position box hull [lo, hi] over the command tokens, shape [n_cmd, d]; zero width where the
    token has no class. Also returns the mask of positions that vary."""
    lo, hi = emb[cmd].clone(), emb[cmd].clone()
    varies = []
    for i, t in enumerate(cmd):
        if t in classes:
            e = emb[classes[t]]
            lo[i], hi[i] = e.min(0).values, e.max(0).values
        varies.append(t in classes)
    return lo, hi, varies


def mine_substitutions(codec, examples):
    """Counter over unordered token pairs {a, b} that swap at one position without changing the formula."""
    by_key = defaultdict(list)
    for e in examples:
        cmd = codec.src(e["natural"])[1]
        by_key[(e["canonical"], len(cmd))].append(tuple(cmd))
    pairs = Counter()
    for seqs in by_key.values():
        seqs = sorted(set(seqs))
        # bucket by "sequence with one position blanked" to find one-token differences quickly
        holes = defaultdict(set)
        for s in seqs:
            for i in range(len(s)):
                holes[(s[:i], s[i + 1:])].add(s[i])
        for toks in holes.values():
            toks = sorted(toks)
            for i in range(len(toks)):
                for j in range(i + 1, len(toks)):
                    pairs[(toks[i], toks[j])] += 1
    return pairs


def substitute_table(pairs, min_count):
    table = defaultdict(set)
    for (a, b), n in pairs.items():
        if n >= min_count:
            table[a].add(b)
            table[b].add(a)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--model", required=True, help="MiniT5 .pt (its codec defines the tokens)")
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    model, codec = load_model("mini", args.model, "cpu")
    seeds, golden, _ = load_domain(args.domain)
    train, _ = split_golden(golden, args.test_frac, args.split_seed)
    pairs = mine_substitutions(codec, seeds + train)
    table = substitute_table(pairs, args.min_count)
    inv = {c: t for t, c in codec.vocab.items()}
    piece = lambda i: codec.tok.convert_ids_to_tokens(inv[i]) if i in inv else f"<{i}>"
    print(f"{args.domain}: {sum(1 for n in pairs.values() if n >= args.min_count)} substitution pairs "
          f"(count >= {args.min_count}) over {len(table)} tokens")
    for (a, b), n in pairs.most_common(25):
        print(f"  {n:4d}  {piece(a)!r:>14} <-> {piece(b)!r}")
    out = Path(args.out or f"runs/e3/substitutions_{args.domain}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"domain": args.domain, "model": args.model, "min_count": args.min_count,
                   "pairs": [[a, b, n, piece(a), piece(b)] for (a, b), n in pairs.most_common()],
                   "table": {str(a): sorted(bs) for a, bs in table.items()}}, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
