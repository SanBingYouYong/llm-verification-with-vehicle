import json
import random
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets"
DOMAINS = ["clean-up", "drone-planning", "pick-and-place"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_domain(domain):
    """Return (train_seed, golden, canonical) for one domain."""
    root = DATASETS_DIR / domain
    train = load_jsonl(root / "train_seed.jsonl")
    golden = load_jsonl(root / "golden.jsonl")
    with open(root / "canonical.json") as f:
        canonical = json.load(f)
    return train, golden, canonical


def split_golden(golden, test_frac, seed):
    """Split golden examples into (train, test), grouped by sentence.

    Duplicate sentences (after lowercasing and stripping) land on the same
    side of the split so no test sentence is seen verbatim in training.
    """
    groups = {}
    for ex in golden:
        groups.setdefault(ex["natural"].strip().lower(), []).append(ex)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_test = round(len(keys) * test_frac)
    test = [ex for k in keys[:n_test] for ex in groups[k]]
    train = [ex for k in keys[n_test:] for ex in groups[k]]
    return train, test


def normalize_formula(s):
    # The T5 tokenizer drops repeated spaces and the space before commas,
    # so compare formulas with all whitespace removed.
    return "".join(s.split())
