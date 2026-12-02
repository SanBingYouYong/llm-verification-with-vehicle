"""Accuracy, IBP-certified and PGD-robust test rates of any MiniT5 checkpoint (same code as train_pdt.py).
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/pdt_eval.py MODEL.pt OUT.json"""
import sys
from pdt_common import evaluate, load_mini, setup
from train_pdt import pgd_robust_rate
from certltl.common import write_json

train, test, codec, trie, classes, _ = setup()
model, blob = load_mini(sys.argv[1], "cuda")
assert blob["vocab"] == codec.vocab
acc, cert = evaluate(model, codec, trie, classes, test, "cuda")
pgd = pgd_robust_rate(model, codec, trie, classes, test, "cuda")
print(f"{sys.argv[1]}: accuracy {acc:.4f} IBP-cert {cert:.4f} PGD-robust {pgd:.4f}")
write_json(sys.argv[2], {"model": sys.argv[1], "accuracy_constrained": acc, "ibp_certified_test": cert, "pgd_robust_test": pgd})
