"""Fine-tune a T5 model to translate English commands into canonical LTL formulas.

By default trains on a domain's train_seed.jsonl and evaluates exact-match accuracy on
all of golden.jsonl. With --split, golden.jsonl is split into train/test by sentence;
the seeds plus --golden-frac of the golden train split are used for training and the
test split for evaluation. Our T5-small models were trained with (scripts/e1_train.sh)

    uv run python -m certltl.train_t5 --domain clean-up --split --golden-frac 1.0 \
        --steps 2000 --batch-size 32 --save-model --out-dir runs/t5 --run-name t5_clean-up_f1.0
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from certltl.data import DOMAINS, load_domain, normalize_formula, split_golden

PREFIX = "translate English to LTL: "


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_collate(tokenizer, max_len):
    def collate(batch):
        enc = tokenizer(
            [PREFIX + ex["natural"] for ex in batch],
            max_length=max_len, truncation=True, padding=True, return_tensors="pt",
        )
        labels = tokenizer(
            [ex["canonical"] for ex in batch],
            max_length=max_len, truncation=True, padding=True, return_tensors="pt",
        ).input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    return collate


@torch.no_grad()
def predict(model, tokenizer, sentences, device, batch_size, max_len, num_beams):
    model.eval()
    preds = []
    for i in range(0, len(sentences), batch_size):
        enc = tokenizer(
            [PREFIX + s for s in sentences[i : i + batch_size]],
            max_length=max_len, truncation=True, padding=True, return_tensors="pt",
        ).to(device)
        out = model.generate(**enc, max_new_tokens=max_len, num_beams=num_beams)
        preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return preds


def evaluate(preds, golden, canonical):
    norm_canonical = {normalize_formula(k): v["raw"] for k, v in canonical.items()}
    rows, correct, valid = [], 0, 0
    for pred, ex in zip(preds, golden):
        norm_pred = normalize_formula(pred)
        is_correct = norm_pred == normalize_formula(ex["canonical"])
        is_valid = norm_pred in norm_canonical
        correct += is_correct
        valid += is_valid
        rows.append({
            "natural": ex["natural"],
            "gold": ex["canonical"],
            "pred": pred,
            "gold_raw": ex["raw_ltl"],
            "pred_raw": norm_canonical.get(norm_pred),
            "correct": is_correct,
        })
    n = len(golden)
    return {"accuracy": correct / n, "valid_rate": valid / n, "n": n}, rows


@torch.no_grad()
def mean_loss(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        total += model(**batch.to(device)).loss.item()
        n += 1
    model.train()
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--steps", type=int, help="train for a fixed number of steps (overrides --epochs)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", action="store_true", help="evaluate on a held-out split of golden.jsonl")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--golden-frac", type=float, default=1.0,
                   help="with --split, fraction of the golden train split added to the seeds")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100, help="steps between test-loss evaluations")
    p.add_argument("--eval-loss-examples", type=int, default=512)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--run-name")
    p.add_argument("--save-model", action="store_true", help="save the fine-tuned model to <run>/model")
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, golden, canonical = load_domain(args.domain)
    if args.split:
        golden_train, test = split_golden(golden, args.test_frac, args.split_seed)
        random.Random(args.split_seed).shuffle(golden_train)
        golden_train = golden_train[: round(len(golden_train) * args.golden_frac)]
        train = seeds + golden_train
    else:
        golden_train, test, train = [], golden, seeds
    print(f"{args.domain}: {len(seeds)} seeds + {len(golden_train)} golden = {len(train)} train, "
          f"{len(test)} test, {len(canonical)} canonical formulas, device={device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    collate = make_collate(tokenizer, args.max_len)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loss_loader = DataLoader(
        random.Random(args.seed).sample(test, min(len(test), args.eval_loss_examples)),
        batch_size=args.eval_batch_size, collate_fn=collate,
    )
    total_steps = args.steps or args.epochs * len(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)

    train_losses, test_losses = [], []
    start = time.time()
    step = 0
    model.train()
    while step < total_steps:
        for batch in loader:
            batch = batch.to(device)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            train_losses.append(loss.item())
            if step % args.eval_every == 0 or step == total_steps:
                test_losses.append((step, mean_loss(model, test_loss_loader, device)))
                recent = np.mean(train_losses[-args.eval_every:])
                print(f"step {step:5d}/{total_steps}  train loss {recent:.4f}  "
                      f"test loss {test_losses[-1][1]:.4f}")
            if step == total_steps:
                break
    train_time = time.time() - start
    print(f"training took {train_time:.1f}s ({total_steps / train_time:.1f} steps/s)")

    preds = predict(
        model, tokenizer, [ex["natural"] for ex in test], device,
        args.eval_batch_size, args.max_len, args.num_beams,
    )
    metrics, rows = evaluate(preds, test, canonical)
    print(f"test exact-match accuracy: {metrics['accuracy']:.4f}  "
          f"valid-formula rate: {metrics['valid_rate']:.4f}  (n={metrics['n']})")

    run_name = args.run_name or f"t5_{args.domain}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({
            **metrics, "n_train": len(train), "n_golden_train": len(golden_train),
            "steps": total_steps, "train_time_s": train_time, "n_params": n_params,
            "args": vars(args),
        }, f, indent=2)
    with open(out_dir / "losses.json", "w") as f:
        json.dump({"train": train_losses, "test": test_losses}, f)
    with open(out_dir / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    if args.save_model:
        model.save_pretrained(out_dir / "model")
        tokenizer.save_pretrained(out_dir / "model")
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
