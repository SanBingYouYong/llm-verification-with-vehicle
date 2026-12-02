"""Property-driven training (Vehicle) of a tiny MiniT5 on clean-up synonym boxes.

Loss = CE(clean) + k * lam * L_vehicle / norm, where L_vehicle is the loss compiled by Vehicle from
vehicle/ltl_train.vcl (property synonymRobust) with
    --sampler default : Vehicle's DefaultPyTorchSampler (PGD inside the box; empirical, part 1)
    --sampler interval: certltl.vehicle_sampler.IntervalSampler (sound IBP upper bound; part 2)
and norm = 1 for --logic vehicle (L = -min masked margin over the batch), batch size for --logic dl2
(L = sum of hinges over the batch). Box scale and k ramp up as in train_cert (Gowal et al. 2018).

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_pdt.py --sampler interval --logic vehicle --lam 1
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import vehicle_lang as vcl
from vehicle_lang.loss import pytorch as lp
from vehicle_lang.loss.pytorch import DefaultPyTorchSampler

from pdt_common import VEHICLE_SPEC, Batcher, evaluate, region, setup, vehicle_datasets
from certltl.common import PAD, write_json
from certltl.minit5 import MiniT5, MiniT5Config
from certltl.vehicle_sampler import IntervalSampler, MarginNetwork

LOGICS = {"vehicle": vcl.VehicleDifferentiableLogic(), "dl2": vcl.DL2DifferentiableLogic()}


def vehicle_loss(spec, model, ids, cmd_mask, dec, lab, allowed, classes, scale, delta, device):
    data = vehicle_datasets(model, ids, cmd_mask, lab, allowed, classes, scale, detach=spec["_detach_box"] == "classes")
    lower, upper = data.pop("lower"), data.pop("upper")
    if not torch.is_grad_enabled() or spec["_detach_box"] == "all":
        lower, upper = lower.detach(), upper.detach()
    net = MarginNetwork(model, ids, dec, lab)
    n, le, d = lower.shape
    with torch.device(device):  # Vehicle builds its constants with torch.full/torch.tensor: put them on the GPU
        loss = spec["synonymRobust"](translator=net, lower=lower, upper=upper, delta=torch.tensor(delta),
                                     n=n, le=le, d=d, ld=lab.shape[1], v=allowed.shape[2], **data)
    return loss


@torch.no_grad()
def pgd_robust_rate(model, codec, trie, classes, test, device, restarts=5, steps=20):
    """Empirical robustness on the synonym box: fraction of test sentences for which PGD (per sentence,
    restarts x steps, sign steps of box/steps*2) finds no input where a teacher-forced competitor wins."""
    model.eval()
    tb = Batcher(test, codec, trie, classes, device)
    ok = []
    for i in range(0, len(test), 64):
        ids, cmd_mask, dec, lab, allowed = tb.make(range(i, min(i + 64, len(test))), codec.size)
        data = vehicle_datasets(model, ids, cmd_mask, lab, allowed, classes)
        comp = data["competitor"].bool()
        lo, hi = data["lower"], data["upper"]
        net = MarginNetwork(model, ids, dec, lab)

        def sent_margin(x):
            return net(x).masked_fill(~comp, float("inf")).flatten(1).min(-1).values  # [B]

        worst = sent_margin((lo + hi) / 2)
        for _ in range(restarts):
            x = lo + torch.rand_like(lo) * (hi - lo)
            for _ in range(steps):
                with torch.enable_grad():
                    xv = x.detach().requires_grad_(True)
                    g, = torch.autograd.grad(sent_margin(xv).clamp(max=1e4).sum(), xv)
                x = torch.minimum(torch.maximum(x - (hi - lo) / steps * 2 * g.sign(), lo), hi)
                worst = torch.minimum(worst, sent_margin(x))
        ok += (worst > 0).tolist()
    return float(np.mean(ok))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sampler", choices=["default", "interval"], required=True)
    p.add_argument("--logic", choices=list(LOGICS), default="vehicle")
    p.add_argument("--lam", type=float, default=1.0, help="final weight of the Vehicle loss")
    p.add_argument("--delta", type=float, default=1.0, help="required margin in the spec (parameter delta)")
    p.add_argument("--sem-scale", type=float, default=1.0)
    p.add_argument("--ramp", type=float, default=0.5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--init", help="start from this MiniT5 checkpoint (e.g. the vanilla model)")
    p.add_argument("--subset", type=int, help="train on the first N training examples only")
    p.add_argument("--num-samples", type=int, default=10, help="default sampler: random restarts")
    p.add_argument("--num-steps", type=int, default=5, help="default sampler: FGSM/PGD steps")
    p.add_argument("--chunk", type=int, default=0,
                   help="call the compiled loss on sub-batches of this size and average (VehicleLoss: max per "
                        "sub-batch; 1 = per-sentence forall, as `foreach i . forall x`); 0 = whole batch")
    p.add_argument("--detach-box", nargs="?", const="all", default=None, choices=["all", "classes"],
                   help="all: no gradient through the box bounds (the whole embedding table) in the Vehicle loss; "
                        "classes: as train_cert --detach-box, only the synonym-class embeddings spanning the box")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pgd-eval", action="store_true")
    p.add_argument("--out-dir", default="runs/vehicle/pdt")
    p.add_argument("--run-name", required=True)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    train, test, codec, trie, classes, _ = setup()
    if args.subset:
        train = random.Random(args.seed).sample(train, args.subset)
    if args.init:
        model, blob = MiniT5.load(args.init)
        assert blob["vocab"] == codec.vocab
        model = model.to(device)
    else:
        cfg = MiniT5Config(vocab_size=codec.size, d_model=args.d_model, d_kv=args.d_model // args.heads,
                           d_ff=args.d_ff, num_heads=args.heads, num_layers=args.layers,
                           num_decoder_layers=args.layers, norm="novar")
        model = MiniT5(cfg).to(device)
        with torch.no_grad():
            model.shared.weight.normal_(0, 1.0)
    sampler = IntervalSampler() if args.sampler == "interval" else \
        DefaultPyTorchSampler(num_samples=args.num_samples, num_steps=args.num_steps)
    spec = lp.load_specification(str(VEHICLE_SPEC), logic=LOGICS[args.logic], samplers={"x": sampler})
    spec["_detach_box"] = args.detach_box
    norm = 1.0 if args.logic == "vehicle" else float(args.batch_size)
    print(f"{len(train)} train, {len(test)} test, vocab {codec.size}; sampler {args.sampler}, logic {args.logic}, "
          f"lam {args.lam}, delta {args.delta}, init {args.init}", flush=True)

    batcher = Batcher(train, codec, trie, classes, device)
    gen = batcher.batches(min(args.batch_size, len(train)), random.Random(args.seed), codec.size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    warm, ramp = int(args.warmup * args.steps), max(1, int(args.ramp * args.steps))
    log, start, nan_steps = [], time.time(), 0
    model.train()
    for step in range(1, args.steps + 1):
        ids, cmd_mask, dec, lab, allowed = next(gen)
        logits = model(ids, dec, ids != PAD)
        clean = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100)
        frac = 1.0 if args.ramp == 0 else min(1.0, max(0.0, (step - warm) / ramp))
        loss, vl = clean, torch.tensor(0.0)
        if frac > 0:
            if args.chunk:
                parts = [vehicle_loss(spec, model, ids[i:i + args.chunk], cmd_mask[i:i + args.chunk],
                                      dec[i:i + args.chunk], lab[i:i + args.chunk], allowed[i:i + args.chunk],
                                      classes, frac * args.sem_scale, args.delta, device)
                         for i in range(0, ids.shape[0], args.chunk)]
                vl = torch.stack(parts).mean() if args.logic == "vehicle" else torch.stack(parts).sum() / norm
            else:
                vl = vehicle_loss(spec, model, ids, cmd_mask, dec, lab, allowed, classes, frac * args.sem_scale,
                                  args.delta, device) / norm
            loss = clean + frac * args.lam * vl
        opt.zero_grad()
        loss.backward()
        # DL2's forall is compiled as 1/min(1/L): its gradient is NaN when L = 0 (property satisfied) and
        # overflows for L > ~1e19. Count and zero such gradients (documented in NOTES.md).
        bad = False
        for prm in model.parameters():
            if prm.grad is not None and not torch.isfinite(prm.grad).all():
                bad = True
                prm.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        nan_steps += bad
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            rec = {"step": step, "clean": clean.item(), "vehicle": vl.item(), "loss": loss.item(), "frac": frac,
                   "nan_grad_steps": nan_steps, "time": time.time() - start}
            log.append(rec)
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
    train_time = time.time() - start

    acc, ibp_cert = evaluate(model, codec, trie, classes, test, device, args.sem_scale)
    pgd = None if args.no_pgd_eval else pgd_robust_rate(model, codec, trie, classes, test, device)
    print(f"constrained-greedy test accuracy {acc:.4f}; IBP-certified (teacher-forced) {ibp_cert:.4f}; "
          f"PGD-robust {pgd}; {train_time:.0f}s; steps with non-finite grads {nan_steps}", flush=True)
    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.pt", extra={"vocab": codec.vocab, "tokenizer": "google-t5/t5-small"})
    write_json(out / "metrics.json", {"accuracy_constrained": acc, "ibp_certified_test": ibp_cert,
                                      "pgd_robust_test": pgd, "n_test": len(test), "train_time_s": train_time,
                                      "nan_grad_steps": nan_steps, "log": log, "args": vars(args)})
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
