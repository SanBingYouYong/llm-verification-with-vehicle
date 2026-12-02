"""Export one verification problem per sentence for the Vehicle specification vehicle/ltl_robust.vcl.

    uv run --with onnx --with onnxruntime python scripts/vehicle_export.py \
        runs/cert/clean-up_sem1.0_k0.25/problems.pt --out runs/vehicle/verify/sem [--region semantic] [--scale 1]

For problem k it writes to OUT/pk/:
  translator.onnx  the teacher-forced translator: encoder input embeddings [1, n, d] -> logits [1, T, V],
                   the decoder fed the gold prefix [PAD] + gold[:-1] (baked in as constants), causal mask
  lower.idx, upper.idx     [n, d] float64: the input box (synonym-box hull, or eps-box), scaled by --scale
                           around the sentence's own embeddings; zero width at fixed positions
  gold.idx                 [T] int32: the gold formula's token at each step
  competitor.idx           [T, V] uint8: 1 if the formula trie allows token j at step t (after the gold prefix)
                           and j != gold[t]; all-zero rows are forced steps
  meta.json                sentence, formula, shapes, max |onnx - torch| on the clean input and box corners

Teacher forcing: by induction over t, constrained greedy decoding returns gold for every x in the box iff (sufficient
condition) at every t, logits(x)[t, gold[t]] > logits(x)[t, j] for every competitor j. With the causal mask the
logits at position t depend on the decoder prefix up to t only, as in StepMargins (the mask is -1e4 as in decoding).
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from certltl.minit5 import MiniT5, MiniT5Config, StepMargins

PAD = 0


class TeacherForcedLogits(nn.Module):
    """Encoder input embeddings [1, n, d] -> logits [1, T, V] with the decoder fed `dec_ids` (constants)."""

    def __init__(self, model, n_enc, dec_ids):
        super().__init__()
        self.m = model
        dev = model.shared.weight.device
        self.register_buffer("enc_bias", model.encoder_bias(n_enc, dev).detach().clone())
        self.register_buffer("dec", model.target_embedding().weight[dec_ids].unsqueeze(0).detach().clone())
        self.register_buffer("dec_bias", model.decoder_bias(len(dec_ids), dev).detach().clone())

    def forward(self, x):
        enc = self.m.encode(x, self.enc_bias)
        y = self.dec
        for layer in self.m.decoder:
            y = layer(y, enc, self.dec_bias)
        y = self.m.dec_ln(y)
        if self.m.cfg.tie_embeddings:
            return torch.matmul(y * self.m.cfg.d_model ** -0.5, self.m.shared.weight.t())
        return self.m.lm_head(y)


def write_idx(path, array):
    """IDX file (LeCun's MNIST format), big-endian; dtype float64, int32 or uint8."""
    codes = {np.dtype(np.uint8): 0x08, np.dtype(np.int32): 0x0C, np.dtype(np.float64): 0x0E}
    a = np.ascontiguousarray(array)
    with open(path, "wb") as f:
        f.write(struct.pack(">BBBB", 0, 0, codes[a.dtype], a.ndim))
        f.write(struct.pack(">" + "I" * a.ndim, *a.shape))
        f.write(a.astype(a.dtype.newbyteorder(">")).tobytes())


def batchable_reshapes(path):
    """torch.onnx.export writes Reshape targets as Constant nodes with the traced batch size 1 ([1, n, H, dk]).
    alpha-beta-CROWN runs the network on a batch (PGD restarts, bounds), so make the batch dimension -1.
    (vnnlib-abcrown does this rewrite only for Reshape targets stored as initializers.)"""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(path))
    const = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}
    for node in model.graph.node:
        if node.op_type == "Reshape" and node.input[1] in const:
            attr = const[node.input[1]].attribute[0]
            shape = numpy_helper.to_array(attr.t).copy()
            if len(shape) >= 2 and shape[0] == 1 and -1 not in shape:
                shape[0] = -1
                attr.t.CopyFrom(numpy_helper.from_array(shape, attr.t.name))
    # onnx2pytorch's Add computes `out = input[0].clone(); out += input[1]`, which fails when input[0] does not
    # depend on the network input (shape [1, T, D], e.g. the decoder's constant residual stream) and input[1]
    # does (batch B > 1). Add commutes: put the input-dependent operand first.
    dependent = {i.name for i in model.graph.input}
    for node in model.graph.node:  # topological order
        if any(i in dependent for i in node.input):
            dependent.update(node.output)
        if node.op_type == "Add" and node.input[0] not in dependent and node.input[1] in dependent:
            node.input[0], node.input[1] = node.input[1], node.input[0]
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("problems")
    p.add_argument("--out", required=True)
    p.add_argument("--region", choices=["semantic", "eps"], default="semantic")
    p.add_argument("--scale", type=float, default=1.0,
                   help="semantic: scale the box offsets from the sentence's embeddings; eps: the eps")
    p.add_argument("--limit", type=int)
    p.add_argument("--only", help="comma-separated problem indices")
    args = p.parse_args()

    import onnxruntime as ort

    blob = torch.load(args.problems, map_location="cpu", weights_only=False)
    model = MiniT5(MiniT5Config(**blob["config"]))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    emb = model.shared.weight
    V = model.cfg.vocab_size if model.cfg.tie_embeddings else model.cfg.target_vocab_size
    probs = blob["problems"][: args.limit]
    classes = None
    if args.region == "semantic":
        from certltl.common import load_model
        from certltl.regions import class_ids
        _, codec = load_model("mini", blob["model_path"], "cpu")
        classes = class_ids(codec, blob["domain"])
    idx = range(len(probs)) if not args.only else [int(i) for i in args.only.split(",")]
    out_root = Path(args.out)
    summary = []
    for k in idx:
        prob = probs[k]
        if classes is not None and not any(t in classes for t in prob["cmd"]):
            continue
        d = out_root / f"p{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        ids = prob["prefix"] + prob["cmd"] + prob["suffix"]
        z0 = emb[ids].unsqueeze(0).clone()
        npre, nsuf = len(prob["prefix"]), len(prob["suffix"])
        e = emb[prob["cmd"]]
        if classes is not None:
            from certltl.regions import semantic_box
            lo, hi, _ = semantic_box(emb, prob["cmd"], classes)
            lo, hi = e + args.scale * (lo - e), e + args.scale * (hi - e)
        else:  # e1_bounds.unit_halfwidth: eps * ||e_token|| / sqrt(d) per coordinate
            w = (e.norm(dim=-1, keepdim=True) / math.sqrt(e.shape[-1])).expand_as(e)
            lo, hi = e - args.scale * w, e + args.scale * w
        lower = torch.cat([emb[prob["prefix"]], lo, emb[prob["suffix"]]])
        upper = torch.cat([emb[prob["prefix"]], hi, emb[prob["suffix"]]])
        assert (lower <= z0[0]).all() and (z0[0] <= upper).all()

        gold = prob["gold"]
        T = len(gold)
        dec_ids = [PAD] + gold[:-1]
        comp = np.zeros((T, V), dtype=np.uint8)
        for s in prob["steps"]:
            assert s["dec_prefix"] == dec_ids[: s["t"] + 1] and s["target"] == gold[s["t"]]
            comp[s["t"], s["competitors"]] = 1
        net = TeacherForcedLogits(model, len(ids), dec_ids).eval()

        # teacher forcing == StepMargins at every branching step (clean input)
        with torch.no_grad():
            logits = net(z0)[0]
            for s in prob["steps"]:
                if s["competitors"]:
                    sm = StepMargins(model, len(ids), s["dec_prefix"], s["target"], s["competitors"]).eval()
                    tf = logits[s["t"], s["target"]] - logits[s["t"], s["competitors"]]
                    assert torch.allclose(sm(z0)[0], tf, atol=1e-4), (k, s["t"])
            # the clean decoding is gold (so the clean point satisfies the property)
            assert all(logits[t, gold[t]] > logits[t, comp[t].nonzero()[0]].max()
                       for t in range(T) if comp[t].any())

        onnx_path = d / "translator.onnx"
        torch.onnx.export(net, (z0,), str(onnx_path), input_names=["embeddings"], output_names=["logits"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
        batchable_reshapes(onnx_path)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        gen = torch.Generator().manual_seed(k)
        pts = [z0] + [(lower + (upper - lower) * torch.rand(lower.shape, generator=gen)).unsqueeze(0)
                      for _ in range(4)]
        err = 0.0
        with torch.no_grad():
            for x in pts:
                (y,) = sess.run(None, {"embeddings": x.numpy().astype(np.float32)})
                err = max(err, float(np.abs(y - net(x).numpy()).max()))
        assert err < 1e-3, err

        write_idx(d / "lower.idx", lower.double().numpy())
        write_idx(d / "upper.idx", upper.double().numpy())
        write_idx(d / "gold.idx", np.array(gold, dtype=np.int32))
        write_idx(d / "competitor.idx", comp)
        meta = {"problem": k, "natural": prob["natural"], "canonical": prob["canonical"], "n_enc": len(ids),
                "d_model": model.cfg.d_model, "T": T, "V": V, "region": args.region, "scale": args.scale,
                "n_branching": int(comp.any(1).sum()), "n_competitor_pairs": int(comp.sum()),
                "box_width_max": float((upper - lower).max()), "onnx_vs_torch_max_abs": err,
                "model_path": blob["model_path"], "problems_pt": args.problems}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        summary.append(meta)
        print(f"p{k:02d}: n={len(ids)} T={T} branching={meta['n_branching']} pairs={meta['n_competitor_pairs']} "
              f"onnx err {err:.1e}  {prob['natural'][:60]}", flush=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
