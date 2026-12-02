"""Interval bound propagation (IBP) through MiniT5, batched and differentiable, for certified training.

Intervals are carried as (center, radius). Everything is plain PyTorch, so the bounds can be trained
through. These bounds are only used for training; certificates are always recomputed independently
with auto_LiRPA's CROWN (scripts/e1_bounds.py), so this code is not part of the trusted base.
Supports the no-variance norm (linear) and RMS norm.
"""

import torch

from certltl.minit5 import Attention, DecoderLayer, EncoderLayer, MiniT5, NoVarNorm, RMSNorm


def lin(c, r, weight):
    """x @ weight.T for a bias-free nn.Linear weight."""
    return c @ weight.t(), r @ weight.abs().t()


def mul(ac, ar, bc, br):
    """Elementwise/broadcast product of two intervals (center-radius form, sound)."""
    return ac * bc, ac.abs() * br + ar * bc.abs() + ar * br


def matmul(ac, ar, bc, br):
    """a @ b for intervals."""
    return ac @ bc, ac.abs() @ br + ar @ bc.abs() + ar @ br


def norm(mod, c, r):
    if isinstance(mod, NoVarNorm):
        d = c.shape[-1]
        # exact interval of the linear map diag(w)(I - 11^T/d)
        rc = (1 - 2 / d) * r + r.sum(-1, keepdim=True) / d
        return (c - c.mean(-1, keepdim=True)) * mod.weight + mod.bias, rc * mod.weight.abs()
    assert isinstance(mod, RMSNorm)
    lo, hi = c - r, c + r
    sq_lo = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo * lo, hi * hi))
    sq_hi = torch.maximum(lo * lo, hi * hi)
    inv_hi = torch.rsqrt(sq_lo.mean(-1, keepdim=True) + mod.eps)  # 1/sqrt is decreasing
    inv_lo = torch.rsqrt(sq_hi.mean(-1, keepdim=True) + mod.eps)
    oc, orad = mul(c, r, (inv_lo + inv_hi) / 2, (inv_hi - inv_lo) / 2)
    return oc * mod.weight, orad * mod.weight.abs()


def softmax(c, r, dim=-1):
    """Interval softmax: lower_i = e^{l_i} / (e^{l_i} + sum_{j!=i} e^{u_j}), upper symmetric."""
    assert dim == -1
    lo, hi = c - r, c + r
    L = c.shape[-1]
    eye = torch.eye(L, dtype=torch.bool, device=c.device)

    # exact leave-one-out log-sum-exp: lse_{j != i}(x_j). (lse(x) + log(1 - softmax_i(x)) is not usable:
    # it must be clamped when one entry dominates, which makes the upper bound unsound.)
    def lse_others(x):
        return torch.logsumexp(x.unsqueeze(-2).expand(*x.shape, L).masked_fill(eye, float("-inf")), -1)
    low = torch.sigmoid(lo - lse_others(hi))
    high = torch.sigmoid(hi - lse_others(lo))
    return (low + high) / 2, (high - low) / 2


def attention(mod: Attention, xc, xr, kvc, kvr, bias):
    B, Lq, _ = xc.shape
    Lk = kvc.shape[1]
    split = lambda t, L: t.reshape(B, L, mod.h, mod.dk).transpose(1, 2)
    qc, qr = (split(t, Lq) for t in lin(xc, xr, mod.q.weight))
    kc, kr = (split(t, Lk) for t in lin(kvc, kvr, mod.k.weight))
    vc, vr = (split(t, Lk) for t in lin(kvc, kvr, mod.v.weight))
    sc, sr = matmul(qc, qr, kc.transpose(2, 3), kr.transpose(2, 3))
    if bias is not None:
        sc = sc + bias
    ac, ar = softmax(sc, sr)
    oc, orad = matmul(ac, ar, vc, vr)
    merge = lambda t: t.transpose(1, 2).reshape(B, Lq, mod.h * mod.dk)
    return lin(merge(oc), merge(orad), mod.o.weight)


def ffn(mod, c, r):
    hc, hr = lin(c, r, mod.wi.weight)
    lo, hi = torch.relu(hc - hr), torch.relu(hc + hr)
    return lin((lo + hi) / 2, (hi - lo) / 2, mod.wo.weight)


def encoder_layer(L: EncoderLayer, c, r, bias):
    hc, hr = norm(L.ln1, c, r)
    ac, ar = attention(L.attn, hc, hr, hc, hr, bias)
    c, r = c + ac, r + ar
    hc, hr = norm(L.ln2, c, r)
    fc, fr = ffn(L.ff, hc, hr)
    return c + fc, r + fr


def decoder_layer(L: DecoderLayer, yc, yr, ec, er, self_bias, cross_bias):
    hc, hr = norm(L.ln1, yc, yr)
    ac, ar = attention(L.self_attn, hc, hr, hc, hr, self_bias)
    yc, yr = yc + ac, yr + ar
    hc, hr = norm(L.ln2, yc, yr)
    ac, ar = attention(L.cross_attn, hc, hr, ec, er, cross_bias)
    yc, yr = yc + ac, yr + ar
    hc, hr = norm(L.ln3, yc, yr)
    fc, fr = ffn(L.ff, hc, hr)
    return yc + fc, yr + fr


def bounds(model: MiniT5, xc, xr, enc_bias, dec_ids, dec_bias, cross_bias):
    """Interval of the final decoder states [B, Ld, D] for encoder inputs in [xc - xr, xc + xr].
    enc_bias [B or 1, H, Le, Le] (relative positions + key padding), cross_bias [B, 1, 1, Le]."""
    c, r = xc, xr
    for L in model.encoder:
        c, r = encoder_layer(L, c, r, enc_bias)
    ec, er = norm(model.enc_ln, c, r)
    yc = model.target_embedding()(dec_ids)
    yr = torch.zeros_like(yc)
    for L in model.decoder:
        yc, yr = decoder_layer(L, yc, yr, ec, er, dec_bias, cross_bias)
    return norm(model.dec_ln, yc, yr)


def margin_lower(model: MiniT5, yc, yr, target, allowed):
    """Lower bounds on logit[target] - logit[j] for every j, [B, Ld, V]; exact interval of the linear
    readout given the state interval. `allowed` [B, Ld, V] bool masks the competitors that matter;
    entries that are not competitors (not allowed, or j = target) are +inf."""
    W = model.shared.weight if model.cfg.tie_embeddings else model.lm_head.weight
    scale = model.cfg.d_model ** -0.5 if model.cfg.tie_embeddings else 1.0
    Wt = W[target] * scale                                   # [B, Ld, D]
    diff_c = (yc * Wt).sum(-1, keepdim=True) - yc @ (W.t() * scale)          # [B, Ld, V]
    # radius of (W_t - W_j) . y  =  |W_t - W_j| . r  -- computed per j without materialising [B,Ld,V,D]
    diff_r = torch.einsum("bld,blvd->blv", yr, (Wt.unsqueeze(2) - W * scale).abs()) \
        if W.shape[0] * yc.shape[1] * yc.shape[0] <= 4_000_000 else None
    if diff_r is None:
        raise ValueError("vocabulary too large for the dense margin radius")
    lb = diff_c - diff_r
    # the gold-vs-gold entry is 0 by definition (computing it suffers cancellation when radii are huge)
    lb = lb.scatter(-1, target[..., None], float("inf"))
    return lb.masked_fill(~allowed, float("inf"))
