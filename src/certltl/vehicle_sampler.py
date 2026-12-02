"""Certified training from a Vehicle specification: an *interval* sampler for Vehicle's PyTorch loss.

Vehicle (0.30) compiles `forall x . lower <= x <= upper => P x` to

    VehicleLoss:  -min( sampler(dims, lower, upper, lambda x: -loss(P x)) )
    DL2Loss:     1 / min( sampler(dims, lower, upper, lambda x: 1 / loss(P x)) )

and the default sampler returns search_lambda at PGD points (an under-approximation of the worst case).
`IntervalSampler` instead evaluates search_lambda once on the whole box: x is an `Interval` (a torch.Tensor
subclass carrying lower/upper bounds) and every torch op the compiled lambda applies to it is replaced, via
__torch_function__, by a sound interval rule. The sampler returns the interval's LOWER end; both negations
above are decreasing, so the compiled loss becomes a sound UPPER bound on the loss over the whole box.
Gradients flow through the bounds, so this is IBP certified training driven by the Vehicle spec.

Ops used by vehicle/ltl_train.vcl's compiled lambda (read from ~/.vehicle/generated_python/ltl_train.py)
and their rules (a = [al, ah], b = [bl, bh], constants are degenerate intervals):
    translator(x)        MarginNetwork: IBP through MiniT5 (certltl.ibp) + exact interval of the margin readout
    torch.sub(a, b)      [al - bh, ah - bl]
    torch.mul(a, b)      [min, max] of the four endpoint products (0 * inf := 0, sound for closed sets)
    torch.add(a, b)      [al + bl, ah + bh]
    torch.neg(a)         [-ah, -al]
    torch.max(a)         [max al, max ah]          (reduceMax; monotone in every argument)
    torch.maximum(a, b)  [max(al, bl), max(ah, bh)] (DL2's hinge max(0, .))
    torch.sum(a)         [sum al, sum ah]          (DL2's reduceAdd)
    torch.div(a, b)      a * [1/bh, 1/bl] if 0 is not inside b (1/0 := +inf at an endpoint, DL2's 1/x on x >= 0)
also supported: min, minimum, exp, log, stack, where (constant condition), indexing, permute, reshape.
Every other op raises: an unknown op must never be silently evaluated on the stub tensor.
"""

from __future__ import annotations

import torch

from certltl import ibp
from certltl.minit5 import MiniT5

try:  # Vehicle's sampler base class (optional: the interval arithmetic works without Vehicle)
    from vehicle_lang.loss.pytorch import PyTorchSampler
except ImportError:  # pragma: no cover
    PyTorchSampler = object


# --------------------------------------------------------------------------------------------------
# Interval tensors
# --------------------------------------------------------------------------------------------------

class Interval(torch.Tensor):
    """A box [lo, hi]. The tensor data itself is a detached copy of lo, used only for shape/dtype/device."""

    @staticmethod
    def __new__(cls, lo, hi):
        lo, hi = torch.as_tensor(lo), torch.as_tensor(hi)
        lo, hi = torch.broadcast_tensors(lo, hi)
        obj = torch.Tensor._make_subclass(cls, lo.detach(), False)
        obj.lo, obj.hi = lo, hi
        return obj

    def __repr__(self, *, tensor_contents=None):
        return f"Interval(shape={tuple(self.lo.shape)}, lo={self.lo.min().item():.4g}, hi={self.hi.max().item():.4g})"

    @property
    def centre(self):
        return (self.lo + self.hi) / 2

    @property
    def radius(self):
        return (self.hi - self.lo) / 2

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name in _PASSTHROUGH or func in (torch.Tensor.dim, torch.Tensor.size, torch.Tensor.numel):
            # shape/dtype/device queries: answer from the stub tensor
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)
        rule = _RULES.get(func)
        if rule is None:
            raise NotImplementedError(f"Interval: no sound rule for {name}")
        return rule(*args, **kwargs)


_PASSTHROUGH = {"__get__", "__len__", "__bool__", "__format__"}  # properties (shape, ndim, dtype, device, ...)


def lohi(a):
    if isinstance(a, Interval):
        return a.lo, a.hi
    t = torch.as_tensor(a)
    return t, t


def _mk(lo, hi):
    return Interval(lo, hi)


def _nan0(t):
    # 0 * inf: the product of a set containing 0 with an unbounded set; 0 is a sound value for that corner
    return torch.nan_to_num(t, nan=0.0, posinf=float("inf"), neginf=float("-inf"))


def r_add(a, b, *, alpha=1, out=None):
    assert out is None and alpha == 1
    (al, ah), (bl, bh) = lohi(a), lohi(b)
    return _mk(al + bl, ah + bh)


def r_sub(a, b, *, alpha=1, out=None):
    assert out is None and alpha == 1
    (al, ah), (bl, bh) = lohi(a), lohi(b)
    return _mk(al - bh, ah - bl)


def r_rsub(a, b):  # b - a (Tensor.__rsub__)
    return r_sub(b, a)


def r_neg(a):
    al, ah = lohi(a)
    return _mk(-ah, -al)


def r_mul(a, b, *, out=None):
    assert out is None
    (al, ah), (bl, bh) = lohi(a), lohi(b)
    p = [_nan0(al * bl), _nan0(al * bh), _nan0(ah * bl), _nan0(ah * bh)]
    return _mk(torch.minimum(torch.minimum(p[0], p[1]), torch.minimum(p[2], p[3])),
               torch.maximum(torch.maximum(p[0], p[1]), torch.maximum(p[2], p[3])))


def r_div(a, b, *, rounding_mode=None, out=None):
    assert out is None and rounding_mode is None
    bl, bh = lohi(b)
    if not bool(((bl >= 0) | (bh <= 0)).all()):
        raise NotImplementedError("Interval division by an interval containing 0 in its interior")
    # reciprocal is decreasing on each half-line; 1/(+0) = +inf, 1/(-0) = -inf
    pos = bl >= 0
    rl, rh = 1.0 / bh, 1.0 / bl  # on either half-line 1/b over [bl, bh] is [1/bh, 1/bl]
    # signed zeros: an endpoint at 0 means the reciprocal is unbounded away from the other endpoint
    rl = torch.where(~pos & (bh == 0), torch.full_like(rl, float("-inf")), rl)
    rh = torch.where(pos & (bl == 0), torch.full_like(rh, float("inf")), rh)
    return r_mul(a, _mk(rl, rh))


def r_rdiv(a, b):  # b / a (Tensor.__rtruediv__)
    return r_div(b, a)


def r_maximum(a, b, *, out=None):
    assert out is None
    (al, ah), (bl, bh) = lohi(a), lohi(b)
    return _mk(torch.maximum(al, bl), torch.maximum(ah, bh))


def r_minimum(a, b, *, out=None):
    assert out is None
    (al, ah), (bl, bh) = lohi(a), lohi(b)
    return _mk(torch.minimum(al, bl), torch.minimum(ah, bh))


def _reduce(op):
    def rule(a, *args, **kwargs):
        if args or kwargs:  # torch.max(a, b) is maximum; reductions along a dim return (values, indices)
            if len(args) == 1 and not kwargs and not isinstance(args[0], int):
                return (r_maximum if op is torch.max else r_minimum)(a, args[0])
            raise NotImplementedError(f"Interval: {op.__name__} with arguments {args} {kwargs}")
        al, ah = lohi(a)
        return _mk(op(al), op(ah))
    return rule


def r_sum(a, *args, **kwargs):
    al, ah = lohi(a)
    return _mk(torch.sum(al, *args, **kwargs), torch.sum(ah, *args, **kwargs))


def _monotone(op):
    def rule(a, *, out=None):
        assert out is None
        al, ah = lohi(a)
        return _mk(op(al), op(ah))
    return rule


def r_as_tensor(a, *args, **kwargs):
    return a


def r_stack(xs, dim=0, *, out=None):
    assert out is None
    los, his = zip(*(lohi(x) for x in xs))
    return _mk(torch.stack(los, dim), torch.stack(his, dim))


def r_where(cond, *args, **kwargs):
    if isinstance(cond, Interval):
        raise NotImplementedError("Interval: where with an interval-valued condition")
    x = kwargs.pop("input", args[0] if args else None)
    y = kwargs.pop("other", args[1] if len(args) > 1 else None)
    (xl, xh), (yl, yh) = lohi(x), lohi(y)
    return _mk(torch.where(cond, xl, yl), torch.where(cond, xh, yh))


def r_getitem(a, idx):
    if isinstance(idx, Interval):
        raise NotImplementedError("Interval: indexing with an interval")
    al, ah = lohi(a)
    return _mk(al[idx], ah[idx])


def _shape_op(name):
    def rule(a, *args, **kwargs):
        al, ah = lohi(a)
        return _mk(getattr(al, name)(*args, **kwargs), getattr(ah, name)(*args, **kwargs))
    return rule


def _unsupported(name):
    def rule(*args, **kwargs):
        raise NotImplementedError(f"Interval: {name} is not supported (no sound rule)")
    return rule


_RULES = {
    torch.add: r_add, torch.Tensor.add: r_add, torch.Tensor.__add__: r_add, torch.Tensor.__radd__: r_add,
    torch.sub: r_sub, torch.Tensor.sub: r_sub, torch.Tensor.__sub__: r_sub, torch.Tensor.__rsub__: r_rsub,
    torch.neg: r_neg, torch.Tensor.neg: r_neg, torch.Tensor.__neg__: r_neg,
    torch.mul: r_mul, torch.Tensor.mul: r_mul, torch.Tensor.__mul__: r_mul, torch.Tensor.__rmul__: r_mul,
    torch.div: r_div, torch.Tensor.div: r_div, torch.Tensor.__truediv__: r_div,
    torch.Tensor.__rtruediv__: r_rdiv,
    torch.maximum: r_maximum, torch.minimum: r_minimum,
    torch.max: _reduce(torch.max), torch.min: _reduce(torch.min),
    torch.Tensor.max: _reduce(torch.max), torch.Tensor.min: _reduce(torch.min),
    torch.sum: r_sum, torch.Tensor.sum: r_sum,
    torch.exp: _monotone(torch.exp), torch.log: _monotone(torch.log),
    torch.as_tensor: r_as_tensor,
    torch.stack: r_stack, torch.where: r_where,
    torch.Tensor.__getitem__: r_getitem,
    torch.Tensor.permute: _shape_op("permute"), torch.Tensor.reshape: _shape_op("reshape"),
    torch.reshape: _shape_op("reshape"), torch.Tensor.squeeze: _shape_op("squeeze"),
    # pow (sign-dependent), prod (sign-dependent) and comparisons are deliberately absent -> raise
}


# --------------------------------------------------------------------------------------------------
# The network: teacher-forced MiniT5 with the margin readout folded in
# --------------------------------------------------------------------------------------------------

def margin_interval(model: MiniT5, yc, yr, target):
    """Interval of logit[target] - logit[j] for every j ([B, Ld, V]) given the decoder state interval
    yc +- yr: the exact interval of the linear readout (W_t - W_j) . y (as ibp.margin_lower, both ends)."""
    W = model.shared.weight if model.cfg.tie_embeddings else model.lm_head.weight
    scale = model.cfg.d_model ** -0.5 if model.cfg.tie_embeddings else 1.0
    Wt = W[target] * scale
    diff_c = (yc * Wt).sum(-1, keepdim=True) - yc @ (W.t() * scale)
    diff_r = torch.einsum("bld,blvd->blv", yr, (Wt.unsqueeze(2) - W * scale).abs())
    # the gold-vs-gold margin is exactly 0
    gold = torch.zeros_like(diff_c, dtype=torch.bool).scatter(-1, target[..., None], True)
    diff_c = diff_c.masked_fill(gold, 0.0)
    diff_r = diff_r.masked_fill(gold, 0.0)
    return diff_c - diff_r, diff_c + diff_r


class MarginNetwork:
    """Vehicle's `translator`: encoder input embeddings [B, Le, D] -> margins [B, Ld, V] with
    margins[b, t, j] = logit[t, gold_t] - logit[t, j], teacher-forced on the gold prefix of sentence b.
    Built per batch (it closes over the batch's padding, decoder prefixes and gold tokens).
    Called on an `Interval`, it propagates the box with certltl.ibp and returns an `Interval`."""

    def __init__(self, model: MiniT5, ids, dec, lab):
        self.model, self.ids, self.dec = model, ids, dec
        self.target = lab.clamp(min=0)
        Le, Ld = ids.shape[1], dec.shape[1]
        self.pad = (ids == 0)[:, None, None, :] * -1e9
        self.enc_bias = model.encoder_bias(Le, ids.device) + self.pad
        self.dec_bias = model.decoder_bias(Ld, ids.device, mask_value=-1e9)
        self.calls = 0

    def logits(self, x):
        m = self.model
        enc = m.encode(x, self.enc_bias)
        y = m.target_embedding()(self.dec)
        for layer in m.decoder:
            h = layer.ln1(y)
            y = y + layer.self_attn(h, h, self.dec_bias)
            y = y + layer.cross_attn(layer.ln2(y), enc, self.pad)
            y = y + layer.ff(layer.ln3(y))
        y = m.dec_ln(y)
        return torch.matmul(y * (m.cfg.d_model ** -0.5), m.shared.weight.t())

    def __call__(self, x):
        self.calls += 1
        if isinstance(x, Interval):
            lo, hi = x.lo, x.hi
            xc, xr = (lo + hi) / 2, (hi - lo) / 2
            yc, yr = ibp.bounds(self.model, xc, xr, self.enc_bias, self.dec, self.dec_bias, self.pad)
            return Interval(*margin_interval(self.model, yc, yr, self.target))
        logits = self.logits(x)
        return logits.gather(-1, self.target[..., None]) - logits


# --------------------------------------------------------------------------------------------------
# The sampler
# --------------------------------------------------------------------------------------------------

class IntervalSampler(PyTorchSampler):
    """Returns a sound LOWER bound on search_lambda over the whole box [lower, upper] (one evaluation,
    differentiable), instead of its value at attack points. With Vehicle's compilation of forall
    (see the module docstring) the resulting loss is an upper bound on the loss over the box."""

    def __init__(self):
        self.last = None  # last interval of search_lambda, for inspection

    def _get_loss_and_input(self, dims, lower_bound, upper_bound, search_lambda):
        out = search_lambda(Interval(lower_bound, upper_bound))
        self.last = out
        lo = out.lo if isinstance(out, Interval) else torch.as_tensor(out)
        return lo.reshape(1), ((lower_bound + upper_bound) / 2)[None]


class PointSampler(PyTorchSampler):
    """Evaluates search_lambda at given points (for soundness checks): points [S, *dims]."""

    def __init__(self, points):
        self.points = points

    def _get_loss_and_input(self, dims, lower_bound, upper_bound, search_lambda):
        return torch.stack([torch.as_tensor(search_lambda(p)) for p in self.points]), self.points
