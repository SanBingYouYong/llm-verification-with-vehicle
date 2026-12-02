"""Numerical fixes for auto_LiRPA's LSE softmax relaxation (softmax="lse"), applied at import time.

auto_LiRPA (June 2026 release) implements the convex LSE bounds of Wei et al. (AISTATS 2023) in
BoundSoftmax._softmax_lse_lower / _softmax_lse_upper. On transformers with unscaled attention scores
(T5: |scores| up to ~50+, hundreds over wide boxes) float32 problems make the CROWN bound wrong (1, 2)
and the IBP bound wrong and loose (3):

1. Overflow -> NaN (upper bound). p_bar_k = e^{u_k} / (e^{u_k} + sum_{j != k} e^{l_j}) is computed
   after shifting by max(l); on wide boxes u_k - max(l) reaches ~90, e^90 = inf, inf / inf = NaN.

2. Cancellation -> UNSOUND bounds (lower bound). The chord of exp over [l, u] is computed as
   kappa = (e^u - e^l) / (u - l), beta = (u e^l - l e^u) / (u - l) whenever u - l > 1e-5. With |u| ~ 50 and
   u - l ~ 1e-5..1e-3 (e.g. intermediate CROWN bounds of a point, eps = 0) the numerators cancel to
   noise, the chord is wrong by O(1) relative, and the resulting "lower bound" on a softmax output can
   exceed its true value: at eps = 0 we saw a final margin bound of [20.55, 20.57] around a true value
   of 16.65. (The upper bound's a_k = (p_ log p^ - p^ log p_) / (log p^ - log p_) has the same form.)

3. Guard epsilon -> UNSOUND and very loose IBP. interval_propagate evaluates the exact interval softmax
   in exp space after shifting by m = max(u), with a 1e-12 guard in the denominators:
     lower_k = e^{l_k-m} / (sum_j e^{u_j-m} - e^{u_k-m} + e^{l_k-m} + 1e-12),
     upper_k = e^{u_k-m} / (sum_j e^{l_j-m} - e^{l_k-m} + e^{u_k-m} + 1e-12).
   Once the exponentials are below ~1e-12 the guard dominates. Upper bounds then come out far too SMALL:
   for x0 in [-32, 0], x1 = -30 it gives softmax_1 <= 0.085, but softmax_1 = 0.88 at x = (-32, -30)
   (patches/repro_ibp_softmax_guard.py). Lower bounds come out far too small (loose): a dominant weight with
   l = 411, u = 443 got lower 0.012 instead of 1.0. Both occur on T5 attention over wide boxes; random sampling
   (scripts/lirpa_soundness.py) did not catch the unsound case, since it needs extreme corners.

Fixes (same mathematics, stable arithmetic):
  * chord of exp:  kappa = e^{l + h(d)},  h(d) = log(expm1(d) / d),  d = u - l  (series for small d,
    d + log1p(-e^{-d}) - log d for large d); chord value at x0 = e^l + kappa (x0 - l).
  * probability bounds in log space: log p_k^lower = logsigmoid(l_k - lse_{j != k} u_j),
    log p_k^upper = logsigmoid(u_k - lse_{j != k} l_j) (exact leave-one-out log-sum-exp).
  * chord of e^s over [log p_, log p^]: c = p_ expm1(D) / D, a = p_ - c log p_, D = log p^ - log p_.
  * IBP (softmax="lse"): the same log-space probability bounds, sigmoid(l_k - lse_{j != k} u_j) and
    sigmoid(u_k - lse_{j != k} l_j), as certltl.ibp.softmax.

Import before building a BoundedModule:  import certltl.lirpa_patches  # noqa: F401
"""

import torch
from auto_LiRPA.operators import softmax as _sm


def _loo_lse(x):
    """lse_{j != k} x_j for every k along the last dim."""
    K = x.shape[-1]
    eye = torch.eye(K, dtype=torch.bool, device=x.device)
    return torch.logsumexp(x.unsqueeze(-2).expand(*x.shape, K).masked_fill(eye, float("-inf")), -1)


def _log_expm1_over(d):
    """log(expm1(d) / d) for d >= 0, stable for tiny and huge d (-> 0 as d -> 0)."""
    small = d < 1e-4
    mid = (~small) & (d < 20)
    ds = torch.where(small, d, torch.zeros_like(d))
    dm = torch.where(mid, d, torch.ones_like(d))
    dl = torch.where(small | mid, torch.full_like(d, 21.0), d)
    return torch.where(small, torch.log1p(ds / 2 + ds * ds / 6),
                       torch.where(mid, torch.log(torch.expm1(dm) / dm),
                                   dl + torch.log1p(-torch.exp(-dl)) - torch.log(dl)))


def _expm1_over(d):
    """expm1(d) / d for d >= 0 (1 at d = 0)."""
    return torch.exp(_log_expm1_over(d))


def _interval_propagate(self, *v):
    """As auto_LiRPA's BoundSoftmax.interval_propagate (exact interval softmax), in log space."""
    assert self.option != 'complex'
    assert self.perturbed
    h_L, h_U = v[0]
    axis = self.axis % h_L.dim()
    last = lambda t: t.movedim(axis, -1)
    lo, hi = last(h_L), last(h_U)
    lower = torch.sigmoid(lo - _loo_lse(hi))
    upper = torch.sigmoid(hi - _loo_lse(lo))
    return lower.movedim(-1, axis), upper.movedim(-1, axis)


def _softmax_lse_lower(self, lb_p, ub_p, x0_p):
    """As auto_LiRPA's BoundSoftmax._softmax_lse_lower (Eqs. 39-40), with a stable chord of exp."""
    max_u = ub_p.max(dim=-1, keepdim=True)[0]
    u_s, l_s, x0_s = ub_p - max_u, lb_p - max_u, x0_p - max_u
    diff = (u_s - l_s).clamp(min=0)
    kappa = torch.exp(l_s + _log_expm1_over(diff))          # chord slope of exp on [l, u]
    chord_x0 = torch.exp(l_s) + kappa * (x0_s - l_s)        # = kappa * x0 + beta, without cancellation
    se_x0 = chord_x0.sum(dim=-1, keepdim=True)
    L_x0 = torch.exp(x0_s) / se_x0
    V_k = L_x0 / se_x0
    J_L_comp = (L_x0, V_k, kappa)
    dot_kappa_x0 = (kappa * x0_p).sum(dim=-1, keepdim=True)
    b_L = L_x0 - (L_x0 * x0_p) + (V_k * dot_kappa_x0)
    return J_L_comp, b_L


def _softmax_lse_upper(self, lb_p, ub_p, x0_p, sm_x0, max_x0, sum_exp_x0, eps):
    """As auto_LiRPA's BoundSoftmax._softmax_lse_upper (Eqs. 46-47), in log space."""
    log_p_under = torch.nn.functional.logsigmoid(lb_p - _loo_lse(ub_p))
    log_p_bar = torch.nn.functional.logsigmoid(ub_p - _loo_lse(lb_p))
    D = (log_p_bar - log_p_under).clamp(min=0)
    p_under = torch.exp(log_p_under)
    c_k = p_under * _expm1_over(D)                           # chord slope of e^s on [log p_, log p^]
    a_k = p_under - c_k * log_p_under
    J_U_comp = (c_k, c_k, sm_x0)
    lse_x0 = max_x0 + torch.log(sum_exp_x0)
    U_x0 = a_k - c_k * (lse_x0 - x0_p)
    dot_sm_x0 = (sm_x0 * x0_p).sum(dim=-1, keepdim=True)
    b_U = U_x0 - (c_k * x0_p) + (c_k * dot_sm_x0)
    return J_U_comp, b_U


_sm.BoundSoftmax.interval_propagate = _interval_propagate
_sm.BoundSoftmax._softmax_lse_lower = _softmax_lse_lower
_sm.BoundSoftmax._softmax_lse_upper = _softmax_lse_upper
PATCHED = True
