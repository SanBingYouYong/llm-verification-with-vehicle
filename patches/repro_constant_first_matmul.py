"""Reproducer: auto_LiRPA (June 2026) CROWN bounds on softmax(q @ k^T) with q a constant and softmax="lse"
are unsound (they exclude the true value even at eps=1e-6). Computing the scores as (k @ q^T)^T fixes it.
Run: uv run python patches/repro_constant_first_matmul.py
Expected: swap=False lse error ~1.09 (> 0 means the bound excludes the true softmax); every other line <= 0."""
import torch, torch.nn as nn
import certltl.lirpa_patches  # noqa
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
torch.manual_seed(0)
class Net(nn.Module):
    def __init__(s, swap, H=4, lq=5, d=16):
        super().__init__(); s.swap, s.H, s.dk = swap, H, d // H
        s.register_buffer("y", torch.randn(1, lq, d) * 3)
        s.q = nn.Linear(d, d, bias=False); s.k = nn.Linear(d, d, bias=False)
    def forward(s, x):
        B, L, d = x.shape; lq = s.y.shape[1]
        q = s.q(s.y).reshape(1, lq, s.H, s.dk).transpose(1, 2)
        k = s.k(x).reshape(B, L, s.H, s.dk).transpose(1, 2)
        sc = (k @ q.transpose(2, 3)).transpose(2, 3) if s.swap else q @ k.transpose(2, 3)
        return torch.softmax(sc, -1)
x = torch.randn(1, 12, 16)
for swap in [False, True]:
    net = Net(swap).eval(); ref = net(x)
    for opt in ["complex", "lse"]:
        bm = BoundedModule(net, (x,), verbose=False, bound_opts={"softmax": opt, "exp": "no-max-input", "fixed_reducemax_index": True})
        with torch.no_grad():
            lb, ub = bm.compute_bounds(x=(BoundedTensor(x, PerturbationLpNorm(norm=float("inf"), eps=1e-6)),), method="CROWN")
        print(f"swap={swap} {opt}: max error of bounds vs true softmax {max((lb - ref).max().item(), (ref - ub).max().item()):.3g}")
