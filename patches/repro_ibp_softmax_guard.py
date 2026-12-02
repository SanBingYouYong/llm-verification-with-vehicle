"""auto_LiRPA's softmax IBP (softmax="lse", June 2026) is UNSOUND when exponentials fall below its 1e-12 guard.

interval_propagate computes upper_k = e^{u_k-m} / (sum_j e^{l_j-m} - e^{l_k-m} + e^{u_k-m} + 1e-12), m = max(u).
With x0 in [-32, 0] and x1 = -30, softmax(x)_1 at the corner x0 = -32 is 0.88, but the bound says <= 0.085.
(certltl.lirpa_patches computes sigmoid(u_k - lse_{j != k} l_j) instead: 0.88.)

    uv run python patches/repro_ibp_softmax_guard.py [--patched]
"""
import sys
import torch
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

if "--patched" in sys.argv:
    import certltl.lirpa_patches  # noqa: F401

class Softmax(torch.nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=-1)

xL, xU = torch.tensor([[-32.0, -30.0]]), torch.tensor([[0.0, -30.0]])
x0 = (xL + xU) / 2
bm = BoundedModule(Softmax(), (x0,), bound_opts={"softmax": "lse"}, verbose=False)
lb, ub = bm.compute_bounds(x=(BoundedTensor(x0, PerturbationLpNorm(norm=float("inf"), x_L=xL, x_U=xU)),), method="IBP")
corner = torch.softmax(torch.tensor([[-32.0, -30.0]]), -1)
print(f"IBP upper bound on softmax_1: {ub[0, 1].item():.4f}; value at the corner x = (-32, -30): {corner[0, 1].item():.4f}")
print("UNSOUND" if corner[0, 1] > ub[0, 1] + 1e-6 else "sound")
