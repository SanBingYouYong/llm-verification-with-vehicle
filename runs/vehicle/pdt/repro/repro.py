"""Minimal reproductions of Vehicle 0.30 PyTorch-loss issues met in PDT (run from the repository root):
    CUDA_VISIBLE_DEVICES=1 uv run python runs/vehicle/pdt/repro/repro.py
"""
import torch, vehicle_lang as vcl
from vehicle_lang.loss import pytorch as lp
from vehicle_lang.loss.pytorch import DefaultPyTorchSampler, PyTorchSampler
spec_path = "runs/vehicle/pdt/repro/tiny.vcl"

class Fixed(PyTorchSampler):  # evaluate the lambda at the box centre only
    def _get_loss_and_input(self, dims, lo, hi, lam):
        x = (lo + hi) / 2
        return torch.as_tensor(lam(x)).reshape(1), x[None]

# 1. Device: constants (ConstTensor -> torch.full) and the default sampler's torch.rand are created on the
#    CPU, so a spec with CUDA datasets/network fails.
lo, hi = torch.zeros(3, device="cuda"), torch.ones(3, device="cuda")
for name, samplers in [("default sampler", None), ("custom sampler", {"x": Fixed()})]:
    spec = lp.load_specification(spec_path, logic=vcl.VehicleDifferentiableLogic(), samplers=samplers)
    try:
        spec["positive"](n=3, f=lambda x: x + 1.0, lower=lo, upper=hi)
        print(f"1. {name}: no error")
    except RuntimeError as e:
        print(f"1. {name}: RuntimeError: {str(e).splitlines()[0]}")
    with torch.device("cuda"):  # workaround
        print(f"   with torch.device('cuda'): loss = {spec['positive'](n=3, f=lambda x: x + 1.0, lower=lo, upper=hi).item():.4f}")

# 2. DL2: forall is compiled as 1 / min_samples(1 / L) (negation = reciprocal). Analytically the gradient is
#    that of L, but numerically it overflows once L > ~1e19: d(1/y)/dy = -1/y^2 with y = 1/L < 1e-19
#    -> inf/NaN gradients (seen when training a vanilla model with the interval sampler: L ~ 1e22).
w = torch.tensor(2.0, requires_grad=True)
spec = lp.load_specification(spec_path, logic=vcl.DL2DifferentiableLogic(), samplers={"x": Fixed()})
loss = spec["positive"](n=3, f=lambda x: w * x + 1.0, lower=torch.zeros(3), upper=torch.ones(3))
loss.backward()
print(f"2. DL2, property satisfied: loss {loss.item()}, d loss / d w = {w.grad.item()}")
w.grad = None
loss = spec["positive"](n=3, f=lambda x: w * x - 1.5, lower=torch.zeros(3), upper=torch.ones(3))
loss.backward()
print(f"   DL2, property violated:  loss {loss.item():.4f}, d loss / d w = {w.grad.item():.4f}")
#    ... and for a large violation (L > ~1e19) the gradient overflows: d(1/y)/dy = -1/y^2 with y = 1/L
w.grad = None
loss = spec["positive"](n=3, f=lambda x: w * x - 1e20, lower=torch.zeros(3), upper=torch.ones(3))
loss.backward()
print(f"   DL2, violation 1e20:     loss {loss.item():.4g}, d loss / d w = {w.grad.item()}")
