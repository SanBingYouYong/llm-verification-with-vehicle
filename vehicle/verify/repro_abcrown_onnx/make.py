"""Two ONNX constructs from torch.onnx.export that break alpha-beta-CROWN behind vnnlib-abcrown.

reshape.onnx: y = relu(x.reshape(1, 2, 2) @ W).reshape(1, 4).sum. torch.onnx.export stores the Reshape target
  [1, 2, 2] as a Constant *node*; vnnlib-abcrown's make_reshapes_batchable only rewrites initializers, so
  alpha-beta-CROWN's batched PGD fails: "shape '[1, 2, 2]' is invalid for input of size 120".
add.onnx: y = c + x @ W with c a computed constant [1, 4] (c = relu(K) here): onnx2pytorch's Add does
  `out = input[0].clone(); out += input[1]` and fails on a batch: "output with shape [1, 4] doesn't match the
  broadcast shape [30, 4]".
Run with alpha-beta-CROWN's python (needs torch + onnx): python make.py
"""
import torch
from torch import nn


class R(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(torch.randn(2, 2))

    def forward(self, x):  # x [1, 4]
        return torch.relu(x.reshape(1, 2, 2) @ self.W).reshape(1, 4).sum(-1, keepdim=True)


class A(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(torch.randn(4, 4))
        self.register_buffer("K", torch.randn(1, 4))

    def forward(self, x):  # x [1, 4]
        c = torch.relu(self.K)  # depends on no input: shape [1, 4]
        return (c + x @ self.W).sum(-1, keepdim=True)


torch.manual_seed(0)
for name, m in [("reshape", R()), ("add", A())]:
    torch.onnx.export(m, (torch.zeros(1, 4),), f"{name}.onnx", input_names=["x"], output_names=["y"],
                      opset_version=17, dynamo=False)
