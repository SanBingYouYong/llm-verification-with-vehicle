# Toolchain issues found and fixed

Everything we hit in auto_LiRPA, α,β-CROWN / vnnlib-abcrown / onnx2pytorch and Vehicle 0.30 while verifying and
training MiniT5. None of the shared tools were edited: fixes are applied at runtime or in our own export code.
Details: `runs/vehicle/verify/` (Vehicle and α,β-CROWN logs), `runs/e6/`
(soundness checks), and the docstring of `src/certltl/lirpa_patches.py`.

| # | tool | symptom | sound? | how found | fix | reproducer |
|---|---|---|---|---|---|---|
| 1 | auto_LiRPA, CROWN + `softmax="lse"` | NaN upper bounds on wide boxes (e^90 = inf, inf/inf) | fails loudly | NaN in E5b runs | log-space probability bounds (`lirpa_patches`) | `patches/auto_lirpa_lse_softmax.patch` |
| 2 | auto_LiRPA, CROWN + `softmax="lse"` | chord of exp cancels when u − l is tiny and \|u\| ~ 50: lower bound above the true value (margin bound [20.55, 20.57] around a true 16.65 at ε = 0) | **unsound** | `scripts/lirpa_soundness.py` (sampled margins below the bound) | stable chord κ = e^{l + log(expm1(d)/d)} (`lirpa_patches`) | same patch |
| 3 | auto_LiRPA, IBP + `softmax="lse"` | 1e-12 guard in exp space swamps small exponentials: upper bound 0.085 where softmax reaches 0.88; lower bounds far too loose (0.012 instead of 1.0) | **unsound** and loose | disagreement with our own `ibp.py`; random sampling did **not** catch it (needs extreme corners) | exact interval softmax in log space (`lirpa_patches`) | `patches/repro_ibp_softmax_guard.py` |
| 4 | auto_LiRPA | a constant-first matmul (q kᵀ with q constant) is bounded wrongly when its own bounds are requested | **unsound** | `scripts/lirpa_soundness.py` | compute attention scores as (k qᵀ)ᵀ in `minit5.Attention` | `patches/repro_constant_first_matmul.py` |
| 5 | auto_LiRPA | `compute_bounds` records an autograd graph of the whole bound computation: 17 GB vs 0.8 GB (encoder), OOM vs 0.45 GB (decoding step) | n/a (memory) | `scripts/memprofile.py` | wrap in `torch.no_grad()` | — |
| 6 | auto_LiRPA | `x * x` in RMSNorm: CROWN lower bound on the variance crosses 0, `sqrt` → NaN | fails loudly | NaN | write `x.pow(2)` | — |
| 7 | auto_LiRPA | `crown_batch_size` with [B, L, D] linear layers: device-side assert in `onehot_mult` | fails loudly | crash on T5-small | `AUTOLIRPA_USE_FULL_C=1` | — |
| 8 | auto_LiRPA | IBP with a C matrix on a [1, T, V] output: "mat1 and mat2 shapes cannot be multiplied" (C merge assumes 2D) | fails loudly | crash | not hit through the adapter (final node is a 2D MatMul) | — |
| 9 | auto_LiRPA | α-CROWN (`CROWN-Optimized`) NaN in the exp relaxation on these models | fails loudly | NaN | not used | — |
| 10 | onnx2pytorch (via vnnlib-abcrown) | Reshape targets stored as Constant nodes keep the traced batch 1: fails on α,β-CROWN's PGD batch of 30 | fails loudly | crash in the Vehicle chain | `scripts/vehicle_export.py` rewrites them to −1 | `vehicle/verify/repro_abcrown_onnx/reshape.onnx` |
| 11 | onnx2pytorch | in-place Add with an input-independent first operand ([1,T,D] += [30,T,D]) | fails loudly | crash in the Vehicle chain | export swaps the Add operands | `vehicle/verify/repro_abcrown_onnx/add.onnx` |
| 12 | α,β-CROWN | `precompute_A` receives the IBP bound tensor when nonlinear_split is auto-enabled for exp/softmax and IBP does not prove the query: `Tensor.__contains__` crash, reported by Vehicle as "errored" | fails loudly | crash on the 3× box control | config `bab.branching.input_split.enable: true` (`vehicle/verify/abcrown_*.yaml`) | `runs/vehicle/verify/sem_x3/p03` query 1 |
| 13 | α,β-CROWN (packaging) | runs in its own Python; our auto_LiRPA fixes must reach it | — | — | `vehicle/verify/abcrown-python` + `site/sitecustomize.py` apply `lirpa_patches` on import (logged per run) | — |
| 14 | Vehicle 0.30 | a Nat dataset used in a comparison (`competitor ! t ! j == 1`) crashes compilation: "ill-typed Nat expression" (TypedValue.hs:218) | fails loudly | compile crash | dataset of type `Index 2` | `vehicle/verify/repro_vehicle_nat_dataset/` |
| 15 | Vehicle 0.30 | `Tensor Nat` not allowed as a dataset type; `@parameter(infer=True)` not allowed in a network type | fails loudly | compile errors | `Vector`/`Index` datasets; sizes passed with `-p` | — |
| 16 | Vehicle 0.30, PyTorch loss | constants (`torch.full`, `torch.tensor`) and the default sampler's `torch.rand` are created on the CPU: device mismatch with CUDA data | fails loudly | crash | build the loss inside `with torch.device("cuda")` | `runs/vehicle/pdt/repro/repro.py` |
| 17 | Vehicle 0.30, DL2 loss | `forall` compiles to 1/min(1/L): gradient overflows to NaN once L > ~1e19 (vacuous bounds at the start of training) | fails loudly | NaN gradients | ramp the box in; zero non-finite gradients (0 such steps in real runs) | same |
| 18 | Vehicle 0.30 | networks must be `Tensor -> Tensor` (no context argument), no scalar × tensor broadcast | design limit | — | training spec stated per batch; δ as a constant tensor | `vehicle/ltl_train.vcl` |
| 19 | Vehicle 0.30, Vehicle logic | the batch-level max trains only the worst entry; with δ = 1 it converges to all margins 0 (loss = δ) | design pitfall | E7b runs (accuracy 6.7%) | use DL2, or chunk the batch | — |

Check any new auto_LiRPA configuration with `scripts/lirpa_soundness.py`, and remember that sampling is evidence,
not proof: it missed #3.
