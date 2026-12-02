# LLM verification with Vehicle

Code and results for the report *Towards Verification of Large Language Models with Vehicle: A Case Study in
English-to-Linear-Temporal-Logic Translation*: specification, verification and property-driven training
of a small encoder–decoder language model with [Vehicle](https://github.com/vehicle-lang/vehicle).

The model translates English robot commands into linear temporal logic (LTL); the property is that every input in a *synonym box* (the box hull of the embeddings of
interchangeable words such as go / move / travel / navigate) decodes, with trie-constrained greedy decoding, to
exactly the gold formula. The property is written once in Vehicle (`vehicle/ltl_robust.vcl`), verified through
VNN-LIB with α,β-CROWN (and directly with auto_LiRPA), and compiled into a training loss (`vehicle/ltl_train.vcl`).

Fixing the decoder input to the gold prefix (teacher forcing) turns each decoding step into a feed-forward
network; if the gold token beats every other token the formula trie allows, at every step and for every input in
the box, then decoding returns the gold formula on the whole box (Proposition 1 of the report).

In brief, on the clean-up domain (Sects. 3.4 and 4.2 of the report):

- Normally trained models are provable only on tiny boxes (median ε ≈ 10⁻³), and the vanilla tiny model is
  correct on every synonym paraphrase for only 56.9% of test sentences (91.6% accuracy).
- Synonym augmentation and Vehicle's default (PGD) sampler make the models correct on nearly every paraphrase,
  but neither proves any synonym box.
- Certified training, with an interval sampler for Vehicle's loss or a hand-written IBP loss, gives models that
  are proved on the whole synonym box, at a substantial cost in accuracy, and it shrinks the box.

## Contents

| path | what |
|---|---|
| `datasets/` | the clean-up, drone-planning and pick-and-place domains of Pan et al. (see Data and license): raw data, preprocessing notebooks, `train_seed.jsonl`, `golden.jsonl`, canonical formulas |
| `src/certltl/minit5.py` | pure-PyTorch T5 (matches HF T5 to 3e-5), `StepMargins` (one teacher-forced decoding step → margins) |
| `src/certltl/common.py`, `data.py` | data loading, codecs, formula trie, trie-constrained greedy decoding, model loading |
| `src/certltl/train_tiny.py` | the vanilla tiny model (2+2 layers, d = 128); `--augment-synonyms` for synonym augmentation |
| `src/certltl/train_t5.py` | fine-tuned T5-small |
| `src/certltl/prep.py` | samples correctly translated test sentences → verification problems (`.pt`) |
| `src/certltl/regions.py` | mined substitutions, the four curated synonym classes, synonym boxes |
| `src/certltl/ibp.py`, `train_cert.py` | interval bound propagation through MiniT5; hand-written IBP certified training (`--detach-box` = box held) |
| `src/certltl/vehicle_sampler.py` | interval sampler for Vehicle's compiled loss (a sound upper bound over the box) |
| `src/certltl/lirpa_patches.py`, `patches/` | soundness fixes for auto_LiRPA's softmax bounds, applied on import; upstreamable diff and reproducers |
| `vehicle/ltl_robust.vcl` | the property, for verification (Fig. 1 of the report) |
| `vehicle/ltl_train.vcl` | its batched form with margin δ, for property-driven training |
| `vehicle/verify/` | α,β-CROWN configs, the wrapper that applies our patches inside α,β-CROWN, minimal reproducers of tool issues |
| `scripts/` | experiments, evaluation and figures (see below) |
| `runs/` | the results behind every number and figure in the report: JSON, logs, Vehicle queries and verdicts |
| `TOOLCHAIN_ISSUES.md` | bugs and workarounds found in auto_LiRPA, α,β-CROWN/ONNX and Vehicle |

Model checkpoints and verification problems (`*.pt`), ONNX networks, VNN-LIB queries compiled by Vehicle and
α,β-CROWN's working directories are not included; the commands below regenerate them.

## Setup

Python 3.11 with [uv](https://docs.astral.sh/uv/); all experiments ran on one 24 GB NVIDIA GPU.

    uv sync --extra export

This installs PyTorch 2.11, auto_LiRPA (pinned upstream commit, unmodified: our fixes are applied at import by
`certltl.lirpa_patches`) and Vehicle 0.30 (`vehicle-lang`, including the `vehicle` executable).

Verification through Vehicle (`scripts/vehicle_verify.py`) needs two more tools, placed next to this directory
or pointed to with environment variables:

- [α,β-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) at commit `e5c7e17`, installed in its own
  `.venv` (`ABCROWN_ROOT`, default `../alpha-beta-CROWN`);
- the [vnnlib-abcrown](https://github.com/SanBingYouYong/vnnlib-abcrown) adapter at commit `2b1b9fd`
  (`VNNLIB_ABCROWN`, default `../vnnlib-abcrown/bin/vnnlib-abcrown`).

Neither is modified: `vehicle/verify/abcrown-python` runs α,β-CROWN's Python with the patches loaded.

## Reproducing the results

Run everything from this directory. `runs/` already holds our outputs, so each step can be checked on its own.

**Figures** (Figs. 2–4 of the report) from the shipped results:

    uv run python scripts/figures.py               # -> figs/{gap,methods,training}.pdf

`gap` (Fig. 2): per sentence, the largest provable ε, the smallest ε at which PGD changes the output, and the ε needed to
contain the synonym box (vanilla models, three domains). `methods` (Fig. 3): accuracy, correctness on every paraphrase and
whole-box verification per training method. `training` (Fig. 4): synonym-box size after training, and IBP interval radius
per layer. Three inputs need checkpoints (the ε to contain each synonym box, the box sizes and the IBP radii), so
they are cached in `runs/figure_data.json`; after regenerating the checkpoints, recompute them with `--refresh`.

**Vanilla models and their ε-box bounds** (Sect. 3; Fig. 2; T5-small; the share of trie-forced steps):

    scripts/e1_train.sh      # runs/tiny/<domain>_novar, runs/t5/t5_<domain>_f1.0
    scripts/e1_prep.sh       # runs/e1/problems/*.pt: 50 test sentences per domain, 8 for T5-small
    scripts/e1_bounds.sh     # runs/e1/bounds/*_crown.json: CROWN-certified ε and PGD ε per sentence

**Synonym box on the vanilla model** (largest provable fraction α of each box,
`runs/e3/portfolio_semantic_novar_clean-up.json`):

    uv run python scripts/e1_bounds.py runs/e1/problems/novar_clean-up.pt --region semantic \
        --configs complex:CROWN,lse:IBP --limit 20 --out runs/e3/portfolio_semantic_novar_clean-up.json

`--configs complex:CROWN,lse:IBP` counts a step as proved if either CROWN or IBP proves it.
The mined substitution candidates are in `runs/e3/substitutions_clean-up.json`
(`uv run python -m certltl.regions --domain clean-up --model runs/tiny/clean-up_novar/model.pt --out ...`).

**Correctness on every paraphrase** (all combinations of substitutions, at most 64 per sentence;
`runs/acc/discrete_all.json`, `runs/aug/discrete_all.json`):

    uv run python scripts/acc_discrete_all.py MODEL.pt [MODEL.pt ...] --out runs/acc/discrete_all.json

**Verification through Vehicle** (Sects. 3.3, 3.4 and 4.2; `runs/vehicle/verify/`). Export one teacher-forced network and its datasets per
sentence, then let Vehicle compile `vehicle/ltl_robust.vcl` to VNN-LIB and α,β-CROWN discharge it:

    # vanilla model: whole box (falsified) and alpha = 0.002 (verified), problems 0,2,8,10,14
    uv run python scripts/vehicle_export.py runs/e1/problems/novar_clean-up.pt --limit 20 --out runs/vehicle/verify/vanilla_sem
    uv run python scripts/vehicle_export.py runs/e1/problems/novar_clean-up.pt --limit 20 --scale 0.002 --out runs/vehicle/verify/vanilla_sem_a0.002
    uv run python scripts/vehicle_verify.py runs/vehicle/verify/vanilla_sem --only 0,2,8,10,14 --out runs/vehicle/verify/vanilla_sem_results.json
    # certified box-free model (runs/cert/clean-up_sem1.0_k0.25; problems from scripts/pdt_verify.sh or certltl.prep --n 20)
    uv run python scripts/vehicle_export.py runs/cert/clean-up_sem1.0_k0.25/problems.pt --out runs/vehicle/verify/sem
    uv run python scripts/vehicle_export.py runs/cert/clean-up_sem1.0_k0.25/problems.pt --scale 3 --only 0,3,7,10,14 --out runs/vehicle/verify/sem_x3
    uv run python scripts/vehicle_export.py runs/cert/clean-up_sem1.0_k0.25/problems.pt --region eps --scale 1 --only 0,3,7,10,14 --out runs/vehicle/verify/sem_eps1
    uv run python scripts/vehicle_verify.py runs/vehicle/verify/sem --out runs/vehicle/verify/sem_results.json   # likewise sem_x3, sem_eps1
    # the same queries, bounded directly with patched auto_LiRPA (agreement to 1e-5)
    uv run python scripts/vehicle_lirpa_check.py runs/vehicle/verify/sem --out runs/vehicle/verify/sem_lirpa.json

`scripts/vehicle_summary.py` tabulates the results (`runs/vehicle/verify/summary_tables.md`); it re-reads
α,β-CROWN's logs, which are not distributed, so its per-query columns are empty on a fresh checkout.

**Training** (Sect. 4). Each trained model's directory holds a `metrics.json` with the trainer's arguments, test accuracy
(`accuracy_constrained`) and the fraction of test sentences proved on the whole synonym box (`ibp_certified_test`,
bounded with `certltl.ibp`). `scripts/train_command.py` prints the exact command that retrains a run:

    uv run python scripts/train_command.py runs/fair/pdt_lam3_detachcls_s42
    # uv run python scripts/train_pdt.py --sampler interval --logic dl2 --lam 3.0 ... --detach-box classes ...

| method (figure `methods`) | runs |
|---|---|
| vanilla | `runs/tiny/clean-up_novar`, evaluated in `runs/vehicle/pdt/eval_clean-up_novar.json` (`scripts/pdt_eval.py`) |
| synonym augmentation | `runs/aug/aug_s{42,1,2}` (`runs/aug/run.sh` trains and evaluates them) |
| Vehicle, attack (PGD) sampler | `runs/vehicle/pdt/scratch_default{3,10}_dl2_lam1` |
| Vehicle, interval sampler, 10k steps, box held | `runs/fair/pdt_lam3_detachcls_s{42,1,2}` |
| hand-written IBP, 10k steps, box held | `runs/fair/tc_k0.25_detach_s{42,1,2}` |
| hand-written IBP, 20k steps, box held | `runs/acc/sem_k0.1_20k_detach{,_seed1,_seed2}` |

Figure `training` adds the box-free runs (hand-written IBP in `runs/acc/sem_k*` and
`runs/cert/clean-up_sem1.0_k0.25`; Vehicle's interval sampler in `runs/vehicle/pdt/int_dl2_lam*`) and the 40k
box-held run `runs/acc/sem_k0.1_40k_detach`. `scripts/pdt_verify.sh RUN` re-checks a trained model on 20 test
sentences with the CROWN/IBP portfolio (`portfolio_semantic.json` in several run directories).

**Qualitative examples** (Table 1): `scripts/qualitative.py` → `runs/qual/examples.json`; `scripts/qualitative_tex.py`
renders the full table, of which the report shows a subset.

**Soundness checks.** The training-time IBP (`scripts/ibp_soundness.py`), the interval sampler and the whole
compiled Vehicle loss (`scripts/pdt_soundness.py` → `runs/vehicle/pdt/soundness*.json`) and every auto_LiRPA
configuration used for proofs (`scripts/lirpa_soundness.py` → `runs/e6/soundness_*.json`) are compared against
sampled points of each box. Sampling is evidence, not proof: it missed the auto_LiRPA softmax IBP bug that
`certltl.lirpa_patches` fixes (`patches/repro_ibp_softmax_guard.py`).

## Practical notes

- Wrap auto_LiRPA's `compute_bounds` in `torch.no_grad()`; otherwise it records an autograd graph of the whole
  backward pass and runs out of memory on a single decoding step (`scripts/memprofile.py`).
- auto_LiRPA's `lse` softmax relaxation was unsound on MiniT5 before `certltl.lirpa_patches` (overflow; chord
  cancellation; a 1e-12 guard in IBP), and a constant-first matmul is bounded wrongly, which is why MiniT5 computes
  attention scores as (k qᵀ)ᵀ. Details and reproducers: `TOOLCHAIN_ISSUES.md`, `patches/`.
- Vehicle 0.30 loss mode: build the loss inside `with torch.device("cuda")` (its constants default to CPU); comparing
  an element of a `Nat` dataset crashes compilation, so `competitor` is a dataset of `Index 2`.

## Data and license

The code is released under the MIT license (`LICENSE`). The datasets in `datasets/` come from Pan et al.,
*Data-Efficient Learning of Natural Language to Linear Temporal Logic Translators for Robot Task Specification*
(ICRA 2023), [UM-ARM-Lab/Efficient-Eng-2-LTL](https://github.com/UM-ARM-Lab/Efficient-Eng-2-LTL), and remain under
their original terms.
