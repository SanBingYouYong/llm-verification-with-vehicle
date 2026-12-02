"""Print the command that retrains a run, from the arguments its trainer saved in <run>/metrics.json.

    python scripts/train_command.py runs/acc/sem_k0.1_20k_detach runs/fair/pdt_lam3_detachcls_s42 ...

The model is written back to the same directory (--out-dir/--run-name are taken from the path, not from the saved
arguments, since some runs were moved after training).
"""
import json
import shlex
import sys
from pathlib import Path


def trainer(args):
    if "sampler" in args:
        return "scripts/train_pdt.py"  # Vehicle property-driven training
    if "kappa" in args:
        return "-m certltl.train_cert"  # hand-written IBP certified training
    if "model" in args and "split" in args:
        return "-m certltl.train_t5"
    return "-m certltl.train_tiny"  # vanilla / synonym augmentation


def command(run_dir):
    run = Path(run_dir.rstrip("/"))
    args = dict(json.loads((run / "metrics.json").read_text())["args"])
    args["out_dir"], args["run_name"] = str(run.parent), run.name
    parts = ["uv run python", trainer(args)]
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            parts.append(flag)
        elif v is False or v is None:
            continue
        else:
            parts.append(f"{flag} {shlex.quote(str(v))}")
    return " ".join(parts)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(command(d))
