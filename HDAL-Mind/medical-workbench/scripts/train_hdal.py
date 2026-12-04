"""Prepare an isolated copy of the existing HDAL trainer and run a tiny GPU smoke fit."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HDAL_SOURCE = ROOT.parent / "SMU-Net" / "model-no5-full-hdal"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / ".local" / "msd-brats-layout")
    parser.add_argument("--epochs", type=int, default=1, help="smoke run only; use a deliberate research protocol for experiments")
    parser.add_argument("--max-batches", type=int, default=1, help="training and validation batches per epoch")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    if not HDAL_SOURCE.is_dir():
        raise SystemExit(f"Existing HDAL source tree not found: {HDAL_SOURCE}")
    if not args.data.is_dir() or len(list(args.data.glob("*GG/Brats18*"))) < 5:
        raise SystemExit("Prepared dataset must contain at least five <group>/Brats18* folders. Run prepare_msd_for_hdal.py first.")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install a CUDA-enabled PyTorch build in the selected environment first") from exc
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. No CPU fallback is attempted for this 3D model.")

    runtime = ROOT / ".local" / "hdal-runtime"
    if runtime.exists():
        shutil.rmtree(runtime)
    shutil.copytree(HDAL_SOURCE, runtime, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", "data"))
    solver = runtime / "solver"
    solver.mkdir()
    # The source archive stores these package files with doubled underscores; materialize
    # the import package only inside ignored runtime output, leaving portfolio research untouched.
    scheduler_source = HDAL_SOURCE / "solver__build.py"
    if not scheduler_source.is_file():
        raise SystemExit(f"Missing source scheduler module: {scheduler_source}")
    shutil.copy2(scheduler_source, solver / "build.py")
    (solver / "__init__.py").write_text("from .build import make_optimizer_double, PolyLR\n", encoding="utf-8")
    data_module = runtime / "data.py"
    source = data_module.read_text(encoding="utf-8")
    source = source.replace('patient_id + "_" + mode + ".nii"', 'patient_id + "_" + mode + ".nii.gz"')
    source = source.replace('patient_id + "_seg.nii"', 'patient_id + "_seg.nii.gz"')
    data_module.write_text(source, encoding="utf-8")
    config_source = (HDAL_SOURCE / "config.yml").read_text(encoding="utf-8")
    config_source = config_source.replace("'../Brats2018/MICCAI_BraTS_2018_Data_Training/'", repr(str(args.data.resolve())))
    (runtime / "workbench-config.yml").write_text(config_source, encoding="utf-8")
    output = ROOT / ".local" / "results" / "hdal-msd-smoke"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    command = [sys.executable, "train.py", "--config", "workbench-config.yml", "--savepath", str(output), "--gpu", "0", "--epochs", str(args.epochs), "--num_workers", "0", "--max_train_batches", str(args.max_batches), "--max_eval_batches", str(args.max_batches), "--skip_final_test", "--min_epochs", "1", "--post_convergence_epochs", "0"]
    completed = subprocess.run(command, cwd=runtime, env=env, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    print(f"Training smoke run finished. Checkpoint path: {output / 'best_model.pth'}")
    print("This tiny fit is only an execution check; it is not a performance evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
