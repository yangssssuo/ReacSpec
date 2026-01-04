#!/usr/bin/env python3
"""
Hyperparameter sweep runner.
- Trains for a configurable number of epochs (default 100).
- After each run, copies the output directory to an archive folder named with hyperparameters.
"""
import argparse
import itertools
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hyperparameter sweep for train.py")
    p.add_argument("data", type=str, help="Path to xxx.npy")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--out-root", type=str, default="sweeps", help="Root directory to store run outputs and archives")
    p.add_argument("--models", nargs="+", default=["transformer"], help="Model names")
    p.add_argument("--lrs", nargs="+", type=float, default=[5e-4])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[128])
    p.add_argument("--loss-types", nargs="+", default=["mae"])
    p.add_argument("--spec-loss-types", nargs="+", default=["grad_l1"])
    p.add_argument("--spec-loss-weights", nargs="+", type=float, default=[0.1])
    p.add_argument("--dropouts", nargs="+", type=float, default=[0.2])
    p.add_argument("--weight-decays", nargs="+", type=float, default=[2e-4])
    p.add_argument("--noise-stds", nargs="+", type=float, default=[0.02])
    p.add_argument("--scheduler", type=str, default="plateau")
    p.add_argument("--pearson-weights", nargs="+", type=float, default=[0.7])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_sweep(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    runs_dir = out_root / "runs"
    archive_dir = out_root / "archive"
    runs_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(
        args.models,
        args.lrs,
        args.batch_sizes,
        args.loss_types,
        args.spec_loss_types,
        args.spec_loss_weights,
        args.dropouts,
        args.weight_decays,
        args.noise_stds,
        args.pearson_weights,
    ))

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for idx, (model, lr, bs, loss, spec_loss, spec_w, dropout, wd, noise, pw) in enumerate(combos, 1):
        tag = f"{timestamp}_m={model}_lr={lr}_bs={bs}_loss={loss}_spec={spec_loss}-w={spec_w}_do={dropout}_wd={wd}_ns={noise}_pw={pw}"
        run_out = runs_dir / tag
        archive_out = archive_dir / tag
        run_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "train.py",
            args.data,
            "--model", model,
            "--epochs", str(args.epochs),
            "--batch-size", str(bs),
            "--lr", str(lr),
            "--scheduler", args.scheduler,
            "--loss-type", loss,
            "--spec-loss-type", spec_loss,
            "--spec-loss-weight", str(spec_w),
            "--dropout", str(dropout),
            "--weight-decay", str(wd),
            "--device", args.device,
            "--noise-std", str(noise),
            "--pearson-weight", str(pw),
            "--output", str(run_out),
            "--checkpoint-every", str(args.checkpoint_every),
            "--num-workers", str(args.num_workers),
            "--seed", str(args.seed),
        ]

        print(f"[{idx}/{len(combos)}] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        # copy run outputs to archive with tag
        if archive_out.exists():
            shutil.rmtree(archive_out)
        shutil.copytree(run_out, archive_out)
        print(f"Archived run to {archive_out}")


def main():
    args = parse_args()
    run_sweep(args)


if __name__ == "__main__":
    main()
