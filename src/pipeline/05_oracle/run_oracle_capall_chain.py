#!/usr/bin/env python
"""Three-stage continued supervised fine-tuning that produces the uncapped
ORACLE endpoint.

Each stage runs as a separate Python process, carrying the model weights forward
from the previous stage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent


def stage_command(
    *,
    python: str,
    reference_h5ad: str,
    model_dir: Path,
    outdir: Path,
    random_state: int,
) -> list[str]:
    return [
        python,
        str(HERE / "train_oracle_supervised.py"),
        "--mode",
        "joint",
        "--h5ad",
        reference_h5ad,
        "--label-level",
        "level4",
        "--outdir",
        str(outdir),
        "--model-dir",
        str(model_dir),
        "--matrix-layer",
        "counts",
        "--max-cells-per-class",
        "0",
        "--balance-level",
        "level4",
        "--test-size",
        "0.2",
        "--random-state",
        str(random_state),
        "--epochs",
        "1",
        "--batch-size",
        "256",
        "--eval-batch-size",
        "256",
        "--lr",
        "2e-5",
        "--weight-decay",
        "1e-4",
        "--class-weight-power",
        "0.5",
        "--max-length",
        "1200",
        "--device",
        "cuda",
        "--unfreeze-last-n-layers",
        "4",
        "--train-embeddings",
        "--log-every",
        "100",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-h5ad", required=True)
    parser.add_argument("--public-model-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--random-state", type=int, default=0, help="Random seed.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.outdir)
    stages = [
        root / "joint_c4capall_supervised_l4_public_stage1_e1",
        root / "joint_c4capall_supervised_l4_public_stage2_e2",
        root / "joint_c4capall_supervised_l4_public_e3_chain",
    ]
    model_dirs = [Path(args.public_model_dir), stages[0], stages[1]]
    commands: list[list[str]] = []

    for number, (model_dir, stage_dir) in enumerate(zip(model_dirs, stages), start=1):
        if number > 1 and not args.dry_run and not (model_dir / "best_model.pt").exists():
            raise FileNotFoundError(f"Missing previous-stage checkpoint: {model_dir / 'best_model.pt'}")
        command = stage_command(
            python=args.python,
            reference_h5ad=args.reference_h5ad,
            model_dir=model_dir,
            outdir=stage_dir,
            random_state=args.random_state,
        )
        commands.append(command)
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)

    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "recipe": "three_stage_uncapped_chain",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_h5ad": args.reference_h5ad,
        "public_model_dir": args.public_model_dir,
        "random_state": args.random_state,
        "stages": [str(path) for path in stages],
        "commands": commands,
    }
    (root / "capall_chain_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
