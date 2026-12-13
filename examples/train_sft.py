"""Run a small LoRA SFT pilot on the licensed Forge v2 train/validation splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from clairlet.training.sft_trainer import SFTTrainConfig, run_sft_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/clairlet-data-v0.1.0"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sft-pilot"))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=16)
    parser.add_argument("--validation-limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = SFTTrainConfig(
        train_path=args.data_root / "data/forge_v2/train/admitted.jsonl",
        val_path=args.data_root / "data/forge_v2/dev/unseen_family_eval.jsonl",
        output_dir=args.output,
        metrics_out=args.output / "metrics.json",
        max_steps=args.steps,
        max_train_samples=args.train_limit,
        max_val_samples=args.validation_limit,
        seed=args.seed,
    )
    metrics = run_sft_experiment(config)
    print(f"Completed {metrics['final_step']} SFT steps; metrics: {config.metrics_out}")


if __name__ == "__main__":
    main()
