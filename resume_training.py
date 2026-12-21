"""Resume training from a checkpoint written by train.py.

Usage:
    python resume_training.py --checkpoint checkpoints/pinn_epoch_05000.pt
"""

import argparse
import os

from runtime import configure_runtime
from geometry import prepare_data
from network import load_checkpoint
from train import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage", type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        return

    configure_runtime()
    net, checkpoint = load_checkpoint(args.checkpoint)
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    start_stage = checkpoint.get("current_stage", 1)
    start_stage2_count = checkpoint.get("stage2_converged_count", 0)
    if args.stage is not None:
        start_stage = args.stage
        start_stage2_count = 0

    print(f"Resuming from epoch {start_epoch}, stage {start_stage}")
    samples = prepare_data()
    train_model(
        net, samples,
        start_epoch=start_epoch,
        start_stage=start_stage,
        start_stage2_count=start_stage2_count,
    )


if __name__ == "__main__":
    main()
