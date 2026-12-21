"""Train the coupled W/Cu monoblock PINN with DeepXDE.

Usage:
    python main.py
    python main.py --smoke
"""

import argparse

from runtime import configure_runtime
from config import print_config, smoke_overrides
from geometry import prepare_data
from network import build_network
from plotting import plot_all_results
from train import train_model


def main():
    parser = argparse.ArgumentParser(description="Train the monoblock PINN")
    parser.add_argument("--smoke", action="store_true", help="Tiny verification run")
    args = parser.parse_args()

    configure_runtime()
    print_config()
    overrides = smoke_overrides() if args.smoke else None

    print("\nSINGLE NETWORK PINN TRAINING\n")
    samples = prepare_data(counts=overrides)
    net = build_network()
    net, history = train_model(net, samples, overrides=overrides)
    plot_all_results(net, history, "./results")
    print("Training complete. Model saved: checkpoints/pinn_final.pt")


if __name__ == "__main__":
    main()
