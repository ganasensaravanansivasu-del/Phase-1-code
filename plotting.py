"""Training curves and field maps."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from inference import predict_field


def plot_training_history(history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    epochs = np.arange(1, len(history["total"]) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    axes[0, 0].plot(epochs, history["total"], "navy", lw=1.0)
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_yscale("log")
    axes[0, 0].grid(True, alpha=0.3)

    if history["validation"]:
        axes[0, 1].plot(epochs, history["validation"], "darkgreen", lw=1.5, label="Validation")
        axes[0, 1].plot(epochs, history["total"], "navy", lw=1.0, alpha=0.5, label="Training")
        axes[0, 1].set_title("Training vs Validation")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_yscale("log")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(epochs, history["thermal_pde"], "crimson", label="Thermal PDE", lw=1.0)
    axes[0, 2].plot(epochs, history["thermal_bc"], "orange", label="Thermal BC", lw=1.0)
    axes[0, 2].set_title("Thermal Losses")
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].set_yscale("log")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history["elastic_pde"], "purple", label="Elastic PDE", lw=1.0)
    axes[1, 0].plot(epochs, history["elastic_bc"], "blue", label="Elastic BC", lw=1.0)
    axes[1, 0].set_title("Elastic Losses")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_yscale("log")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    if history["L1"]:
        axes[1, 1].plot(epochs, history["L1"], label="L1 (Temp)", lw=1.0)
        axes[1, 1].plot(epochs, history["L2"], label="L2 (Flux)", lw=1.0)
        axes[1, 1].plot(epochs, history["L3"], label="L3 (Disp)", lw=1.0)
        axes[1, 1].plot(epochs, history["L4"], label="L4 (Trac)", lw=1.0)
        axes[1, 1].set_title("Interface Losses")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_yscale("log")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(epochs, history["lr"], "darkblue", lw=1.0)
    axes[1, 2].set_title("Learning Rate")
    axes[1, 2].set_xlabel("Epoch")
    axes[1, 2].set_yscale("log")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_fields(net, save_dir, times=cfg.FIELD_TIMES, resolution=80):
    """Write the field maps and temperature snapshots stored in pinn_results."""
    os.makedirs(save_dir, exist_ok=True)
    snapshots = []
    for t_sec in times:
        XX, YY, temperature, u_um, v_um = predict_field(net, t_sec, resolution=resolution)
        snapshots.append((t_sec, XX, YY, temperature))
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        panels = (
            (temperature, "hot", f"Temperature (C) at t={t_sec:.0f}s"),
            (u_um, "RdBu_r", f"u-displacement (um) at t={t_sec:.0f}s"),
            (v_um, "RdBu_r", f"v-displacement (um) at t={t_sec:.0f}s"),
        )
        for axis, (field, cmap, title) in zip(axes, panels):
            contour = axis.contourf(XX, YY, field, levels=50, cmap=cmap)
            axis.set_title(title)
            axis.set_xlabel("x (mm)")
            axis.set_ylabel("y (mm)")
            axis.set_aspect("equal")
            fig.colorbar(contour, ax=axis)
        plt.tight_layout()
        path = os.path.join(save_dir, f"fields_t{t_sec:.0f}s.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved: {path}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, (t_sec, XX, YY, temperature) in zip(axes.ravel(), snapshots):
        contour = axis.contourf(XX, YY, temperature, levels=40, cmap="hot")
        axis.set_title(f"T (C) at t={t_sec:.0f}s")
        axis.set_aspect("equal")
        fig.colorbar(contour, ax=axis)
    plt.tight_layout()
    path = os.path.join(save_dir, "temperature_snapshots.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_all_results(net, history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    plot_training_history(history, save_dir)
    plot_fields(net, save_dir)
    print(f"All plots saved to: {save_dir}\n")
