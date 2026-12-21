"""Load the trained network and predict temperature and displacement fields.

Usage:
    python inference.py --checkpoint checkpoints/pinn_final.pt --field --time 5.0
"""

import argparse

import numpy as np
import torch

from config import DT_REF, L_REF, T_REF, U_REF, X_MAX_STAR, Y_MAX_STAR, Y_MIN_STAR, t_REF
from geometry import in_domain
from network import load_checkpoint


def load_model(checkpoint_path):
    net, _ = load_checkpoint(checkpoint_path)
    net.eval()
    return net


def predict_field(net, t_sec, resolution=100):
    t_star = t_sec / t_REF
    x_lin = np.linspace(0.0, X_MAX_STAR, resolution)
    y_lin = np.linspace(Y_MIN_STAR, Y_MAX_STAR, resolution)
    XX, YY = np.meshgrid(x_lin, y_lin)
    flat_x = XX.reshape(-1, 1).astype(np.float32)
    flat_y = YY.reshape(-1, 1).astype(np.float32)
    flat_t = np.full_like(flat_x, t_star)
    mask = in_domain(flat_x.ravel(), flat_y.ravel())

    temperature = np.full(flat_x.shape[0], np.nan)
    u_um = np.full(flat_x.shape[0], np.nan)
    v_um = np.full(flat_x.shape[0], np.nan)
    if mask.any():
        coords = torch.tensor(
            np.hstack([flat_x[mask], flat_y[mask], flat_t[mask]]),
            dtype=torch.get_default_dtype(),
        )
        with torch.no_grad():
            pred = net(coords)
        temperature[mask] = (T_REF + pred[:, 0].cpu().numpy() * DT_REF) - 273.15
        u_um[mask] = pred[:, 1].cpu().numpy() * U_REF * 1e6
        v_um[mask] = pred[:, 2].cpu().numpy() * U_REF * 1e6

    shape = (resolution, resolution)
    return (
        XX * L_REF * 1e3,
        YY * L_REF * 1e3,
        temperature.reshape(shape),
        u_um.reshape(shape),
        v_um.reshape(shape),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--field", action="store_true")
    parser.add_argument("--time", type=float, required=True)
    args = parser.parse_args()

    net = load_model(args.checkpoint)
    if not args.field:
        print("Pass --field to write a contour plot.")
        return

    import matplotlib.pyplot as plt

    XX, YY, temperature, u_um, v_um = predict_field(net, args.time)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    panels = (
        (temperature, "hot", f"Temperature (C) at t={args.time}s"),
        (u_um, "RdBu_r", f"u-displacement (um) at t={args.time}s"),
        (v_um, "RdBu_r", f"v-displacement (um) at t={args.time}s"),
    )
    for axis, (field, cmap, title) in zip(axes, panels):
        contour = axis.contourf(XX, YY, field, levels=50, cmap=cmap)
        axis.set_title(title)
        fig.colorbar(contour, ax=axis)
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
        axis.set_aspect("equal")
    plt.tight_layout()
    filename = f"inference_t{args.time:.0f}s.png"
    plt.savefig(filename, dpi=150)
    print(f"Plot saved: {filename}")


if __name__ == "__main__":
    main()
