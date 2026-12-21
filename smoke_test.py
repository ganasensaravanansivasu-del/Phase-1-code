"""Syntax, import, and short DeepXDE training checks."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = [
    "config.py", "runtime.py", "materials.py", "geometry.py", "network.py",
    "physics.py", "problem.py", "train.py", "plotting.py", "inference.py",
    "main.py", "resume_training.py",
]


def check_syntax():
    for name in MODULES:
        ast.parse((ROOT / name).read_text(encoding="utf-8"), filename=name)
        print(f"syntax ok: {name}")


def check_imports_and_physics():
    from runtime import configure_runtime
    configure_runtime()

    import numpy as np
    import torch
    from geometry import build_geometry, in_domain, prepare_data
    from materials import heat_transfer_biot, material_properties
    from network import build_network
    from problem import build_problem, geometry_time

    solid, _time, _geom = build_geometry()
    assert bool(solid.inside(np.array([[0.5, 0.0]]))[0])
    assert not bool(solid.inside(np.array([[0.1, 0.0]]))[0])
    assert in_domain(np.array([0.5]), np.array([0.0]))[0]

    samples = prepare_data(counts={
        "N_INTERIOR": 32, "N_IC": 8, "N_BC_TOP": 4, "N_BC_BOTTOM": 4,
        "N_BC_INNER": 6, "N_BC_LEFT": 4, "N_BC_RIGHT": 4,
        "N_INTERFACE": 4, "N_VALIDATION": 8,
    })
    assert samples["pde"].shape[1] == 3

    coords = torch.tensor(samples["pde"][:8], dtype=torch.get_default_dtype())
    props = material_properties(coords[:, 0:1], coords[:, 1:2], torch.zeros(8, 1))
    assert props["K_star"].shape == (8, 1)
    assert torch.all(heat_transfer_biot(torch.zeros(8, 1)) > 0)

    net = build_network()
    outputs = net(coords)
    assert outputs.shape == (8, 3)
    ic = torch.tensor(samples["ic"][:4], dtype=torch.get_default_dtype())
    assert torch.allclose(net(ic), torch.zeros(4, 3), atol=1e-6)

    data, groups = build_problem(samples, geometry_time(), net)
    assert data.train_x.shape[1] == 3
    assert groups["thermal_pde"] == [0]
    print("imports and physics checks ok")


def check_short_training():
    from config import smoke_overrides
    from geometry import prepare_data
    from network import build_network
    from train import train_model
    from inference import predict_field

    overrides = smoke_overrides()
    samples = prepare_data(counts=overrides)
    net = build_network()
    net, history = train_model(net, samples, overrides=overrides)
    assert len(history["total"]) == overrides["N_EPOCHS_ADAM"]
    _XX, _YY, temperature, _u, _v = predict_field(net, 1.0, resolution=20)
    assert temperature.shape == (20, 20)
    print("short DeepXDE training ok")


if __name__ == "__main__":
    check_syntax()
    check_imports_and_physics()
    check_short_training()
    print("All smoke tests passed.")
