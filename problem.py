"""Assemble the DeepXDE TimePDE problem for the coupled monoblock network."""

import numpy as np

import deepxde as dde

from geometry import build_geometry
from physics import (
    coupled_pde,
    elastic_horizontal_residual,
    elastic_inner_residual,
    elastic_left_residual,
    elastic_right_residual,
    make_interface_residuals,
    thermal_bottom_residual,
    thermal_inner_residual,
    thermal_left_residual,
    thermal_right_residual,
    thermal_top_residual,
)


def _operator(points, residual_fn):
    return dde.icbc.PointSetOperatorBC(points, 0.0, residual_fn)


def geometry_time():
    _solid, _time, geomtime = build_geometry()
    return geomtime


def build_problem(samples, geomtime, net):
    """Constraints and loss-group indices.

    DeepXDE loss order:
        0 thermal PDE, 1 elastic-x PDE, 2 elastic-y PDE,
        3-5 IC components, 6-10 thermal BCs, 11-15 elastic BCs,
        then 4 interface operators per material interface.
    """
    zeros = np.zeros((len(samples["ic"]), 1), dtype=np.float32)
    constraints = [
        dde.icbc.PointSetBC(samples["ic"], zeros, component=0),
        dde.icbc.PointSetBC(samples["ic"], zeros, component=1),
        dde.icbc.PointSetBC(samples["ic"], zeros, component=2),
        _operator(samples["bc_top"], thermal_top_residual),
        _operator(samples["bc_bot"], thermal_bottom_residual),
        _operator(samples["bc_left"], thermal_left_residual),
        _operator(samples["bc_right"], thermal_right_residual),
        _operator(samples["bc_inner"], thermal_inner_residual),
        _operator(samples["bc_top"], elastic_horizontal_residual),
        _operator(samples["bc_bot"], elastic_horizontal_residual),
        _operator(samples["bc_left"], elastic_left_residual),
        _operator(samples["bc_right"], elastic_right_residual),
        _operator(samples["bc_inner"], elastic_inner_residual),
    ]

    interface_index = {"L1": [], "L2": [], "L3": [], "L4": []}
    next_loss = 3 + len(constraints)  # three PDE residuals precede the constraints
    for minus, plus, normals in samples["interfaces"]:
        operators = make_interface_residuals(net, minus, plus, normals)
        for key, operator in zip(("L1", "L2", "L3", "L4"), operators):
            constraints.append(_operator(minus, operator))
            interface_index[key].append(next_loss)
            next_loss += 1

    data = dde.data.TimePDE(
        geomtime,
        coupled_pde,
        constraints,
        num_domain=0,
        num_boundary=0,
        num_initial=0,
        anchors=samples["pde"],
    )
    groups = {
        "thermal_pde": [0],
        "elastic_pde": [1, 2],
        "ic": [3, 4, 5],
        "thermal_bc": [6, 7, 8, 9, 10],
        "elastic_bc": [11, 12, 13, 14, 15],
        "interface": list(range(16, next_loss)),
        "L1": interface_index["L1"],
        "L2": interface_index["L2"],
        "L3": interface_index["L3"],
        "L4": interface_index["L4"],
    }
    return data, groups
