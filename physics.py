"""PDE residuals and boundary / interface operators for the coupled network.

Heat equation:
    (1/Fo) rho* cp* dT*/dt* - div*(K* grad* T*) = 0
Thermoelastic equilibrium is driven by the same network's temperature field.

Each operator returns a residual whose mean square matches the corresponding
loss in the latest trainer. Training properties are detached; validation
properties are not.
"""

import numpy as np
import torch

import deepxde as dde

from config import FO_INV, Q_TOP_STAR, T_COOL_STAR
from materials import frozen_properties, heat_transfer_biot, material_properties


def _d_dx(values, inputs, component):
    gradient = torch.autograd.grad(
        values, inputs, grad_outputs=torch.ones_like(values),
        create_graph=True, retain_graph=True,
    )[0]
    return gradient[:, component:component + 1]


def _radial_normal(inputs):
    radius = torch.sqrt(inputs[:, 0:1] ** 2 + inputs[:, 1:2] ** 2).clamp(min=1e-12)
    return inputs[:, 0:1] / radius, inputs[:, 1:2] / radius


def _packed(a, b):
    """sqrt(a^2 + b^2), so MSE equals mean(a^2 + b^2)."""
    return torch.sqrt(a ** 2 + b ** 2 + 1e-30)


def thermal_residual(inputs, outputs, detach_props=True):
    temperature = outputs[:, 0:1]
    props = frozen_properties(inputs, temperature) if detach_props else material_properties(
        inputs[:, 0:1], inputs[:, 1:2], temperature
    )
    dT_dt = dde.grad.jacobian(outputs, inputs, i=0, j=2)
    dT_dx = dde.grad.jacobian(outputs, inputs, i=0, j=0)
    dT_dy = dde.grad.jacobian(outputs, inputs, i=0, j=1)
    d_kTx_dx = _d_dx(props["K_star"] * dT_dx, inputs, 0)
    d_kTy_dy = _d_dx(props["K_star"] * dT_dy, inputs, 1)
    return FO_INV * props["rho_star"] * props["cp_star"] * dT_dt - (d_kTx_dx + d_kTy_dy)


def elastic_residuals(inputs, outputs, detach_props=True):
    temperature = outputs[:, 0:1]
    props = frozen_properties(inputs, temperature) if detach_props else material_properties(
        inputs[:, 0:1], inputs[:, 1:2], temperature
    )
    lam, mu, beta = props["lam_star"], props["mu_star"], props["beta_star"]

    d2u_dx2 = dde.grad.hessian(outputs, inputs, component=1, i=0, j=0)
    d2u_dy2 = dde.grad.hessian(outputs, inputs, component=1, i=1, j=1)
    d2u_dxdy = dde.grad.hessian(outputs, inputs, component=1, i=0, j=1)
    d2v_dx2 = dde.grad.hessian(outputs, inputs, component=2, i=0, j=0)
    d2v_dy2 = dde.grad.hessian(outputs, inputs, component=2, i=1, j=1)
    d2v_dxdy = dde.grad.hessian(outputs, inputs, component=2, i=0, j=1)
    dT_dx = dde.grad.jacobian(outputs, inputs, i=0, j=0)
    dT_dy = dde.grad.jacobian(outputs, inputs, i=0, j=1)

    residual_x = -(lam + mu) * (d2u_dx2 + d2v_dxdy) - mu * (d2u_dx2 + d2u_dy2) + beta * dT_dx
    residual_y = -(lam + mu) * (d2u_dxdy + d2v_dy2) - mu * (d2v_dx2 + d2v_dy2) + beta * dT_dy
    return residual_x, residual_y


def coupled_pde(inputs, outputs):
    """DeepXDE PDE: thermal residual plus the two elastic residuals."""
    residual_x, residual_y = elastic_residuals(inputs, outputs, detach_props=True)
    return [thermal_residual(inputs, outputs, detach_props=True), residual_x, residual_y]


def validation_residual_loss(net, points):
    """Thermal + elastic PDE residual, matching compute_validation_loss."""
    inputs = torch.as_tensor(points, dtype=torch.get_default_dtype()).clone().requires_grad_(True)
    outputs = net(inputs)
    r_t = thermal_residual(inputs, outputs, detach_props=False)
    r_x, r_y = elastic_residuals(inputs, outputs, detach_props=False)
    return torch.mean(r_t ** 2) + torch.mean(r_x ** 2 + r_y ** 2)


def thermal_top_residual(inputs, outputs, _X):
    """Top surface: K* dT*/dy* = Q*."""
    temperature = outputs[:, 0:1]
    conductivity = frozen_properties(inputs, temperature)["K_star"]
    dT_dy = dde.grad.jacobian(outputs, inputs, i=0, j=1)
    return conductivity * dT_dy - Q_TOP_STAR


def thermal_bottom_residual(inputs, outputs, _X):
    """Bottom surface: insulated, dT*/dy* = 0."""
    return dde.grad.jacobian(outputs, inputs, i=0, j=1)


def thermal_left_residual(inputs, outputs, _X):
    """Left symmetry: dT*/dx* = 0."""
    return dde.grad.jacobian(outputs, inputs, i=0, j=0)


def thermal_right_residual(inputs, outputs, _X):
    """Right edge: insulated, dT*/dx* = 0."""
    return dde.grad.jacobian(outputs, inputs, i=0, j=0)


def thermal_inner_residual(inputs, outputs, _X):
    """Cooling wall: -K* dT*/dn* = Bi(T*) (T* - T*_cool)."""
    temperature = outputs[:, 0:1]
    conductivity = frozen_properties(inputs, temperature)["K_star"]
    biot = heat_transfer_biot(temperature.detach())
    dT_dx = dde.grad.jacobian(outputs, inputs, i=0, j=0)
    dT_dy = dde.grad.jacobian(outputs, inputs, i=0, j=1)
    nx, ny = _radial_normal(inputs)
    return -conductivity * (dT_dx * nx + dT_dy * ny) - biot * (temperature - T_COOL_STAR)


def _stresses(inputs, outputs):
    temperature = outputs[:, 0:1]
    props = frozen_properties(inputs, temperature)
    lam, mu, beta = props["lam_star"], props["mu_star"], props["beta_star"]
    du_dx = dde.grad.jacobian(outputs, inputs, i=1, j=0)
    du_dy = dde.grad.jacobian(outputs, inputs, i=1, j=1)
    dv_dx = dde.grad.jacobian(outputs, inputs, i=2, j=0)
    dv_dy = dde.grad.jacobian(outputs, inputs, i=2, j=1)
    exy = 0.5 * (du_dy + dv_dx)
    sxx = lam * (du_dx + dv_dy) + 2.0 * mu * du_dx - beta * temperature
    syy = lam * (du_dx + dv_dy) + 2.0 * mu * dv_dy - beta * temperature
    sxy = 2.0 * mu * exy
    return sxx, syy, sxy


def elastic_horizontal_residual(inputs, outputs, _X):
    """Traction-free top or bottom: sigma_yy = sigma_xy = 0."""
    _sxx, syy, sxy = _stresses(inputs, outputs)
    return _packed(syy, sxy)


def elastic_left_residual(inputs, outputs, _X):
    """Symmetry plane: u* = 0."""
    return outputs[:, 1:2]


def elastic_right_residual(inputs, outputs, _X):
    """Traction-free right edge: sigma_xx = sigma_xy = 0."""
    sxx, _syy, sxy = _stresses(inputs, outputs)
    return _packed(sxx, sxy)


def elastic_inner_residual(inputs, outputs, _X):
    """Traction-free cooling wall."""
    sxx, syy, sxy = _stresses(inputs, outputs)
    nx, ny = _radial_normal(inputs)
    return _packed(sxx * nx + sxy * ny, sxy * nx + syy * ny)


def _match_rows(X, points):
    table = {
        (round(float(row[0]), 7), round(float(row[1]), 7), round(float(row[2]), 7)): i
        for i, row in enumerate(X)
    }
    return [
        table[(round(float(p[0]), 7), round(float(p[1]), 7), round(float(p[2]), 7))]
        for p in points
    ]


def _forward_at(net, points, like):
    coords = torch.as_tensor(points, dtype=like.dtype, device=like.device).clone().requires_grad_(True)
    return coords, net(coords)


def make_interface_residuals(net, minus, plus, normals):
    """L1 temperature, L2 flux, L3 displacement, L4 traction on one interface."""
    minus = np.asarray(minus, dtype=np.float32)
    plus = np.asarray(plus, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)

    def scatter(inputs, values, X):
        residual = torch.zeros((inputs.shape[0], 1), dtype=inputs.dtype, device=inputs.device)
        residual[_match_rows(X, minus)] = values
        return residual

    def normals_like(inputs):
        nx = torch.as_tensor(normals[:, 0:1], dtype=inputs.dtype, device=inputs.device)
        ny = torch.as_tensor(normals[:, 1:2], dtype=inputs.dtype, device=inputs.device)
        return nx, ny

    def temperature_jump(inputs, outputs, X):
        _plus_in, out_plus = _forward_at(net, plus, inputs)
        rows = _match_rows(X, minus)
        return scatter(inputs, outputs[rows, 0:1] - out_plus[:, 0:1], X)

    def flux_jump(inputs, outputs, X):
        plus_in, out_plus = _forward_at(net, plus, inputs)
        props_m = frozen_properties(inputs, outputs[:, 0:1])
        props_p = frozen_properties(plus_in, out_plus[:, 0:1])
        dTm_dx = dde.grad.jacobian(outputs, inputs, i=0, j=0)
        dTm_dy = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        dTp_dx = dde.grad.jacobian(out_plus, plus_in, i=0, j=0)
        dTp_dy = dde.grad.jacobian(out_plus, plus_in, i=0, j=1)
        rows = _match_rows(X, minus)
        nx, ny = normals_like(inputs)
        flux_m = props_m["K_star"][rows] * (dTm_dx[rows] * nx + dTm_dy[rows] * ny)
        flux_p = props_p["K_star"] * (dTp_dx * nx + dTp_dy * ny)
        return scatter(inputs, flux_m - flux_p, X)

    def displacement_jump(inputs, outputs, X):
        _plus_in, out_plus = _forward_at(net, plus, inputs)
        rows = _match_rows(X, minus)
        jump_u = outputs[rows, 1:2] - out_plus[:, 1:2]
        jump_v = outputs[rows, 2:3] - out_plus[:, 2:3]
        return scatter(inputs, _packed(jump_u, jump_v), X)

    def traction_jump(inputs, outputs, X):
        plus_in, out_plus = _forward_at(net, plus, inputs)
        sxx_m, syy_m, sxy_m = _stresses(inputs, outputs)
        sxx_p, syy_p, sxy_p = _stresses(plus_in, out_plus)
        rows = _match_rows(X, minus)
        nx, ny = normals_like(inputs)
        tx_m = sxx_m[rows] * nx + sxy_m[rows] * ny
        ty_m = sxy_m[rows] * nx + syy_m[rows] * ny
        tx_p = sxx_p * nx + sxy_p * ny
        ty_p = sxy_p * nx + syy_p * ny
        return scatter(inputs, _packed(tx_m - tx_p, ty_m - ty_p), X)

    return temperature_jump, flux_jump, displacement_jump, traction_jump
