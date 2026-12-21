"""Temperature-dependent, dimensionless material properties.

Polynomials are fitted in kelvin. Training residuals look properties up with
detached coordinates and temperature, so the PDE uses locally constant
coefficients. Validation keeps the original non-detached lookup.
"""

import torch

from config import (
    ALPHA_REF, CP_REF, DT_REF, E_REF, K_REF, L_REF, RHO_REF, T_REF,
    R_INNER, R_CuCrZr, R_Cu, R_FGM1, R_FGM2, R_FGM3,
)

KWx = [-6.8211068211068e-9, 5.40498e-5, -0.134744, 208.011]
KCux = [-1.0082743748739e-8, 2.0357e-5, -0.083297, 423.912]
K50W_50Cux = [1.9578544061307e-9, 3.13021e-5, -0.13179, 277.656]
K75W_25Cux = [1.1401095230903e-9, 3.54073e-5, -0.129008, 236.397]
K25W_75Cux = [4.019820024199e-9, 1.79597e-5, -0.119895, 335.108]
KCuCrZrx = [-3.12865e-4, 0.378544, 233.946]

AWx = [4.256756756756e-10, 4.375277027027e-6]
ACux = [3.448275862070e-9, 1.57897e-5]
A50W_50Cux = [1.9284482758620e-9, 1.0085e-5]
A75W_25Cux = [1.1685344827586e-9, 7.232619396551e-6]
A25W_75Cux = [2.688362068965e-9, 1.29373e-5]
ACuCrZrx = [3.6842131578947e-9, 1.56205e-5]

EWx = [0.00999516, -39.8223, 26397.9, -1.58551e7, 4.01307e11]
ECux = [138.889, -255417.0, 9.45149e7, 1.07741e11]
E50W_50Cux = [165.387, -312203.0, 1.16888e8, 1.69233e11]
E75W_25Cux = [148.251, -292628.0, 1.0947e8, 2.38002e11]
E25W_75Cux = [153.878, -285626.0, 1.06269e8, 1.31591e11]
ECuCrZrx = [-57017.6, 1.03421e7, 1.28865e11]

VWx = [-6.894650157070043e-9, 2.10011e-5, 0.274439]
VCux = [0.33]
V50W_50Cux = [2.1392921960072e-8, -1.63235e-5, 0.307946]
V75W_25Cux = [3.2089382940108e-8, -2.44852e-5, 0.296919]
V25W_75Cux = [1.069646098003e-8, -8.161728675135e-6, 0.318973]
VCuCrZrx = [0.33]

PWx = [-1.7690618121557e-10, 7.250565605464e-7, -1.00667e-3, 0.454783, 19186.2]
PCux = [-6.692946914699e-8, 1.22628e-4, -0.163938, 8969.19]
P50W_50Cux = [-4.102389594676e-8, 7.65772e-5, -0.106939, 14115.8]
P75W_25Cux = [-2.807395644283e-8, 5.35563e-5, -0.0784423, 16689.1]
P25W_75Cux = [-5.397383545069e-8, 9.95982e-5, -0.135436, 11542.5]
PCuCrZrx = [2.19298e-4, -0.501316, 9088.06]

CWx = [6.3178194061408e-9, -2.81279e-5, 0.0513195, 119.219]
CCux = [-9.046680167372e-7, 1.60153e-3, -0.760216, 493.01]
C50W_50Cux = [-4.535572948175e-7, 8.02545e-4, -0.364258, 307.738]
C75W_25Cux = [-2.2800180227868e-7, 4.03054e-4, -0.166279, 215.103]
C25W_75Cux = [-6.791127873563e-7, 1.20203e-3, -0.562236, 400.374]
CCuCrZrx = [-1.90061e-4, 0.36781, 288.548]

HTCx = [1.786510591e-5, -1.7920819e-2, 6.117605546, -573.3485334]

_ZONES = (
    (R_INNER, R_CuCrZr, KCuCrZrx, ACuCrZrx, ECuCrZrx, VCuCrZrx, PCuCrZrx, CCuCrZrx),
    (R_CuCrZr, R_Cu, KCux, ACux, ECux, VCux, PCux, CCux),
    (R_Cu, R_FGM1, K25W_75Cux, A25W_75Cux, E25W_75Cux, V25W_75Cux, P25W_75Cux, C25W_75Cux),
    (R_FGM1, R_FGM2, K50W_50Cux, A50W_50Cux, E50W_50Cux, V50W_50Cux, P50W_50Cux, C50W_50Cux),
    (R_FGM2, R_FGM3, K75W_25Cux, A75W_25Cux, E75W_25Cux, V75W_25Cux, P75W_25Cux, C75W_25Cux),
    (R_FGM3, None, KWx, AWx, EWx, VWx, PWx, CWx),
)


def poly_eval(coeffs, temperature):
    result = torch.zeros_like(temperature)
    for coeff in coeffs:
        result = result * temperature + float(coeff)
    return result


def heat_transfer_biot(t_star):
    """Bi = h(T) L_ref / K_ref, with T clamped to the HTC fit range."""
    t_dim = (T_REF + t_star * DT_REF).clamp(293.0, 523.0)
    h = (poly_eval(HTCx, t_dim) * 1000.0).clamp(min=1.0)
    return h * L_REF / K_REF


def material_properties(x_star, y_star, t_star):
    """Return K*, rho*, cp*, lambda*, mu*, beta* at the given starred points."""
    radius = torch.sqrt((x_star * L_REF) ** 2 + (y_star * L_REF) ** 2)
    t_dim = (T_REF + t_star * DT_REF).clamp(293.0, 1800.0)

    conductivity = torch.zeros_like(t_star)
    cte = torch.zeros_like(t_star)
    young = torch.zeros_like(t_star)
    poisson = torch.zeros_like(t_star)
    density = torch.zeros_like(t_star)
    specific_heat = torch.zeros_like(t_star)

    for r_min, r_max, k_c, a_c, e_c, v_c, p_c, c_c in _ZONES:
        mask = radius >= r_min if r_max is None else (radius >= r_min) & (radius < r_max)
        if not torch.any(mask):
            continue
        t_zone = t_dim[mask].reshape(-1, 1)
        conductivity[mask] = poly_eval(k_c, t_zone).reshape(-1)
        cte[mask] = poly_eval(a_c, t_zone).reshape(-1)
        young[mask] = poly_eval(e_c, t_zone).reshape(-1)
        poisson[mask] = poly_eval(v_c, t_zone).reshape(-1)
        density[mask] = poly_eval(p_c, t_zone).reshape(-1)
        specific_heat[mask] = poly_eval(c_c, t_zone).reshape(-1)

    conductivity = conductivity.clamp(min=1.0)
    cte = cte.clamp(min=1e-7)
    young = young.clamp(min=1e8)
    poisson = poisson.clamp(min=0.10, max=0.49)
    density = density.clamp(min=100.0)
    specific_heat = specific_heat.clamp(min=50.0)

    e_star = young / E_REF
    cte_star = cte / ALPHA_REF
    return {
        "K_star": conductivity / K_REF,
        "rho_star": density / RHO_REF,
        "cp_star": specific_heat / CP_REF,
        "lam_star": (poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))) * e_star,
        "mu_star": e_star / (2.0 * (1.0 + poisson)),
        "beta_star": (cte_star * e_star) / (1.0 - 2.0 * poisson),
    }


def frozen_properties(inputs, t_star):
    with torch.no_grad():
        return material_properties(
            inputs[:, 0:1].detach(), inputs[:, 1:2].detach(), t_star.detach()
        )
