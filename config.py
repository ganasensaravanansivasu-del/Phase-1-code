"""Constants, geometry, and training settings for the W/Cu monoblock PINN.

The latest master formulation uses one network for (T*, u*, v*), a half-height
domain y ∈ [-14, 14] mm, top-surface heat flux only, and insulated bottom and
right walls.
"""

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Geometry (metres)
# ---------------------------------------------------------------------------
R_INNER = 6.0e-3
R_CuCrZr = 7.5e-3
R_Cu = 8.25e-3
R_FGM1 = 9.0e-3
R_FGM2 = 9.75e-3
R_FGM3 = 10.5e-3

X_MAX = 14.0e-3
Y_MIN = -14.0e-3
Y_MAX = 14.0e-3

INTERFACE_RADII = (R_CuCrZr, R_Cu, R_FGM1, R_FGM2, R_FGM3)

# ---------------------------------------------------------------------------
# Reference scales
# ---------------------------------------------------------------------------
L_REF = 14.0e-3
T_REF = 293.0
DT_REF = 1500.0
K_REF = 200.0
RHO_REF = 15000.0
CP_REF = 200.0
E_REF = 2.0e11
ALPHA_REF = 1.0e-5
U_REF = ALPHA_REF * DT_REF * L_REF

# Time scale chosen so that the Fourier number equals 1.
t_REF = (RHO_REF * CP_REF * L_REF**2) / K_REF

R_INNER_STAR = R_INNER / L_REF
R_CuCrZr_STAR = R_CuCrZr / L_REF
R_Cu_STAR = R_Cu / L_REF
R_FGM1_STAR = R_FGM1 / L_REF
R_FGM2_STAR = R_FGM2 / L_REF
R_FGM3_STAR = R_FGM3 / L_REF
INTERFACE_RADII_STAR = (
    R_CuCrZr_STAR, R_Cu_STAR, R_FGM1_STAR, R_FGM2_STAR, R_FGM3_STAR
)

X_MAX_STAR = X_MAX / L_REF       # 1.0
Y_MIN_STAR = Y_MIN / L_REF       # -1.0
Y_MAX_STAR = Y_MAX / L_REF       # +1.0

# ---------------------------------------------------------------------------
# Boundary data
# ---------------------------------------------------------------------------
Q_TOP = 10.0e6
T_COOL = 293.0
T_COOL_STAR = (T_COOL - T_REF) / DT_REF
Q_TOP_STAR = Q_TOP * L_REF / (K_REF * DT_REF)
FO_INV = 1.0

T_MAX = 10.0
T_STAR_MAX = T_MAX / t_REF

# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
HIDDEN_LAYERS = 4
HIDDEN_NEURONS = 96
DROPOUT_RATE = 0.1
FF_SIGMA = [1.0, 5.0, 10.0]
FF_FEATURES = 96                 # embedding dim = 2 * 96 * 3 = 576

# ---------------------------------------------------------------------------
# Collocation
# ---------------------------------------------------------------------------
N_INTERIOR = 20000
N_IC = 2000
N_BC_TOP = 800
N_BC_BOTTOM = 800
N_BC_INNER = 1000
N_BC_LEFT = 600
N_BC_RIGHT = 600
N_INTERFACE = 500
N_VALIDATION = 1000
PDE_BATCH_SIZE = 2000

INTERFACE_BIAS_FRACTION = 0.40
INTERFACE_ZONE_WIDTH = 0.015

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
N_EPOCHS_ADAM = 15000
N_EPOCHS_LBFGS = 2000
N_EPOCHS_TOTAL = N_EPOCHS_ADAM + N_EPOCHS_LBFGS

LR_ADAM = 1e-3
LR_ADAM_MIN = 1e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0

SWA_START = 12000
SWA_LR = 5e-5
SWA_FREQ = 100
N_ADAM_AFTER_SWA = 100

CURRICULUM_STAGES = {
    1: {"start": 1, "end": 3000, "losses": ["ic", "thermal_bc", "elastic_bc"]},
    2: {"start": 3000, "end": 8000, "losses": ["ic", "thermal_bc", "elastic_bc", "thermal_pde", "elastic_pde"]},
    3: {"start": 8000, "end": 15000, "losses": ["ic", "thermal_bc", "elastic_bc", "thermal_pde", "elastic_pde", "interface"]},
    4: {"start": 15000, "end": 17000, "losses": ["ic", "thermal_bc", "elastic_bc", "thermal_pde", "elastic_pde", "interface"]},
}

VAL_EVAL_EVERY = 10

STAGE1_LOSS_THRESHOLD = 5e-3
STAGE1_RATIO_THRESHOLD = 7.0

STAGE2_LOSS_THRESHOLD = 1e-3
STAGE2_RATIO_THRESHOLD = 7.0
STAGE2_CONVERGE_EPOCHS = 10

LBFGS_LOSS_THRESHOLD = 5e-5
LBFGS_RATIO_THRESHOLD = 7.0
LBFGS_CONVERGE_EPOCHS = 10

INTERFACE_NORM_WARMUP = 500
INTERFACE_NORM_EPSILON = 1e-6

SAVE_EVERY = 50
CKPT_DIR = "checkpoints"
RESULTS_DIR = "./results"
FIELD_TIMES = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def print_config():
    print("\n" + "=" * 70)
    print("  PINN CONFIGURATION (DeepXDE rewrite of the latest master code)")
    print("=" * 70)
    print(f"  X domain: [0, {X_MAX * 1e3:.1f}] mm")
    print(f"  Y domain: [{Y_MIN * 1e3:.1f}, {Y_MAX * 1e3:.1f}] mm")
    print("  Dimensionless: x* ∈ [0, 1], y* ∈ [-1, +1]")
    print(f"  Top heat flux: {Q_TOP / 1e6:.1f} MW/m²   Q* = {Q_TOP_STAR:.4f}")
    print("  Bottom / right: insulated")
    print("  Left: symmetry")
    print(f"  Inner wall: convection, T_cool = {T_COOL:.0f} K")
    print(f"  Network: {HIDDEN_LAYERS} × {HIDDEN_NEURONS}, dropout {DROPOUT_RATE:.0%}")
    print(f"  Fourier features: {len(FF_SIGMA)} scales × {FF_FEATURES}")
    print(f"  Interior points: {N_INTERIOR:,}  (PDE batch {PDE_BATCH_SIZE:,})")
    print("  Time sampling: 50% in 0–2 s, 30% in 2–4 s, 20% in 4–10 s")
    print(f"  t_ref = {t_REF:.3f} s,  t* max = {T_STAR_MAX:.3f}")
    print("=" * 70 + "\n")


def smoke_overrides():
    """Reduced sizes for a short verification run."""
    return {
        "N_INTERIOR": 64,
        "N_IC": 16,
        "N_BC_TOP": 8,
        "N_BC_BOTTOM": 8,
        "N_BC_INNER": 12,
        "N_BC_LEFT": 8,
        "N_BC_RIGHT": 8,
        "N_INTERFACE": 8,
        "N_VALIDATION": 16,
        "PDE_BATCH_SIZE": 32,
        "N_EPOCHS_ADAM": 2,
        "N_EPOCHS_LBFGS": 0,
        "SWA_START": 10**9,
        "SAVE_EVERY": 10**9,
        "VAL_EVAL_EVERY": 1,
    }
