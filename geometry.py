"""Half-monoblock geometry and collocation sampling.

Domain: x* in [0, 1], y* in [-1, 1], excluding the cooling-channel hole.
Time is sampled non-uniformly: 50% in 0-2 s, 30% in 2-4 s, 20% in 4-10 s.
Forty percent of interior points lie near a material interface.
"""

import numpy as np

import config as cfg

try:
    import deepxde as dde
except ImportError:  # pragma: no cover
    dde = None


def in_domain(x_star, y_star):
    radius = np.sqrt(x_star**2 + y_star**2)
    inside = (
        (x_star >= 0.0) & (x_star <= cfg.X_MAX_STAR)
        & (y_star >= cfg.Y_MIN_STAR) & (y_star <= cfg.Y_MAX_STAR)
    )
    return inside & (radius >= cfg.R_INNER_STAR)


def build_geometry():
    rectangle = dde.geometry.Rectangle(
        [0.0, cfg.Y_MIN_STAR], [cfg.X_MAX_STAR, cfg.Y_MAX_STAR]
    )
    channel = dde.geometry.Disk([0.0, 0.0], cfg.R_INNER_STAR)
    solid = dde.geometry.CSGDifference(rectangle, channel)
    timedomain = dde.geometry.TimeDomain(0.0, cfg.T_STAR_MAX)
    return solid, timedomain, dde.geometry.GeometryXTime(solid, timedomain)


def sample_nonuniform_time(n_points):
    """50% of samples in 0-2 s, 30% in 2-4 s, 20% in 4-10 s."""
    t_break1 = 2.0 / cfg.t_REF
    t_break2 = 4.0 / cfg.t_REF
    n_early = int(0.50 * n_points)
    n_mid = int(0.30 * n_points)
    n_late = n_points - n_early - n_mid
    times = np.concatenate([
        np.random.uniform(0.0, t_break1, n_early),
        np.random.uniform(t_break1, t_break2, n_mid),
        np.random.uniform(t_break2, cfg.T_STAR_MAX, n_late),
    ])
    np.random.shuffle(times)
    return times.astype(np.float32)[:, None]


def _points(xs, ys, ts):
    return np.hstack([
        np.asarray(xs, dtype=np.float32).reshape(-1, 1),
        np.asarray(ys, dtype=np.float32).reshape(-1, 1),
        np.asarray(ts, dtype=np.float32).reshape(-1, 1),
    ])


def _sample_xy(n_points, accept):
    xs, ys = [], []
    count = 0
    while count < n_points:
        batch = max(n_points * 2, 16)
        x_c = np.random.uniform(0.0, cfg.X_MAX_STAR, batch)
        y_c = np.random.uniform(cfg.Y_MIN_STAR, cfg.Y_MAX_STAR, batch)
        mask = accept(x_c, y_c)
        take = min(int(mask.sum()), n_points - count)
        if take:
            xs.append(x_c[mask][:take])
            ys.append(y_c[mask][:take])
            count += take
    return np.concatenate(xs)[:n_points], np.concatenate(ys)[:n_points]


def sample_interior(n_points, bias_fraction=cfg.INTERFACE_BIAS_FRACTION):
    n_biased = int(n_points * bias_fraction)
    n_uniform = n_points - n_biased
    n_per = max(n_biased // len(cfg.INTERFACE_RADII_STAR), 1)

    bias_x, bias_y = [], []
    for radius in cfg.INTERFACE_RADII_STAR:
        def near(xs, ys, r=radius):
            radial = np.sqrt(xs**2 + ys**2)
            return in_domain(xs, ys) & (np.abs(radial - r) < cfg.INTERFACE_ZONE_WIDTH)

        bx, by = _sample_xy(n_per, near)
        bias_x.append(bx)
        bias_y.append(by)

    ux, uy = _sample_xy(max(n_uniform, 1), in_domain)
    xs = np.concatenate(bias_x + [ux])[:n_points]
    ys = np.concatenate(bias_y + [uy])[:n_points]
    if len(xs) < n_points:
        extra_x, extra_y = _sample_xy(n_points - len(xs), in_domain)
        xs = np.concatenate([xs, extra_x])
        ys = np.concatenate([ys, extra_y])
    return _points(xs, ys, sample_nonuniform_time(len(xs)))


def sample_initial(n_points):
    xs, ys = _sample_xy(n_points, in_domain)
    return _points(xs, ys, np.zeros(n_points))


def sample_bc_top(n_points):
    return _points(
        np.random.uniform(0.0, cfg.X_MAX_STAR, n_points),
        np.full(n_points, cfg.Y_MAX_STAR),
        sample_nonuniform_time(n_points),
    )


def sample_bc_bottom(n_points):
    return _points(
        np.random.uniform(0.0, cfg.X_MAX_STAR, n_points),
        np.full(n_points, cfg.Y_MIN_STAR),
        sample_nonuniform_time(n_points),
    )


def sample_bc_left(n_points):
    # Matches the latest sampler: y is drawn over the full height.
    return _points(
        np.zeros(n_points),
        np.random.uniform(cfg.Y_MIN_STAR, cfg.Y_MAX_STAR, n_points),
        sample_nonuniform_time(n_points),
    )


def sample_bc_right(n_points):
    return _points(
        np.full(n_points, cfg.X_MAX_STAR),
        np.random.uniform(cfg.Y_MIN_STAR, cfg.Y_MAX_STAR, n_points),
        sample_nonuniform_time(n_points),
    )


def sample_bc_inner(n_points):
    """Upper quarter of the cooling wall, theta in [0, pi/2]."""
    theta = np.random.uniform(0.0, np.pi / 2, n_points)
    points = _points(
        cfg.R_INNER_STAR * np.cos(theta),
        cfg.R_INNER_STAR * np.sin(theta),
        sample_nonuniform_time(n_points),
    )
    normals = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    return points, normals


def sample_interface(n_points, radius, offset=1e-5):
    theta = np.random.uniform(0.0, np.pi / 2, n_points)
    times = sample_nonuniform_time(n_points)
    minus = _points((radius - offset) * np.cos(theta), (radius - offset) * np.sin(theta), times)
    plus = _points((radius + offset) * np.cos(theta), (radius + offset) * np.sin(theta), times)
    normals = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    return minus, plus, normals


def sample_validation(n_points):
    state = np.random.get_state()
    np.random.seed(999)
    xs, ys = _sample_xy(n_points, in_domain)
    points = _points(xs, ys, sample_nonuniform_time(n_points))
    np.random.set_state(state)
    return points


def prepare_data(counts=None):
    counts = counts or {}

    def n(key, default):
        return counts.get(key, default)

    print("\nPreparing training data...")
    data = {
        "pde": sample_interior(n("N_INTERIOR", cfg.N_INTERIOR)),
        "ic": sample_initial(n("N_IC", cfg.N_IC)),
        "bc_top": sample_bc_top(n("N_BC_TOP", cfg.N_BC_TOP)),
        "bc_bot": sample_bc_bottom(n("N_BC_BOTTOM", cfg.N_BC_BOTTOM)),
        "bc_left": sample_bc_left(n("N_BC_LEFT", cfg.N_BC_LEFT)),
        "bc_right": sample_bc_right(n("N_BC_RIGHT", cfg.N_BC_RIGHT)),
        "validation": sample_validation(n("N_VALIDATION", cfg.N_VALIDATION)),
        "interfaces": [
            sample_interface(n("N_INTERFACE", cfg.N_INTERFACE), radius)
            for radius in cfg.INTERFACE_RADII_STAR
        ],
    }
    inner, normals = sample_bc_inner(n("N_BC_INNER", cfg.N_BC_INNER))
    data["bc_inner"] = inner
    data["bc_inner_normals"] = normals

    print(f"  Interior points (interface-biased): {len(data['pde']):,}")
    print(f"  Initial condition points: {len(data['ic']):,}")
    print(f"  Validation points: {len(data['validation']):,}")
    print("  Time sampling: non-uniform (50% / 30% / 20%)")
    print("Data preparation complete\n")
    return data
