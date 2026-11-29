"""Native-pixel multistart fit with the adopted parameter bounds and support tests."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
import native
START_ALPHAS = (-12., -3., -.5, .5, 3., 12.)
START_WIDTH_FACTORS = (.7, 1., 1.4)
STD_FLOOR_PIXELS = .5
SKEW_START_PAIRS = ((0., 0.), (-3., 3.), (3., -3.), (-3., -3.), (3., 3.),
                    (-1., 1.), (1., -1.), (-1., -1.), (1., 1.),
                    (-6., 6.), (6., -6.), (-6., -6.), (6., 6.))
WIDTH_START_FACTORS = (.7, 1., 1.4)
def gaussian_seed(data):
    base = native.baseline_initial(data)
    x = data["wave"] - float(data["wave0"])
    good = data["good"]
    near = good & (np.abs(x) <= 6.)
    centre = float(x[np.flatnonzero(near)[np.argmax(data["residual"][near])]])
    floor = float(data["legacy_sigma_floor_A"])
    top = native.SIGMA_MAX_KMS * float(data["wave0"]) / native.C_KMS
    bound = native.SINGLE_LOCATION_KMS * float(data["wave0"]) / native.C_KMS
    b = float(data["baseline_limit"])
    low, high = np.array([0., -bound, floor, -b, -b]), np.array([np.inf, bound, top, b, b])
    def predict(q):
        area, mu, sigma, baseline, slope = q
        masses = ndtr((data["upper_edges"] - float(data["wave0"]) - mu) / sigma)
        masses -= ndtr((data["lower_edges"] - float(data["wave0"]) - mu) / sigma)
        return area * masses / data["dlam"] + baseline + slope * x / native.BASELINE_REFERENCE_A
    solutions = []
    for factor in (1.05, 2., 4.):
        width = min(top * .95, floor * factor)
        area = max(float(np.max(data["residual"][near]) - base[0]), .1 * float(data["optimizer_scale"]))
        q = np.array([area * width * np.sqrt(2 * np.pi), centre, width, *base])
        q = np.clip(q, low + 1e-9, high - 1e-9)
        result = least_squares(lambda z: ((predict(z) - data["residual"]) * np.sqrt(data["weight"]))[good],
                               q, bounds=(low, high), max_nfev=native.LS_MAX_NFEV, x_scale="jac",
                               ftol=native.LS_TOLERANCE, xtol=native.LS_TOLERANCE, gtol=native.LS_TOLERANCE)
        solutions.append((float(result.fun @ result.fun), result))
    chi2, result = min(solutions, key=lambda item: item[0])
    return dict(parameters=result.x, chi2=chi2, success=bool(result.success))


def fresh_seeds(data, kind, gaussian):
    geometry = native.geometry(data, kind)
    base = native.baseline_initial(data)
    gp = gaussian["parameters"]
    centre, width = float(gp[1]), max(float(gp[2]), geometry["floor"])
    x = data["wave"] - float(data["wave0"])
    near = data["good"] & (np.abs(x) <= 6.)
    height = data["residual"] - base[0] - base[1] * x / native.BASELINE_REFERENCE_A
    area = max(float(np.max(height[near])), .1 * geometry["scale"]) * 2 * np.sqrt(2 * np.pi)
    seeds = []
    def add(label, parameters):
        seeds.append((label, native.from_physical(np.asarray(parameters), kind, geometry)))
    if kind == "skew":
        add("gaussian_embedding", [gp[0], centre, width, 0., *base])
        for alpha in START_ALPHAS:
            delta = alpha / np.sqrt(1 + alpha**2)
            for factor in START_WIDTH_FACTORS:
                omega = width * factor / np.sqrt(1 - 2 * delta**2 / np.pi)
                add(f"alpha{alpha:g}_width{factor:g}",
                    [gp[0], centre - omega * delta * np.sqrt(2 / np.pi), omega, alpha, *base])
        add("valid_peak_reference", [area, centre, max(geometry["floor"], 1.), 0., *base])
    return seeds

def width_moment_factor(skew_parameter):
    alpha = np.sqrt(2.) * skew_parameter
    delta = alpha / np.sqrt(1 + alpha**2)
    return np.sqrt(1 - 2 * delta**2 / np.pi)


def physical_parameters(q, geometry, std_floor):
    """Enforce the existing component-moment floor by a smooth width map.

    Other parameters retain the frozen double-skew geometry. Native pixel
    integrals and the likelihood are unchanged. Each width fraction spans
    exactly [std_floor / moment_factor(s), maximum omega], so the old
    nonlinear minimum-width constraint becomes an ordinary [0, 1] bound.
    """
    trial = np.asarray(q, dtype=float).copy()
    maximum = native.DS_OMEGA_MAX_PIXELS * geometry["step"]
    for width_index, skew_index in ((2, 3), (6, 7)):
        minimum = std_floor / width_moment_factor(trial[skew_index])
        trial[width_index] = minimum + trial[width_index] * (maximum - minimum)
    return native.to_physical(trial, "double_skew", geometry)


def optimizer_parameters(parameters, geometry, std_floor):
    q = native.from_physical(np.asarray(parameters), "double_skew", geometry)
    maximum = native.DS_OMEGA_MAX_PIXELS * geometry["step"]
    for width_index, skew_index in ((2, 3), (6, 7)):
        minimum = std_floor / width_moment_factor(q[skew_index])
        q[width_index] = np.clip((q[width_index] - minimum) / (maximum - minimum), 0., 1.)
    return q


def make_seeds(data, double, legacy_parameters):
    geometry = native.geometry(data, "double_skew")
    std_floor = STD_FLOOR_PIXELS * float(data["step"])
    seeds = []
    def add(label, parameters):
        q = optimizer_parameters(parameters, geometry, std_floor)
        if not any(np.allclose(q, previous[1], rtol=0, atol=1e-9) for previous in seeds):
            seeds.append((label, q))
    if legacy_parameters is not None:
        add("previous_double_skew", legacy_parameters)
    p = np.asarray(double["parameters"])
    for factor in WIDTH_START_FACTORS:
        for s1, s2 in SKEW_START_PAIRS:
            parts = []
            for area, mean, sigma, skew in ((p[0], p[1], p[2], s1), (p[3], p[4], p[5], s2)):
                omega = sigma * factor / width_moment_factor(skew)
                alpha = np.sqrt(2.) * skew
                delta = alpha / np.sqrt(1 + alpha**2)
                xi = mean - omega * delta * np.sqrt(2 / np.pi)
                amplitude = area * float(data["step"]) * np.sqrt(2.) / (np.pi * omega)
                parts.append((xi, amplitude, omega, skew))
            parts.sort(key=lambda part: part[0])
            a, b = parts
            add(f"double_embedding_width{factor:g}_s{s1:g}_{s2:g}",
                [a[1], b[0] - a[0], a[2], a[3], b[1], (a[0] + b[0]) / 2,
                 b[2], b[3], p[-2], p[-1]])
    return seeds, geometry, std_floor


def parameterization(data, original):
    kind = original["model"]
    geom = native.geometry(data, kind)
    low, high = geom["lower"].copy(), geom["upper"].copy()
    names = geom["names"].copy()
    if kind == "skew":
        q_of = lambda p: native.from_physical(p, kind, geom)
        p_of = lambda q: native.to_physical(q, kind, geom)
        seeds = [("adopted", q_of(original["parameters"]))]
        seeds += fresh_seeds(data, kind, gaussian_seed(data))
    else:
        double = original["double_initializer"]
        seeds, _, floor = make_seeds(data, double, original["parameters"])
        q_of = lambda p: optimizer_parameters(p, geom, floor)
        p_of = lambda q: physical_parameters(q, geom, floor)
        low[[2, 6]], high[[2, 6]] = 0., 1.
        names[2], names[6] = "width_fraction1", "width_fraction2"
        # Positive residual backgrounds can be absorbed by a broad component
        # when the baseline is fixed. Include both component orderings.
        for broad in (0, 1):
            for skew in (-1.5, 0., 1.5):
                trial = seeds[0][1].copy()
                amplitude, width, shape = (0, 2, 3) if broad == 0 else (4, 6, 7)
                trial[width], trial[shape] = .86, skew
                trial[amplitude] = np.clip(.8, 1e-8, high[amplitude])
                seeds.append((f"broad_c{broad+1}_{skew:g}", trial))
    return low, high, names, p_of, q_of, seeds


def refit(data, original, setup, variant, previous_zero):
    low, high, names, p_of, q_of, original_seeds = setup
    kind = original["model"]
    nfree = len(low) - {"linear": 0, "flat": 1, "zero": 2}[variant]
    low, high = low[:nfree], high[:nfree]
    good = data["good"]
    root_weight = np.sqrt(data["weight"][good])
    def physical(active):
        return p_of(np.pad(active, (0, len(names)-nfree)))
    def residual(active):
        prediction = native.pixel_model(data, physical(active), kind)
        return root_weight * (prediction[good] - data["residual"][good])
    seeds = list(original_seeds)
    if previous_zero is not None:
        seeds.insert(0, ("embedded_zero", q_of(previous_zero["parameters"])))
    candidates, endpoints = [], []
    for name, start in seeds:
        initial = np.clip(start[:nfree], low + 1e-10, high - 1e-10)
        solution = least_squares(residual, initial, bounds=(low, high), x_scale="jac",
                                 max_nfev=500, ftol=3e-10, xtol=3e-10, gtol=3e-10)
        p = physical(solution.x)
        _, masses = native.pixel_parts(data, p, kind)
        coverage = masses[:, good].sum(axis=1)
        loss = float(solution.fun @ solution.fun)
        eligible = np.min(coverage) >= original["coverage_floor"] - native.SUPPORT_TOLERANCE
        endpoints.append(dict(seed=name, chi2=loss, success=bool(solution.success),
                              coverage_accepted=bool(eligible), nfev=solution.nfev))
        if solution.success and eligible:
            candidates.append((loss, name, solution, coverage))
    if not candidates:
        raise RuntimeError(f"No feasible converged {kind} endpoint for {variant}")
    loss, best_name, winner, coverage = min(candidates, key=lambda item: item[0])
    normalized = winner.jac / np.maximum(np.linalg.norm(winner.jac, axis=0), 1e-30)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * native.RANK_TOLERANCE))
    near = []
    for name, v, lo, hi in zip(names, winner.x, low, high):
        if np.isfinite(hi):
            if v-lo < native.BOUNDARY_FRACTION*(hi-lo): near.append(name + ":lower")
            if hi-v < native.BOUNDARY_FRACTION*(hi-lo): near.append(name + ":upper")
    result = dict(status="COMPLETED", model=kind, baseline_mode=variant, parameters=physical(winner.x),
                  parameter_names=original["parameter_names"], fixed_parameters=original["parameter_names"][nfree:],
                  n_free_parameters=nfree, optimizer_converged=True, chi2=loss,
                  coverage_floor=original["coverage_floor"], component_coverage=coverage,
                  near_bounds=near, best_start=best_name, n_starts=len(seeds),
                  n_converged_feasible=len(candidates), endpoints=endpoints, scaled_jacobian_rank=rank,
                  jacobian_condition=(singular[0]/singular[-1] if singular[-1] > 0 else None))
    result, prediction = native.decorate(data, result)
    # The frozen decoration function counts the full vector, including its
    # fixed baseline slots. Use only free quantities for dof and rank flags.
    result["dof"] = result["n_good"] - nfree
    if rank == nfree and "LOCAL_PARAMETER_RANK_DEFICIENT" in result["quality_flags"]:
        result["quality_flags"].remove("LOCAL_PARAMETER_RANK_DEFICIENT")
    if any(not e["success"] and e["coverage_accepted"] and e["chi2"] < loss-.01 for e in endpoints):
        result["quality_flags"].append("LOWER_CHI2_NONCONVERGED_TRIAL")
    result["component_std_min_A"] = (float(data["legacy_sigma_floor_A"]) if kind == "skew" else .5*float(data["step"]))
    assert all(c["std_A"] >= result["component_std_min_A"] - 1e-8 for c in result["component_audit"])
    assert variant == "linear" or result["slope_per_25A"] == 0.
    assert variant != "zero" or result["baseline"] == 0.
    return result, prediction
