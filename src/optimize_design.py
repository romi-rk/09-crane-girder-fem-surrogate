"""Surrogate based design optimisation of the crane box girder.

Task: for a given span and hoist capacity, find the lightest girder that meets
deflection, stress, buckling and frequency requirements. The Gaussian process
surrogates replace FEM inside the optimiser; the uncertainty of the GP is used to
make every constraint conservative. The optimum is rounded to commercial plate
thicknesses and then verified with CalculiX.

The requirement values below are simplified screening values chosen for this
demonstration. They are NOT a proof according to EN 13001 or any other standard.
"""
from __future__ import annotations

import json
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution

from generate_dataset import BOUNDS, INPUTS, OUTPUTS
from girder_model import GirderDesign
import provenance
from run_fem import CCX, run_design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

DEFLECTION_RATIO = 750      # deflection <= L / 750
STRESS_LIMIT = 240.0        # MPa, about 355 / (1.10 * 1.34): S355, resistance and load factor
BUCKLING_MIN = 2.0          # linear buckling factor on the design load
F_VERT_MIN = 3.0            # Hz
F_LAT_MIN = 2.0             # Hz
Z95 = 1.645                 # one sided 95 % confidence on the GP prediction
PLATES = np.array([6, 8, 10, 12, 15, 20, 25, 30], dtype=float)

GP = {o: joblib.load(os.path.join(RES, "models", f"gp_{o}.joblib")) for o in OUTPUTS}
with open(os.path.join(RES, "models", "calibration.json")) as _f:
    STD_SCALE = json.load(_f)          # from cross validation in train_surrogates.py


def predict(X: np.ndarray):
    """GP mean and std in log space for every output. X has the columns of INPUTS."""
    out = {}
    for o, m in GP.items():
        mu, sd = m[-1].predict(m[:-1].transform(X), return_std=True)
        out[o] = (mu, sd * STD_SCALE[o])
    return out


def conservative(pred: dict) -> dict:
    """Upper bound for quantities with a maximum limit, lower bound for minimum limits."""
    up = lambda o: np.exp(pred[o][0] + Z95 * pred[o][1])
    lo = lambda o: np.exp(pred[o][0] - Z95 * pred[o][1])
    return dict(deflection_mm=up("deflection_mm"), sigma_vm_mpa=up("sigma_vm_mpa"),
                buckling_factor=lo("buckling_factor"), f_vert_hz=lo("f_vert_hz"), f_lat_hz=lo("f_lat_hz"))


def utilisation(vals: dict, span: float) -> dict:
    """Utilisation per requirement; <= 1 means fulfilled."""
    return dict(deflection=vals["deflection_mm"] / (span / DEFLECTION_RATIO),
                stress=vals["sigma_vm_mpa"] / STRESS_LIMIT,
                buckling=BUCKLING_MIN / vals["buckling_factor"],
                f_vert=F_VERT_MIN / vals["f_vert_hz"],
                f_lat=F_LAT_MIN / vals["f_lat_hz"])


def ratios_to_X(z: np.ndarray, span: float, cap: float) -> np.ndarray:
    """z columns: L/h, b/h, t_web, t_flange, diaphragm spacing  ->  INPUTS matrix."""
    h = span / z[:, 0]
    return np.column_stack([np.full(len(z), span), h, z[:, 1] * h, z[:, 2], z[:, 3], np.full(len(z), cap), z[:, 4]])


def mass_of(X: np.ndarray) -> np.ndarray:
    return np.array([GirderDesign(**dict(zip(INPUTS, x))).mass_t() for x in X])


def _de(span, cap, fixed, seed, maxiter):
    """Differential evolution over the free variables; `fixed` holds plate thicknesses or None."""
    keys = ["span_to_height", "width_to_height", "t_web", "t_flange", "diaphragm_spacing"]
    free = [i for i, k in enumerate(keys) if not (fixed and k in fixed)]
    bounds = [BOUNDS[keys[i]] for i in free]

    def full(zf):
        z = np.empty((zf.shape[0], len(keys)))
        for j, i in enumerate(free):
            z[:, i] = zf[:, j]
        for k, v in (fixed or {}).items():
            z[:, keys.index(k)] = v
        return z

    def objective(zT):
        X = ratios_to_X(full(np.atleast_2d(zT.T)), span, cap)
        u = utilisation(conservative(predict(X)), span)
        viol = sum(np.maximum(0.0, v - 1.0) for v in u.values())
        return mass_of(X) * (1.0 + 20.0 * viol)

    r = differential_evolution(objective, bounds, seed=seed, maxiter=maxiter, popsize=25, tol=1e-8,
                               vectorized=True, updating="deferred", polish=False)
    return ratios_to_X(full(r.x[None, :]), span, cap)[0], float(r.fun)


def feasible(x) -> bool:
    u = utilisation(conservative(predict(x[None, :])), x[0])
    return all(float(v[0]) <= 1.0 for v in u.values())


def practical(x: np.ndarray) -> np.ndarray:
    """Round h and b up to 10 mm and use a diaphragm spacing that divides the span."""
    x = x.copy()
    x[1] = np.ceil(x[1] / 10) * 10
    x[2] = np.ceil(x[2] / 10) * 10
    x[6] = x[0] / max(1, round(x[0] / x[6]))
    return x


def optimise(span: float, cap: float, seed: int = 0, maxiter: int = 200) -> np.ndarray:
    """Two stage optimisation.

    1. continuous: all five variables free (plate thicknesses as real numbers)
    2. discrete: web and flange plates restricted to stock thicknesses around the
       continuous optimum; height, width and diaphragm spacing re optimised for every
       combination, the lightest feasible combination wins.
    """
    x_c, _ = _de(span, cap, None, seed, maxiter)
    near = lambda t: sorted({float(PLATES[max(0, np.searchsorted(PLATES, t) - 1)]),
                             float(PLATES[min(len(PLATES) - 1, np.searchsorted(PLATES, t))]),
                             float(PLATES[min(len(PLATES) - 1, np.searchsorted(PLATES, t) + 1)])})
    best = None
    for tw in near(x_c[3]):
        for tf in near(x_c[4]):
            if not (BOUNDS["t_web"][0] <= tw <= BOUNDS["t_web"][1] and BOUNDS["t_flange"][0] <= tf <= BOUNDS["t_flange"][1]):
                continue
            x, _ = _de(span, cap, {"t_web": tw, "t_flange": tf}, seed, maxiter)
            x = practical(x)
            if feasible(x):
                m = mass_of(x[None, :])[0]
                if best is None or m < best[0]:
                    best = (m, x)
    return best[1], x_c


def describe(x):
    return {k: float(v) for k, v in zip(INPUTS, x)}


def main(span=20000.0, cap=16.0):
    os.makedirs(FIG, exist_ok=True)
    report = dict(task=dict(span_mm=span, capacity_t=cap, deflection_limit_mm=span / DEFLECTION_RATIO,
                            stress_limit_mpa=STRESS_LIMIT, buckling_min=BUCKLING_MIN, f_vert_min_hz=F_VERT_MIN,
                            f_lat_min_hz=F_LAT_MIN))

    # reference: a conventional first guess (L/h = 16, b = h/2, 8 mm web, 20 mm flanges)
    h0 = span / 16
    base = np.array([span, h0, h0 / 2, 8.0, 20.0, cap, 2000.0])

    t0 = time.time()
    x_opt, x_cont = optimise(span, cap)
    t_opt = time.time() - t0
    report["optimiser_time_s"] = t_opt
    report["continuous_optimum"] = dict(design=describe(x_cont), mass_t=float(mass_of(x_cont[None, :])[0]))

    work = os.path.join(ROOT, "runs", "optimum")
    rows = {}
    for name, x in (("baseline", base), ("optimum", x_opt)):
        d = GirderDesign(**describe(x))
        p = predict(x[None, :])
        fem = run_design(d, work, job=name)
        fem_fine = run_design(d, work, job=name + "_fine", es=75.0)
        rows[name] = dict(design=describe(x), mass_t=d.mass_t(),
                          surrogate={o: float(np.exp(p[o][0][0])) for o in OUTPUTS},
                          surrogate_std_log={o: float(p[o][1][0]) for o in OUTPUTS},
                          fem={o: fem[o] for o in OUTPUTS}, fem_fine_75mm={o: fem_fine[o] for o in OUTPUTS},
                          utilisation_fem_fine={k: float(v) for k, v in utilisation(fem_fine, span).items()})
        print(name, round(d.mass_t(), 3), "t", {o: round(fem_fine[o], 2) for o in OUTPUTS})
    report.update(rows)
    report["mass_saving_pct"] = 100 * (1 - rows["optimum"]["mass_t"] / rows["baseline"]["mass_t"])

    chart = design_chart(work)
    report["design_chart"] = chart
    report["environment"] = provenance.environment(CCX)
    report["models_provenance"] = os.path.join("results", "models", "provenance.json")
    with open(os.path.join(RES, "optimisation.json"), "w") as f:
        json.dump(report, f, indent=2)
    plot_utilisation(report, span)
    print("mass saving", report["mass_saving_pct"], "optimiser time", t_opt)


def plot_utilisation(rep, span):
    names = ["deflection", "stress", "buckling", "f_vert", "f_lat"]
    labels = ["Deflection\n≤ L/750", "Stress\n≤ 240 MPa", "Buckling\nfactor ≥ 2", "f vertical\n≥ 3 Hz", "f lateral\n≥ 2 Hz"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(names))
    for i, (n, c) in enumerate((("baseline", "#9e9e9e"), ("optimum", "#55A868"))):
        v = [rep[n]["utilisation_fem_fine"][k] for k in names]
        lab = f"{'Conventional first guess' if n == 'baseline' else 'Surrogate optimum'}: {rep[n]['mass_t']:.2f} t"
        ax.bar(x + (i - 0.5) * 0.38, v, 0.38, color=c, label=lab)
        for xi, vi in zip(x + (i - 0.5) * 0.38, v):
            ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=8)
    ax.axhline(1.0, color="#C44E52", ls="--", lw=1.2)
    ax.text(len(names) - 0.6, 1.03, "limit", color="#C44E52", fontsize=8)
    ax.set_ylim(0, 1.3)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Utilisation (FEM, 75 mm mesh)")
    t = rep["task"]
    ax.set_title(f"Lightest girder for L = {t['span_mm'] / 1000:.0f} m, {t['capacity_t']:.0f} t, checked with FEM")
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "optimum_utilisation.png"), dpi=150)


def design_chart(work):
    spans = np.arange(10000, 25001, 2500.0)
    caps = [5, 10, 16, 25, 32]
    res = {}
    t0 = time.time()
    for cap in caps:
        res[cap] = []
        for L in spans:
            x, _ = optimise(L, cap, maxiter=100)
            res[cap].append(dict(span=float(L), mass_t=float(mass_of(x[None, :])[0]), design=describe(x)))
    t_chart = time.time() - t0
    # FEM spot checks of three chart points
    checks = []
    for cap, i in ((5, 1), (16, 4), (32, 6)):
        x = np.array([res[cap][i]["design"][k] for k in INPUTS])
        fem = run_design(GirderDesign(**describe(x)), work, job=f"chart_{cap}_{i}")
        u = utilisation(fem, x[0])
        checks.append(dict(capacity_t=cap, span=float(x[0]), max_utilisation_fem=float(max(u.values())),
                           governing=max(u, key=u.get)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cap, c in zip(caps, plt.cm.viridis(np.linspace(0.1, 0.9, len(caps)))):
        ax.plot(spans / 1000, [r["mass_t"] for r in res[cap]], "o-", color=c, label=f"{cap} t")
    for ch in checks:
        m = [r for r in res[ch["capacity_t"]] if r["span"] == ch["span"]][0]["mass_t"]
        ax.plot(ch["span"] / 1000, m, "s", mfc="none", mec="#C44E52", ms=12, mew=1.5)
    ax.plot([], [], "s", mfc="none", mec="#C44E52", ms=10, label="checked with FEM")
    ax.set_xlabel("Span [m]")
    ax.set_ylabel("Minimum girder mass [t]")
    ax.set_title(f"Design chart from the surrogate: {len(caps) * len(spans)} optimisations in {t_chart / 60:.1f} min")
    ax.legend(title="Capacity", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "design_chart.png"), dpi=150)
    return dict(time_s=t_chart, curves={str(k): v for k, v in res.items()}, fem_checks=checks)


if __name__ == "__main__":
    main()
