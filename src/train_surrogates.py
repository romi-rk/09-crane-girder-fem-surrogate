"""Train and compare surrogate models for the crane girder FEM results.

Models
  * BEAM   analytical Timoshenko beam theory (physics baseline, no data needed;
           not available for the buckling factor)
  * RSM    quadratic response surface (classical DoE metamodel), ridge regularised
  * GP     Gaussian process, Matern 5/2 kernel with one length scale per input
  * MLP    small neural network (two hidden layers)
All data driven models work on log transformed inputs and outputs.

Outputs: results/metrics.json, results/models/*.joblib, results/figures/*.png
"""
from __future__ import annotations

import json
import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from generate_dataset import INPUTS, OUTPUTS
import provenance
from features import physics_features
from girder_model import GirderDesign
from verify_model import beam_theory

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
MOD = os.path.join(RES, "models")

LABELS = {"deflection_mm": "Midspan deflection [mm]", "sigma_vm_mpa": "Max von Mises bottom flange [MPa]",
          "buckling_factor": "Linear buckling factor [-]", "f_vert_hz": "1st vertical frequency [Hz]",
          "f_lat_hz": "1st lateral frequency [Hz]"}
SHORT = {"deflection_mm": "Deflection", "sigma_vm_mpa": "Stress", "buckling_factor": "Buckling",
         "f_vert_hz": "f vertical", "f_lat_hz": "f lateral"}
NICE_IN = {"span": "Span L", "web_height": "Web height h", "flange_width": "Flange width b", "t_web": "t web",
           "t_flange": "t flange", "capacity_t": "Capacity", "diaphragm_spacing": "Diaphragm spacing"}


def make_model(kind: str, seed: int = 0):
    log = FunctionTransformer(np.log)
    if kind == "GP_PHYS":
        n = 15
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(n), length_scale_bounds=(1e-2, 1e4), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1e-1))
        return make_pipeline(FunctionTransformer(physics_features), StandardScaler(),
                             GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=4, random_state=seed))
    if kind == "RSM":
        return make_pipeline(log, StandardScaler(), PolynomialFeatures(2), RidgeCV(alphas=np.logspace(-6, 2, 30)))
    if kind == "GP":
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(len(INPUTS)), length_scale_bounds=(1e-2, 1e3), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1e-1))
        return make_pipeline(log, StandardScaler(), GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=4, random_state=seed))
    if kind == "MLP":
        return make_pipeline(log, StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", solver="lbfgs",
                                                                  alpha=1e-2, max_iter=5000, random_state=seed))
    raise ValueError(kind)


def errors(y_true, y_pred) -> dict:
    rel = np.abs(y_pred / y_true - 1) * 100
    return dict(R2=float(r2_score(y_true, y_pred)), MAPE_pct=float(rel.mean()),
                P95_pct=float(np.percentile(rel, 95)), MAX_pct=float(rel.max()))


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(MOD, exist_ok=True)
    tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
    te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
    Xtr, Xte = tr[INPUTS].values, te[INPUTS].values
    print(f"train {len(tr)} samples, test {len(te)} samples")

    metrics = {"n_train": len(tr), "n_test": len(te),
               "fem_time_mean_s": float(pd.concat([tr, te])["fem_time_s"].mean()), "models": {}}

    # physics baseline
    bt = pd.DataFrame([beam_theory(GirderDesign(**{k: r[k] for k in INPUTS})) for _, r in te.iterrows()])
    metrics["models"]["BEAM"] = {o: errors(te[o].values, bt[o].values) for o in OUTPUTS if o in bt}

    preds, stds, fitted = {}, {}, {}
    for kind in ("RSM", "GP", "GP_PHYS", "MLP"):
        metrics["models"][kind] = {}
        for o in OUTPUTS:
            m = make_model(kind)
            t0 = time.time()
            m.fit(Xtr, np.log(tr[o].values))
            fit_t = time.time() - t0
            if kind.startswith("GP"):
                Xt = m[:-1].transform(Xte)
                mu, sd = m[-1].predict(Xt, return_std=True)
                stds[kind, o] = sd
            else:
                mu = m.predict(Xte)
            preds[kind, o] = np.exp(mu)
            metrics["models"][kind][o] = errors(te[o].values, preds[kind, o])
            metrics["models"][kind][o]["fit_time_s"] = fit_t
            fitted[kind, o] = m
            print(kind, SHORT[o], {k: round(v, 3) for k, v in metrics["models"][kind][o].items()})

    # Model choice per output, made with 5 fold cross validation on the TRAINING data
    # only (the test set stays untouched until the final check).
    sel, cv = {}, {}
    for o in OUTPUTS:
        cv[o] = {}
        for kind in ("GP", "GP_PHYS"):
            errs = []
            for itr, iva in KFold(5, shuffle=True, random_state=0).split(Xtr):
                m = make_model(kind)
                m.fit(Xtr[itr], np.log(tr[o].values[itr]))
                errs.append(np.abs(np.exp(m.predict(Xtr[iva])) / tr[o].values[iva] - 1).mean() * 100)
            cv[o][kind] = float(np.mean(errs))
        sel[o] = min(cv[o], key=cv[o].get)
    metrics["cv_mape_pct"] = cv
    metrics["selected_model"] = sel
    print("selected surrogate per output:", sel)

    # Uncertainty calibration. A GP trained on few points is often over confident.
    # 5 fold cross validation on the TRAINING data gives a scale factor for the GP
    # standard deviation so that 95 % of the CV residuals fall inside +/- 1.96 sigma.
    # The test set is only used afterwards to check the result.
    calib = {}
    for o in OUTPUTS:
        z = []
        for itr, iva in KFold(5, shuffle=True, random_state=0).split(Xtr):
            m = make_model(sel[o])
            m.fit(Xtr[itr], np.log(tr[o].values[itr]))
            mu, sd = m[-1].predict(m[:-1].transform(Xtr[iva]), return_std=True)
            z.append((np.log(tr[o].values[iva]) - mu) / sd)
        calib[o] = float(max(1.0, np.quantile(np.abs(np.concatenate(z)), 0.95) / 1.96))
    metrics["std_scale_factor"] = calib
    with open(os.path.join(MOD, "calibration.json"), "w") as f:
        json.dump(calib, f, indent=2)
    for o in OUTPUTS:
        stds[sel[o], o] = stds[sel[o], o] * calib[o]
    metrics["models"]["SELECTED"] = {o: metrics["models"][sel[o]][o] for o in OUTPUTS}

    # share of test points inside the calibrated 95 % interval
    metrics["gp_coverage_95"] = {}
    for o in OUTPUTS:
        lo = np.exp(np.log(preds[sel[o], o]) - 1.96 * stds[sel[o], o])
        hi = np.exp(np.log(preds[sel[o], o]) + 1.96 * stds[sel[o], o])
        metrics["gp_coverage_95"][o] = float(np.mean((te[o].values >= lo) & (te[o].values <= hi)))

    # prediction speed of the surrogate set (all five outputs) vs FEM
    big = np.repeat(Xte, 200, axis=0)
    t0 = time.time()
    for o in OUTPUTS:
        fitted[sel[o], o].predict(big)
    per = (time.time() - t0) / len(big)
    metrics["gp_time_per_design_s"] = per
    metrics["speedup_vs_fem"] = metrics["fem_time_mean_s"] / per

    for o in OUTPUTS:
        joblib.dump(fitted[sel[o], o], os.path.join(MOD, f"gp_{o}.joblib"))

    plot_parity(te, preds, stds, sel)
    plot_model_comparison(metrics)
    imp = plot_importance(fitted, Xte, te, sel)
    metrics["permutation_importance"] = imp
    lc = learning_curves(tr, te)
    metrics["learning_curve"] = lc

    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    provenance.write(os.path.join(MOD, "provenance.json"), dict(
        training_data={n: provenance.sha256(os.path.join(ROOT, "data", n)) for n in ("train.csv", "test.csv")},
        selected_model=sel, std_scale_factor=calib,
        test_mape_pct={o: metrics["models"]["SELECTED"][o]["MAPE_pct"] for o in OUTPUTS},
        model_files={f"gp_{o}.joblib": provenance.sha256(os.path.join(MOD, f"gp_{o}.joblib")) for o in OUTPUTS},
        environment=provenance.environment()))
    print("coverage", metrics["gp_coverage_95"])
    print("GP time per design", per, "speedup", metrics["speedup_vs_fem"])


def plot_parity(te, preds, stds, sel):
    fig, axs = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, o in zip(axs, OUTPUTS):
        y, p = te[o].values, preds[sel[o], o]
        sd = stds[sel[o], o]
        err = np.vstack([p - np.exp(np.log(p) - 1.96 * sd), np.exp(np.log(p) + 1.96 * sd) - p])
        ax.errorbar(y, p, yerr=err, fmt="o", ms=4, alpha=0.75, elinewidth=0.8, capsize=0, label="GP mean, 95% interval")
        lim = [min(y.min(), p.min()) * 0.9, max(y.max(), p.max()) * 1.1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        if o == "buckling_factor":
            ax.set_xscale("log")
            ax.set_yscale("log")
            ticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if lim[0] <= t <= lim[1]]
            for a in (ax.xaxis, ax.yaxis):
                a.set_major_locator(FixedLocator(ticks))
                a.set_major_formatter(FormatStrFormatter("%g"))
                a.set_minor_formatter(NullFormatter())
        ax.set_xlabel("FEM (CalculiX)")
        ax.set_ylabel("Surrogate (GP)")
        r = errors(y, p)
        tag = "GP + physics" if sel[o] == "GP_PHYS" else "GP"
        ax.set_title(f"{LABELS[o]}\n{tag}: R² = {r['R2']:.4f}, mean error {r['MAPE_pct']:.2f} %", fontsize=10)
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Selected surrogate vs FEM on 50 unseen test designs (error bars: calibrated 95 % interval)", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "parity_gp.png"), dpi=150, bbox_inches="tight")


def plot_model_comparison(metrics):
    kinds = ["BEAM", "RSM", "MLP", "GP", "GP_PHYS"]
    colors = {"BEAM": "#9e9e9e", "RSM": "#4C72B0", "GP": "#8fd19e", "GP_PHYS": "#2e7d32", "MLP": "#C44E52"}
    names = {"BEAM": "Beam theory", "RSM": "Quadratic RSM", "GP": "Gaussian process",
             "GP_PHYS": "GP + physics features", "MLP": "Neural network"}
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.16
    x = np.arange(len(OUTPUTS))
    for i, k in enumerate(kinds):
        vals = [metrics["models"][k].get(o, {}).get("MAPE_pct", np.nan) for o in OUTPUTS]
        ax.bar(x + (i - 2) * w, vals, w, label=names[k], color=colors[k])
        for xi, v in zip(x + (i - 2) * w, vals):
            if np.isfinite(v):
                ax.text(xi, v * 1.08, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", fontsize=7)
    ax.text(x[2] - 2 * w, ax.get_ylim()[0] * 1.3 if ax.get_yscale() == "log" else 0.1, "n/a", ha="center", fontsize=7, color="#555")
    ax.set_yscale("log")
    ax.set_xticks(x, [SHORT[o] for o in OUTPUTS])
    ax.set_ylabel("Mean absolute error on test set [%]")
    ax.set_title(f"Prediction error by model ({metrics['n_train']} training runs, {metrics['n_test']} test runs)")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "model_comparison.png"), dpi=150)


def plot_importance(fitted, Xte, te, sel):
    imp = {}
    M = np.zeros((len(OUTPUTS), len(INPUTS)))
    for i, o in enumerate(OUTPUTS):
        r = permutation_importance(fitted[sel[o], o], Xte, np.log(te[o].values), n_repeats=10, random_state=0, scoring="r2")
        v = np.clip(r.importances_mean, 0, None)
        M[i] = v / v.sum()
        imp[o] = dict(zip(INPUTS, map(float, M[i])))
    draw_importance(M)
    return imp


def draw_importance(M):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    im = ax.imshow(M * 100, cmap="Greens", vmin=0, vmax=100 * M.max(), aspect="auto")
    ax.set_xticks(range(len(INPUTS)), [NICE_IN[k] for k in INPUTS], rotation=30, ha="right")
    ax.set_yticks(range(len(OUTPUTS)), [SHORT[o] for o in OUTPUTS])
    for i in range(len(OUTPUTS)):
        for j in range(len(INPUTS)):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.5 * M.max() else "black")
    ax.set_title("Which design parameter drives which result?\n(permutation importance of the surrogate, % per row)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.04, label="%")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sensitivity.png"), dpi=150)


def learning_curves(tr, te, sizes=(15, 30, 60, 100, 150)):
    sizes = [n for n in sizes if n < len(tr)] + [len(tr)]
    kinds = ("RSM", "GP", "GP_PHYS")
    out = {k: {o: [] for o in OUTPUTS} for k in kinds}
    for n in sizes:
        seeds = (0, 1, 2) if n < 100 else (0,)
        for k in kinds:
            for o in OUTPUTS:
                errs = []
                for s in seeds:
                    if k == "RSM" and n < 40:          # 36 coefficients, not enough data
                        continue
                    idx = np.random.default_rng(s).choice(len(tr), n, replace=False)
                    m = make_model(k, s)
                    m.fit(tr[INPUTS].values[idx], np.log(tr[o].values[idx]))
                    errs.append(errors(te[o].values, np.exp(m.predict(te[INPUTS].values)))["MAPE_pct"])
                out[k][o].append(float(np.mean(errs)) if errs else None)
        print("learning curve n =", n, flush=True)
    style = {"RSM": ("s:", "#4C72B0", "Quadratic RSM"), "GP": ("o--", "#8fd19e", "Gaussian process"),
             "GP_PHYS": ("o-", "#2e7d32", "GP + physics features")}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    glob = [o for o in OUTPUTS if o != "buckling_factor"]
    for k in kinds:
        f, c, lab = style[k]
        b = [np.nan if v is None else v for v in out[k]["buckling_factor"]]
        g = [np.nan if any(out[k][o][i] is None for o in glob) else np.mean([out[k][o][i] for o in glob]) for i in range(len(sizes))]
        axs[0].plot(sizes, g, f, color=c, label=lab)
        axs[1].plot(sizes, b, f, color=c, label=lab)
    axs[0].set_title("Global response (deflection, stress, both frequencies, mean)")
    axs[1].set_title("Local buckling factor (web or flange)")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of FEM training runs")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel("Mean absolute test error [%]")
    axs[0].legend(fontsize=9)
    fig.suptitle("How many FEM runs does the surrogate need?", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "learning_curve.png"), dpi=150, bbox_inches="tight")
    return dict(sizes=sizes, **out)


if __name__ == "__main__":
    main()
