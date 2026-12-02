"""Verification of the shell model.

1. Mesh convergence study on the reference design.
2. Comparison with Timoshenko beam theory for several designs
   (midspan deflection, bending stress, vertical and lateral first frequency).
Results: results/verification.json and results/figures/mesh_convergence.png
"""
from __future__ import annotations

import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np

from girder_model import E_MOD, NU, RHO, G_ACC, GirderDesign
from run_fem import run_design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")


def beam_theory(d: GirderDesign) -> dict:
    L, h, b, tw, tf = d.span, d.web_height, d.flange_width, d.t_web, d.t_flange
    Iy = 2 * b * tf * (h / 2) ** 2 + 2 * b * tf ** 3 / 12 + 2 * tw * h ** 3 / 12
    Iz = 2 * tf * b ** 3 / 12 + 2 * h * tw * (b / 2) ** 2
    G = E_MOD / (2 * (1 + NU))
    As = 2 * h * tw
    m_line = d.mass_t() / L                      # t/mm, diaphragms smeared
    q = m_line * G_ACC                           # N/mm
    P = d.wheel_load_total() / 2                 # one axle
    a = L / 2 - d.wheelbase / 2
    defl = (P * a * (3 * L ** 2 - 4 * a ** 2) / (24 * E_MOD * Iy) + P * a / (G * As)
            + 5 * q * L ** 4 / (384 * E_MOD * Iy) + q * L ** 2 / (8 * G * As))
    M = P * a + q * L ** 2 / 8
    sigma = M * (h / 2 + tf / 2) / Iy
    f_vert = math.pi / (2 * L ** 2) * math.sqrt(E_MOD * Iy / m_line)
    f_lat = math.pi / (2 * L ** 2) * math.sqrt(E_MOD * Iz / m_line)
    return dict(deflection_mm=defl, sigma_vm_mpa=sigma, f_vert_hz=f_vert, f_lat_hz=f_lat)


def mesh_convergence(work: str) -> list:
    d = GirderDesign()
    rows = []
    for es in (250, 200, 150, 100, 75):
        r = run_design(d, work, job=f"mesh{es}", es=es)
        r["element_size_mm"] = es
        rows.append(r)
        print("mesh", es, {k: round(r[k], 4) for k in ("deflection_mm", "sigma_vm_mpa", "buckling_factor", "f_vert_hz", "fem_time_s")})
    return rows


def plot_convergence(rows: list):
    es = np.array([r["element_size_mm"] for r in rows])
    ref = rows[-1]
    keys = [("deflection_mm", "Midspan deflection"), ("sigma_vm_mpa", "Max von Mises, bottom flange"),
            ("buckling_factor", "Buckling factor"), ("f_vert_hz", "First vertical frequency")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, lab in keys:
        vals = np.array([r[k] for r in rows])
        ax[0].plot(es, 100 * (vals / ref[k] - 1), "o-", label=lab)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].axvline(150, color="grey", ls="--", lw=1)
    ax[0].text(148, ax[0].get_ylim()[1] * 0.85, "chosen size", color="grey")
    ax[0].set_xlabel("Element size [mm]")
    ax[0].set_ylabel("Difference to 75 mm mesh [%]")
    ax[0].invert_xaxis()
    ax[0].legend(fontsize=8)
    ax[0].set_title("Mesh convergence, reference girder (S8R)")
    ax[1].plot(es, [r["fem_time_s"] for r in rows], "s-", color="tab:red")
    ax[1].set_xlabel("Element size [mm]")
    ax[1].set_ylabel("CalculiX wall time [s]")
    ax[1].invert_xaxis()
    ax[1].set_title("Cost per analysis (2 CPU cores)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "mesh_convergence.png"), dpi=150)


def beam_comparison(work: str) -> list:
    designs = [
        GirderDesign(),
        GirderDesign(span=22000, web_height=1300, flange_width=600, t_web=10, t_flange=20, capacity_t=20, diaphragm_spacing=2500),
        GirderDesign(span=11000, web_height=700, flange_width=400, t_web=6, t_flange=12, capacity_t=5, diaphragm_spacing=1500),
        GirderDesign(span=18000, web_height=1100, flange_width=450, t_web=8, t_flange=22, capacity_t=16, diaphragm_spacing=2000),
    ]
    rows = []
    for i, d in enumerate(designs):
        fem = run_design(d, work, job=f"beam{i}")
        bt = beam_theory(d)
        row = dict(design=i, span=d.span, web_height=d.web_height, capacity_t=d.capacity_t)
        for k in bt:
            row[k + "_fem"] = fem[k]
            row[k + "_beam"] = bt[k]
            row[k + "_diff_pct"] = 100 * (fem[k] / bt[k] - 1)
        rows.append(row)
        print("beam", i, {k: round(v, 2) for k, v in row.items() if k.endswith("diff_pct")})
    return rows


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    work = os.path.join(ROOT, "runs", "verify")
    conv = mesh_convergence(work)
    plot_convergence(conv)
    comp = beam_comparison(work)
    with open(os.path.join(RES, "verification.json"), "w") as f:
        json.dump(dict(mesh_convergence=conv, beam_theory_comparison=comp), f, indent=2)
