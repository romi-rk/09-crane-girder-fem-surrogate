"""Element and solver verification: CalculiX S8R shells against problems with known answers.

The crane girder model relies on three things the S8R shell element must get right:
membrane stress, linear buckling and natural frequencies. Each is checked here on a
classic benchmark with an exact or reference solution, on three mesh levels:

  LE1   NAFEMS elliptic membrane (plane stress), sigma_yy at point D = 92.7 MPa,
        with S8R (used in the girder model) and, for comparison, fully integrated S8
  BUCK  simply supported square plate under uniaxial compression,
        sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t/b)^2 with k = 4
  FREQ  simply supported square plate, first natural frequency
        f_11 = (pi/2) (1/a^2 + 1/b^2) sqrt(D / (rho t))

Units: mm, N, t, s.  Results: results/benchmarks.json, results/figures/benchmarks.png
usage: python benchmarks.py
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np

import provenance
from girder_model import E_MOD, NU, RHO
from run_fem import CCX, FLOAT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
LEVELS = {"LE1": (8, 16, 32), "LE1_S8": (8, 16, 32), "BUCK": (4, 8, 16), "FREQ": (4, 8, 16)}

# --- reference values ---------------------------------------------------------
LE1_REF = 92.7                                     # MPa, NAFEMS LE1 target
PLATE_A, PLATE_T = 1000.0, 10.0                    # square plate, mm
D_PLATE = E_MOD * PLATE_T ** 3 / (12 * (1 - NU ** 2))
BUCK_REF = 4 * math.pi ** 2 * D_PLATE / (PLATE_A ** 2 * PLATE_T)          # MPa
FREQ_REF = math.pi / 2 * (2 / PLATE_A ** 2) * math.sqrt(D_PLATE / (RHO * PLATE_T))  # Hz
TOL_PCT = {"LE1": 2.0, "LE1_S8": 2.0, "BUCK": 1.5, "FREQ": 1.0}  # pass criteria on the finest mesh


# --- structured mesh of 8 node shells on a mapped surface ---------------------
def quad8_mesh(nu: int, nv: int, mapping):
    """mapping(s, r) -> (x, y, z) for s, r in [0, 1]. Returns nodes, elements, node index grid."""
    nodes, grid = {}, {}
    nid = 1
    for i in range(2 * nu + 1):
        for j in range(2 * nv + 1):
            if i % 2 and j % 2:
                continue                       # no centre node in S8R
            grid[i, j] = nid
            nodes[nid] = mapping(i / (2 * nu), j / (2 * nv))
            nid += 1
    elems = []
    for i in range(0, 2 * nu, 2):
        for j in range(0, 2 * nv, 2):
            g = grid
            elems.append((g[i, j], g[i + 2, j], g[i + 2, j + 2], g[i, j + 2],
                          g[i + 1, j], g[i + 2, j + 1], g[i + 1, j + 2], g[i, j + 1]))
    return nodes, elems, grid


def edge_line_load(nodes, edge_ids, q_vec):
    """Consistent nodal forces of a line load along a quadratic edge.

    edge_ids: node ids along the edge in order (odd count). q_vec(x, y, tangent) -> force per length.
    3 point Gauss quadrature on every 3 node segment, geometry interpolated quadratically.
    """
    F = {n: np.zeros(3) for n in edge_ids}
    gp = [(-math.sqrt(0.6), 5 / 9), (0.0, 8 / 9), (math.sqrt(0.6), 5 / 9)]
    for k in range(0, len(edge_ids) - 2, 2):
        ids = edge_ids[k:k + 3]
        P = np.array([nodes[n] for n in ids], dtype=float)
        for xi, w in gp:
            N = np.array([xi * (xi - 1) / 2, 1 - xi ** 2, xi * (xi + 1) / 2])
            dN = np.array([xi - 0.5, -2 * xi, xi + 0.5])
            x = N @ P
            t = dN @ P
            ds = np.linalg.norm(t)
            f = np.asarray(q_vec(x, t / ds))
            for a, n in enumerate(ids):
                F[n] += N[a] * f * ds * w
    return F


def write_deck(path, nodes, elems, thickness, boundary, cloads, step, etype="S8R"):
    L = ["*NODE"] + [f"{n}, {x:.6f}, {y:.6f}, {z:.6f}" for n, (x, y, z) in nodes.items()]
    L += [f"*ELEMENT, TYPE={etype}, ELSET=EALL"] + [f"{i + 1}, " + ", ".join(map(str, e)) for i, e in enumerate(elems)]
    L += ["*MATERIAL, NAME=STEEL", "*ELASTIC", f"{E_MOD}, {NU}", "*DENSITY", f"{RHO:.4e}",
          "*SHELL SECTION, ELSET=EALL, MATERIAL=STEEL", f"{thickness}", "*BOUNDARY"]
    L += [f"{n}, {a}, {b}" for n, a, b in boundary]
    L += ["*STEP"] + step(cloads) + ["*END STEP"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def run(workdir, job):
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
    p = subprocess.run([CCX, "-i", job], cwd=workdir, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"CalculiX failed for {job}:\n{p.stdout[-1500:]}")


def frd_nodal(path, name, node):
    """Values of result block `name` (e.g. STRESS) at one node from a .frd file (last block wins)."""
    out, cur = None, False
    with open(path) as f:
        for line in f:
            if line.startswith(" -4"):
                cur = line[5:13].strip() == name
                continue
            if cur and line.startswith(" -3"):
                cur = False
            if cur and line.startswith(" -1") and int(line[3:13]) == node:
                out = [float(line[13 + 12 * i:25 + 12 * i]) for i in range((len(line.rstrip()) - 13) // 12)]
    return out


# --- benchmark 1: NAFEMS LE1 elliptic membrane --------------------------------
def le1(n: int, work: str, etype: str = "S8R") -> dict:
    nu_, nv_ = n, max(2, n // 2)
    inner = lambda s: (2000 * math.cos(s * math.pi / 2), 1000 * math.sin(s * math.pi / 2))
    outer = lambda s: (3250 * math.cos(s * math.pi / 2), 2750 * math.sin(s * math.pi / 2))

    def mapping(s, r):
        (xi, yi), (xo, yo) = inner(s), outer(s)
        return ((1 - r) * xi + r * xo, (1 - r) * yi + r * yo, 0.0)

    nodes, elems, g = quad8_mesh(nu_, nv_, mapping)
    I, J = 2 * nu_, 2 * nv_
    bc = [(g[0, j], 2, 2) for j in range(J + 1)]                     # y = 0: symmetry
    bc += [(g[I, j], 1, 1) for j in range(J + 1)]                    # x = 0: symmetry
    bc += [(nid, 3, 3) for nid in nodes]                             # plane problem
    outer_ids = [g[i, J] for i in range(I + 1)]

    def q(x, tan):                                                   # outward normal pressure 10 MPa * t 100 mm
        nrm = np.array([tan[1], -tan[0], 0.0])
        nrm *= np.sign(nrm[0] * x[0] / 3250 ** 2 + nrm[1] * x[1] / 2750 ** 2)
        return 10.0 * 100.0 * nrm

    F = edge_line_load(nodes, outer_ids, q)
    cl = [f"{k}, {d + 1}, {v[d]:.6f}" for k, v in F.items() for d in range(2) if abs(v[d]) > 0]
    step = lambda c: ["*STATIC", "*CLOAD"] + c + ["*NODE FILE, OUTPUT=2D", "U", "*EL FILE, OUTPUT=2D", "S"]
    job = f"le1_{etype}_{n}"
    write_deck(os.path.join(work, job + ".inp"), nodes, elems, 100.0, bc, cl, step, etype)
    run(work, job)
    s = frd_nodal(os.path.join(work, job + ".frd"), "STRESS", g[0, 0])      # point D = (2000, 0)
    return dict(n_elems=len(elems), value=s[1])


# --- benchmarks 2 and 3: simply supported square plate ------------------------
def plate(n: int, work: str, kind: str) -> dict:
    a, t = PLATE_A, PLATE_T
    nodes, elems, g = quad8_mesh(n, n, lambda s, r: (s * a, r * a, 0.0))
    E2 = 2 * n
    edge = {nid for (i, j), nid in g.items() if i in (0, E2) or j in (0, E2)}
    bc = [(nid, 3, 3) for nid in edge]                               # simply supported: w = 0 on all edges
    if kind == "BUCK":
        bc += [(g[0, j], 1, 1) for j in range(E2 + 1)] + [(g[0, 0], 2, 2)]
        F = edge_line_load(nodes, [g[E2, j] for j in range(E2 + 1)], lambda x, tan: np.array([-1.0 * t, 0, 0]))
        cl = [f"{k}, 1, {v[0]:.6f}" for k, v in F.items()]          # 1 MPa compression on x = a
        # at least 4 buckling factors: with only 1 requested the Lanczos solver of
        # CalculiX can miss the lowest mode (REVIEW.md, D13)
        step = lambda c: ["*BUCKLE", "4", "*CLOAD"] + c
    else:
        bc += [(g[0, 0], 1, 2), (g[E2, 0], 2, 2)]                    # remove in plane rigid body motion
        cl = []
        step = lambda c: ["*FREQUENCY", "3"]
    job = f"{kind.lower()}_{n}"
    write_deck(os.path.join(work, job + ".inp"), nodes, elems, t, bc, cl, step)
    run(work, job)
    dat = open(os.path.join(work, job + ".dat")).read()
    if kind == "BUCK":
        m = re.search(r"B U C K L I N G\s+F A C T O R\s+O U T P U T.*?\n\s*1\s+(" + FLOAT + ")", dat, re.S)
        return dict(n_elems=len(elems), value=float(m.group(1)))
    freqs = []
    eig = re.search(r"E I G E N V A L U E\s+O U T P U T(.*?)(?:\n\s*\n\s*\n|P A R T I C)", dat, re.S)
    for line in eig.group(1).splitlines():
        vals = re.findall(FLOAT, line)
        if len(vals) == 5 and re.match(r"^\s*\d+\s", line):
            freqs.append(float(vals[3]))
    return dict(n_elems=len(elems), value=freqs[0], higher_modes=freqs[1:3])


CASES = {
    "LE1": ("NAFEMS LE1, sigma_yy at D, S8R [MPa]", LE1_REF, le1),
    "LE1_S8": ("NAFEMS LE1, sigma_yy at D, S8 for comparison [MPa]", LE1_REF, lambda n, w: le1(n, w, "S8")),
    "BUCK": ("Square plate buckling, sigma_cr [MPa]", BUCK_REF, lambda n, w: plate(n, w, "BUCK")),
    "FREQ": ("Square plate, first natural frequency [Hz]", FREQ_REF, lambda n, w: plate(n, w, "FREQ")),
}


def run_all(work: str | None = None, levels: dict | None = None) -> dict:
    """levels: optional {case: mesh levels} to override LEVELS (for example a quick run in the tests)."""
    work = work or os.path.join(ROOT, "runs", "benchmarks")
    os.makedirs(work, exist_ok=True)
    out = {}
    for key, (label, ref, fn) in CASES.items():
        rows = []
        for n in (levels or LEVELS)[key]:
            r = fn(n, work)
            r.update(level=n, error_pct=100 * (r["value"] / ref - 1))
            rows.append(r)
            print(f"{key:5s} n={n:3d}  {r['value']:10.4f}  ref {ref:.4f}  error {r['error_pct']:+.3f} %", flush=True)
        out[key] = dict(label=label, reference=ref, tolerance_pct=TOL_PCT[key], levels=rows,
                        passed=abs(rows[-1]["error_pct"]) <= TOL_PCT[key])
    return out


def plot(res: dict):
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    style = {"LE1": ("o-", "#4C72B0"), "LE1_S8": ("o--", "#8fb3e0"), "BUCK": ("s-", "#C44E52"), "FREQ": ("^-", "#55A868")}
    for key, r in res.items():
        f, c = style[key]
        n = [row["n_elems"] for row in r["levels"]]
        e = [max(abs(row["error_pct"]), 1e-3) for row in r["levels"]]
        ax.plot(n, e, f, color=c, label=r["label"])
    ax.axhline(2.0, color="#4C72B0", ls=":", lw=1)
    ax.axhline(1.5, color="#C44E52", ls=":", lw=1)
    ax.axhline(1.0, color="#55A868", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FormatStrFormatter("%g"))
        a.set_minor_formatter(NullFormatter())
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_yticks([0.3, 0.5, 1, 1.5, 2, 3, 5, 7])
    ax.set_xlabel("Number of shell elements")
    ax.set_ylabel("|Error| vs reference solution [%]")
    ax.set_title("CalculiX shell element verification (dotted: pass limits)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "figures", "benchmarks.png"), dpi=150)


def main():
    res = run_all()
    plot(res)
    provenance.write(os.path.join(RES, "benchmarks.json"), dict(benchmarks=res, environment=provenance.environment(CCX)))
    for k, r in res.items():
        print(k, "PASS" if r["passed"] else "FAIL", f"{r['levels'][-1]['error_pct']:+.3f} %")
    if not all(r["passed"] for k, r in res.items() if k != "LE1_S8"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
