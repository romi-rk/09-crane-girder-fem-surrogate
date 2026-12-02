"""Figure of the FEM model: mesh with static deflection and the first buckling mode.

Runs the reference design once (keeps the .frd result file) and plots it with matplotlib.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from girder_model import GirderDesign, build_mesh, element_size
from run_fem import parse_dat, run_design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")


def read_frd(path):
    """Return node coordinates and a dict {(result set number, name): {node: values}}."""
    nodes, res = {}, {}
    cur, setno, mode = None, None, None
    with open(path) as f:
        for line in f:
            if line.startswith("    2C"):
                mode = "nodes"
                continue
            if line.startswith("  100CL"):
                setno = int(line[7:12])
                continue
            if line.startswith(" -4"):
                name = line[5:13].strip()
                cur = {}
                if name == "DISP":
                    res[(setno, name)] = cur
                    mode = "res"
                else:
                    mode = None
                continue
            if line.startswith(" -3"):
                mode = None
                continue
            if line.startswith(" -1") and mode in ("nodes", "res"):
                nid = int(line[3:13])
                vals = [float(line[13 + 12 * i:25 + 12 * i]) for i in range(3)]
                (nodes if mode == "nodes" else cur)[nid] = vals
    return nodes, res


def quads(mesh, groups):
    for g in groups:
        for e in mesh.elsets[g]:
            yield g, e[1:5]


def draw(ax, mesh, X, U, scale, groups, xlim=None, cmap="viridis", title=""):
    mag = {n: np.linalg.norm(U.get(n, (0, 0, 0))) for n in mesh.nodes}
    vmax = max(mag.values())
    polys, vals = [], []
    for g, q in quads(mesh, groups):
        pts = np.array([np.array(X[n]) + scale * np.array(U.get(n, (0, 0, 0))) for n in q])
        if xlim and not (xlim[0] <= pts[:, 0].mean() <= xlim[1]):
            continue
        polys.append(pts / 1000.0)
        vals.append(np.mean([mag[n] for n in q]) / vmax)
    pc = Poly3DCollection(polys, facecolors=getattr(cm, cmap)(np.array(vals)), edgecolors="k", linewidths=0.15)
    ax.add_collection3d(pc)
    P = np.vstack(polys)
    ax.set_xlim(P[:, 0].min(), P[:, 0].max())
    ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_zlim(P[:, 2].min(), P[:, 2].max())
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, y=0.92)
    return pc


def main():
    d = GirderDesign()
    work = os.path.join(ROOT, "runs", "vis")
    if os.path.exists(os.path.join(work, "ref.frd")):          # reuse an earlier run
        r = parse_dat(os.path.join(work, "ref.dat"))
        r["n_elems"] = sum(len(v) for v in build_mesh(d, element_size(d))[0].elsets.values())
    else:
        r = run_design(d, work, job="ref", keep=True)
    nodes, res = read_frd(os.path.join(work, "ref.frd"))
    mesh, info = build_mesh(d, element_size(d))
    static = res[(101, "DISP")]
    buck = res[(103, "DISP")]

    fig = plt.figure(figsize=(15, 4.6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc = 40.0
    draw(ax1, mesh, nodes, static, sc, ["BOTF", "WEBL", "WEBR", "TOPF"],
         title=f"Static load case: deflection {r['deflection_mm']:.1f} mm (shape scaled x{sc:.0f})")
    ax1.set_box_aspect((8, 1.2, 1.4))
    ax1.view_init(elev=18, azim=-62)
    for xa in (d.span / 2 - d.wheelbase / 2, d.span / 2 + d.wheelbase / 2):
        for y in (-d.flange_width / 2, d.flange_width / 2):
            ax1.quiver(xa / 1000, y / 1000, (d.web_height + 900) / 1000, 0, 0, -0.7, color="#C44E52", lw=1.5, arrow_length_ratio=0.35)
    ax1.text(d.span / 2000, 0, (d.web_height + 1500) / 1000, "trolley wheel loads", color="#C44E52", fontsize=8, ha="center")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    bmax = max(np.linalg.norm(v) for v in buck.values())
    xm = d.span / 2
    draw(ax2, mesh, nodes, buck, 120.0 / bmax, ["BOTF", "WEBL", "TOPF", "DIAPH"], xlim=(xm - 2600, xm + 2600), cmap="magma",
         title=f"First buckling mode: local web buckling under the wheels, factor {r['buckling_factor']:.2f}")
    ax2.set_box_aspect((5.2, 0.6, 1.1))
    ax2.view_init(elev=14, azim=-72)
    for xa in (xm - d.wheelbase / 2, xm + d.wheelbase / 2):
        ax2.quiver(xa / 1000, -d.flange_width / 2000, (d.web_height + 700) / 1000, 0, 0, -0.55, color="#2a9d8f", lw=1.5, arrow_length_ratio=0.3)
    ax2.text(xm / 1000 - 2.4, 0, (d.web_height + 500) / 1000, "x = 5.4 ... 10.6 m", fontsize=8, color="#555")
    fig.colorbar(cm.ScalarMappable(colors.Normalize(0, 1), "magma"), ax=ax2, shrink=0.6, label="normalised mode amplitude")
    fig.suptitle(f"CalculiX S8R shell model, reference girder L = {d.span / 1000:.0f} m, h = {d.web_height:.0f} mm, "
                 f"{d.capacity_t:.0f} t  ({r['n_elems']} elements, right web hidden in the buckling view)", fontsize=11)
    fig.subplots_adjust(left=0.0, right=0.95, top=0.88, bottom=0.0, wspace=0.0)
    fig.savefig(os.path.join(FIG, "model_overview.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
