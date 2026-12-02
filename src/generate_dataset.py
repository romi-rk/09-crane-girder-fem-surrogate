"""Design of experiments: Latin hypercube sampling of the girder design space and
batch execution of the CalculiX model. Results are appended to data/*.csv so the
run can be interrupted and resumed.

usage: python generate_dataset.py train 260 1   (stopped after 200 runs, see README)
       python generate_dataset.py test 50 2
An optional fourth argument limits the number of runs, e.g. ... train 260 1 200
"""
from __future__ import annotations

import csv
import os
import sys
import traceback
from multiprocessing import Pool

import numpy as np
from scipy.stats import qmc

from girder_model import GirderDesign
import provenance
from run_fem import CCX, run_design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# sampled variables and bounds. Height and width are sampled as ratios so that
# every sample is a plausible girder proportion.
BOUNDS = {
    "span": (10000.0, 25000.0),           # mm
    "span_to_height": (12.0, 22.0),       # L / h
    "width_to_height": (0.35, 0.75),      # b / h
    "t_web": (6.0, 12.0),                 # mm
    "t_flange": (10.0, 30.0),             # mm
    "capacity_t": (5.0, 32.0),            # t
    "diaphragm_spacing": (1000.0, 3000.0),  # mm
}
INPUTS = ["span", "web_height", "flange_width", "t_web", "t_flange", "capacity_t", "diaphragm_spacing"]
OUTPUTS = ["deflection_mm", "sigma_vm_mpa", "buckling_factor", "f_vert_hz", "f_lat_hz"]


def unit_to_design(u: np.ndarray) -> GirderDesign:
    v = {k: lo + ui * (hi - lo) for ui, (k, (lo, hi)) in zip(u, BOUNDS.items())}
    h = v["span"] / v["span_to_height"]
    return GirderDesign(span=round(v["span"], 1), web_height=round(h, 1),
                        flange_width=round(v["width_to_height"] * h, 1),
                        t_web=round(v["t_web"], 2), t_flange=round(v["t_flange"], 2),
                        capacity_t=round(v["capacity_t"], 2),
                        diaphragm_spacing=round(v["diaphragm_spacing"], 1))


def _job(args):
    idx, u, tag = args
    d = unit_to_design(u)
    try:
        res = run_design(d, os.path.join(ROOT, "runs", f"{tag}_{idx % 4}"), job=f"s{idx}")
    except Exception:
        traceback.print_exc()
        return None
    row = dict(sample=idx, **{k: getattr(d, k) for k in INPUTS}, **res)
    return row


def main(tag: str, n: int, seed: int, limit: int | None = None, workers: int = 2):
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, f"{tag}.csv")
    U = qmc.LatinHypercube(d=len(BOUNDS), seed=seed).random(n)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {int(r["sample"]) for r in csv.DictReader(f)}
    todo = [(i, U[i], tag) for i in range(n if limit is None else min(n, limit)) if i not in done]
    print(f"{tag}: {len(done)} done, {len(todo)} to run", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    with Pool(workers) as pool:
        for row in pool.imap_unordered(_job, todo):
            if row is None:
                continue
            new = not os.path.exists(out)
            with open(out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"{tag} sample {row['sample']} done in {row['fem_time_s']:.1f} s", flush=True)
    if os.path.exists(out):
        with open(out) as f:
            rows = sum(1 for _ in f) - 1
        provenance.write(os.path.join(DATA, f"{tag}_provenance.json"), dict(
            dataset=tag, rows=rows, sampler="scipy.stats.qmc.LatinHypercube", n_planned=n, seed=seed,
            limit=limit, bounds=BOUNDS, csv_sha256=provenance.sha256(out),
            environment=provenance.environment(CCX)))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
