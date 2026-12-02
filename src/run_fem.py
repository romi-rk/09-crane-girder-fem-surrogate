"""Run one CalculiX analysis of a GirderDesign and extract the key results."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict

import numpy as np

import provenance
from girder_model import GirderDesign, write_inp

CCX = os.environ.get("CCX", shutil.which("ccx") or "ccx")
FLOAT = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"


def _split_steps(text: str) -> dict:
    """Split the .dat file into static, buckling and frequency part.

    Uses the section headers instead of the "S T E P" lines, because older
    CalculiX versions (for example 2.17) do not write those lines.
    """
    b = re.search(r"B U C K L I N G\s+F A C T O R\s+O U T P U T", text)
    e = re.search(r"E I G E N V A L U E\s+O U T P U T", text[b.end():])
    i_b, i_e = b.start(), b.end() + e.start()
    return {1: text[:i_b], 2: text[i_b:i_e], 3: text[i_e:]}


def _blocks(step_text: str, header: str):
    """Return list of numeric row lists for every block that starts with `header`."""
    out = []
    for chunk in step_text.split(header)[1:]:
        rows = []
        for line in chunk.splitlines()[1:]:
            s = line.strip()
            if not s:
                if rows:
                    break
                continue
            if not re.match(r"^\d", s):
                break
            rows.append([float(v.replace("D", "E")) for v in re.findall(FLOAT, s.split("_shell")[0])])
        out.append(rows)
    return out


def von_mises(sxx, syy, szz, sxy, sxz, syz):
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2))


def parse_dat(path: str) -> dict:
    text = open(path).read()
    steps = _split_steps(text)

    # step 1: static
    disp = np.array(_blocks(steps[1], "displacements (vx,vy,vz)")[0])
    defl = float(np.max(np.abs(disp[:, 3])))
    stress = np.array(_blocks(steps[1], "stresses (elem, integ.pnt.")[0])
    vm = von_mises(*[stress[:, c] for c in range(2, 8)])
    elem = stress[:, 0].astype(int)
    # element mean of the integration point values, then the maximum over the set
    sums = np.bincount(elem, weights=vm)
    cnt = np.bincount(elem)
    sigma = float(np.max(sums[cnt > 0] / cnt[cnt > 0]))

    # step 2: buckling factor
    m = re.search(r"B U C K L I N G\s+F A C T O R\s+O U T P U T.*?\n\s*1\s+(" + FLOAT + ")", steps[2], re.S)
    buck = float(m.group(1))

    # step 3: eigenfrequencies and midspan mode shapes
    eig = re.search(r"E I G E N V A L U E\s+O U T P U T(.*?)(?:\n\s*\n\s*\n|P A R T I C)", steps[3], re.S)
    freqs = []
    for line in eig.group(1).splitlines():
        vals = re.findall(FLOAT, line)
        if len(vals) == 5 and re.match(r"^\s*\d+\s", line):
            freqs.append(float(vals[3]))
    shapes = _blocks(steps[3], "displacements (vx,vy,vz)")
    f_vert = f_lat = np.nan
    for f, sh in zip(freqs, shapes):
        sh = np.abs(np.array(sh))
        ux, uy, uz = sh[:, 1].max(), sh[:, 2].max(), sh[:, 3].max()
        if np.isnan(f_vert) and uz > max(ux, uy):
            f_vert = f
        if np.isnan(f_lat) and uy > max(ux, uz):
            f_lat = f
    return dict(deflection_mm=defl, sigma_vm_mpa=sigma, buckling_factor=buck,
                f1_hz=freqs[0], f_vert_hz=f_vert, f_lat_hz=f_lat)


def run_design(d: GirderDesign, workdir: str, job: str = "girder", es: float | None = None,
               keep: bool = False) -> dict:
    os.makedirs(workdir, exist_ok=True)
    inp = os.path.join(workdir, job + ".inp")
    stats = write_inp(d, inp, es=es)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
    t0 = time.time()
    proc = subprocess.run([CCX, "-i", job], cwd=workdir, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    dat = os.path.join(workdir, job + ".dat")
    if proc.returncode != 0 or not os.path.exists(dat):
        raise RuntimeError(f"CalculiX failed for {asdict(d)}:\n{proc.stdout[-2000:]}")
    res = parse_dat(dat)
    bad = [k for k, v in res.items() if not (np.isfinite(v) and v > 0)]
    if bad:
        raise RuntimeError(f"implausible FEM result {bad} for {asdict(d)}; check the .dat file in {workdir}")
    res.update(mass_t=d.mass_t(), wheel_load_kN=d.wheel_load_total() / 1000.0,
               fem_time_s=wall, n_elems=stats["n_elems"], n_nodes=stats["n_nodes"])
    if keep:
        # provenance record next to the result files (see REQUIREMENTS.md, section 5)
        provenance.write(os.path.join(workdir, job + "_provenance.json"), dict(
            design=asdict(d), element_size_mm=stats["element_size_mm"],
            files={job + ".inp": provenance.sha256(inp), job + ".dat": provenance.sha256(dat)},
            environment=provenance.environment(CCX), results=res))
    if not keep:
        for ext in (".frd", ".dat", ".sta", ".cvg", ".12d", ".inp"):
            p = os.path.join(workdir, job + ext)
            if os.path.exists(p):
                os.remove(p)
    return res


if __name__ == "__main__":
    # single test run of the reference girder; results are kept in runs/check
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = run_design(GirderDesign(), os.path.join(root, "runs", "check"), job="reference", keep=True)
    for k, v in res.items():
        print(f"{k:16s} {v:.4g}" if isinstance(v, float) else f"{k:16s} {v}")
