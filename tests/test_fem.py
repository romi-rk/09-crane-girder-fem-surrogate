"""Tests that run CalculiX: verification and the end to end workflow.

Run only these with:   pytest -m fem
Skip them with:        pytest -m "not fem"
"""
import json
import os

import numpy as np
import pytest

from conftest import REFERENCE, ROOT, needs_ccx
from generate_dataset import INPUTS, OUTPUTS
from girder_model import GirderDesign
from run_fem import run_design
from verify_model import beam_theory

pytestmark = [pytest.mark.fem, needs_ccx]


@pytest.fixture(scope="module")
def reference_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("reference")
    return run_design(GirderDesign(), str(work), job="reference", keep=True), work


# Requirement R5: reproducible reference result (regression test)
def test_reference_regression(reference_run):
    res, _ = reference_run
    for k, v in REFERENCE.items():
        assert res[k] == pytest.approx(v, rel=0.005), k


# Requirement V1: verification against Timoshenko beam theory
def test_reference_against_beam_theory(reference_run):
    res, _ = reference_run
    bt = beam_theory(GirderDesign())
    assert res["deflection_mm"] == pytest.approx(bt["deflection_mm"], rel=0.01)
    assert res["sigma_vm_mpa"] == pytest.approx(bt["sigma_vm_mpa"], rel=0.03)
    assert res["f_vert_hz"] == pytest.approx(bt["f_vert_hz"], rel=0.05)
    assert res["f_lat_hz"] == pytest.approx(bt["f_lat_hz"], rel=0.03)


# Requirement R8: every kept run writes a provenance record
def test_provenance_written(reference_run):
    _, work = reference_run
    rec = json.load(open(work / "reference_provenance.json"))
    assert len(rec["files"]["reference.inp"]) == 64
    assert rec["environment"]["calculix"]["version"] not in ("unknown", "not available")
    assert rec["design"]["span"] == GirderDesign().span
    assert rec["results"]["buckling_factor"] == pytest.approx(REFERENCE["buckling_factor"], rel=0.005)


def test_physics_direction_thicker_web(tmp_path):
    """A thicker web must raise the buckling factor and lower the deflection."""
    thick = run_design(GirderDesign(t_web=10.0), str(tmp_path), job="thick")
    assert thick["buckling_factor"] > 1.3 * REFERENCE["buckling_factor"]
    assert thick["deflection_mm"] < REFERENCE["deflection_mm"]


# Requirement V2 / end to end: the optimised design passes an independent FEM check,
# and the surrogate agrees with FEM at that design
def test_end_to_end_optimum_passes_fem_check(tmp_path):
    from optimize_design import predict, utilisation
    rep = json.load(open(os.path.join(ROOT, "results", "optimisation.json")))
    x = np.array([[rep["optimum"]["design"][k] for k in INPUTS]])
    fem = run_design(GirderDesign(**dict(zip(INPUTS, x[0]))), str(tmp_path), job="optimum")
    u = utilisation(fem, x[0, 0])
    assert max(u.values()) <= 1.0, u
    p = predict(x)
    for o in OUTPUTS:
        tol = 0.10 if o == "buckling_factor" else 0.02
        assert np.exp(p[o][0][0]) == pytest.approx(fem[o], rel=tol), o
