"""Tests of the trained surrogates (no solver needed)."""
import json
import os

import numpy as np
import pytest

from conftest import REFERENCE, ROOT
from features import outside_design_space, physics_features
from generate_dataset import INPUTS, OUTPUTS
from girder_model import GirderDesign

MOD = os.path.join(ROOT, "results", "models")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MOD, "gp_deflection_mm.joblib")),
                                reason="trained models missing, run train_surrogates.py first")

REF_X = np.array([[getattr(GirderDesign(), k) for k in INPUTS]])


def test_physics_features_are_finite():
    F = physics_features(REF_X)
    assert F.shape == (1, 15)
    assert np.all(np.isfinite(F))


# Requirement R6: the surrogate refuses to be trusted outside its training domain
def test_reference_design_inside_domain():
    assert outside_design_space(REF_X) == []


@pytest.mark.parametrize("change, key", [
    (dict(span=40000.0), "span"), (dict(capacity_t=50.0), "capacity_t"),
    (dict(web_height=3000.0), "span_to_height"), (dict(t_web=4.0), "t_web"),
])
def test_out_of_domain_detected(change, key):
    x = dict(zip(INPUTS, REF_X[0]), **change)
    msgs = outside_design_space(np.array([[x[k] for k in INPUTS]]))
    assert any(key in m for m in msgs)


# Requirement R7: accuracy on a known FEM result
def test_surrogate_reproduces_reference_fem():
    from optimize_design import predict
    p = predict(REF_X)
    tol = dict(deflection_mm=0.01, sigma_vm_mpa=0.02, buckling_factor=0.10, f_vert_hz=0.01, f_lat_hz=0.01)
    for o in OUTPUTS:
        assert np.exp(p[o][0][0]) == pytest.approx(REFERENCE[o], rel=tol[o]), o


def test_uncertainty_calibration_factors():
    calib = json.load(open(os.path.join(MOD, "calibration.json")))
    assert set(calib) == set(OUTPUTS)
    assert all(1.0 <= v < 5.0 for v in calib.values())


def test_reported_test_accuracy_meets_requirement():
    m = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
    sel = m["models"]["SELECTED"]
    for o in OUTPUTS:
        limit = 5.0 if o == "buckling_factor" else 1.0
        assert sel[o]["MAPE_pct"] < limit, o
    assert all(c >= 0.90 for c in m["gp_coverage_95"].values())
