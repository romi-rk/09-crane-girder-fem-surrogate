"""Unit tests of the parametric model: inputs, mesh and loads (no solver needed)."""
import math
import re

import pytest

from girder_model import G_ACC, GirderDesign, build_mesh, element_size, write_inp
from verify_model import beam_theory


# Requirement R1: correct derived quantities
def test_reference_mass_and_wheel_load():
    d = GirderDesign()
    # plates 2*16000*1000*8 + 2*16000*500*16, plus 9 diaphragms 500*1000*8, steel 7.85e-9 t/mm3
    assert d.mass_t() == pytest.approx(4.3018, rel=1e-6)
    # 10 t * 1.25 * 9.81 m/s2 * 1.2
    assert d.wheel_load_total() == pytest.approx(10 * 1.25 * G_ACC * 1.2, rel=1e-12)
    assert d.n_bays() == 8


# Requirement R2: invalid inputs are rejected before any FEM run
@pytest.mark.parametrize("kwargs, text", [
    (dict(t_web=-8.0), "t_web must be a positive number"),
    (dict(t_flange=0.0), "t_flange must be a positive number"),
    (dict(capacity_t=-5.0), "capacity_t must be a positive number"),
    (dict(span=float("nan")), "span must be a positive number"),
    (dict(diaphragm_spacing=0.0), "diaphragm_spacing must be a positive number"),
    (dict(span=2000.0), "trolley fits between the supports"),
    (dict(web_height=80.0), "at least 100 mm"),
    (dict(flange_width=200.0, t_flange=60.0), "too thick for a shell model"),
    (dict(diaphragm_spacing=20000.0), "must not exceed the span"),
    (dict(dynamic_factor=0.9), "dynamic_factor must be at least 1.0"),
])
def test_invalid_inputs_raise(kwargs, text):
    with pytest.raises(ValueError, match=re.escape(text)):
        GirderDesign(**kwargs)


def test_all_problems_reported_together():
    with pytest.raises(ValueError) as e:
        GirderDesign(t_web=-1.0, t_flange=-2.0)
    assert "t_web" in str(e.value) and "t_flange" in str(e.value)


# Requirement R3: mesh rule and mesh integrity
def test_element_size_rule():
    assert element_size(GirderDesign()) == pytest.approx(1000 / 7)
    assert element_size(GirderDesign(web_height=1400.0)) == 150.0


def test_mesh_integrity():
    d = GirderDesign()
    mesh, info = build_mesh(d, element_size(d))
    ids = [e[0] for els in mesh.elsets.values() for e in els]
    assert len(ids) == len(set(ids)), "duplicate element ids"
    used = {n for els in mesh.elsets.values() for e in els for n in e[1:]}
    assert used <= set(mesh.nodes), "element refers to a missing node"
    assert used == set(mesh.nodes), "mesh contains unused nodes"
    assert all(len(e) == 9 for els in mesh.elsets.values() for e in els), "S8R needs 8 nodes"
    # one diaphragm per bay boundary, each with (ny/2) x (nz/2) elements
    assert len(mesh.elsets["DIAPH"]) == (d.n_bays() + 1) * (info["ny"] // 2) * (info["nz"] // 2)
    xs = [p[0] for p in mesh.nodes.values()]
    assert min(xs) == pytest.approx(0.0) and max(xs) == pytest.approx(d.span)


# Requirement R4: the applied loads add up to the design wheel load
@pytest.mark.parametrize("d", [GirderDesign(), GirderDesign(span=12000.0, capacity_t=25.0, web_height=800.0)])
def test_wheel_loads_sum_to_design_load(tmp_path, d):
    path = tmp_path / "g.inp"
    write_inp(d, str(path))
    text = path.read_text()
    static = text.split("*STATIC")[1].split("*DLOAD")[0]
    loads = [float(line.split(",")[2]) for line in static.splitlines()[2:] if line.count(",") == 2]
    assert sum(loads) == pytest.approx(-d.wheel_load_total(), rel=1e-6)
    assert all(f < 0 for f in loads), "wheel loads must point downwards"


def test_beam_theory_reference_by_hand():
    """Independent hand calculation of the reference girder (README, section 2)."""
    d = GirderDesign()
    I = 2 * 500 * 16 * 500 ** 2 + 2 * 500 * 16 ** 3 / 12 + 2 * 8 * 1000 ** 3 / 12
    P, a, L = d.wheel_load_total() / 2, 8000 - 750, 16000
    q = d.mass_t() / L * G_ACC
    M = P * a + q * L ** 2 / 8
    assert beam_theory(d)["sigma_vm_mpa"] == pytest.approx(M * (500 + 8) / I, rel=1e-9)
    assert 13.0 < beam_theory(d)["deflection_mm"] < 14.0
    assert math.isfinite(beam_theory(d)["f_vert_hz"])
