"""Reproducibility: the provenance records must match the files in the repository (requirement R10)."""
import json
import os

import pytest

import provenance
from conftest import ROOT


def test_text_hash_ignores_line_endings(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x,y\r\n1,2\r\n")
    b.write_bytes(b"x,y\n1,2\n")
    assert provenance.sha256(str(a)) == provenance.sha256(str(b))


@pytest.mark.parametrize("tag", ["train", "test"])
def test_dataset_hash_matches_record(tag):
    rec = json.load(open(os.path.join(ROOT, "data", f"{tag}_provenance.json")))
    assert provenance.sha256(os.path.join(ROOT, "data", f"{tag}.csv")) == rec["csv_sha256"]


def test_models_match_record():
    rec = json.load(open(os.path.join(ROOT, "results", "models", "provenance.json")))
    for name, h in rec["model_files"].items():
        assert provenance.sha256(os.path.join(ROOT, "results", "models", name)) == h, name
    for name, h in rec["training_data"].items():
        assert provenance.sha256(os.path.join(ROOT, "data", name)) == h, name


def test_stored_benchmarks_passed():
    rec = json.load(open(os.path.join(ROOT, "results", "benchmarks.json")))
    for case in ("LE1", "BUCK", "FREQ"):
        assert rec["benchmarks"][case]["passed"], case
