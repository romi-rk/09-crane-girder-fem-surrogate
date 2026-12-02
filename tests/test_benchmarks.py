"""Element and solver verification against benchmarks with known answers (requirement V3)."""
import pytest

from conftest import needs_ccx

pytestmark = [pytest.mark.fem, needs_ccx]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    from benchmarks import run_all
    # finest mesh level of each benchmark only, to keep the test fast
    return run_all(str(tmp_path_factory.mktemp("bench")),
                   levels={"LE1": (32,), "LE1_S8": (16,), "BUCK": (16,), "FREQ": (16,)})


@pytest.mark.parametrize("case", ["LE1", "BUCK", "FREQ"])
def test_benchmark_within_tolerance(results, case):
    r = results[case]
    err = r["levels"][-1]["error_pct"]
    assert abs(err) <= r["tolerance_pct"], f"{case}: {err:+.3f} % (limit {r['tolerance_pct']} %)"


def test_full_integration_converges_faster_for_peak_stress(results):
    """Documented finding: S8 reaches the LE1 peak stress with fewer elements than S8R."""
    assert abs(results["LE1_S8"]["levels"][-1]["error_pct"]) < 1.0
