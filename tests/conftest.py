import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from run_fem import CCX  # noqa: E402

HAS_CCX = shutil.which(CCX) is not None or os.path.isfile(CCX)
needs_ccx = pytest.mark.skipif(not HAS_CCX, reason="CalculiX (ccx) not found; set the CCX environment variable")

# Reference girder (GirderDesign defaults), FEM results with the standard mesh.
# Same values with CalculiX 2.17 and 2.24 (see CHANGELOG.md).
REFERENCE = dict(deflection_mm=13.544, sigma_vm_mpa=58.005, buckling_factor=7.599,
                 f_vert_hz=12.194, f_lat_hz=6.203)
