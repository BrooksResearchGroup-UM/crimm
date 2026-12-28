"""Known bug #236, not fixed yet: CGenFF cannot be the first topology loaded into CHARMM.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import glob
import os
import subprocess
import sys

import pytest


@pytest.mark.pycharmm
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#236: cgenff.rtf is always appended, and CHARMM stops if there is nothing yet",
)
def test_cgenff_can_be_the_first_topology_in_charmm():
    """As for a model that has only ligands. CHARMM ends the process, hence another one."""
    if not glob.glob(os.path.join(os.environ.get("CHARMM_LIB_DIR", ""), "libchmm.*")):
        pytest.skip("CHARMM library not found (set CHARMM_LIB_DIR)")
    pytest.importorskip("pycharmm")
    code = "from crimm.Adaptors import pyCHARMMAdaptors as a; a.load_cgenff_toppar(); "
    code += "import os; os._exit(0)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert done.returncode == 0
