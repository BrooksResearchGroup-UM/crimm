"""Known bug #233, not fixed yet: The CT3 cap is often placed on top of the residue's O.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import pytest


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#233: the N of a CT3 cap is placed at a fixed N-CA-C-NT dihedral of 180 degrees, "
    "whatever the position of the O",
)
def test_c_terminal_cap_is_opposite_the_carbonyl_oxygen(shared_prepared):
    last = shared_prepared("1ubq")["A"].residues[-1]
    # 2.25 A apart in an amide; 0.86 A here
    assert last["O"] - last["NT"] == pytest.approx(2.25, abs=0.1)
