"""Coordinates of the atoms that terminal patches add."""

import pytest


@pytest.mark.parametrize("pdb_id", ["1ubq", "1crn", "2igd", "3ptb"])
def test_c_terminal_cap_is_opposite_the_carbonyl_oxygen(shared_prepared, pdb_id):
    """#233: the N of a CT3 cap was built at N-CA-C-NT = 180 degrees whatever the
    O, 0.86 A from it in 1UBQ. In an amide O and N are 2.25 A apart."""
    model = shared_prepared(pdb_id)
    last = model.protein[0].residues[-1]
    assert last["O"] - last["NT"] == pytest.approx(2.25, abs=0.1)
    assert last["C"] - last["NT"] == pytest.approx(1.35, abs=0.05)
