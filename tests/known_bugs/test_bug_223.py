"""Known bug #223, not fixed yet: Links to a symmetry copy are bonded inside the deposited model.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import io

import pytest
from conftest import DATA_DIR

from crimm.IO import MMCIFParser


def _parse_changed(pdb_id, old, new):
    """Parse a fixture with one piece of its text replaced."""
    text = (DATA_DIR / f"{pdb_id}.cif").read_text()
    assert text.count(old) == 1
    parser = MMCIFParser(QUIET=True, use_bio_assembly=False)
    return parser.get_structure(io.StringIO(text.replace(old, new))).models[0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#223: ptnr1_symmetry and ptnr2_symmetry of struct_conn are not read",
)
def test_link_to_a_symmetry_copy_is_not_a_bond_in_the_model():
    """The first disulfide of 1CRN, changed to go to a symmetry copy of Cys40."""
    model = _parse_changed("1crn", "A CYS 3  A CYS 40 1_555", "A CYS 3  A CYS 40 2_555")
    bonded = {
        frozenset(atom.parent.id[1] for atom in pair)
        for pair in model.connect_atoms["disulf"]
    }
    assert bonded == {frozenset((4, 32)), frozenset((16, 26))}
