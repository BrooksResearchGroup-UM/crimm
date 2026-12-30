"""Connection records (struct_conn) read from mmCIF."""

import io

import pytest
from conftest import DATA_DIR

from crimm.IO import MMCIFParser

# The first disulfide of 1CRN: Cys3 SG - Cys40 SG, both under 1_555
FIRST_DISULFIDE = "A CYS 3  A CYS 40 1_555"


def _parse_changed(old, new):
    text = (DATA_DIR / "1crn.cif").read_text()
    assert text.count(old) == 1
    parser = MMCIFParser(QUIET=True, use_bio_assembly=False)
    return parser.get_structure(io.StringIO(text.replace(old, new))).models[0]


def _bonded(model):
    return {
        frozenset(atom.parent.id[1] for atom in pair)
        for pair in model.connect_atoms["disulf"]
    }


def test_link_to_a_symmetry_copy_is_not_a_bond_in_the_model():
    """#223: the first disulfide of 1CRN changed to go to a symmetry copy of Cys40."""
    with pytest.warns(UserWarning, match="Left out 1 disulf .* symmetry copy"):
        model = _parse_changed(FIRST_DISULFIDE, "A CYS 3  A CYS 40 2_555")
    assert _bonded(model) == {frozenset((4, 32)), frozenset((16, 26))}


def test_link_under_one_operator_is_kept():
    model = _parse_changed(FIRST_DISULFIDE, FIRST_DISULFIDE)
    assert _bonded(model) == {
        frozenset((3, 40)),
        frozenset((4, 32)),
        frozenset((16, 26)),
    }
