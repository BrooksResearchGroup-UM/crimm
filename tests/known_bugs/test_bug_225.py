"""Known bug #225, not fixed yet: Links to branched glycans are dropped.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import pytest
from conftest import parse_structure


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#225: residues of branched entities have no label_seq_id and are not found",
)
def test_links_to_branched_glycans_are_kept():
    """1WCT has NGA on Thr10, and GAL on the NGA."""
    model = parse_structure("1wct", use_bio_assembly=False).models[0]
    lengths = {
        frozenset((a.parent.resname, b.parent.resname)): a - b
        for a, b in model.connect_atoms["covale"]
    }
    assert len(model.connect_atoms["covale"]) == 8
    assert lengths[frozenset(("THR", "NGA"))] == pytest.approx(1.465, abs=0.01)
    assert lengths[frozenset(("NGA", "GAL"))] == pytest.approx(1.440, abs=0.01)
