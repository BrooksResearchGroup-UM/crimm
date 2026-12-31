"""Move to test_assembly.py when the parser copies connection records."""

import pytest
from test_assembly import FOURFOLD, IDENTITY, parse


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#256: only the deposited chain receives disulfide records",
)
def test_assembly_copies_have_their_own_disulfides():
    model = parse("1crn", [(1, "(1,2)", "A")], {1: IDENTITY, 2: FOURFOLD})
    expected = {
        frozenset((id(chain[i]["SG"]), id(chain[j]["SG"])))
        for chain in model
        for i, j in [(3, 40), (4, 32), (16, 26)]
    }
    pairs = model.connect_atoms["disulf"]
    assert {frozenset(map(id, pair)) for pair in pairs} == expected
    assert len(pairs) == len(expected)
