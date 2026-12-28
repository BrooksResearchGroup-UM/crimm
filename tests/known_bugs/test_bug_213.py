"""Known bug #213, not fixed yet: Chains of one entity share het_resseq_lookup, so one copy breaks residue lookup in another.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import pytest
from conftest import parse_structure

from crimm.StructEntities.Residue import Residue


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="#213: Chain.copy() shares het_resseq_lookup with the original",
)
def test_residue_lookup_is_not_shared_with_a_copy():
    chain = parse_structure("1crn").models[0]["A"]
    before = chain[40]
    chain.copy().add(Residue((" ", 40, "A"), "GLY", " "))
    assert chain[40] is before
