"""Known bug #230, not fixed yet: Overlapping loop junctions are not reported.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import warnings

import pytest
from conftest import parse_structure

from crimm.Modeller import LoopBuilder


def _ubiquitin(without=()):
    """Chain A of 1UBQ; the residues left out still are in its sequence."""
    chain = parse_structure("1ubq", include_solvent=False).models[0]["A"]
    for number in without:
        chain.detach_child(chain[number].id)
    return chain


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#230: only junctions longer than 2.0 A are reported",
)
def test_overlapping_junction_warns():
    template = _ubiquitin()
    towards_30 = template[30]["C"].coord - template[31]["N"].coord
    for atom in template[31]:
        atom.coord = atom.coord + 0.7 * towards_30
    chain = _ubiquitin(without=range(31, 41))
    builder = LoopBuilder.ChainLoopBuilder(chain, pdbid="NONE")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder.build_from_template(template)
    # an ideal C-N is 1.33 A
    if builder.build_report[0]["junction_CN"]["before"] > 1.0:
        raise ValueError("the changed template does not overlap the chain")
    assert any("31-40 (before" in str(w.message) for w in caught)
