"""Known bug #227, not fixed yet: One unsuitable template stops build_from_homology for all gaps.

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
    raises=ZeroDivisionError,
    reason="#227: no residue is found to superimpose on when the gap lies beyond the last "
    "one that model and template share",
)
def test_template_that_ends_before_a_gap_does_not_stop_the_others(monkeypatch):
    def fetch(pdb_id, **kwargs):
        # 2AAA has the residues of the gap, and shares only 1 to 30 with the model
        far = [*range(31, 50), *range(53, 77)]
        return {"A": _ubiquitin(without=far if pdb_id == "2AAA" else ())}

    monkeypatch.setattr(LoopBuilder, "fetch_rcsb", fetch)
    builder = LoopBuilder.ChainLoopBuilder(_ubiquitin(without=(50, 51, 52)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        builder.build_from_pdbids(["2AAA.A", "1UBQ.A"])
    assert [item["gap"] for item in builder.build_report] == [(50, 52)]
    assert builder.build_report[0]["template"] == "1UBQ.A"
