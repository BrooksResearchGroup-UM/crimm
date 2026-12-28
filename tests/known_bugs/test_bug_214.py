"""Known bug #214, not fixed yet: A chain ending in ACE corrupts TopologyGenerator: every later structure fails.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import warnings

import pytest
from conftest import parse_structure

from crimm.Modeller import TopologyGenerator


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#214: the patch ACE is taken as the definition of a residue named ACE, and the "
    "patched patch stays in the generator",
)
def test_generator_works_after_a_failure():
    def generate(chain):
        generator.generate(chain, first_patch="ACE", last_patch="CT3", QUIET=True)

    generator = TopologyGenerator()
    capped = parse_structure("1crn").models[0]["A"]
    last = capped.residues[-1]
    last.resname = "ACE"
    for atom in list(last):
        if atom.name not in ("C", "O"):
            last.detach_child(atom.id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            generate(capped)
        except ValueError:
            pass  # whether this chain can be generated is not the point
        generate(parse_structure("1crn").models[0]["A"])
