"""Known bug #224, not fixed yet: Chains of one entity all get the author chain id of the last one.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import pytest
from conftest import parse_structure


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#224: the chains of an entity all get the last one's author chain id",
)
def test_each_chain_of_an_entity_has_its_own_author_chain_id():
    """1BNA has two copies of one strand, chains A and B by either naming."""
    model = parse_structure("1bna", use_bio_assembly=False, include_solvent=False)
    chains = {chain.id: chain.author_chain_id for chain in model.models[0]}
    assert chains == {"A": "A", "B": "B"}
