"""Known bug #228, not fixed yet: AlphaFold models without pdbx_strand_id cannot be parsed.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import io

import pytest
from conftest import DATA_DIR, parse_structure

from crimm.IO import MMCIFParser


def _parse_changed(pdb_id, old, new):
    """Parse a fixture with one piece of its text replaced."""
    text = (DATA_DIR / f"{pdb_id}.cif").read_text()
    assert text.count(old) == 1
    parser = MMCIFParser(QUIET=True, use_bio_assembly=False)
    return parser.get_structure(io.StringIO(text.replace(old, new))).models[0]


def _ubiquitin(without=()):
    """Chain A of 1UBQ; the residues left out still are in its sequence."""
    chain = parse_structure("1ubq", include_solvent=False).models[0]["A"]
    for number in without:
        chain.detach_child(chain[number].id)
    return chain


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason="#228: the parser needs the optional item _entity_poly.pdbx_strand_id",
)
def test_file_without_strand_ids_is_parsed():
    """Some models of the AlphaFold database lack the item."""
    item = "_entity_poly.pdbx_strand_id                 A \n"
    chain = _parse_changed("1ubq", item, "")["A"]
    assert len(chain) == 76
    assert chain.can_seq == _ubiquitin().can_seq
