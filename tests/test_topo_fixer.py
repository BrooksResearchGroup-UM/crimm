"""fix_chain with residues whose backbone is incomplete.

1E66 (acetylcholinesterase) ends with Ala536, of which only N is deposited. Two
things failed on it: Leu535 looked up +CA in Ala536 (KeyError), and Ala536 could
not be built from its own internal coordinates, which need CA or C next to N.
1UBQ residues are reduced to their N here to reproduce both.
"""

import warnings

import numpy as np
import pytest
from conftest import make_organized_model

from crimm.Modeller import TopologyGenerator
from crimm.Modeller.TopoFixer import fix_chain

BACKBONE = ("N", "CA", "C", "O")


def _chain_with_lone_n(resseq, **generate_options):
    model = make_organized_model("1ubq")
    chain = model.protein[0]
    crystal = {atom.get_id(): atom.coord.copy() for atom in chain[resseq]}
    for atom in list(chain[resseq]):
        if atom.get_id() != "N":
            chain[resseq].detach_child(atom.get_id())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            chain, first_patch="ACE", last_patch="CT3", QUIET=True, **generate_options
        )
    return chain, crystal


@pytest.mark.parametrize("resseq", [40, 76])
def test_residue_with_only_n_is_built(resseq):
    """76 is the C-terminal residue (the 1E66 case); 40 is mid-chain, so 39 also
    finds no +CA."""
    chain, _ = _chain_with_lone_n(resseq)
    with pytest.warns(
        UserWarning, match=r"Neighbor backbone atoms \['\+N', '\+CA'\]|place holders"
    ):
        fix_chain(chain)
    residue = chain[resseq]
    assert set(BACKBONE) <= {atom.get_id() for atom in residue}
    assert set(residue.topo_definition.atom_dict) == {a.get_id() for a in residue}
    assert 1.2 < chain[resseq - 1]["C"] - residue["N"] < 1.45
    assert 1.4 < residue["N"] - residue["CA"] < 1.55
    assert 1.45 < residue["CA"] - residue["C"] < 1.6


def test_c_terminal_residue_with_only_n_follows_the_chain():
    """CA is placed from the previous residue's backbone (CA-C-+N-+CA), so it lands
    near the deposited one."""
    chain, crystal = _chain_with_lone_n(76)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fix_chain(chain)
    assert np.linalg.norm(chain[76]["CA"].coord - crystal["CA"]) < 0.3


def test_lone_n_residue_in_a_segmented_chain(organized_model):
    """The 1E66 workflow: allow_segments, no terminal patches, then fix_chain."""
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] in (30, 31):
            chain.detach_child(residue.id)
    for atom in list(chain[76]):
        if atom.get_id() != "N":
            chain[76].detach_child(atom.get_id())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(chain, allow_segments=True, QUIET=True)
        fix_chain(chain)
    assert chain.segmented
    assert set(BACKBONE) <= {atom.get_id() for atom in chain[76]}
