"""Known bug #235, not fixed yet: Dihedrals over linear angles are generated and stop CHARMM.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import numpy as np
import pytest

from crimm.Modeller.TopoLoader import (
    CGENFFTopologyLoader,
    CGENFFTopologySet,
    HeterogenTopology,
)
from crimm.StructEntities.Atom import Atom
from crimm.StructEntities.Chain import Heterogens
from crimm.StructEntities.Residue import Heterogen

ACETONITRILE = """\
* Acetonitrile, as in cgenff.rtf
*
36 1

RESI ACN           0.000 ! C2H3N
GROUP
ATOM C1   CG331   -0.17
ATOM H11  HGA3     0.09
ATOM H12  HGA3     0.09
ATOM H13  HGA3     0.09
ATOM C2   CG1N1    0.36
ATOM N3   NG1T1   -0.46
BOND C1  C2  C2  N3
BOND C1  H11 C1  H12 C1  H13
END
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#235: dihedrals over a linear angle are generated, for which CGenFF has no "
    "parameters",
)
def test_no_dihedral_over_a_linear_angle():
    """CHARMM generates none (CHECKDH), so H-C-C#N must not be in the topology."""
    pytest.importorskip("rdkit")
    definitions = CGENFFTopologySet()
    definitions.load_rtf_block(ACETONITRILE)
    ligand = Heterogen(("H_ACN", 1, " "), "ACN", " ")
    for i, name in enumerate(("C1", "H11", "H12", "H13", "C2", "N3")):
        ligand.add(Atom(name, np.zeros(3), 0, 1, " ", name, i + 1, name[0]))
    CGENFFTopologyLoader._apply_ligand_topology_definition(ligand, definitions["ACN"])
    chain = Heterogens("A")
    chain.add(ligand)
    topology = HeterogenTopology().load_chain(chain)
    assert len(topology.angles) == 7
    assert not topology.dihedrals
