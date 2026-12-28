"""Known bug #216, not fixed yet: Twelve of the bundled RTF files cannot be loaded as a ResidueTopologySet.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import pytest

from crimm.Modeller.TopoLoader import (
    ResidueTopologySet,
    rtf_path_dict,
)

LOADABLE = ("protein", "nucleic", "lipid", "carb", "ethers", "water_ions")


@pytest.mark.parametrize(
    "name",
    [
        name
        if name in LOADABLE
        else pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                raises=(TypeError, ValueError),
                reason="#216: masses are in another file, or a DONO line has a comment",
            ),
        )
        for name in rtf_path_dict
    ],
)
def test_every_bundled_rtf_file_loads(name):
    assert ResidueTopologySet(name).residues
