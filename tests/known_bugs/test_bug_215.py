"""Known bug #215, not fixed yet: Modified and unmodified residue at one position are kept as two consecutive residues.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import io

import pytest
from conftest import DATA_DIR

from crimm.IO import MMCIFParser
from crimm.StructEntities.Residue import DisorderedResidue


@pytest.mark.xfail(
    strict=True,
    reason="#215: alternatives of one position are not merged if one is HETATM",
)
def test_modified_and_unmodified_residue_share_a_position():
    """1EJG has Pro22/Ser22. Here Ser22 is a HETATM record, as a modified residue is."""
    lines = (DATA_DIR / "1ejg.cif").read_text().splitlines(keepends=True)
    changed = [
        line.replace("ATOM ", "HETATM ", 1)
        if line.startswith("ATOM ") and " SER A 1 22 " in line
        else line
        for line in lines
    ]
    assert changed != lines
    chain = (
        MMCIFParser(QUIET=True)
        .get_structure(io.StringIO("".join(changed)))
        .models[0]["A"]
    )
    at_22 = [residue for residue in chain if residue.id[1] == 22]
    assert len(at_22) == 1
    assert isinstance(at_22[0], DisorderedResidue)
