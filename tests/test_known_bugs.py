"""Bugs found by running crimm over the PDB, not fixed yet.

Each test states the correct behaviour. The change that fixes a bug removes its marker and
moves the test to the module it belongs to.
"""

import io
import warnings

import pytest
from conftest import DATA_DIR, parse_structure

from crimm.IO import MMCIFParser
from crimm.Modeller import TopologyGenerator
from crimm.Modeller.TopoLoader import ResidueTopologySet, rtf_path_dict
from crimm.StructEntities.Residue import DisorderedResidue, Residue

LOADABLE = ("protein", "nucleic", "lipid", "carb", "ethers", "water_ions")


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
