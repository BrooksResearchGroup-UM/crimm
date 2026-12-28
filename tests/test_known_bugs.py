"""Bugs found by running crimm over the PDB, not fixed yet.

Each test states the correct behaviour. The change that fixes a bug removes its marker and
moves the test to the module it belongs to.
"""

import glob
import io
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from conftest import DATA_DIR, parse_structure

from crimm.IO import MMCIFParser
from crimm.Modeller import LoopBuilder, TopologyGenerator
from crimm.Modeller.TopoLoader import (
    CGENFFTopologyLoader,
    CGENFFTopologySet,
    HeterogenTopology,
    ResidueTopologySet,
    rtf_path_dict,
)
from crimm.StructEntities.Atom import Atom
from crimm.StructEntities.Chain import Heterogens
from crimm.StructEntities.Residue import DisorderedResidue, Heterogen, Residue
from crimm.Utils import query_db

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


def _parse_changed(pdb_id, old, new):
    """Parse a fixture with one piece of its text replaced."""
    text = (DATA_DIR / f"{pdb_id}.cif").read_text()
    assert text.count(old) == 1
    parser = MMCIFParser(QUIET=True, use_bio_assembly=False)
    return parser.get_structure(io.StringIO(text.replace(old, new))).models[0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#223: ptnr1_symmetry and ptnr2_symmetry of struct_conn are not read",
)
def test_link_to_a_symmetry_copy_is_not_a_bond_in_the_model():
    """The first disulfide of 1CRN, changed to go to a symmetry copy of Cys40."""
    model = _parse_changed("1crn", "A CYS 3  A CYS 40 1_555", "A CYS 3  A CYS 40 2_555")
    bonded = {
        frozenset(atom.parent.id[1] for atom in pair)
        for pair in model.connect_atoms["disulf"]
    }
    assert bonded == {frozenset((4, 32)), frozenset((16, 26))}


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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#225: residues of branched entities have no label_seq_id and are not found",
)
def test_links_to_branched_glycans_are_kept():
    """1WCT has NGA on Thr10, and GAL on the NGA."""
    model = parse_structure("1wct", use_bio_assembly=False).models[0]
    lengths = {
        frozenset((a.parent.resname, b.parent.resname)): a - b
        for a, b in model.connect_atoms["covale"]
    }
    assert len(model.connect_atoms["covale"]) == 8
    assert lengths[frozenset(("THR", "NGA"))] == pytest.approx(1.465, abs=0.01)
    assert lengths[frozenset(("NGA", "GAL"))] == pytest.approx(1.440, abs=0.01)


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


class _NoAccession:
    """RCSB's answer for an entity without a UniProt accession (5G22, entity 1)."""

    status_code = 200

    @staticmethod
    def json():
        return [None]


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="#229: RCSB answers [null], and the accession is looked up in it",
)
def test_entity_without_uniprot_accession_gives_none(monkeypatch):
    monkeypatch.setattr(query_db.requests, "get", lambda *a, **k: _NoAccession())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert query_db.uniprot_id_query("5G22", 1) is None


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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#233: the N of a CT3 cap is placed at a fixed N-CA-C-NT dihedral of 180 degrees, "
    "whatever the position of the O",
)
def test_c_terminal_cap_is_opposite_the_carbonyl_oxygen(shared_prepared):
    last = shared_prepared("1ubq")["A"].residues[-1]
    # 2.25 A apart in an amide; 0.86 A here
    assert last["O"] - last["NT"] == pytest.approx(2.25, abs=0.1)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#234: an ion without a CHARMM definition stops the generation for the model",
)
def test_undefined_ion_does_not_stop_the_other_chains(organized_model):
    """3PTB with its calcium changed to nickel, which water_ions.str does not have."""
    model = organized_model("3ptb")
    (ion,) = model.ion[0].residues
    ion.resname = "NI"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
    assert model.protein[0].topology is not None
    assert model.ion[0].topology is None  # as for a ligand that is not defined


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


@pytest.mark.pycharmm
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#236: cgenff.rtf is always appended, and CHARMM stops if there is nothing yet",
)
def test_cgenff_can_be_the_first_topology_in_charmm():
    """As for a model that has only ligands. CHARMM ends the process, hence another one."""
    if not glob.glob(os.path.join(os.environ.get("CHARMM_LIB_DIR", ""), "libchmm.*")):
        pytest.skip("CHARMM library not found (set CHARMM_LIB_DIR)")
    pytest.importorskip("pycharmm")
    code = "from crimm.Adaptors import pyCHARMMAdaptors as a; a.load_cgenff_toppar(); "
    code += "import os; os._exit(0)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert done.returncode == 0
