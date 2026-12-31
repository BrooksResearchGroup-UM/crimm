"""Sequence heterogeneity is parsed into a DisorderedResidue (#189, #190).

Crambin at 0.54 Å (1EJG) has two residue names at two positions: Pro22/Ser22 and
Leu25/Ile25. At 22 the backbone N is listed once, with a blank altloc, in the Pro
residue; it belongs to both alternatives. At 25 every atom has a label (A for Leu,
B and C for Ile).
"""

import io
import warnings

import numpy as np
import pytest
from conftest import DATA_DIR, parse_structure

from crimm.IO import MMCIFParser, PDBParser
from crimm.IO.StructureBuilder import StructureBuilder
from crimm.Modeller import TopologyGenerator
from crimm.StructEntities.OrganizedModel import OrganizedModel
from crimm.StructEntities.Residue import DisorderedResidue
from crimm.Utils.StructureUtils import get_altloc_entities, resolve_altlocs


def _parse(fmt):
    if fmt == "cif":
        return parse_structure("1ejg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PDBParser(QUIET=True).get_structure(str(DATA_DIR / "1ejg.pdb"))


def _labels(atom):
    if atom.is_disordered() == 2:
        return "".join(sorted(atom.child_dict))
    return atom.get_altloc()


def _heavy(residue):
    return {a.get_id(): _labels(a) for a in residue if a.element != "H"}


@pytest.fixture(params=["cif", "pdb"])
def chain(request):
    return _parse(request.param).models[0].child_list[0]


def test_heterogeneous_positions_become_disordered_residues(chain):
    assert chain.chain_type == "Polypeptide(L)"
    assert len(chain) == 46
    assert [r.id[1] for r in chain.child_list] == list(range(1, 47))
    for resseq, names in ((22, {"PRO", "SER"}), (25, {"LEU", "ILE"})):
        res = chain[resseq]
        assert isinstance(res, DisorderedResidue)
        assert set(res.child_dict) == names
    assert chain.missing_res == []


def test_alternatives_hold_their_own_atoms(chain):
    pro, ser = chain[22].child_dict["PRO"], chain[22].child_dict["SER"]
    assert _heavy(pro) == {
        "N": " ", "CA": "A", "C": "A", "O": "A", "CB": "A", "CG": "A", "CD": "A"
    }  # fmt: skip
    assert _heavy(ser) == {
        "N": " ", "CA": "BC", "C": "BC", "O": "BC", "CB": "BC", "OG": "BC"
    }  # fmt: skip
    # Before #189 the mmCIF parser merged both into one PRO that held an OG.
    assert "OG" not in pro
    leu, ile = chain[25].child_dict["LEU"], chain[25].child_dict["ILE"]
    assert set(_heavy(leu).values()) == {"A"}
    assert set(_heavy(ile).values()) == {"BC"}


def test_blank_altloc_atom_is_shared_by_every_alternative(chain):
    """The file lists Pro22/Ser22's N once; the Ser alternative gets a copy."""
    pro, ser = chain[22].child_dict["PRO"], chain[22].child_dict["SER"]
    assert ser["N"] is not pro["N"]
    assert ser["N"].parent is ser
    assert (ser["N"].coord == pro["N"].coord).all()
    assert ser.child_list[0].get_id() == "N"  # in the donor's order


def test_altloc_a_alternative_is_selected(chain):
    """All alternatives share the wrapper's id; selection goes by first label."""
    assert chain[22].resname == "PRO"
    assert chain[25].resname == "LEU"


@pytest.mark.parametrize(
    "altloc, at22, at25", [("first", "PRO", "LEU"), ("B", "SER", "ILE")]
)
def test_resolve_then_topology(altloc, at22, at25):
    model = OrganizedModel(parse_structure("1ejg").models[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        counts = resolve_altlocs(model, altloc=altloc)
        assert counts["residues"] == 2
        assert get_altloc_entities(model) == []
        TopologyGenerator().generate_model(model, QUIET=True)
    chain = model.protein[0]
    assert (chain[22].resname, chain[25].resname) == (at22, at25)
    assert chain[22].topo_definition is not None
    assert chain[22]["N"].get_altloc() == " "  # the shared N, not a rebuilt one
    assert chain.missing_res == []


def test_duplicate_id_in_a_plain_chain_makes_a_disordered_residue():
    """PDB chains are plain Chains while they are parsed (#190)."""
    from crimm.StructEntities.Atom import Atom
    from crimm.StructEntities.Chain import Chain
    from crimm.StructEntities.Residue import Residue

    builder = StructureBuilder()
    chain = Chain("A")
    for resname, altloc in (("PRO", "A"), ("SER", "B")):
        res = Residue((" ", 22, " "), resname, " ")
        res.add(Atom("CA", [0.0, 0.0, 0.0], 0.0, 0.5, altloc, " CA ", 1, "C"))
        builder.add_residue(res, chain)
    (res,) = chain.child_list
    assert isinstance(res, DisorderedResidue)
    assert set(res.child_dict) == {"PRO", "SER"}


def test_blank_altloc_atom_in_a_later_alternative(tmp_path):
    """The shared atom may come with the second name, not the first."""
    lines = [
        "ATOM      1  CA APRO A  22       0.000   0.000   0.000  0.50  5.00           C",
        "ATOM      2  N   SER A  22       1.000   0.000   0.000  1.00  5.00           N",
        "ATOM      3  CA BSER A  22       0.100   0.000   0.000  0.50  5.00           C",
        "END",
    ]
    path = tmp_path / "late_blank.pdb"
    path.write_text("\n".join(lines) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = PDBParser(QUIET=True).get_structure(str(path))
    (res,) = structure.models[0].child_list[0].child_list
    assert isinstance(res, DisorderedResidue)
    pro, ser = res.child_dict["PRO"], res.child_dict["SER"]
    assert set(_heavy(pro)) == {"CA", "N"} and set(_heavy(ser)) == {"CA", "N"}
    assert pro["N"].get_altloc() == ser["N"].get_altloc() == " "


def _build_late_blank(builder):
    """Alternative A (PRO) lacks N; the blank-altloc N comes with SER."""
    builder.init_structure("late")
    builder.set_header({})
    builder.init_model(0)
    builder.init_chain("A")
    builder.init_seg("    ")
    atoms = (
        ("PRO", "CA", "A", 0.0),
        ("SER", "N", " ", 1.0),
        ("SER", "CA", "B", 0.1),
    )
    for resname, name, altloc, x in atoms:
        builder.init_residue(resname, " ", 22, " ")
        builder.init_atom(
            name,
            np.array([x, 0.0, 0.0]),
            5.0,
            0.5,
            altloc,
            f" {name:<3}",
            None,
            name[0],
        )


@pytest.mark.parametrize("resname", ["PRO", "SER"])
def test_connect_record_names_an_alternative_before_sharing(resname):
    """Records are resolved before get_structure(); the N named for PRO is the
    one listed with SER, so it must already be shared (#189)."""
    builder = StructureBuilder()
    _build_late_blank(builder)
    record = {"chain": "A", "resname": resname, "resseq": 22, "altloc": None}
    builder.set_connect(
        {"covale": [({**record, "atom_id": "N"}, {**record, "atom_id": "CA"})]}
    )
    model = builder.get_structure().models[0]
    ((n_atom, ca_atom),) = model.connect_atoms["covale"]
    alternative = model.child_list[0][22].child_dict[resname]
    assert n_atom.parent is alternative and ca_atom.parent is alternative


def _1ejg_with_hetatm_ser22():
    """1EJG with Ser22 written as HETATM records, as a modified residue is."""
    lines = (DATA_DIR / "1ejg.cif").read_text().splitlines(keepends=True)
    changed = [
        line.replace("ATOM ", "HETATM ", 1)
        if line.startswith("ATOM ") and " SER A 1 22 " in line
        else line
        for line in lines
    ]
    assert changed != lines
    return MMCIFParser(QUIET=True).get_structure(io.StringIO("".join(changed)))


def test_modified_and_unmodified_residue_share_a_position():
    """#215: alternatives under different hetero flags (5L6U H_CME/CYS 244) were
    kept as two consecutive residues."""
    chain = _1ejg_with_hetatm_ser22().models[0]["A"]
    at_22 = [residue for residue in chain if residue.id[1] == 22]
    assert len(at_22) == 1
    assert isinstance(at_22[0], DisorderedResidue)
    assert sorted(at_22[0].child_dict) == ["PRO", "SER"]
    assert len(chain) == 46


@pytest.mark.parametrize("altloc", ["A", "B"])
def test_hetatm_alternative_resolves_to_one_residue(altloc):
    """#215: after resolve_altlocs one residue is left at 22 and topology builds."""
    model = _1ejg_with_hetatm_ser22().models[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolve_altlocs(model, altloc)
        organized = OrganizedModel(model)
        TopologyGenerator().generate_model(organized, QUIET=True)
    chain = organized.protein[0]
    assert len([r for r in chain if r.id[1] == 22]) == 1
    assert chain.undefined_res == []


def test_resolving_leaves_another_residue_lookup_alone():
    """From the Macroscope review of #261: resolving Pro22/Ser22 must not drop
    the lookup entry of another residue numbered 22 (a heterogen, say)."""
    chain = _parse("cif").models[0].child_list[0]
    other = ("H_NAG", 22, " ")
    chain.het_resseq_lookup[22] = other
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolve_altlocs(chain, "A")
    assert chain.het_resseq_lookup.get(22) == other
