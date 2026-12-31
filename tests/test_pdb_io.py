"""PDB string output and the PDB parser."""

import io
import warnings

import numpy as np
import pytest

from crimm.IO import PDBParser
from crimm.IO.PDBString import get_pdb_str
from crimm.StructEntities.Residue import DisorderedResidue


def reparse(text, tmp_path):
    path = tmp_path / "out.pdb"
    path.write_text(text)
    return PDBParser(QUIET=True).get_structure(str(path))


def test_atom_line_format(load_structure):
    residue = load_structure("1ubq").models[0]["A"][1]
    lines = get_pdb_str(residue).splitlines()
    assert lines[0] == (
        "ATOM      1  N   MET A   1      27.340  24.430   2.614  1.00  9.67"
        "           N  "
    )
    assert all(len(line) == 80 for line in lines if line.startswith("ATOM"))
    assert lines[-2].startswith("TER")
    assert lines[-1] == "END"


def test_one_line_per_atom(load_structure):
    model = load_structure("1ubq").models[0]
    lines = get_pdb_str(model).splitlines()
    records = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    assert len(records) == 660
    assert sum(line.startswith("TER") for line in lines) == 2


def test_round_trip_of_parsed_structure(load_structure, tmp_path):
    model = load_structure("1ubq").models[0]
    original = np.array([atom.coord for atom in model.get_atoms()])
    reread = reparse(get_pdb_str(model), tmp_path)
    chains = [(c.id, c.chain_type, len(c)) for c in reread.models[0]]
    assert chains == [("A", "Polypeptide(L)", 76), ("B", "Solvent", 58)]
    coords = np.array([atom.coord for atom in reread.get_atoms()])
    assert coords == pytest.approx(original, abs=1e-3)


def test_round_trip_after_topology_with_water_conversion(shared_prepared, tmp_path):
    model = shared_prepared("1ubq")
    reread = reparse(get_pdb_str(model, convert_water=True), tmp_path)
    assert len(list(reread.get_atoms())) == len(list(model.get_atoms()))
    assert [c.chain_type for c in reread.models[0]] == ["Polypeptide(L)", "Solvent"]


def test_round_trip_after_topology_default_options(shared_prepared, tmp_path):
    model = shared_prepared("1ubq")
    reread = reparse(get_pdb_str(model), tmp_path)
    assert len(list(reread.get_atoms())) == len(list(model.get_atoms()))
    water = reread.models[0]["B"]
    assert [c.chain_type for c in reread.models[0]] == ["Polypeptide(L)", "Solvent"]
    assert {res.resname for res in water} == {"TIP3"}
    assert [res.id for res in water] == [res.id for res in model["B"]]


def test_four_character_resname_keeps_chain_column(shared_prepared):
    lines = get_pdb_str(shared_prepared("1ubq")).splitlines()
    water = next(line for line in lines if "TIP3" in line)
    # residue name in columns 18-21, chain ID in column 22, resseq in 23-26
    assert water[17:21] == "TIP3"
    assert water[21] == "B"
    assert water[22:26] == "   1"
    assert len(water) == 80
    ter = [line for line in lines if line.startswith("TER")][-1]
    assert ter[17:21] == "TIP3"
    assert ter[21] == "B"


def test_parser_reads_four_character_resnames_in_every_model(tmp_path):
    # columns: 1-6 record, 7-11 serial, 13-16 atom, 18-21 residue, 22 chain, 23-26 resseq
    record = "HETATM    1  P   POPCL   1       0.000   0.000   0.000  1.00  0.00           P  "
    text = f"MODEL        1\n{record}\nENDMDL\nMODEL        2\n{record}\nENDMDL\nEND\n"
    path = tmp_path / "lipid.pdb"
    path.write_text(text)
    structure = PDBParser(QUIET=True, first_model_only=False).get_structure(str(path))
    residues = [res for model in structure for res in model.get_residues()]
    assert [(res.resname, res.id) for res in residues] == [
        ("POPC", ("H_POPC", 1, " ")),
        ("POPC", ("H_POPC", 1, " ")),
    ]


def _hetatm(record, serial, atom, resname, chain, resseq, element):
    return (
        f"{record:<6}{serial:>5} {atom:<4} {resname:<4}{chain}{resseq:>4}    "
        f"   0.000   0.000{3.0 * serial:8.3f}  1.00  0.00          {element:>2}  "
    )


def test_wide_resname_does_not_rename_an_atom_residue_of_the_same_number():
    lines = [
        _hetatm("ATOM", 1, "CA", "ALA", "A", 1, "C"),
        _hetatm("HETATM", 2, "C1", "ALAD", "A", 1, "C"),
    ]
    structure = PDBParser(QUIET=True, strict_parser=False).get_structure(
        io.StringIO("\n".join(lines) + "\nEND\n"), "atom-and-hetatm"
    )
    protein = [res for res in structure.get_residues() if res.id[0] == " "]
    assert [res.resname for res in protein] == ["ALA"]


def test_tip3_and_hoh_of_the_same_number_both_parse():
    lines = [
        _hetatm("HETATM", 1, "O", "HOH", "W", 1, "O"),
        _hetatm("HETATM", 2, "OH2", "TIP3", "W", 1, "O"),
    ]
    structure = PDBParser(QUIET=True, strict_parser=False).get_structure(
        io.StringIO("\n".join(lines) + "\nEND\n"), "two-waters"
    )
    residues = sorted((res.resname, res.id[0]) for res in structure.get_residues())
    assert residues == [("HOH", "W"), ("TIP3", "H_TIP3")]


def test_two_wide_resnames_of_the_same_number_both_restored():
    lines = [
        _hetatm("HETATM", 1, "P", "POPC", "L", 1, "P"),
        _hetatm("HETATM", 2, "O3", "CHOL", "L", 1, "O"),
    ]
    structure = PDBParser(QUIET=True, strict_parser=False).get_structure(
        io.StringIO("\n".join(lines) + "\nEND\n"), "two-lipids"
    )
    assert sorted(res.resname for res in structure.get_residues()) == ["CHOL", "POPC"]


@pytest.mark.parametrize("resname", ["POPC", "ALA"])
def test_parser_reads_an_open_file_handle(resname):
    # The SwissModel fetchers pass an io.StringIO and an explicit structure id.
    record = (
        f"HETATM    1  P   {resname:<4}L   1       0.000   0.000   0.000  1.00  0.00"
        "           P  "
    )
    handle = io.StringIO(f"{record}\nEND\n")
    structure = PDBParser(QUIET=True).get_structure(handle, "from-handle")
    residues = list(structure.get_residues())
    assert [res.resname for res in residues] == [resname]


def test_include_alt_writes_all_locations(load_structure):
    model = load_structure("2igd").models[0]

    def n_records(text):
        return sum(line.startswith(("ATOM", "HETATM")) for line in text.splitlines())

    assert n_records(get_pdb_str(model)) == 574
    assert n_records(get_pdb_str(model, include_alt=True)) == 606


def test_pdb_parser_keeps_hetatm_residues_of_a_polymer_chain():
    """#178: ligands and waters with the polymer's chain ID used to be dropped."""
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   3.000  1.00  0.00           C  ",
        "HETATM    2  C1  ALD A 101       0.000   0.000   6.000  1.00  0.00           C  ",
        "HETATM    3  O   HOH A 201       0.000   0.000   9.000  1.00  0.00           O  ",
    ]
    structure = PDBParser(QUIET=True).get_structure(
        io.StringIO("\n".join(lines) + "\nEND\n"), "polymer-and-hetatm"
    )
    resnames = sorted(res.resname for res in structure.get_residues())
    assert resnames == ["ALA", "ALD", "HOH"]
    found = [(c.chain_type, [r.resname for r in c]) for c in structure[0]]
    assert found == [
        ("Polypeptide(L)", ["ALA"]),
        ("Heterogens", ["ALD"]),
        ("Solvent", ["HOH"]),
    ]
    assert len({c.id for c in structure[0]}) == 3


def _parse_lines(lines):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PDBParser(QUIET=True).get_structure(
            io.StringIO("\n".join(lines) + "\nEND\n"), "test"
        )


def _ca(serial, record, resname, resseq, z, altloc=" ", icode=" "):
    return (
        f"{record:<6}{serial:>5}  CA {altloc}{resname} A{resseq:>4}{icode}   "
        f"{0.0:8.3f}{0.0:8.3f}{z:8.3f}  1.00  0.00           C  "
    )


def test_polymer_keeps_the_order_of_the_file():
    """From the Macroscope review of #260: residues with insertion codes (1NSA
    numbers a segment 7A-95A after 4-308) keep the file's order."""
    lines = [
        _ca(1, "ATOM", "ALA", 10, 0.0),
        _ca(2, "ATOM", "GLY", 11, 3.8),
        _ca(3, "ATOM", "SER", 7, 7.6, icode="A"),
        _ca(4, "HETATM", "MSE", 8, 11.4, icode="A"),
    ]
    chain = _parse_lines(lines)[0].child_list[0]
    assert [(r.resname, r.id[1], r.id[2]) for r in chain] == [
        ("ALA", 10, " "),
        ("GLY", 11, " "),
        ("SER", 7, "A"),
        ("MSE", 8, "A"),
    ]


def test_modified_residue_alternative_of_an_atom_residue():
    """From the Macroscope review of #260: MET altloc A and MSE altloc B at one
    position are one DisorderedResidue, not two residues."""
    lines = [
        _ca(1, "ATOM", "ALA", 1, 0.0),
        _ca(2, "ATOM", "MET", 2, 3.8, altloc="A"),
        _ca(3, "HETATM", "MSE", 2, 3.9, altloc="B"),
        _ca(4, "ATOM", "GLY", 3, 7.6),
    ]
    chain = _parse_lines(lines)[0].child_list[0]
    assert len(chain) == 3
    at_2 = chain.child_list[1]
    assert isinstance(at_2, DisorderedResidue)
    assert sorted(at_2.child_dict) == ["MET", "MSE"]
    assert len(list(chain.get_atoms())) == 3


def test_same_name_under_both_flags_is_not_an_alternative():
    """From the Macroscope review of #260: an ATOM ALA and a HETATM ALA at one
    position raised AssertionError (alternatives must differ in name)."""
    lines = [
        _ca(1, "ATOM", "ALA", 1, 0.0),
        _ca(2, "HETATM", "ALA", 1, 0.5),
        _ca(3, "ATOM", "GLY", 2, 3.8),
    ]
    structure = _parse_lines(lines)
    polymer = structure[0].child_list[0]
    assert [r.resname for r in polymer] == ["ALA", "GLY"]
    assert not any(isinstance(r, DisorderedResidue) for r in polymer)


def test_modified_residue_stays_in_its_polymer_chain():
    """#178: a HETATM residue of the polymer (MSE) is not taken for a ligand."""
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   3.000  1.00  0.00           C  ",
        "HETATM    2  CA  MSE A   2       0.000   0.000   6.800  1.00  0.00           C  ",
        "ATOM      3  CA  GLY A   3       0.000   0.000  10.600  1.00  0.00           C  ",
        "HETATM    4  C1  ALD A 101       5.000   0.000   6.000  1.00  0.00           C  ",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = PDBParser(QUIET=True).get_structure(
            io.StringIO("\n".join(lines) + "\nEND\n"), "modified"
        )
    found = [(c.chain_type, [r.resname for r in c]) for c in structure[0]]
    assert found == [
        ("Polypeptide(L)", ["ALA", "MSE", "GLY"]),
        ("Heterogens", ["ALD"]),
    ]


@pytest.mark.xfail(
    strict=True,
    raises=IndexError,
    reason="#195: PDBParser leaves reported_res empty, and Chain.masked_seq "
    "indexes it for a chain of one residue",
)
def test_single_residue_chain_gets_topology(load_structure, tmp_path):
    import warnings

    from crimm.Modeller import TopologyGenerator
    from crimm.StructEntities.OrganizedModel import OrganizedModel

    gln = load_structure("1ubq").models[0].child_list[0][2]
    lines = []
    for i, atom in enumerate(gln, start=1):
        name = f" {atom.name}" if len(atom.name) < 4 else atom.name
        x, y, z = atom.coord
        lines.append(
            f"ATOM  {i:5d} {name:<4} GLN A   2    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {atom.element:>2}"
        )
    path = tmp_path / "gln.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = OrganizedModel(PDBParser(QUIET=True).get_structure(str(path)))
        TopologyGenerator().generate_model(model, QUIET=True)
    assert model.protein[0].residues[0].topo_definition is not None
