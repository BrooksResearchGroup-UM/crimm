"""CHARMM topology generation on the fixture structures (no CGenFF)."""

import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.vectors import calc_dihedral
from conftest import ALL_IDS, EXPECTED, make_organized_model, parse_structure

from crimm.Modeller import TopologyGenerator
from crimm.Modeller.TopoLoader import prm_path_dict
from crimm.StructEntities.TopoElements import CMap, Dihedral, Improper

POLYMER_TYPES = ("Polypeptide(L)", "Polydeoxyribonucleotide", "Polyribonucleotide")


def polymers(model):
    return [chain for chain in model if chain.chain_type in POLYMER_TYPES]


def test_write_toppar_preserves_parameter_file(tmp_path):
    generator = TopologyGenerator()
    generator.load_residue_definitions("Polypeptide(L)")
    generator.write_toppar(tmp_path)
    exported = tmp_path / "toppar" / "protein.prm"
    assert exported.read_bytes() == Path(prm_path_dict["protein"]).read_bytes()


def test_write_toppar_loads_cgenff_dependencies_before_ligand(tmp_path):
    generator = TopologyGenerator()
    ligand = "* Ligand\n*\nreturn\n"
    generator.res_def_dict["cgenff"] = SimpleNamespace()
    generator.cgenff_loader = SimpleNamespace(toppar_blocks={"LIG": ligand})
    generator.write_toppar(tmp_path)
    script = (tmp_path / "load_toppar.str").read_text()
    for name in ("protein", "nucleic", "carb", "lipid"):
        assert script.index(f"{name}.prm") < script.index("cgenff.prm")
    assert script.index("cgenff.prm") < script.index('"toppar/LIG.str"')
    assert (tmp_path / "toppar" / "LIG.str").read_text() == ligand


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_every_polymer_atom_is_typed(shared_prepared, pdb_id):
    for chain in polymers(shared_prepared(pdb_id)):
        assert chain.undefined_res == []
        assert all(atom.topo_definition is not None for atom in chain.get_atoms())


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_polymer_charge_is_integer_and_expected(shared_prepared, pdb_id):
    model = shared_prepared(pdb_id)
    for chain in polymers(model):
        charge = chain.total_charge
        assert charge == pytest.approx(round(charge), abs=1e-6)
        assert round(charge) == EXPECTED[pdb_id]["polymer_charge"][chain.id]


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_hydrogens_and_missing_atoms_are_built(shared_prepared, pdb_id):
    for chain in polymers(shared_prepared(pdb_id)):
        atoms = list(chain.get_atoms())
        coords = np.array([atom.coord for atom in atoms], dtype=float)
        assert np.isfinite(coords).all()
        assert any(atom.element == "H" for atom in atoms)


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_bond_lengths_are_physical(shared_prepared, pdb_id):
    """Every bonded pair, including built hydrogens, sits at a covalent distance."""
    model = shared_prepared(pdb_id)
    lengths = np.array(
        [np.linalg.norm(a.coord - b.coord) for a, b in model.topology.bonds]
    )
    assert len(lengths) > 0
    assert lengths.min() > 0.8
    assert lengths.max() < 2.3


def test_water_gets_tip3_hydrogens(shared_prepared):
    solvent = shared_prepared("1ubq").solvent[0]
    assert len(solvent) == 58
    for water in solvent:
        assert sorted(atom.name for atom in water) == ["H1", "H2", "OH2"]
    assert solvent.total_charge == pytest.approx(0.0, abs=1e-6)


def test_disulfides_are_patched(shared_prepared):
    for pdb_id, n_bonds in (("1crn", 3), ("3ptb", 6), ("1ubq", 0)):
        model = shared_prepared(pdb_id)
        disulfides = model.topology.disulfide_topology
        assert len(disulfides.bonds) == n_bonds
        for sg1, sg2 in disulfides.bonds:
            assert (sg1.name, sg2.name) == ("SG", "SG")
            # the thiol hydrogen is removed from both bonded cysteines
            assert "HG1" not in sg1.get_parent()
            assert "HG1" not in sg2.get_parent()


def test_ion_is_typed_and_charged(shared_prepared):
    ion_chain = shared_prepared("3ptb").ion[0]
    assert ion_chain.total_charge == pytest.approx(2.0)


def test_terminal_patches_are_default_caps(shared_prepared):
    chain = shared_prepared("1ubq").protein[0]
    first, last = chain.residues[0], chain.residues[-1]
    # ACE cap on the N-terminus, CT3 (N-methylamide) on the C-terminus
    assert {"CAY", "CY", "OY"} <= {atom.name for atom in first}
    assert {"NT", "CAT"} <= {atom.name for atom in last}


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_every_atom_is_in_exactly_one_group(shared_prepared, pdb_id):
    # DEOX respecifies P before any GROUP; P must stay in its group, not gain a second one
    for chain in polymers(shared_prepared(pdb_id)):
        for residue in chain:
            grouped = [atom for group in residue.atom_groups for atom in group]
            assert sorted(a.name for a in grouped) == sorted(
                a.name for a in residue.get_atoms()
            ), residue


def test_ungrouped_patch_atom_keeps_its_group(shared_prepared):
    residue = polymers(shared_prepared("1bna"))[0].residues[1]
    groups = [[atom.name for atom in group] for group in residue.atom_groups]
    assert ["P", "OP1", "OP2", "O5'", "C5'", "H5'", "H5''"] in groups
    assert sum(group.count("P") for group in groups) == 1
    assert residue["P"].topo_definition.atom_type == "P2"


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#164: na.rtf 3PO3 has BILD lines naming O3T and H3T, atoms the patch does not "
    "define; crimm raises 'Atom O3T not found in residue definition'",
)
def test_na_3po3_patch_generates(organized_model):
    model = organized_model("1bna")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True, na_last_patch="3PO3")
    assert "P3" in polymers(model)[0].residues[-1]


def test_ligand_without_cgenff_warns_and_stays_untyped(organized_model):
    model = organized_model("3ptb")
    with pytest.warns(UserWarning, match="CGENFF is not configured"):
        TopologyGenerator().generate_model(model)
    ligand_atoms = list(model.ligand[0].get_atoms())
    assert all(atom.topo_definition is None for atom in ligand_atoms)


@pytest.mark.parametrize(
    "start, requested, applied, charge",
    [
        (19, "NTER", "PROP", 1),  # PRO 19
        (19, "ACE", "ACP", 0),
        (19, "ACED", "ACPD", 0),
        (19, "ACP", "ACP", 0),
        (19, "PROP", "PROP", 1),
        (10, "NTER", "GLYP", 1),  # GLY 10
        (10, "ACE", "ACE", 0),
        (10, "ACED", "ACED", 0),
        (10, "NNEU", "NGNE", 0),
        (10, "NGNE", "NGNE", 0),
        (10, "GLYP", "GLYP", 1),
        (1, "NTER", "NTER", 1),  # MET 1: no correction
        (1, "ACE", "ACE", 0),
    ],
)
def test_n_terminal_patch_correction(
    organized_model, start, requested, applied, charge
):
    """PRO and GLY get the patch for their N-terminus that matches the request,
    and a cap stays neutral (#183)."""
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] < start:
            chain.detach_child(residue.id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(
            model, prot_first_patch=requested, prot_last_patch="CTER", QUIET=True
        )
    first = chain.residues[0]
    assert first.topo_definition.patch_with == applied
    total = sum(atom.topo_definition.charge for atom in first)
    assert total == pytest.approx(charge, abs=1e-6)


def test_discontinuous_chain_is_rejected(organized_model):
    chain = organized_model("1ubq").protein[0]
    for resseq in (30, 31, 32):
        chain.detach_child(chain[resseq].id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="discontinuous backbone"):
            TopologyGenerator().generate(chain, QUIET=True)


def test_generate_model_rejects_plain_model(load_structure):
    with pytest.raises(TypeError):
        TopologyGenerator().generate_model(load_structure("1crn").models[0])


def _angle_difference(a, b):
    """a - b in degrees, wrapped into [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


def _stub_atom(name, coord):
    """The few Atom attributes a TopoEntity reads, with a given coordinate."""
    return SimpleNamespace(
        name=name,
        coord=np.array(coord, dtype=np.float32),
        topo_definition=SimpleNamespace(atom_type=name),
        get_full_id=lambda: ("A", (" ", 1, " "), name),
    )


@pytest.mark.parametrize("element", [Dihedral, Improper])
@pytest.mark.parametrize(
    "expected", [0.0, 60.0, -60.0, 120.0, -120.0, 180.0, 179.9, -179.9]
)
def test_dihedral_angle_of_constructed_geometry(element, expected):
    # Looking along b->c, d is turned counterclockwise from a by `expected` when
    # seen from c, so the IUPAC dihedral (positive = clockwise from b) is `expected`.
    r = np.radians(expected)
    coords = [(1.0, 0.0, 0.0), (0, 0, 0), (0, 0, 1.5), (np.cos(r), np.sin(r), 1.5)]
    atoms = [_stub_atom(n, c) for n, c in zip("ABCD", coords)]
    angle = element(*atoms).angle
    assert isinstance(angle, float)
    assert -180.0 < angle <= 180.0
    assert _angle_difference(angle, expected) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("element", [Dihedral, Improper])
def test_dihedral_angle_is_none_when_an_atom_has_no_coordinates(element):
    atoms = [_stub_atom(n, (i, i * i, 0)) for i, n in enumerate("ABCD")]
    atoms[2].coord = None
    assert element(*atoms).angle is None


def test_cmap_angle_is_phi_psi():
    coords = [(1.0, 0.0, 0.0), (0, 0, 0), (0, 0, 1.5), (0, 1.0, 1.5), (1.0, 1.0, 2.0)]
    atoms = [_stub_atom(n, c) for n, c in zip("ABCDE", coords)]
    phi, psi = Dihedral(*atoms[:4]), Dihedral(*atoms[1:])
    cmap = CMap(phi, psi)
    assert cmap.angle == pytest.approx((phi.angle, psi.angle))
    assert f"phi={phi.angle:.2f} psi={psi.angle:.2f}" in repr(cmap)
    atoms[4].coord = None
    assert cmap.angle is None
    assert "phi=" not in repr(cmap)


def test_dihedral_angle_is_computed(shared_prepared):
    dihedrals = shared_prepared("1crn").topology.dihedrals
    assert any(abs(dihedral.angle) > 1.0 for dihedral in dihedrals[:200])


def test_dihedral_and_improper_angles_match_biopython(shared_prepared):
    topology = shared_prepared("1crn").topology
    for element in list(topology.dihedrals) + list(topology.impropers):
        expected = np.degrees(calc_dihedral(*(atom.get_vector() for atom in element)))
        assert _angle_difference(element.angle, expected) == pytest.approx(
            0.0, abs=1e-3
        ), element


def test_backbone_phi_psi_match_biopython(shared_prepared):
    """phi = C(i-1)-N-CA-C and psi = N-CA-C-N(i+1), against Bio.PDB's polypeptide."""
    chain = shared_prepared("1crn").protein[0]
    by_names = {}
    for dihedral in chain.topology.dihedrals:
        key = tuple((atom.get_parent().id[1], atom.name) for atom in dihedral)
        by_names[key] = by_names[key[::-1]] = dihedral
    residues = chain.residues
    reference = PPBuilder().build_peptides(chain)[0].get_phi_psi_list()
    assert len(reference) == len(residues)
    n_checked = 0
    for prev, res, nxt, (phi, psi) in zip(
        residues[:-2], residues[1:-1], residues[2:], reference[1:-1]
    ):
        i = res.id[1]
        phi_key = ((prev.id[1], "C"), (i, "N"), (i, "CA"), (i, "C"))
        psi_key = ((i, "N"), (i, "CA"), (i, "C"), (nxt.id[1], "N"))
        for key, expected in ((phi_key, phi), (psi_key, psi)):
            difference = _angle_difference(by_names[key].angle, np.degrees(expected))
            assert difference == pytest.approx(0.0, abs=1e-3), key
        n_checked += 1
    assert n_checked == len(residues) - 2


@pytest.mark.parametrize("pdb_id", ALL_IDS)
def test_no_dihedral_is_listed_twice(shared_prepared, pdb_id):
    seen = set()
    duplicated = []
    for dihedral in shared_prepared(pdb_id).topology.dihedrals:
        key = tuple((a.parent.parent.id, a.parent.id[1], a.name) for a in dihedral)
        key = min(key, key[::-1])
        if key in seen:
            duplicated.append(key)
        seen.add(key)
    assert duplicated == []


@pytest.mark.cgenff
@pytest.mark.network
def test_ligand_topology_with_cgenff(organized_model, cgenff_path, tmp_path):
    # network: the ligand's bond orders and hydrogens are looked up on RCSB
    model = organized_model("3ptb")
    generator = TopologyGenerator(
        cgenff_excutable_path=cgenff_path, cgenff_output_path=str(tmp_path)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generator.generate_model(model, QUIET=True)
    ligand_atoms = list(model.ligand[0].get_atoms())
    assert all(atom.topo_definition is not None for atom in ligand_atoms)
    charge = sum(atom.topo_definition.charge for atom in ligand_atoms)
    assert charge == pytest.approx(round(charge), abs=1e-4)
    assert os.listdir(tmp_path)


GAP_RESIDUES = (30, 31, 32, 50)  # two gaps in 1UBQ: 30-32 and 50


def _gapped_ubq(organized_model):
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] in GAP_RESIDUES:
            chain.detach_child(residue.id)
    return model, chain


def test_broken_chain_is_refused_with_a_hint(organized_model):
    model, _ = _gapped_ubq(organized_model)
    with pytest.raises(ValueError, match="allow_segments=True"):
        TopologyGenerator().generate_model(model, QUIET=True)


def test_allow_segments_builds_each_stretch_as_a_segment(organized_model):
    model, chain = _gapped_ubq(organized_model)
    with pytest.warns(UserWarning, match="3 segments: PA1 \\(1-29\\), PA2 \\(33-49\\)"):
        TopologyGenerator().generate_model(model, allow_segments=True)
    assert chain.segmented
    segids = {}
    for residue in chain:
        segids.setdefault(residue.segid, []).append(residue.id[1])
    assert {k: (v[0], v[-1]) for k, v in segids.items()} == {
        "PA1": (1, 29),
        "PA2": (33, 49),
        "PA3": (51, 76),
    }
    # terminal patches at each segment's ends
    for first, last in ((1, 29), (33, 49), (51, 76)):
        assert {"CAY", "CY", "OY"} <= {a.name for a in chain[first]}  # ACE
        assert {"NT", "CAT"} <= {a.name for a in chain[last]}  # CT3
        # the caps are built bonded to their own residue
        cy_n = chain[first]["CY"] - chain[first]["N"]
        c_nt = chain[last]["C"] - chain[last]["NT"]
        assert 1.2 < cy_n < 1.5 and 1.2 < c_nt < 1.5
    topology = chain.topology
    assert not [b for b in topology.bonds if b[0].parent.segid != b[1].parent.segid]
    for term in ("angles", "dihedrals", "impropers"):
        for element in getattr(topology, term):
            assert len({atom.parent.segid for atom in element}) == 1, term
    assert chain[33]["N"] not in chain[29]["C"].neighbors
    # angles and dihedrals reach every segment
    reached = {atom.parent.segid for angle in topology.angles for atom in angle}
    assert reached == {"PA1", "PA2", "PA3"}


def test_allow_segments_matches_separate_chains(organized_model, tmp_path):
    """A segmented chain has the same terms as its segments built one by one."""
    from crimm.IO import read_psf
    from crimm.IO.PSFWriter import write_psf

    model, chain = _gapped_ubq(organized_model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            chain, first_patch="ACE", last_patch="CT3", allow_segments=True, QUIET=True
        )
    write_psf(chain, str(tmp_path / "seg.psf"))
    whole = read_psf(str(tmp_path / "seg.psf"))

    counts = {"atoms": 0, "bonds": 0, "angles": 0, "dihedrals": 0, "impropers": 0}
    for start, end in ((1, 29), (33, 49), (51, 76)):
        part_model = organized_model("1ubq")
        part = part_model.protein[0]
        for residue in list(part):
            if not start <= residue.id[1] <= end:
                part.detach_child(residue.id)
        part.truncate_missing_terminal()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            TopologyGenerator().generate(
                part, first_patch="ACE", last_patch="CT3", QUIET=True
            )
        write_psf(part, str(tmp_path / f"{start}.psf"))
        data = read_psf(str(tmp_path / f"{start}.psf"))
        for key in counts:
            counts[key] += len(getattr(data, key))
    assert {key: len(getattr(whole, key)) for key in counts} == counts
    assert len(whole.cmap) == 76 - len(GAP_RESIDUES) - 2 * 3


def test_allow_segments_leaves_a_continuous_chain_alone(organized_model):
    model = organized_model("1ubq")
    chain = model.protein[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, allow_segments=True, QUIET=True)
    assert chain.segmented is False
    assert {res.segid for res in chain} == {"PA1"}


@pytest.mark.parametrize("pdb_id", ["1ubq", "3ptb"])
def test_topology_generation_assigns_chain_segids(organized_model, pdb_id):
    """Every chain gets <type letter><chain id>1 once its topology is generated: protein,
    ions and water (ligands need CGenFF and are covered by its tests)."""
    model = organized_model(pdb_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
    prefix = {"Polypeptide(L)": "P", "Ion": "I", "Solvent": "S"}
    chains = model.protein + model.ion + model.solvent
    assert {c.chain_type for c in chains} >= {"Polypeptide(L)", "Solvent"}
    for chain in chains:
        expected = f"{prefix[chain.chain_type]}{chain.id}1"
        assert {res.segid for res in chain} == {expected}, chain.chain_type


def test_generated_segids_are_written(organized_model, tmp_path):
    from crimm.IO import read_psf
    from crimm.IO.PSFWriter import write_psf

    model = organized_model("1ubq")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
        write_psf(model, str(tmp_path / "m.psf"))
    assert {a.segid for a in read_psf(str(tmp_path / "m.psf")).atoms} == {"PA1", "SB1"}


def _gapped(organized_model, pdb_id, removed):
    model = organized_model(pdb_id)
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] in removed:
            chain.detach_child(residue.id)
    return model, chain


def test_allow_segments_splits_after_an_isolated_residue(organized_model):
    """Residue 1 alone before a gap: the peptide builder drops it, so the chain
    looks continuous; segmentation goes by the reported gaps (Macroscope)."""
    model, chain = _gapped(organized_model, "1ubq", {2, 3})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, allow_segments=True, QUIET=True)
    assert chain.segmented
    assert chain[1].segid == "PA1" and chain[4].segid == "PA2"
    assert chain[4]["N"] not in chain[1]["C"].neighbors


@pytest.mark.parametrize(
    "first, resname, applied",
    [
        ("ACE", "PRO", "ACP"),
        ("NTER", "PRO", "PROP"),
        ("ACE", "GLY", "ACE"),
        ("NTER", "GLY", "GLYP"),
        (None, "GLY", None),
    ],
)
def test_segment_n_term_correction_follows_the_request(
    organized_model, first, resname, applied
):
    """1UBQ: PRO 19 and GLY 10 start a segment after a gap."""
    start = {"PRO": 19, "GLY": 10}[resname]
    model, chain = _gapped(organized_model, "1ubq", {start - 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            chain, first_patch=first, last_patch="CT3", allow_segments=True, QUIET=True
        )
    residue = chain[start]
    assert residue.resname == resname
    patched = residue.topo_definition.patch_with if applied else None
    if applied is None:
        assert getattr(residue.topo_definition, "patch_loc", None) != "NTER"
    else:
        assert patched == applied


def test_single_residue_segment_refuses_clashing_patches(organized_model):
    model, chain = _gapped(organized_model, "1ubq", {30, 32})
    with pytest.raises(ValueError, match="cannot take both NTER and CT3"):
        TopologyGenerator().generate(
            chain, first_patch="NTER", last_patch="CT3", allow_segments=True, QUIET=True
        )
    model, chain = _gapped(organized_model, "1ubq", {30, 32})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            chain, first_patch="ACE", last_patch="CT3", allow_segments=True, QUIET=True
        )
    assert {"CAY", "CAT"} <= set(chain[31].topo_definition.atom_dict)


def test_single_residue_pro_segment_checks_the_corrected_patch(organized_model):
    """PRO 19 alone between gaps: NTER becomes PROP, which fits CT3 (Macroscope)."""
    model, chain = _gapped(organized_model, "1ubq", {18, 20})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            chain, first_patch="NTER", last_patch="CT3", allow_segments=True, QUIET=True
        )
    assert {"HN1", "HN2", "CAT"} <= set(chain[19].topo_definition.atom_dict)


@pytest.mark.parametrize(
    "chain_type, source, chain_id, segid",
    [
        ("Polypeptide(L)", None, "A", "PA1"),
        ("Polydeoxyribonucleotide", None, "B", "NB1"),
        ("Polyribonucleotide", None, "AB", "NAB1"),
        ("Ligand", None, "C", "LC1"),
        ("CoSolvent", None, "D", "LD1"),
        ("Solvent", None, "E", "SE1"),
        ("Ion", None, "F", "IF1"),
        ("Solvent", "generated", "WA", "WA1"),  # Solvator
        ("Ion", "generated", "IA", "IA1"),
    ],
)
def test_chain_segid_convention(chain_type, source, chain_id, segid):
    from crimm.Modeller.TopoLoader import chain_segid

    chain = SimpleNamespace(id=chain_id, chain_type=chain_type, source=source)
    assert chain_segid(chain) == segid


@pytest.mark.parametrize(
    "chain_id, number, match",
    [
        ("A1", 1, "ends in a digit"),
        ("AB", 10, "longer than 4"),
        ("ABCD", 1, "longer than 4"),
    ],
)
def test_chain_segid_refuses_ambiguous_or_long_ids(chain_id, number, match):
    from crimm.Modeller.TopoLoader import chain_segid

    chain = SimpleNamespace(id=chain_id, chain_type="Polypeptide(L)", source=None)
    with pytest.raises(ValueError, match=match):
        chain_segid(chain, number)


def test_allow_segments_refuses_a_digit_chain_id(organized_model):
    model, chain = _gapped_ubq(organized_model)
    chain.id = "A1"
    with pytest.raises(ValueError, match="ends in a digit"):
        TopologyGenerator().generate(
            chain, first_patch="ACE", last_patch="CT3", allow_segments=True, QUIET=True
        )


def test_generate_model_checks_segids_before_changing_anything(organized_model):
    model = organized_model("1ubq")
    model.solvent[0].id = "B2"
    with pytest.raises(ValueError, match="ends in a digit"):
        TopologyGenerator().generate_model(model, QUIET=True)
    assert model.protein[0].topology is None


@pytest.mark.parametrize("pdb_id", ["1crn", "3ptb"])
def test_disulfide_dihedrals_match_the_disu_patch(shared_prepared, pdb_id):
    """#112: across each SG-SG bond, CHARMM's DISU patch with AUTOgenerate gives
    X-CB-SG-SG' for X in CA, HB1, HB2 on both sides, and CB-SG-SG'-CB'."""
    model = shared_prepared(pdb_id)
    across = set()
    for dihedral in model.topology.dihedrals:
        names = [a.name for a in dihedral]
        residues = {id(a.parent) for a in dihedral}
        if len(residues) == 2 and names.count("SG") >= 2:
            if names[1:3] == ["SG", "SG"]:
                across.add("CB-SG-SG-CB")
            else:
                key = names if names[2] == "SG" else names[::-1]
                across.add("-".join(key))
    assert across == {"CA-CB-SG-SG", "HB1-CB-SG-SG", "HB2-CB-SG-SG", "CB-SG-SG-CB"}
    n_bonds = len(model.connect_atoms["disulf"])
    disu = model.topology.disulfide_topology.dihedrals
    assert len(disu) == 7 * n_bonds


def _crambin_ending_in(resname):
    """1CRN chain A with its last residue renamed, atoms C and O only."""
    chain = parse_structure("1crn").models[0]["A"]
    last = chain.residues[-1]
    last.resname = resname
    for atom in list(last):
        if atom.name not in ("C", "O"):
            last.detach_child(atom.id)
    return chain


@pytest.mark.parametrize("resname", ["ACE", "CT3"])
def test_residue_named_like_a_patch_is_undefined(resname):
    """#214: a residue is not given a patch of the same name as its definition;
    undefined, it cannot take the C-terminal patch."""
    generator = TopologyGenerator()
    chain = _crambin_ending_in(resname)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=f"patch residue {resname} 46 with CT3"):
            generator.generate(chain, first_patch="ACE", last_patch="CT3")
    assert chain.residues[-1].topo_definition is None


@pytest.mark.parametrize("resname", ["ACE", "CT3"])
def test_generator_works_after_a_residue_named_like_a_patch(resname):
    """#214: the generator stayed broken for every later structure."""
    generator = TopologyGenerator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            generator.generate(
                _crambin_ending_in(resname), first_patch="ACE", last_patch="CT3"
            )
        except ValueError:
            pass  # whether this chain can be generated is not the point
        chain = parse_structure("1crn").models[0]["A"]
        generator.generate(chain, first_patch="ACE", last_patch="CT3", QUIET=True)
    assert chain.undefined_res == []
    assert not any(
        "__" in key and key.startswith(resname)
        for key in generator.res_def_dict["protein"].patched_defs
    )


def _crambin_from_cys3_to_cys40(**options):
    """1CRN residues 3-40: the disulfide Cys3-Cys40 joins the two terminal
    residues, each with its terminal patch."""
    model = make_organized_model("1crn")
    chain = model.protein[0]
    for residue in list(chain):
        if not 3 <= residue.id[1] <= 40:
            chain.detach_child(residue.id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True, **options)
    return model


def test_disulfide_between_terminal_cysteines():
    """#208: a disulfide on a terminal-patched cysteine raised "Modified
    disulfides are not supported"."""
    model = _crambin_from_cys3_to_cys40()
    chain = model.protein[0]
    first, last = chain[3], chain[40]
    for residue, patch in ((first, "ACE"), (last, "CT3")):
        assert residue.topo_definition.patch_with == patch
        assert residue.topo_definition.disulfide
        assert "HG1" not in residue
        assert residue["SG"].topo_definition.atom_type == "SM"
        assert residue["SG"].topo_definition.charge == pytest.approx(-0.08)
        assert residue["CB"].topo_definition.charge == pytest.approx(-0.10)
    assert "CAY" in first and "NT" in last  # the terminal patches are still there
    pairs = {
        frozenset(atom.parent.id[1] for atom in bond)
        for bond in model.topology.disulfide_topology.bonds
    }
    assert pairs == {frozenset((3, 40)), frozenset((4, 32)), frozenset((16, 26))}


def test_disulfide_partners_keep_their_own_definitions():
    """Each cysteine gets its own patched definition, not its partner's."""
    model = _crambin_from_cys3_to_cys40()
    chain = model.protein[0]
    assert chain[3].topo_definition is not chain[40].topo_definition
    assert chain[4].topo_definition.patch_with == "DISU"
