"""PSF and CRD writing, reading, and round trips."""

import warnings

import numpy as np
import pytest

from crimm.IO import (
    CRDParser,
    get_crd_str,
    get_psf_str,
    read_psf,
    write_crd,
    write_psf,
)
from crimm.Modeller import TopologyGenerator

# Fixtures whose PSF and CRD agree today. The others are covered by the xfail tests below.
CONSISTENT = ["1ubq", "1crn", "2igd", "1bna"]


@pytest.fixture
def written(shared_prepared, tmp_path):
    """Factory: write PSF and CRD for a fixture, return (model, psf_path, crd_path)."""

    def write(pdb_id):
        model = shared_prepared(pdb_id)
        psf_path = tmp_path / f"{pdb_id}.psf"
        crd_path = tmp_path / f"{pdb_id}.crd"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_psf(model, str(psf_path))
            write_crd(model, str(crd_path))
        return model, str(psf_path), str(crd_path)

    return write


def crd_atoms(crd_path):
    return list(CRDParser().get_structure(crd_path).get_atoms())


@pytest.mark.parametrize("pdb_id", CONSISTENT)
def test_psf_matches_model(written, pdb_id):
    model, psf_path, _ = written(pdb_id)
    psf = read_psf(psf_path)
    topology = model.topology
    assert len(psf.atoms) == len(list(model.get_atoms()))
    assert len(psf.bonds) == len(topology.bonds)
    assert len(psf.angles) == len(topology.angles)
    assert len(psf.dihedrals) == len(topology.dihedrals)
    assert len(psf.impropers) == len(topology.impropers)
    assert psf.extended and psf.xplor


@pytest.mark.parametrize("pdb_id", CONSISTENT)
def test_psf_charge_matches_model(written, pdb_id):
    model, psf_path, _ = written(pdb_id)
    psf_charge = sum(atom.charge for atom in read_psf(psf_path).atoms)
    model_charge = sum(atom.topo_definition.charge for atom in model.get_atoms())
    assert psf_charge == pytest.approx(model_charge, abs=1e-4)
    assert psf_charge == pytest.approx(round(psf_charge), abs=1e-4)


@pytest.mark.parametrize("pdb_id", CONSISTENT)
def test_psf_and_crd_have_the_same_atoms(written, pdb_id):
    _, psf_path, crd_path = written(pdb_id)
    assert len(read_psf(psf_path).atoms) == len(crd_atoms(crd_path))


def test_psf_segids(written):
    _, psf_path, _ = written("1ubq")
    assert {atom.segid for atom in read_psf(psf_path).atoms} == {"PA1", "SB1"}


def test_protein_psf_has_one_cmap_per_residue(written):
    _, psf_path, _ = written("1ubq")
    psf = read_psf(psf_path)
    assert psf.has_cmap
    assert len(psf.cmap) == 76


def test_bond_indices_are_valid(written):
    _, psf_path, _ = written("1crn")
    psf = read_psf(psf_path)
    n_atoms = len(psf.atoms)
    for i, j in psf.bonds:
        assert 1 <= i <= n_atoms and 1 <= j <= n_atoms and i != j


def test_string_and_file_output_agree(shared_prepared, tmp_path):
    """Apart from the title block (timestamp, user), both routes give the same text."""
    model = shared_prepared("1crn")
    path = tmp_path / "out.crd"
    write_crd(model, str(path))

    def body(text):
        return [line for line in text.splitlines() if not line.startswith("*")]

    assert body(path.read_text()) == body(get_crd_str(model))
    assert "PSF" in get_psf_str(model).splitlines()[0]


def atom_key(atom):
    return atom.parent.segid, atom.parent.id[1], atom.name


@pytest.mark.parametrize("pdb_id", CONSISTENT)
def test_crd_round_trip_preserves_coordinates(written, pdb_id):
    model, _, crd_path = written(pdb_id)
    original = sorted(model.get_atoms(), key=atom_key)
    reread = sorted(crd_atoms(crd_path), key=atom_key)
    assert [atom_key(atom) for atom in reread] == [atom_key(atom) for atom in original]
    for before, after in zip(original, reread):
        assert after.coord == pytest.approx(before.coord, abs=1e-5), atom_key(before)


@pytest.mark.parametrize(
    "pdb_id",
    [
        "1ubq",
        "1crn",
        "2igd",
        pytest.param(
            "1bna",
            marks=pytest.mark.xfail(
                strict=True,
                reason="#161: load_psf_crd gives the DNA strands chain_type 'Ligand' and builds "
                "cgenff.rtf definitions for them, which fail ('too many values to unpack' "
                "in assign_donor_acceptor)",
            ),
        ),
    ],
)
def test_load_psf_crd_round_trip(written, pdb_id):
    model, psf_path, crd_path = written(pdb_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = TopologyGenerator().load_psf_crd(psf_path, crd_path, QUIET=True)
    assert type(reloaded).__name__ == "OrganizedModel"
    assert len(list(reloaded.get_atoms())) == len(list(model.get_atoms()))
    assert [len(chain) for chain in reloaded.protein] == [
        len(chain) for chain in model.protein
    ]
    original = sorted(model.get_atoms(), key=atom_key)
    reread = sorted(reloaded.get_atoms(), key=atom_key)
    assert [atom_key(atom) for atom in reread] == [atom_key(atom) for atom in original]
    for before, after in zip(original, reread):
        assert after.coord == pytest.approx(before.coord, abs=1e-5), atom_key(before)


def reload(psf_path, crd_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TopologyGenerator().load_psf_crd(psf_path, crd_path, QUIET=True)


def patches(chain):
    """(resseq, patch_with, patch_loc) of each patched residue of a chain."""
    return [
        (
            res.id[1],
            res.topo_definition.patch_with,
            getattr(res.topo_definition, "patch_loc", None),
        )
        for res in chain
        if getattr(res.topo_definition, "patch_with", None) is not None
    ]


def assert_same_definitions(old, new):
    """Every atom has the same charge and type, and each residue the same patches."""
    assert all(atom.topo_definition is not None for atom in new.get_atoms())
    assert new.total_charge == pytest.approx(old.total_charge, abs=1e-4)
    before = {atom_key(atom): atom.topo_definition for atom in old.get_atoms()}
    after = {atom_key(atom): atom.topo_definition for atom in new.get_atoms()}
    assert after.keys() == before.keys()
    for key, definition in after.items():
        assert definition.charge == pytest.approx(before[key].charge, abs=1e-6), key
        assert definition.atom_type == before[key].atom_type, key
    assert patches(new) == patches(old)
    for kind in ("bonds", "angles", "dihedrals", "impropers"):
        assert len(getattr(new.topology, kind)) == len(getattr(old.topology, kind)), (
            kind
        )


@pytest.mark.parametrize(
    "pdb_id",
    [
        "1ubq",
        "1crn",
        "2igd",
        pytest.param(
            "1bna",
            marks=pytest.mark.xfail(
                strict=True,
                reason="#161: load_psf_crd gives the DNA strands chain_type 'Ligand' and "
                "builds cgenff.rtf definitions for them, which fail",
            ),
        ),
    ],
)
def test_load_psf_crd_restores_charges(written, pdb_id):
    """ACE and CT3 caps (and DISU on 1CRN) come back with their patch definitions."""
    model, psf_path, crd_path = written(pdb_id)
    reloaded = reload(psf_path, crd_path)
    assert_same_definitions(model.protein[0], reloaded.protein[0])


@pytest.mark.parametrize(
    "first, last, start",
    [
        ("NTER", "CTER", 1),
        ("NTER", "CT2", 10),  # GLY 10: NTER becomes GLYP
        ("ACE", "CTER", 19),  # PRO 19: ACE becomes ACP
        ("ACP", "CNEU", 19),
        ("NNEU", "PCTE", 1),
    ],
)
def test_load_psf_crd_restores_terminal_patches(
    organized_model, tmp_path, first, last, start
):
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] < start:
            chain.detach_child(residue.id)
    psf_path, crd_path = str(tmp_path / "t.psf"), str(tmp_path / "t.crd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(
            model, prot_first_patch=first, prot_last_patch=last, QUIET=True
        )
        write_psf(model, psf_path)
        write_crd(model, crd_path)
    reloaded = reload(psf_path, crd_path)
    assert_same_definitions(model.protein[0], reloaded.protein[0])


def test_load_psf_crd_restores_disulfide_bonds(written):
    """#162: the CRD has no connectivity, so the 3 disulfides of 1CRN were lost."""
    model, psf_path, crd_path = written("1crn")
    reloaded = reload(psf_path, crd_path)
    assert len(reloaded.topology.bonds) == len(model.topology.bonds)
    assert len(reloaded.topology.dihedrals) == len(model.topology.dihedrals)
    pairs = {
        frozenset(atom.parent.id[1] for atom in pair)
        for pair in reloaded.connect_atoms["disulf"]
    }
    assert pairs == {frozenset((3, 40)), frozenset((4, 32)), frozenset((16, 26))}


def _round_trip(model, tmp_path, **psf_options):
    psf_path, crd_path = str(tmp_path / "t.psf"), str(tmp_path / "t.crd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_psf(model, psf_path, **psf_options)
        write_crd(model, crd_path)
    return reload(psf_path, crd_path)


def test_disulfides_reload_from_a_psf_with_numeric_atom_types(tmp_path):
    """From the Macroscope review of #264: with numeric atom types (xplor=False)
    a patch that only deletes HG1 (CYSD) could tie with DISU; the PSF bond
    between the SG atoms decides."""
    from conftest import make_organized_model

    model = make_organized_model("1crn")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
    reloaded = _round_trip(model, tmp_path, xplor=False)
    assert len(reloaded.topology.bonds) == len(model.topology.bonds)
    for a, b in reloaded.connect_atoms["disulf"]:
        for residue in (a.parent, b.parent):
            assert residue.topo_definition.disulfide


def test_disu_applies_to_a_definition_without_hg1():
    """From the Macroscope review of #264: DISU on a definition whose HG1 an
    earlier patch deleted (CYSD) raised KeyError."""
    from crimm.Modeller.TopoLoader import ResiduePatcher, ResidueTopologySet

    definitions = ResidueTopologySet("protein")
    cysd = ResiduePatcher().patch_residue_definition(
        definitions["CYS"], definitions["CYSD"]
    )
    assert "HG1" not in cysd.atom_dict
    patched = ResiduePatcher().patch_disulfide_residue(cysd)
    assert patched.disulfide
    assert patched["SG"].atom_type == "SM"


def test_patched_definitions_are_cached_by_their_whole_history():
    """From the Macroscope review of #264: ACE then CNEU and NTER then CNEU gave
    one cache key, the last patch's, though the definitions differ."""
    from crimm.Modeller.TopoLoader import ResiduePatcher, ResidueTopologySet

    definitions = ResidueTopologySet("protein")
    keys = []
    for first in ("ACE", "NTER"):
        definition = ResiduePatcher().patch_residue_definition(
            definitions["CYS"], definitions[first], patch_loc="NTER"
        )
        definition = ResiduePatcher().patch_residue_definition(
            definition, definitions["CNEU"], patch_loc="NTER"
        )
        keys.append(
            TopologyGenerator._patched_definition_cache_key(
                definition, "DISU", "MIDCHAIN"
            )
        )
    assert keys[0] != keys[1]


def test_reloaded_disulfides_are_in_the_connect_records(written):
    """From the Macroscope review of #264: patch_disu_from_model reads
    connect_dict, which the reload left without the disulfides."""
    _, psf_path, crd_path = written("1crn")
    reloaded = reload(psf_path, crd_path)
    records = reloaded.connect_dict["disulf"]
    assert sorted(tuple(end["resseq"] for end in record) for record in records) == [
        (3, 40),
        (4, 32),
        (16, 26),
    ]
    assert {end["atom_id"] for record in records for end in record} == {"SG"}


def test_disulfide_on_a_one_residue_segment_reloads(tmp_path):
    """From the Macroscope review of #264: Cys40 alone in its segment (39 and 41
    removed) carries ACE, CT3 and DISU, three patches to infer."""
    from conftest import make_organized_model

    model = make_organized_model("1crn")
    chain = model.protein[0]
    for number in (39, 41):
        chain.detach_child(chain[number].id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, allow_segments=True, QUIET=True)
    reloaded = _round_trip(model, tmp_path)
    assert len(reloaded.topology.bonds) == len(model.topology.bonds)
    (alone,) = [c for c in reloaded.protein if len(c) == 1]
    cys = alone.residues[0]
    assert cys.topo_definition.disulfide
    assert all(atom.topo_definition is not None for atom in cys)


def test_reloaded_terminal_disulfide_keeps_its_definitions(tmp_path):
    """#208 with #162: a disulfide between terminal-patched cysteines survives a
    PSF/CRD round trip with the same atom types and charges."""
    from conftest import make_organized_model

    model = make_organized_model("1crn")
    chain = model.protein[0]
    for residue in list(chain):
        if not 3 <= residue.id[1] <= 40:
            chain.detach_child(residue.id)
    psf_path, crd_path = str(tmp_path / "t.psf"), str(tmp_path / "t.crd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
        write_psf(model, psf_path)
        write_crd(model, crd_path)
    reloaded = reload(psf_path, crd_path)
    assert len(reloaded.topology.bonds) == len(model.topology.bonds)
    first, last = reloaded.protein[0].residues[0], reloaded.protein[0].residues[-1]
    for residue in (first, last):
        assert residue["SG"].topo_definition.atom_type == "SM"
    assert first.topo_definition.patch_with == "ACE"
    assert last.topo_definition.patch_with == "CT3"


def test_loading_infers_dna_patches(shared_prepared):
    """5TER and DEO5 on the first residue, DEOX, then 3PHO and DEOX on the last.

    load_psf_crd cannot load 1BNA yet (#161 and the xfail tests below), so this
    checks the patch inference of the loading step on the prepared model itself.
    """
    from crimm.IO.PSFReader import PSFAtom
    from crimm.Modeller.TopoLoader import ResidueTopologySet

    model = shared_prepared("1bna")
    generator = TopologyGenerator()
    generator.cur_defs = ResidueTopologySet("nucleic")
    for chain in model.DNA:
        psf_atom_map = {}
        for serial, atom in enumerate(chain.get_atoms(), start=1):
            definition = atom.topo_definition
            segid = (atom.parent.segid or "").strip()
            psf_atom_map[segid, str(atom.parent.id[1]), atom.name] = PSFAtom(
                serial,
                "",
                "",
                "",
                atom.name,
                definition.atom_type,
                definition.charge,
                0.0,
            )
        residues = list(chain)
        for i, residue in enumerate(residues):
            patch_loc = {0: "NTER", len(residues) - 1: "CTER"}.get(i, "MIDCHAIN")
            inferred = generator._infer_patched_definition(
                residue, generator.cur_defs[residue.resname], patch_loc, psf_atom_map
            )
            assert inferred.is_modified, residue
            assert set(inferred.atom_dict) == {atom.name for atom in residue}
            for atom in residue:
                assert inferred[atom.name].charge == pytest.approx(
                    atom.topo_definition.charge, abs=1e-6
                ), (residue, atom.name)
                assert inferred[atom.name].atom_type == atom.topo_definition.atom_type


def test_loading_picks_acp_for_an_acetylated_proline():
    """ACE and ACP give a proline the same atoms, charges and types.

    Only ACP's amide improper (N CY CA CD) exists on a proline; ACE's (N CY CA HN)
    names an atom proline does not have. A PSF from CHARMM with ACP must reload
    as ACP, not as ACE with the improper silently dropped.
    """
    import numpy as np

    from crimm.IO.PSFReader import PSFAtom
    from crimm.Modeller.TopoLoader import ResidueTopologySet
    from crimm.StructEntities.Atom import Atom
    from crimm.StructEntities.Residue import Residue

    generator = TopologyGenerator()
    generator.cur_defs = ResidueTopologySet("protein")
    proline = generator.cur_defs["PRO"]
    acp = generator._get_patched_definition(proline, "ACP", "NTER")

    residue = Residue((" ", 1, " "), "PRO", " ")
    residue.segid = "A"
    psf_atom_map = {}
    for serial, name in enumerate(acp.atom_dict, start=1):
        residue.add(
            Atom(name, np.zeros(3), 0.0, 1.0, " ", name, serial, element=name[0])
        )
        psf_atom_map["A", "1", name] = PSFAtom(
            serial, "A", "1", "PRO", name, acp[name].atom_type, acp[name].charge, 0.0
        )

    inferred = generator._infer_patched_definition(
        residue, proline, "NTER", psf_atom_map
    )
    assert inferred.patch_with == "ACP"
    impropers = {tuple(term) for term in inferred.impropers}
    assert ("N", "CY", "CA", "CD") in impropers
    assert not any("HN" in term for term in impropers)


def test_reloaded_capped_chain_rebuilds_hydrogens(written):
    """Patched definitions chosen on reload get their IC tables filled."""
    import numpy as np

    from crimm.Modeller.TopoFixer import build_hydrogens_for_chain

    _, psf_path, crd_path = written("1ubq")
    chain = reload(psf_path, crd_path).protein[0]
    n_atoms = len(list(chain.get_atoms()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build_hydrogens_for_chain(chain, rebuild=True)
    coords = np.array([atom.coord for atom in chain.get_atoms()])
    assert len(coords) == n_atoms
    assert np.isfinite(coords).all()


def test_loading_keeps_rejected_patch_trials_out_of_the_cache(written, organized_model):
    """Patches tried and rejected on reload do not reach ``patched_defs``.

    ``fill_ic`` walks every cached definition, and a rejected trial (ACP on MET,
    whose IC names CD) made a later ``generate_model`` raise.
    """
    _, psf_path, crd_path = written("1ubq")
    generator = TopologyGenerator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = generator.load_psf_crd(psf_path, crd_path, QUIET=True)
    in_use = {id(res.topo_definition) for res in reloaded.protein[0]}
    cached = generator.res_def_dict["protein"].patched_defs.values()
    assert all(id(definition) in in_use for definition in cached)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generator.generate_model(organized_model("1ubq"), QUIET=True)


@pytest.mark.parametrize("quiet", [False, True])
def test_no_fitting_patch_warns_unless_quiet(quiet):
    """A residue no patch fits keeps its definition, with a warning unless QUIET."""
    import numpy as np

    from crimm.IO.PSFReader import PSFAtom
    from crimm.Modeller.TopoLoader import ResidueTopologySet
    from crimm.StructEntities.Atom import Atom
    from crimm.StructEntities.Residue import Residue

    generator = TopologyGenerator()
    generator.cur_defs = ResidueTopologySet("protein")
    proline = generator.cur_defs["PRO"]
    residue = Residue((" ", 1, " "), "PRO", " ")
    residue.segid = "A"
    psf_atom_map = {}
    # PRO without its HA: neither the plain definition nor any patch fits
    names = [name for name in proline.atom_dict if name != "HA"]
    for serial, name in enumerate(names, start=1):
        residue.add(
            Atom(name, np.zeros(3), 0.0, 1.0, " ", name, serial, element=name[0])
        )
        psf_atom_map["A", "1", name] = PSFAtom(
            serial, "A", "1", "PRO", name, proline[name].atom_type, 0.0, 0.0
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inferred = generator._infer_patched_definition(
            residue, proline, "NTER", psf_atom_map, QUIET=quiet
        )
    assert inferred is proline
    fits = [w for w in caught if "No patch combination fits" in str(w.message)]
    assert len(fits) == (0 if quiet else 1)


def test_load_psf_crd_single_residue_chain(organized_model, tmp_path):
    """Alanine-dipeptide-like chain: one residue capped with ACE and CT3."""
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] != 2:
            chain.detach_child(residue.id)
    psf_path, crd_path = str(tmp_path / "one.psf"), str(tmp_path / "one.crd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(
            model, prot_first_patch="ACE", prot_last_patch="CT3", QUIET=True
        )
        write_psf(model, psf_path)
        write_crd(model, crd_path)
    reloaded = reload(psf_path, crd_path)
    assert_same_definitions(model.protein[0], reloaded.protein[0])
    chain = reloaded.protein[0]
    assert chain.reported_res == [(2, "GLN")]
    assert str(chain.can_seq) == "Q"
    assert chain.is_continuous()


@pytest.mark.parametrize("pdb_id", ["1ubq", "1crn", "2igd"])
def test_load_psf_crd_reports_the_psf_residues(written, pdb_id):
    """reported_res and the sequences come from the PSF; they match the model
    written (HSD/HSE/HSP read as HIS) and leave nothing missing (#182)."""
    model, psf_path, crd_path = written(pdb_id)
    reloaded = reload(psf_path, crd_path)
    for original, chain in zip(model.protein, reloaded.protein):
        present = [
            (res.id[1], "HIS" if res.resname in ("HSD", "HSE", "HSP") else res.resname)
            for res in original
        ]
        assert chain.reported_res == present
        assert chain.missing_res == []
        assert str(chain.can_seq) == str(chain.known_seq) == str(original.seq)
        assert chain.is_continuous()


def test_load_psf_crd_warns_when_the_files_disagree(written):
    """A residue the PSF lists and the CRD does not is reported."""
    from crimm.IO.PSFReader import read_psf

    _, psf_path, crd_path = written("1crn")
    reloaded = reload(psf_path, crd_path)
    chain = reloaded.protein[0]
    chain.detach_child(chain.child_list[-1].id)
    with pytest.warns(
        UserWarning, match=r"in the PSF but not the CRD: \[\(46, 'ASN'\)\]"
    ):
        TopologyGenerator._set_reported_residues(reloaded, read_psf(psf_path))
    assert chain.reported_res[-1] == (46, "ASN")
    assert chain.missing_res == [(46, "ASN")]


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#164: 3PO3's BILD lines name O3T and H3T, which the patch does not define, "
    "and filling the IC table of the inferred definition raises",
)
def test_loading_infers_3po3():
    import numpy as np

    from crimm.IO.PSFReader import PSFAtom
    from crimm.Modeller.TopoLoader import ParameterLoader, ResidueTopologySet
    from crimm.StructEntities.Atom import Atom
    from crimm.StructEntities.Residue import Residue

    generator = TopologyGenerator()
    generator.cur_defs = ResidueTopologySet("nucleic")
    generator.cur_param = ParameterLoader("nucleic")
    cytosine = generator.cur_defs["CYT"]
    patched = generator._get_patched_definition(cytosine, "3PO3", "CTER", cache={})
    residue = Residue((" ", 1, " "), "CYT", " ")
    residue.segid = "A"
    psf_atom_map = {}
    for serial, name in enumerate(patched.atom_dict, start=1):
        residue.add(
            Atom(name, np.zeros(3), 0.0, 1.0, " ", name, serial, element=name[0])
        )
        psf_atom_map["A", "1", name] = PSFAtom(
            serial,
            "A",
            "1",
            "CYT",
            name,
            patched[name].atom_type,
            patched[name].charge,
            0.0,
        )
    inferred = generator._infer_patched_definition(
        residue, cytosine, "CTER", psf_atom_map, QUIET=True
    )
    assert inferred.patch_with == "3PO3"


@pytest.mark.xfail(
    strict=True,
    reason="#161: CRD-parsed DNA strands of 1BNA are organized as four Ligand chains, so "
    "load_psf_crd cannot restore DNA",
)
def test_crd_dna_is_organized_as_dna(shared_prepared, tmp_path):
    from crimm.StructEntities.OrganizedModel import OrganizedModel

    model = shared_prepared("1bna")
    crd_path = str(tmp_path / "d.crd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_crd(model, crd_path)
        structure = CRDParser(include_solvent=True, QUIET=True).get_structure(crd_path)
        loaded = OrganizedModel(structure.models[0], fetch_web_data=False)
    assert len(loaded.DNA) == 2


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#161: load_psf_crd reads Ligand chains with ResidueTopologySet('cgenff'), which "
    "fails to parse cgenff.rtf (H_donors unpack)",
)
def test_load_path_reads_cgenff_topology():
    from crimm.Modeller.TopoLoader import ResidueTopologySet

    ResidueTopologySet("cgenff")


@pytest.mark.parametrize("writer", [write_psf, write_crd])
def test_writers_refuse_untyped_ligand(shared_prepared, tmp_path, writer):
    """#46: 3PTB's benzamidine has no topology without CGenFF. The PSF could not
    hold its atoms while the CRD did, so both writers refuse the model."""
    with pytest.raises(
        ValueError, match=r"B \(Ligand: BEN\).*drop_untyped_chains=True"
    ):
        writer(shared_prepared("3ptb"), str(tmp_path / "t.out"))


@pytest.mark.parametrize("writer", [get_psf_str, get_crd_str])
def test_string_writers_refuse_untyped_ligand(shared_prepared, writer):
    with pytest.raises(ValueError, match="Chains without topology"):
        writer(shared_prepared("3ptb"))


def test_psf_refusal_comes_before_validation_warnings(shared_prepared, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Chains without topology"):
            write_psf(shared_prepared("3ptb"), str(tmp_path / "t.psf"))


def test_psf_and_crd_agree_when_untyped_chains_are_dropped(shared_prepared, tmp_path):
    model = shared_prepared("3ptb")
    psf_path, crd_path = str(tmp_path / "t.psf"), str(tmp_path / "t.crd")
    with pytest.warns(UserWarning, match=r"left out of the PSF .*B \(Ligand: BEN\)"):
        issues = write_psf(model, psf_path, drop_untyped_chains=True)
    with pytest.warns(UserWarning, match=r"left out of the CRD .*B \(Ligand: BEN\)"):
        write_crd(model, crd_path, drop_untyped_chains=True)
    assert not any("BEN" in issue for issue in issues)
    psf_atoms = read_psf(psf_path).atoms
    crd = crd_atoms(crd_path)
    assert len(psf_atoms) == len(crd)
    assert "BEN" not in {atom.parent.resname for atom in crd}
    typed = [chain for chain in model if chain.topology is not None]
    assert len(crd) == sum(len(list(chain.get_atoms())) for chain in typed)
    for path in (psf_path, crd_path):  # the title lists only the chains written
        with open(path) as handle:
            assert "B(ligand)" not in handle.read()


def test_psf_of_a_chain_list_refuses_an_untyped_chain(shared_prepared):
    """From the Macroscope review of #219: a list of chains is checked too."""
    model = shared_prepared("3ptb")
    with pytest.raises(ValueError, match=r"B \(Ligand: BEN\)"):
        get_psf_str([model["A"], model["B"]])
    with pytest.warns(UserWarning, match="left out of the PSF"):
        text = get_psf_str([model["A"], model["B"]], drop_untyped_chains=True)
    assert " BEN " not in text


def test_title_counts_only_the_solvent_and_ions_written(prepared_model):
    """From the Macroscope review of #219: a dropped ion chain is not counted."""
    model = prepared_model("3ptb")
    model.ion[0].topology = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text in (
            get_psf_str(model, drop_untyped_chains=True),
            get_crd_str(model, drop_untyped_chains=True),
        ):
            title = [line for line in text.splitlines() if line.startswith("*")]
            solvation = [line for line in title if "Solvation" in line]
            assert solvation and "62 waters" in solvation[0]
            assert "ions" not in solvation[0], solvation


def test_dropping_keeps_a_model_without_untyped_chains_unchanged(shared_prepared):
    def body(text):
        return [line for line in text.splitlines() if not line.startswith("*")]

    model = shared_prepared("1ubq")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing to drop, nothing to warn about
        dropped_psf = get_psf_str(model, drop_untyped_chains=True)
        dropped_crd = get_crd_str(model, drop_untyped_chains=True)
    assert body(dropped_psf) == body(get_psf_str(model))
    assert body(dropped_crd) == body(get_crd_str(model))


def test_dna_psf_atom_count_matches_model(written):
    model, psf_path, _ = written("1bna")
    assert len(read_psf(psf_path).atoms) == len(list(model.get_atoms()))


def test_dna_psf_charge_matches_model(written):
    model, psf_path, _ = written("1bna")
    psf_charge = sum(atom.charge for atom in read_psf(psf_path).atoms)
    model_charge = sum(atom.topo_definition.charge for atom in model.get_atoms())
    assert psf_charge == pytest.approx(model_charge, abs=1e-4)


@pytest.mark.xfail(
    strict=True,
    reason="#163: The atoms a nucleotide RESI lists before its first GROUP (P OP1 OP2 O5' "
    "C5' H5' H5'') get a group of their own (charge -0.53, the C3' group -0.47); CHARMM "
    "joins them to the previous residue's last group, so every group charge is integral",
)
def test_dna_psf_groups_have_integral_charge(written):
    _, psf_path, _ = written("1bna")
    psf = read_psf(psf_path)
    starts = [group[0] for group in psf.groups] + [len(psf.atoms)]
    for start, end in zip(starts, starts[1:]):
        charge = sum(atom.charge for atom in psf.atoms[start:end])
        assert charge == pytest.approx(round(charge), abs=1e-4)


# --- #124: segids come from topology generation; writers never assign them ---


def _blank_segid_columns(text, extended):
    """The CRD text with every segid field blanked."""
    start, end = (102, 110) if extended else (51, 55)
    lines = text.splitlines(keepends=True)
    out, header_seen = [], False
    for line in lines:
        if line.startswith("*") or not header_seen:
            header_seen = header_seen or not line.startswith("*")
            out.append(line)
            continue
        out.append(line[:start] + " " * (end - start) + line[end:])
    return "".join(out)


@pytest.mark.parametrize("extended", [True, False])
def test_crd_parser_reads_blank_segids(shared_prepared, tmp_path, extended):
    """#124: CRDParser reads the fixed columns, so a blank segid is read as
    blank instead of shifting the fields after it."""
    full = get_crd_str(shared_prepared("1crn"), extended=extended)
    parsed = {}
    for name, text in (("full", full), ("blank", _blank_segid_columns(full, extended))):
        path = tmp_path / f"{name}.crd"
        path.write_text(text)
        parsed[name] = list(CRDParser(QUIET=True).get_structure(str(path)).get_atoms())
    assert {atom.parent.segid.strip() for atom in parsed["blank"]} == {""}
    assert [(a.parent.id[1], a.get_id()) for a in parsed["blank"]] == [
        (a.parent.id[1], a.get_id()) for a in parsed["full"]
    ]
    blank_coords = np.array([a.coord for a in parsed["blank"]])
    full_coords = np.array([a.coord for a in parsed["full"]])
    assert blank_coords == pytest.approx(full_coords)


def test_crd_parser_splits_blank_segid_segments_where_resid_restarts(
    shared_prepared, tmp_path
):
    """From the Macroscope review of #221: two blank-segid segments that share
    RESIDs are kept apart by the RESID numbering restarting."""
    text = _blank_segid_columns(get_crd_str(shared_prepared("1crn")), True)
    lines = text.splitlines(keepends=True)
    first_atom = next(i for i, line in enumerate(lines) if not line.startswith("*")) + 1
    header, atoms = lines[:first_atom], lines[first_atom:]
    n_atoms, n_res = len(atoms), int(atoms[-1][10:20])
    copy = [
        f"{int(line[:10]) + n_atoms:>10d}{int(line[10:20]) + n_res:>10d}" + line[20:]
        for line in atoms
    ]
    header[-1] = f"{2 * n_atoms:>10d}  EXT\n"
    path = tmp_path / "two.crd"
    path.write_text("".join(header + atoms + copy))
    chains = list(CRDParser(QUIET=True).get_structure(str(path)).get_chains())
    assert [len(chain) for chain in chains] == [n_res, n_res]
    assert sum(len(list(chain.get_atoms())) for chain in chains) == 2 * n_atoms


def test_crd_parser_reads_both_formats_alike(shared_prepared, tmp_path):
    model = shared_prepared("1crn")
    parsed = {}
    for extended in (True, False):
        path = tmp_path / f"{extended}.crd"
        path.write_text(get_crd_str(model, extended=extended))
        parsed[extended] = [
            (a.parent.segid, a.parent.id[1], a.get_id())
            for a in CRDParser(QUIET=True).get_structure(str(path)).get_atoms()
        ]
    assert parsed[True] == parsed[False]
    assert {segid for segid, _, _ in parsed[True]} == {"PA1"}


def test_crd_written_before_the_psf_matches_it(prepared_model, tmp_path):
    """#124: a fresh model's CRD, written before any PSF, carries the segids."""
    model = prepared_model("1ubq")
    crd_path = tmp_path / "first.crd"
    write_crd(model, str(crd_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_psf(model, str(tmp_path / "second.psf"))
    crd_segids = [a.parent.segid for a in crd_atoms(str(crd_path))]
    psf_segids = [a.segid for a in read_psf(str(tmp_path / "second.psf")).atoms]
    assert crd_segids == psf_segids


@pytest.mark.parametrize("writer", [get_psf_str, get_crd_str])
def test_writers_refuse_blank_segids_and_leave_the_model_alone(prepared_model, writer):
    """#124: get_psf_str used to assign PROA/SOLV/... to the model in place."""
    model = prepared_model("1ubq")
    for residue in model.protein[0]:
        residue.segid = " "
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no segid .*chains A"):
            writer(model)
    assert {residue.segid for residue in model.protein[0]} == {" "}


def test_writing_a_psf_does_not_change_segids(prepared_model):
    model = prepared_model("1ubq")
    before = [residue.segid for residue in model.get_residues()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        get_psf_str(model)
    assert [residue.segid for residue in model.get_residues()] == before


def test_separate_crystal_segids_is_deprecated(shared_prepared):
    with pytest.warns(DeprecationWarning, match="separate_crystal_segids"):
        get_psf_str(shared_prepared("1ubq"), separate_crystal_segids=True)
