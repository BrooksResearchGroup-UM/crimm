"""crimm and pyCHARMM: what crimm builds is what CHARMM builds.

Needs pyCHARMM and a CHARMM shared library found through ``CHARMM_LIB_DIR``; every test is
marked ``pycharmm``, so the default run deselects them and CI never runs them. CHARMM is
licensed (see CONTRIBUTING). Run with ``pytest -m pycharmm``.

The reference is CHARMM generating the same segments itself from the RTF: same sequence,
same terminal patches, ``patch DISU`` for each disulfide, and crimm's coordinates. Models are
polymer only (no solvent), so no water or ion segments need building on the CHARMM side.

pyCHARMM holds one PSF per process, so every test starts by deleting all atoms. Never call
CHARMM's ``stop`` from here: pyCHARMM dumps core on it.
"""

import glob
import os
import warnings
from collections import Counter

import numpy as np
import pytest
from conftest import parse_structure

from crimm.IO import read_psf, write_crd
from crimm.Modeller import TopologyGenerator
from crimm.StructEntities.OrganizedModel import OrganizedModel
from crimm.Utils.StructureUtils import polymer_chain_to_charmm_segid, resolve_altlocs

pytestmark = pytest.mark.pycharmm

ENERGY_TERMS = ("BOND", "ANGL", "UREY", "DIHE", "IMPR", "CMAP", "VDW", "ELEC")

# (pdb_id, C-terminal patch). 1CRN uses CTER: the default CT3 cap is built onto the
# Arg10-Asn46 salt bridge (docs/dev/PDB_PREP_LOG.md). None keeps the default.
CASES = [("1crn", "CTER"), ("1ubq", None), ("2igd", None)]
CASES_VS_GENERATED = CASES


@pytest.fixture(scope="module")
def pca():
    """crimm's pyCHARMM adaptor module; skips when CHARMM is not available."""
    lib_dir = os.environ.get("CHARMM_LIB_DIR", "")
    if not lib_dir or not glob.glob(os.path.join(lib_dir, "libchmm.*")):
        pytest.skip("CHARMM library not found (set CHARMM_LIB_DIR)")
    pytest.importorskip("pycharmm")
    from crimm.Adaptors import pyCHARMMAdaptors

    return pyCHARMMAdaptors


@pytest.fixture
def fresh_charmm(pca):
    """The adaptor, with no atoms left in CHARMM from an earlier test."""
    pca.empty_charmm()
    yield pca
    pca.empty_charmm()


def protein_model(pdb_id, last_patch):
    model = OrganizedModel(parse_structure(pdb_id, include_solvent=False).models[0])
    options = {} if last_patch is None else {"prot_last_patch": last_patch}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolve_altlocs(model)
        TopologyGenerator().generate_model(model, QUIET=True, **options)
    return model


def load(pca, model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pca.load_model(model)


def generate_in_charmm(model):
    """Replace the PSF in CHARMM with segments CHARMM generates itself for ``model``."""
    import pycharmm.generate as generate
    import pycharmm.psf as psf
    import pycharmm.read as read

    from crimm.Adaptors.pyCHARMMAdaptors import patch_disu_from_model

    psf.delete_atoms()
    for chain in model.protein:
        read.sequence_string(" ".join(res.topo_definition.resname for res in chain))
        generate.new_segment(
            seg_name=polymer_chain_to_charmm_segid(chain),
            first_patch=chain.residues[0].topo_definition.patch_with,
            last_patch=chain.residues[-1].topo_definition.patch_with,
            setup_ic=True,
        )
    patch_disu_from_model(model)


def charmm_psf(path):
    """Write the PSF currently in CHARMM and return it keyed by atom (see ``keyed``)."""
    import pycharmm.write as write

    write.psf_card(str(path))
    return keyed(read_psf(str(path)))


def keyed(psf_data):
    """Atoms and bonded terms keyed by (segid, resid, atom name), independent of atom order.

    Terms are multisets, so a term listed twice differs from one listed once.
    """
    key = {a.serial: (a.segid, a.resid.strip(), a.atomname) for a in psf_data.atoms}
    atoms = {key[a.serial]: (a.atomtype, round(a.charge, 4)) for a in psf_data.atoms}

    def terms(items, symmetric=True):
        out = Counter()
        for item in items:
            k = tuple(key[i] for i in item)
            out[min(k, k[::-1]) if symmetric else k] += 1
        return out

    return {
        "atoms": atoms,
        "bonds": terms(psf_data.bonds),
        "angles": terms(psf_data.angles),
        "dihedrals": terms(psf_data.dihedrals),
        "impropers": terms(psf_data.impropers, symmetric=False),
    }


def energy_terms():
    import pycharmm.energy as energy

    energy.show()
    return {term: energy.get_term_by_name(term) for term in ENERGY_TERMS}


def assert_same_psf(actual, expected):
    assert actual["atoms"] == expected["atoms"]
    for name in ("bonds", "angles", "dihedrals", "impropers"):
        assert actual[name] == expected[name], name


@pytest.mark.parametrize("pdb_id, last_patch", CASES)
def test_charmm_reads_crimm_psf_as_written(fresh_charmm, tmp_path, pdb_id, last_patch):
    import pycharmm.psf as psf

    from crimm.IO import write_psf

    model = protein_model(pdb_id, last_patch)
    load(fresh_charmm, model)
    assert psf.get_natom() == len(list(model.get_atoms()))

    write_psf(model, str(tmp_path / "crimm.psf"))
    written = keyed(read_psf(str(tmp_path / "crimm.psf")))
    assert_same_psf(charmm_psf(tmp_path / "charmm.psf"), written)


@pytest.mark.parametrize("pdb_id, last_patch", CASES_VS_GENERATED)
def test_crimm_psf_matches_charmm_generated(fresh_charmm, tmp_path, pdb_id, last_patch):
    model = protein_model(pdb_id, last_patch)
    load(fresh_charmm, model)
    from_crimm = charmm_psf(tmp_path / "from_crimm.psf")

    generate_in_charmm(model)
    assert_same_psf(from_crimm, charmm_psf(tmp_path / "generated.psf"))


@pytest.mark.parametrize("pdb_id, last_patch", CASES_VS_GENERATED)
def test_energy_matches_charmm_generated(fresh_charmm, tmp_path, pdb_id, last_patch):
    import pycharmm.coor as coor
    import pycharmm.read as read

    model = protein_model(pdb_id, last_patch)
    load(fresh_charmm, model)
    from_crimm = energy_terms()

    crd_path = str(tmp_path / "model.crd")
    write_crd(model, crd_path)
    generate_in_charmm(model)
    read.coor_card(crd_path)
    # CHARMM leaves unset coordinates at 9999.0; every atom must have been read.
    assert np.abs(coor.get_positions().to_numpy()).max() < 9999.0
    generated = energy_terms()

    assert all(np.isfinite(value) for value in from_crimm.values())
    for term in ENERGY_TERMS:
        assert from_crimm[term] == pytest.approx(generated[term], abs=1e-3), term


def _renumber_keys(keyed_psf, offsets):
    """Shift the resid of every (segid, resid, atom) key by ``-offsets[segid]``."""

    def key(k):
        segid, resid, name = k
        return (segid, str(int(resid) - offsets.get(segid, 0)), name)

    out = {"atoms": {key(k): v for k, v in keyed_psf["atoms"].items()}}
    for name in ("bonds", "angles", "dihedrals", "impropers"):
        out[name] = Counter()
        for term, n in keyed_psf[name].items():
            new = tuple(key(k) for k in term)
            if name != "impropers":  # symmetric terms: same canonical order as keyed
                new = min(new, new[::-1])
            out[name][new] += n
    return out


def test_segmented_chain_matches_charmm_generated(fresh_charmm, tmp_path):
    """1UBQ with residues 30-32 and 50 removed, generated with allow_segments: the
    PSF and energy match CHARMM generating segments PA1, PA2 and PA3 itself."""
    import pycharmm.coor as coor
    import pycharmm.generate as generate
    import pycharmm.psf as psf
    import pycharmm.read as read

    model = OrganizedModel(parse_structure("1ubq", include_solvent=False).models[0])
    chain = model.protein[0]
    for residue in list(chain):
        if residue.id[1] in (30, 31, 32, 50):
            chain.detach_child(residue.id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, allow_segments=True, QUIET=True)
    load(fresh_charmm, model)
    from_crimm = charmm_psf(tmp_path / "from_crimm.psf")
    crimm_energy = energy_terms()

    crd_path = str(tmp_path / "model.crd")
    write_crd(model, crd_path)
    psf.delete_atoms()
    segments = {}
    for residue in chain:
        segments.setdefault(residue.segid, []).append(residue)
    assert list(segments) == ["PA1", "PA2", "PA3"]
    for segid, residues in segments.items():
        read.sequence_string(" ".join(r.topo_definition.resname for r in residues))
        generate.new_segment(
            seg_name=segid, first_patch="ACE", last_patch="CT3", setup_ic=True
        )
    read.coor_card(crd_path)
    assert np.abs(coor.get_positions().to_numpy()).max() < 9999.0
    # CHARMM numbers each generated segment's residues from 1; crimm keeps the
    # chain's numbers (A2 starts at 33). Compare by position in the segment.
    starts = {segid: residues[0].id[1] - 1 for segid, residues in segments.items()}
    from_crimm = _renumber_keys(from_crimm, starts)
    assert_same_psf(from_crimm, charmm_psf(tmp_path / "generated.psf"))
    generated = energy_terms()
    for term in ENERGY_TERMS:
        assert crimm_energy[term] == pytest.approx(generated[term], abs=1e-3), term


@pytest.mark.parametrize(
    "last_patch, charge",
    [(None, -22.0), ("3PHO", -24.0)],  # None: the default, 3TER
)
def test_dna_psf_and_crd_match_charmm_generated(
    fresh_charmm, tmp_path, last_patch, charge
):
    """1BNA as CHARMM builds it: 5TER/3TER (or 3PHO) strands, DEO5 then DEOX."""
    import pycharmm.generate as generate
    import pycharmm.lingo as lingo
    import pycharmm.psf as psf
    import pycharmm.read as read

    model = OrganizedModel(parse_structure("1bna", include_solvent=False).models[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        options = {} if last_patch is None else {"na_last_patch": last_patch}
        TopologyGenerator().generate_model(model, QUIET=True, **options)
    n_atoms = len(list(model.get_atoms()))
    load(fresh_charmm, model)  # CHARMM reads the PSF and CRD crimm writes
    assert psf.get_natom() == n_atoms
    assert sum(psf.get_charges()) == pytest.approx(charge, abs=1e-4)
    from_crimm = charmm_psf(tmp_path / "from_crimm.psf")
    crimm_terms = energy_terms()

    crd_path = str(tmp_path / "model.crd")
    write_crd(model, crd_path)
    psf.delete_atoms()
    for chain in model:
        segid = polymer_chain_to_charmm_segid(chain)
        read.sequence_string(" ".join(res.topo_definition.resname for res in chain))
        generate.new_segment(
            seg_name=segid,
            first_patch="5TER",
            last_patch=last_patch or "3TER",
            setup_ic=True,
        )
        resids = [res.id[1] for res in chain]
        lingo.charmm_script(f"patch DEO5 {segid} {resids[0]} setup")
        for resid in resids[1:]:
            lingo.charmm_script(f"patch DEOX {segid} {resid} setup")
    lingo.charmm_script("autogenerate angles dihedrals")
    read.coor_card(crd_path)
    assert_same_psf(from_crimm, charmm_psf(tmp_path / "generated.psf"))
    charmm_terms = energy_terms()
    for term in ENERGY_TERMS:
        assert crimm_terms[term] == pytest.approx(charmm_terms[term], abs=1e-3), term


def test_crimm_reloads_a_charmm_built_acp_proline(fresh_charmm, tmp_path):
    """A PSF CHARMM builds with ``first ACP`` on Pro19 reloads as ACP, not ACE.

    ACE and ACP give proline the same atoms, charges and types; only ACP's amide
    improper exists on a proline (#47 review). crimm does not build ACP itself, so
    CHARMM writes the files.
    """
    import pycharmm.coor as coor
    import pycharmm.generate as generate
    import pycharmm.psf as psf
    import pycharmm.read as read
    import pycharmm.write as write

    model = protein_model("1ubq", None)
    sequence = [
        res.topo_definition.resname for res in model.protein[0] if res.id[1] >= 19
    ]
    assert sequence[0] == "PRO"
    load(fresh_charmm, model)  # reads the topology and parameters into CHARMM
    psf.delete_atoms()
    read.sequence_string(" ".join(sequence))
    generate.new_segment(
        seg_name="PROA", first_patch="ACP", last_patch="CTER", setup_ic=True
    )
    positions = coor.get_positions()
    coor.set_positions(positions * 0 + np.arange(len(positions))[:, None] * 0.1)
    write.psf_card(str(tmp_path / "acp.psf"))
    write.coor_card(str(tmp_path / "acp.crd"))
    expected = charmm_psf(tmp_path / "charmm.psf")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = TopologyGenerator().load_psf_crd(
            str(tmp_path / "acp.psf"), str(tmp_path / "acp.crd"), QUIET=True
        )
    first = reloaded.protein[0].residues[0]
    assert first.topo_definition.patch_with == "ACP"

    from crimm.IO import write_psf

    write_psf(reloaded, str(tmp_path / "reloaded.psf"))
    assert_same_psf(keyed(read_psf(str(tmp_path / "reloaded.psf"))), expected)


def test_fetch_coords_from_charmm_moves_the_model(fresh_charmm):
    import pycharmm.coor as coor

    model = protein_model("1ubq", None)
    load(fresh_charmm, model)
    atoms = list(model.get_atoms())
    before = np.array([atom.coord for atom in atoms])

    shift = np.array([1.5, -2.0, 0.5])
    positions = coor.get_positions()
    coor.set_positions(positions + shift)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh_charmm.fetch_coords_from_charmm(model)

    after = np.array([atom.coord for atom in atoms])
    np.testing.assert_allclose(
        after - before, np.broadcast_to(shift, before.shape), atol=1e-4
    )


def test_arc_loop_minimises_in_charmm(fresh_charmm):
    """#50: a 3-residue arc loop in 1UBQ, with side chains from fix_chain, loads
    into CHARMM and minimises to a sane backbone."""
    import pycharmm
    import pycharmm.energy as energy
    import pycharmm.minimize as minimize

    from crimm.Modeller.LoopBuilder import build_arc_loops
    from crimm.Modeller.TopoFixer import fix_chain

    model = OrganizedModel(parse_structure("1ubq", include_solvent=False).models[0])
    chain = model.protein[0]
    for resseq in (30, 31, 32):
        chain.detach_child((" ", resseq, " "))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build_arc_loops(chain, inplace=True)
        TopologyGenerator().generate_model(model, QUIET=True)
        fix_chain(chain)
    load(fresh_charmm, model)
    pycharmm.NonBondedScript(
        cutnb=14.0,
        ctonnb=10.0,
        ctofnb=12.0,
        eps=1.0,
        cdie=True,
        atom=True,
        vatom=True,
        fswitch=True,
        vfswitch=True,
    ).run()
    minimize.run_sd(nstep=300, nprint=300)
    minimize.run_abnr(nstep=500, nprint=500, tolenr=1e-3)
    energy.show()
    assert energy.get_total() < 0
    fresh_charmm.fetch_coords_from_charmm(model)
    for resseq in range(29, 33):
        assert chain[resseq]["C"] - chain[resseq + 1]["N"] == pytest.approx(
            1.34, abs=0.05
        )


def _crambin_from_cys3_to_cys40():
    model = OrganizedModel(parse_structure("1crn", include_solvent=False).models[0])
    chain = model.protein[0]
    for residue in list(chain):
        if not 3 <= residue.id[1] <= 40:
            chain.detach_child(residue.id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
    return model


def test_disulfide_between_terminal_cysteines_matches_charmm(fresh_charmm, tmp_path):
    """#208: Cys3-Cys40 joins an ACE-capped and a CT3-capped cysteine; CHARMM
    applies PATCH DISU on top of the terminal patches."""
    import pycharmm.coor as coor
    import pycharmm.generate as generate
    import pycharmm.psf as psf
    import pycharmm.read as read

    model = _crambin_from_cys3_to_cys40()
    chain = model.protein[0]
    load(fresh_charmm, model)
    from_crimm = charmm_psf(tmp_path / "from_crimm.psf")
    crimm_energy = energy_terms()

    crd_path = str(tmp_path / "model.crd")
    write_crd(model, crd_path)
    psf.delete_atoms()
    segid = chain.residues[0].segid
    read.sequence_string(" ".join(r.topo_definition.resname for r in chain))
    generate.new_segment(
        seg_name=segid, first_patch="ACE", last_patch="CT3", setup_ic=True
    )
    # CHARMM numbers the segment from 1; crimm keeps 3-40
    offset = chain.residues[0].id[1] - 1
    for a, b in model.connect_atoms["disulf"]:
        first, second = a.parent.id[1] - offset, b.parent.id[1] - offset
        generate.patch("DISU", f"{segid} {first} {segid} {second}")
    read.coor_card(crd_path)
    assert np.abs(coor.get_positions().to_numpy()).max() < 9999.0
    from_crimm = _renumber_keys(from_crimm, {segid: offset})
    assert_same_psf(from_crimm, charmm_psf(tmp_path / "generated.psf"))
    generated = energy_terms()
    for term in ENERGY_TERMS:
        assert crimm_energy[term] == pytest.approx(generated[term], abs=1e-3), term
