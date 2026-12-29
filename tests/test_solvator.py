"""Solvation and ion placement on small systems."""

from itertools import product

import numpy as np
import pytest
from scipy.linalg import sqrtm
from scipy.spatial import cKDTree

from crimm.Modeller.CrystalSDF import (
    sdf_hexagonal,
    sdf_hexagonal_batch,
    sdf_truncated_octahedron,
    sdf_truncated_octahedron_batch,
)
from crimm.Modeller.Solvator import CRYSTAL_TYPES, Solvator
from crimm.StructEntities.Model import Model

CUTOFF = 6.0
SOLVCUT = 2.10
BULK_WATER_DENSITY = 0.0334  # molecules per cubic angstrom at 298 K


def solute_chains(model):
    return [chain for chain in model if chain.chain_type not in ("Solvent", "Ion")]


def heavy_coords(chains):
    return np.array(
        [a.coord for c in chains for a in c.get_atoms() if a.element != "H"],
        dtype=float,
    )


def chirality_signs(chain):
    """Sign of the N, C, CB arrangement around each CA; positive for L-amino acids."""
    signs = []
    for residue in chain:
        if not all(name in residue for name in ("N", "CA", "C", "CB")):
            continue
        n, ca, c, cb = (residue[name].coord for name in ("N", "CA", "C", "CB"))
        signs.append(np.sign(np.dot(np.cross(n - ca, c - ca), cb - ca)))
    return np.array(signs)


@pytest.fixture
def solvated_cube(prepared_model):
    model = prepared_model("1ubq")
    solvator = Solvator(model)
    water_chains = solvator.solvate(cutoff=CUTOFF, solvcut=SOLVCUT, box_type="cube")
    return model, solvator, water_chains


def test_cube_box_dimensions(solvated_cube):
    model, solvator, _ = solvated_cube
    extent = np.ptp(heavy_coords(solute_chains(model)), axis=0)
    assert solvator.box_dim >= extent.max() + 2 * CUTOFF - 1e-3
    info = model._solvation_info
    assert info["box_type"] == "cube"
    assert info["charmm_name"] == "CUBI"
    assert info["angles"] == (90.0, 90.0, 90.0)
    assert info["box_dims"] == pytest.approx([solvator.box_dim] * 3)


def test_waters_are_added_to_the_model_in_place(solvated_cube):
    model, _, water_chains = solvated_cube
    assert len(water_chains) >= 1
    for chain in water_chains:
        assert chain.chain_type == "Solvent"
        assert chain in list(model)
        for water in chain:
            assert sorted(atom.name for atom in water) == ["H1", "H2", "OH2"]


def test_waters_fill_the_box_at_bulk_density(solvated_cube):
    model, solvator, water_chains = solvated_cube
    n_water = sum(len(chain) for chain in water_chains)
    oxygens = np.array(
        [w["OH2"].coord for chain in water_chains for w in chain], dtype=float
    )
    half = solvator.box_dim / 2
    assert np.abs(oxygens).max() <= half + 1e-3
    # the solute displaces some water, so the box-wide density is a little below bulk
    density = n_water / solvator.box_dim**3
    assert 0.85 * BULK_WATER_DENSITY < density < BULK_WATER_DENSITY


def test_no_water_overlaps_the_solute(solvated_cube):
    model, _, water_chains = solvated_cube
    oxygens = np.array(
        [w["OH2"].coord for chain in water_chains for w in chain], dtype=float
    )
    solute = np.array(
        [a.coord for c in solute_chains(model) for a in c.get_atoms()], dtype=float
    )
    nearest, _ = cKDTree(solute).query(oxygens)
    assert nearest.min() >= SOLVCUT - 1e-3


def test_solute_is_centred_and_rigid(prepared_model):
    model = prepared_model("1ubq")
    protein = model.protein[0]
    before = np.array([atom.coord for atom in protein.get_atoms()], dtype=float)
    Solvator(model).solvate(cutoff=CUTOFF)
    after = np.array([atom.coord for atom in protein.get_atoms()], dtype=float)
    # internal geometry is unchanged
    sample = slice(0, 300, 3)
    d_before = np.linalg.norm(before[sample, None] - before[None, sample], axis=-1)
    d_after = np.linalg.norm(after[sample, None] - after[None, sample], axis=-1)
    assert d_after == pytest.approx(d_before, abs=1e-2)
    assert np.abs(after.mean(axis=0)).max() < 3.0


def test_solvation_preserves_chirality(prepared_model):
    model = prepared_model("1ubq")
    protein = model.protein[0]
    before = chirality_signs(protein)
    Solvator(model).solvate(cutoff=CUTOFF, box_type="cube")
    after = chirality_signs(protein)
    assert len(before) > 60
    assert (after == before).all()


def test_existing_waters_removed_by_default(prepared_model):
    model = prepared_model("1ubq")
    # keep the residue objects alive so identity comparison is meaningful
    crystal_waters = [res for chain in model.solvent for res in chain]
    Solvator(model).solvate(cutoff=CUTOFF)
    remaining = {id(res) for chain in model.solvent for res in chain}
    assert not any(id(res) in remaining for res in crystal_waters)
    assert model._solvation_info["preserved_waters"] == 0


def test_no_orientation_keeps_coordinates(prepared_model):
    model = prepared_model("1crn")
    atoms = list(model.protein[0].get_atoms())
    before = np.array([atom.coord for atom in atoms])
    solvator = Solvator(model)
    solvator.solvate(box_type="octa", cutoff=CUTOFF, orient_coords=False)
    np.testing.assert_array_equal([atom.coord for atom in atoms], before)
    center = (before.min(0) + before.max(0)) / 2
    np.testing.assert_allclose(solvator.box_center, center)
    np.testing.assert_allclose(
        solvator.water_box_coords[:, 0].mean(0), center, atol=1.0
    )


def test_fixed_orientation_rhdo_padding(organized_model, monkeypatch):
    model = organized_model("1crn")
    atoms = model.get_atoms()
    tip = np.array([40.0, 100.0, 40.0])
    next(atoms).coord = tip
    next(atoms).coord = -tip
    solvator = Solvator(model)
    monkeypatch.setattr(solvator, "_solvate_model", lambda: None)
    solvator.solvate(box_type="rhdo", orient_coords=False, cutoff=9)
    normal = sqrtm([[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])[1]
    assert solvator.box_dim / 2 - tip @ normal == pytest.approx(9)


@pytest.mark.parametrize(
    "kind,projection",
    [
        ("octa", 27 / np.sqrt(3)),
        ("rhdo", 19 / np.sqrt(2)),
        ("hexa", 5 + 4.5 * np.sqrt(3)),
    ],
)
def test_oriented_face_padding(organized_model, kind, projection):
    # The rotated cuboid has distinct PCA axes and corners near the slanted faces.
    model = organized_model("1crn")
    corners = np.array(list(product((-10, 10), (-9, 9), (-8, 8))))
    for i, atom in enumerate(model.get_atoms()):
        atom.coord = corners[i] if i < 8 else np.zeros(3)
    model.transform(np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]]), np.zeros(3))
    solvator = Solvator(model)
    estimate = solvator.suggest_optimal_crystal(cutoff=2, candidates=["cube", kind])
    solvator.solvate(box_type=kind, cutoff=2)
    assert solvator.box_dims[0] / 2 - projection == pytest.approx(2)
    assert estimate["volumes"][kind] == pytest.approx(
        solvator._calculate_solvent_volume()
    )


def test_all_models_use_same_orientation(load_structure):
    structure = load_structure("1crn")
    first = structure.models[0]
    second = first.copy()
    second.id = 2
    structure.add(second)
    Solvator(structure).solvate(box_type="rhdo", cutoff=CUTOFF)
    np.testing.assert_allclose(heavy_coords([first["A"]]), heavy_coords([second["A"]]))


def system_charge(model):
    return sum(
        atom.topo_definition.charge
        for atom in model.get_atoms()
        if atom.topo_definition is not None
    )


def ion_counts(model):
    counts = {}
    for chain in model:
        if chain.chain_type == "Ion":
            for residue in chain:
                counts[residue.resname] = counts.get(residue.resname, 0) + 1
    return counts


def test_ions_for_neutral_protein(prepared_model, capsys):
    model = prepared_model("1ubq")
    solvator = Solvator(model)
    solvator.solvate(cutoff=CUTOFF)
    n_water = sum(len(chain) for chain in model.solvent)
    ion_chain = solvator.add_ions(concentration=0.15)
    capsys.readouterr()  # add_ions prints a report
    counts = ion_counts(model)
    assert counts["SOD"] == counts["CLA"]
    assert ion_chain.chain_type == "Ion"
    # 0.15 M in pure water is one ion pair per 55.5 / 0.15 = 370 waters
    assert counts["SOD"] == pytest.approx(n_water * 0.15 / 55.5, abs=2)


def test_ions_neutralize_charged_dna(prepared_model, capsys):
    model = prepared_model("1bna")
    solvator = Solvator(model)
    solvator.solvate(cutoff=CUTOFF)
    solvator.add_ions(concentration=0.15)
    capsys.readouterr()
    counts = ion_counts(model)
    # two strands of -11 e each (5TER ... 3TER)
    assert counts["SOD"] - counts["CLA"] == 22
    assert counts["CLA"] > 0


def test_ions_do_not_overlap_solute(prepared_model, capsys):
    model = prepared_model("1ubq")
    solvator = Solvator(model)
    solvator.solvate(cutoff=CUTOFF)
    solvator.add_ions(concentration=0.15, min_dist_solute=5.0)
    capsys.readouterr()
    ions = np.array(
        [a.coord for c in model if c.chain_type == "Ion" for a in c.get_atoms()],
        dtype=float,
    )
    solute = np.array(
        [a.coord for c in solute_chains(model) for a in c.get_atoms()], dtype=float
    )
    nearest, _ = cKDTree(solute).query(ions)
    assert nearest.min() >= 5.0 - 1e-3


def test_empty_model_is_rejected(prepared_model):
    model = prepared_model("1crn")
    model.remove_chains([chain.id for chain in list(model)])
    with pytest.raises(ValueError):
        Solvator(model).solvate()


def test_added_water_and_ions_keep_solvator_segids(solvated_cube):
    """Solvator's chains are named WA1 and IA1, without a type letter; the
    model's own chains carry theirs (PA1, SB1)."""
    model, solvator, water_chains = solvated_cube
    solvator.add_ions(concentration=0.15)
    segids = {chain.id: {res.segid for res in chain} for chain in model}
    assert segids["WA"] == {"WA1"}
    assert segids["IA"] == {"IA1"}
    assert segids["A"] == {"PA1"}


def test_octahedral_face_distances():
    # Each hexagonal face bisects a body-diagonal translation of length a.
    a = 100.0
    normal = np.array([1, -1, 1]) / np.sqrt(3)
    points = np.array([49 * normal, 50 * normal, 54 * normal, [a / np.sqrt(3), 0, 0]])
    expected = [-1, 0, 4, 0]
    scalar = [sdf_truncated_octahedron(point, a) for point in points]
    batch = sdf_truncated_octahedron_batch(points, a)
    np.testing.assert_allclose(scalar, expected, atol=1e-12)
    np.testing.assert_allclose(batch, expected, atol=1e-12)


def test_hexagonal_faces():
    points = np.array([[50, 0, 0], [0, 100 / np.sqrt(3), 0], [0, 0, 41], [51, 0, 0]])
    expected = [0, 0, 1, 1]
    np.testing.assert_allclose(
        [sdf_hexagonal(p, 100, 80) for p in points], expected, atol=1e-12
    )
    np.testing.assert_allclose(
        sdf_hexagonal_batch(points, 100, 80), expected, atol=1e-12
    )


def test_empty_water_box():
    solvator = Solvator(Model(1))
    solvator.box_type = "cube"
    solvator.box_dim = 0.5
    solvator.box_dims = (solvator.box_dim,) * 3
    assert solvator.create_water_box_coords().shape == (0, 3, 3)


def test_water_excludes_periodic_solute(monkeypatch):
    solvator = Solvator(Model(1))
    solvator.box_type = "cube"
    solvator.box_dims = (10.0,) * 3
    solvator.solvcut = SOLVCUT
    solvator.coords = np.array([[4.5, 0.0, 0.0]])
    waters = np.zeros((2, 3, 3))
    waters[0, 0, 0] = -4.5  # 1 Å from the solute across the boundary.
    monkeypatch.setattr(solvator, "create_water_box_coords", lambda: waters)
    np.testing.assert_array_equal(solvator.get_expelled_water_box_coords(), waters[1:])


@pytest.mark.parametrize("kind", ["cube", "ortho", "tetra", "hexa", "octa", "rhdo"])
def test_periodic_water_box(kind):
    # A water box needs no protein or topology.
    solvator = Solvator(Model(1))
    solvator.box_type = kind
    solvator.solvcut = SOLVCUT
    # At 41 Å the RHDO vertices expose a clash beyond the nearest 26 cells.
    solvator.box_dim = 41.0 if kind == "rhdo" else 30.0
    solvator.box_dims = (solvator.box_dim,) * 3
    oxygen = solvator.create_water_box_coords()[:, 0]

    # Reconstruct CHARMM's symmetric lattice from the cell angles.
    x, y, z = np.cos(np.deg2rad(CRYSTAL_TYPES[kind].angles))
    lattice = solvator.box_dim * sqrtm([[1, z, y], [z, 1, x], [y, x, 1]])
    density = len(oxygen) / np.linalg.det(lattice)
    assert density == pytest.approx(BULK_WATER_DENSITY, rel=0.03)
    tree = cKDTree(oxygen)
    assert not tree.query_pairs(2.4 - 1e-6)
    images = list(product((-1, 0, 1), repeat=3))
    if kind == "rhdo":
        images.append((1, -2, 1))
    for image in images:
        if image > (0, 0, 0):
            shift = image @ lattice
            assert np.max(np.abs(oxygen @ shift)) <= shift @ shift / 2 + 1e-6
            assert tree.query(oxygen + shift)[0].min() >= 2.4 - 1e-6
