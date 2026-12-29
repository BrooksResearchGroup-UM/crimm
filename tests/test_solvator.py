"""Solvation and ion placement on small systems."""

from itertools import product

import numpy as np
import pytest
from scipy.linalg import sqrtm
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from crimm.Modeller.CrystalSDF import (
    sdf_hexagonal,
    sdf_hexagonal_batch,
    sdf_truncated_octahedron,
    sdf_truncated_octahedron_batch,
)
from crimm.Modeller.Solvator import (
    _TO_CHARMM,
    CRYSTAL_TYPES,
    Solvator,
    _fit_cell,
    _image_batches,
    _image_clash,
    _rotations,
)
from crimm.StructEntities.Model import Model

CUTOFF = 6.0
SOLVCUT = 2.10
SHAPES = ("cube", "ortho", "tetra", "hexa", "octa", "rhdo")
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
    tree = cKDTree(solvator.coords)
    shifts = np.array([v for v in product((-1, 0, 1), repeat=3) if v > (0, 0, 0)])
    gap = min(
        tree.query(solvator.coords + shift)[0].min()
        for shift in shifts * solvator.box_dim
    )
    assert gap == pytest.approx(2 * CUTOFF, abs=1e-5)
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
    # Account for the volume displaced by the periodic protein.
    length = solvator.box_dim
    pure = solvator.create_water_box_coords()[:, 0]
    assert len(pure) / length**3 == pytest.approx(BULK_WATER_DENSITY, rel=0.03)
    tree = cKDTree(solvator.coords % length, boxsize=length)
    assert n_water == np.count_nonzero(tree.query(pure)[0] >= SOLVCUT)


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
    solvator = Solvator(model)
    solvator.solvate()
    assert model._solvation_info["charmm_name"] == "CUBI"
    np.testing.assert_allclose(solvator.coords.mean(axis=0), 0, atol=1e-4)
    after = np.array([atom.coord for atom in protein.get_atoms()], dtype=float)
    # internal geometry is unchanged
    sample = slice(0, 300, 3)
    d_before = np.linalg.norm(before[sample, None] - before[None, sample], axis=-1)
    d_after = np.linalg.norm(after[sample, None] - after[None, sample], axis=-1)
    assert d_after == pytest.approx(d_before, abs=1e-2)
    assert np.abs(after.mean(axis=0)).max() < 3.0


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize(
    "orientation",
    [
        pytest.param({}, id="auto"),
        pytest.param({"orient_method": "default"}, id="default"),
        pytest.param({"orient_method": "octa"}, id="octa"),
        pytest.param({"orient_coords": False}, id="fixed"),
    ],
)
def test_solvation_preserves_chirality(prepared_model, kind, orientation):
    model = prepared_model("1ubq")
    protein = model.protein[0]
    before = chirality_signs(protein)
    Solvator(model).solvate(cutoff=CUTOFF, box_type=kind, **orientation)
    after = chirality_signs(protein)
    assert len(before) > 60
    np.testing.assert_array_equal(after, before)
    assert (after > 0).all()


def test_cell_rotations_preserve_handedness():
    matrices = list(_TO_CHARMM.values())
    for kind in SHAPES:
        matrices.extend(_rotations(kind, True))
    np.testing.assert_allclose(np.linalg.det(matrices), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", [None, "default", "octa"])
def test_solvation_moves_all_alternate_locations(organized_model, method):
    model = organized_model("1ejg")
    atoms = list(model.protein[0].get_atoms(include_alt=True))
    alternates = [a for a in atoms if a.altloc != " "]
    anchors = [a for a in atoms if a.altloc == " "][:5]

    def distances():
        return cdist([a.coord for a in alternates], [a.coord for a in anchors])

    before = distances()
    Solvator(model).solvate(orient_method=method)
    # CoordManipulator rounds each coordinate to four decimal places.
    np.testing.assert_allclose(distances(), before, atol=2e-4)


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


def test_fixed_orientation_rhdo_image_gap(organized_model, monkeypatch):
    model = organized_model("1crn")
    atoms = model.get_atoms()
    tip = np.array([40.0, 100.0, 40.0])
    next(atoms).coord = tip
    next(atoms).coord = -tip
    solvator = Solvator(model)
    monkeypatch.setattr(solvator, "_solvate_model", lambda: None)
    solvator.solvate(box_type="rhdo", orient_coords=False, cutoff=9)
    normal = sqrtm([[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])[1]
    image = solvator.coords + solvator.box_dim * normal
    assert cKDTree(solvator.coords).query(image)[0].min() >= 18 - 1e-6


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


@pytest.mark.parametrize("kind", SHAPES)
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


def test_long_diagonal_solute_keeps_the_closest_image_across_batches():
    # Only the two endpoints coincide across images of this 2 Å trial cell.
    coords = np.arange(17)[:, None] * [4.125, -4.25, 4.375]
    lattice = 2 * np.eye(3)
    batches = list(_image_batches(coords, lattice, 2))
    assert len(batches) > 1
    assert max(map(len, batches)) < 1000

    pairs = cKDTree((coords[:, None] - coords).reshape(-1, 3))
    index, delta = _image_clash(coords, lattice, 2, pairs, cKDTree(coords))
    np.testing.assert_array_equal(index @ lattice, coords[-1] - coords[0])
    np.testing.assert_array_equal(delta, np.zeros(3))


def test_fixed_lengths_respect_image_gap():
    coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="periodic solute separation"):
        _fit_cell(coords, "cube", CUTOFF, dimensions=(20.0,) * 3)
    dims, _ = _fit_cell(coords, "tetra", CUTOFF, dimensions=(22.0, 22.0, 30.0))
    assert dims == (22.0, 22.0, 30.0)


def test_periodic_exclusion(organized_model, monkeypatch):
    model = organized_model("3ptb")
    solvator = Solvator(model)
    solvator.box_type = "cube"
    solvator.box_dims = (100.0,) * 3
    solvator.solvcut = SOLVCUT
    solvator.coords = np.array([[0.0, 0.0, 249.0]])
    next(model.ion[0].get_atoms()).coord = np.array([49.0, 0.0, 0.0])
    model.solvent[0].source = "crystallographic"
    next(model.solvent[0].get_atoms()).coord = np.array([0.0, 49.0, 0.0])

    # First three clash with images of the ion, retained oxygen and solute.
    waters = np.zeros((4, 3, 3))
    waters[:, 0] = [[-49.5, 0, 0], [0, -48.7, 0], [0, 0, -49.5], [0, 0, 0]]
    monkeypatch.setattr(solvator, "create_water_box_coords", lambda: waters)
    np.testing.assert_array_equal(solvator.get_expelled_water_box_coords(), waters[3:])


@pytest.mark.parametrize("chain", ["ion", "solvent"])
@pytest.mark.parametrize("partner", ["protein", "solvent"])
def test_retained_site_near_image(organized_model, monkeypatch, chain, partner):
    model = organized_model("3ptb")
    site = next(getattr(model, chain)[0].get_atoms())
    atom = next(a for a in getattr(model, partner)[0].get_atoms() if a is not site)
    if partner == "solvent":
        atom.coord = np.array([0.0, 0.0, -40.0])
    # Two cells away. Only water pairs have a 2.4 Å minimum.
    gap = 2.3 if chain == partner == "solvent" else 0.0
    site.coord = atom.coord + [200.0 + gap, 0.0, 0.0]
    solvator = Solvator(model)
    monkeypatch.setattr(
        solvator, "create_water_box_coords", lambda: np.empty((0, 3, 3))
    )
    with pytest.raises(ValueError, match="periodic .*image"):
        solvator.solvate(
            box_type="cube",
            box_dims=(100.0,) * 3,
            orient_coords=False,
            remove_existing_water=False,
        )


def test_crystal_recommendation_is_optional(organized_model):
    model = organized_model("1crn")
    before = heavy_coords(model.protein)
    solvator = Solvator(model)
    result = solvator.suggest_optimal_crystal()
    volumes = result["volumes"]
    assert set(volumes) == {"cube", "ortho", "tetra", "hexa", "octa", "rhdo"}
    assert result["recommended"] == min(volumes, key=volumes.get)
    assert solvator.box_type is None
    np.testing.assert_array_equal(heavy_coords(model.protein), before)
