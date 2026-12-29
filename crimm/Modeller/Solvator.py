"""This module contains the Solvator class, which solvates a Structure, Model,
or Chain level entity with water molecules.
"""

import heapq
import math
import os
import random
import warnings
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from random import choices
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import polar
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from crimm import Data
from crimm.Data.components_dict import CHARMM_PDB_ION_NAMES
from crimm.Modeller.CoordManipulator import CoordManipulator
from crimm.Modeller.CrystalSDF import SDF_FUNCTIONS_BATCH
from crimm.Modeller.TopoLoader import TopologyGenerator
from crimm.StructEntities.Chain import Ion, Solvent
from crimm.StructEntities.Model import Model
from crimm.StructEntities.Residue import Residue

## TODO(#66): Gather all constants in one place under Data/constants.py
WATER_COORD_PATH = os.path.join(os.path.dirname(Data.__file__), "water_coords.npy")
# Unit lattice vectors in the coordinate frames used by CrystalSDF.
_LATTICES = {
    "octa": np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1]]) / math.sqrt(3),
    "rhdo": np.array([[1, 1, 0], [1, 0, 1], [1, -1, 0]]) / math.sqrt(2),
    "hexa": np.array([[1, 0, 0], [-0.5, math.sqrt(3) / 2, 0], [0, 0, 1]]),
}
# CHARMM uses the symmetric factor H in the polar decomposition L = H @ R.
_TO_CHARMM = {
    key: polar(lattice, side="left")[0].T for key, lattice in _LATTICES.items()
}
BOXWIDTH = 18.662  # water unit cube width

# Physical constants for ion calculations
WATER_MOLARITY = (
    55.5  # Molar concentration of pure water at 298K (often approximated as 56)
)
MIN_OO_DISTANCE = 2.4  # Å between water oxygens
AVOGADRO = 6.02214076e23  # mol^-1
NM3_TO_L = 1e-24  # nm³ to liters conversion
A3_TO_NM3 = 1e-3  # Å³ to nm³ conversion
WATERS_PER_NM3 = 33.3  # Approximate number of water molecules per nm³ at 298K


# Crystal type definition
@dataclass
class CrystalType:
    """CHARMM crystal type definition.

    Attributes
    ----------
    name : str
        Display name for the crystal type
    charmm_name : str
        CHARMM 4-character code (CUBI, OCTA, RHDO, etc.)
    dof : int
        Degrees of freedom for lattice optimization
    volume_factor : float
        Volume relative to cubic box with same max dimension (for isotropic types)
    angles : Tuple[float, float, float]
        Crystal angles (alpha, beta, gamma) in degrees
    supports_solvation : bool
        Whether water box generation is supported for this type
    """

    name: str
    charmm_name: str
    dof: int
    volume_factor: float
    angles: Tuple[float, float, float]
    supports_solvation: bool


# All CHARMM crystal types (from ~/software/charmm/doc/crystl.info)
CRYSTAL_TYPES = {
    "cube": CrystalType(
        name="Cubic",
        charmm_name="CUBI",
        dof=1,
        volume_factor=1.0,
        angles=(90.0, 90.0, 90.0),
        supports_solvation=True,
    ),
    "octa": CrystalType(
        name="Truncated Octahedron",
        charmm_name="OCTA",
        dof=1,
        volume_factor=4 * math.sqrt(3) / 9,
        angles=(109.4712206344907, 109.4712206344907, 109.4712206344907),
        supports_solvation=True,
    ),
    "rhdo": CrystalType(
        name="Rhombic Dodecahedron",
        charmm_name="RHDO",
        dof=1,
        volume_factor=math.sqrt(0.5),
        angles=(60.0, 90.0, 60.0),
        supports_solvation=True,
    ),
    "ortho": CrystalType(
        name="Orthorhombic",
        charmm_name="ORTH",
        dof=3,
        volume_factor=1.0,  # Variable, depends on a,b,c
        angles=(90.0, 90.0, 90.0),
        supports_solvation=True,
    ),
    "tetra": CrystalType(
        name="Tetragonal",
        charmm_name="TETR",
        dof=2,
        volume_factor=1.0,  # Variable, depends on a,c
        angles=(90.0, 90.0, 90.0),
        supports_solvation=True,
    ),
    "hexa": CrystalType(
        name="Hexagonal",
        charmm_name="HEXA",
        dof=2,
        volume_factor=math.sqrt(0.75),
        angles=(90.0, 90.0, 120.0),
        supports_solvation=True,
    ),
    "mono": CrystalType(
        name="Monoclinic",
        charmm_name="MONO",
        dof=4,
        volume_factor=1.0,
        angles=(90.0, 90.0, 90.0),  # beta varies
        supports_solvation=False,
    ),
    "tric": CrystalType(
        name="Triclinic",
        charmm_name="TRIC",
        dof=6,
        volume_factor=1.0,
        angles=(90.0, 90.0, 90.0),  # all vary
        supports_solvation=False,
    ),
    "rhomb": CrystalType(
        name="Rhombohedral",
        charmm_name="RHOM",
        dof=2,
        volume_factor=1.0,  # Variable
        angles=(60.0, 60.0, 60.0),  # all equal, <120
        supports_solvation=False,
    ),
}

# Volume factors for different box geometries (relative to cubic)
# Kept for backward compatibility
BOX_VOLUME_FACTORS = {k: v.volume_factor for k, v in CRYSTAL_TYPES.items()}

# Ion valence table - only ions defined in crimm/Data/toppar/water_ions.str
ION_VALENCES = {
    # Alkali metals (+1)
    "LIT": +1,  # Lithium
    "SOD": +1,  # Sodium
    "POT": +1,  # Potassium
    "RUB": +1,  # Rubidium
    "CES": +1,  # Cesium
    # Alkaline earth (+2)
    "MG": +2,  # Magnesium
    "CAL": +2,  # Calcium
    "BAR": +2,  # Barium
    # Transition metals (defined in toppar)
    "ZN2": +2,  # Zinc
    "CD2": +2,  # Cadmium
    # Anions
    "CLA": -1,  # Chloride
    "OH": -1,  # Hydroxide
}

# Topology definitions for water and ions
_topo = TopologyGenerator()
_topo_def, _params = _topo.load_residue_definitions("Solvent")

TIP3_def = _topo_def["TIP3"]
# Create new Atom instances without coordinates
OH2 = TIP3_def["OH2"].create_new_atom()
H1 = TIP3_def["H1"].create_new_atom()
H2 = TIP3_def["H2"].create_new_atom()


## TODO(#65): deal with atom serial number > 99999 for larger structures (e.g. 1A8I)
def _index_grid(limits):
    """Integer triples from -limits through +limits, in lexicographic order."""
    return np.indices(2 * limits + 1).reshape(3, -1).T - limits


def _image_batches(coords, lattice, gap):
    """Yield one of each pair of opposite translations that can bridge the gap."""
    inverse = np.linalg.inv(lattice)
    fractional = coords @ inverse
    margin = gap * np.linalg.norm(inverse, axis=0)
    limits = (np.ptp(fractional, axis=0) + margin).astype(int)
    if math.prod(2 * int(n) + 1 for n in limits) <= 65_536:
        grid = _index_grid(limits)
        yield grid[len(grid) // 2 + 1 :]  # skip negative triples and the origin
        return

    # A long, tilted solute can span millions of mostly empty trial cells.
    # Only differences of occupied cells can contribute. The fractional
    # remainders differ by less than one, so ceil(margin) covers both ends.
    cells = np.unique(np.floor(fractional).astype(int), axis=0)
    # Trial cells need at most 5³ offsets per pair. A 16 by 16 block
    # therefore covers at most 32,000 shifts before adding their opposites.
    blocks = np.array_split(cells, math.ceil(len(cells) / 16))
    offsets = _index_grid(np.ceil(margin).astype(int))
    for a, b in combinations_with_replacement(blocks, 2):
        diff = (a[:, None] - b).reshape(-1, 3)
        centers = np.unique(diff, axis=0)
        indices = (centers[:, None] + offsets).reshape(-1, 3)
        # Include the reverse pairs, then keep only the positive half.
        grid = np.unique(np.vstack((indices, -indices)), axis=0)
        yield grid[(len(grid) + 1) // 2 :]


def _image_shifts(coords, lattice, gap):
    """Yield both directions for water and retained-site checks."""
    for indices in _image_batches(coords, lattice, gap):
        shifts = indices @ lattice
        yield from shifts
        yield from -shifts


def _image_clash(coords, lattice, gap, pairs, tree):
    """Keep the clash with the smallest sampled distance across all batches."""
    best = np.inf
    clash = None
    for indices in _image_batches(coords, lattice, gap):
        shifts = indices @ lattice
        distances, ids = pairs.query(shifts)
        for j in np.argsort(distances):
            if distances[j] >= best:
                break
            if distances[j] < gap:
                delta = pairs.data[ids[j]] - shifts[j]
            else:
                dist, nearest = tree.query(coords + shifts[j], distance_upper_bound=gap)
                atom = dist.argmin()
                if dist[atom] >= gap:
                    continue
                delta = coords[nearest[atom]] - coords[atom] - shifts[j]
            best = distances[j]
            clash = indices[j], delta
            break
    return clash


def _frame(kind):
    """Unit translations in CHARMM's symmetric frame, as row vectors."""
    return _LATTICES.get(kind, np.eye(3)) @ _TO_CHARMM.get(kind, np.eye(3))


def _rotations(kind, search):
    """Sample proper rotations of the PCA axes, including the original pose."""
    frame = _TO_CHARMM.get(kind, np.eye(3))
    yield frame
    if not search:
        return
    yield np.eye(3)
    # Sample six directions and 15-degree spins about each principal axis.
    spins = Rotation.from_euler(
        "x", np.arange(0, 180, 15)[:, None], degrees=True
    ).as_matrix()
    for direction in (
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [2, 1, 0]])
        @ frame
    ):
        u = direction / np.linalg.norm(direction)
        v = np.cross(u, np.eye(3)[np.argmin(abs(u))])
        v /= np.linalg.norm(v)
        basis = np.stack([u, v, np.cross(u, v)])
        for axis in range(3):
            yield from np.roll(spins @ basis, axis, axis=1)


def _fit_cell(coords, kind, cutoff, search=True, dimensions=None, orient=True):
    """Find a low-volume cell with at least 2*cutoff Å between solute images."""
    gap = 2.0 * cutoff
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("cutoff must be finite and positive")
    axes = np.array(
        {"ortho": [0, 1, 2], "hexa": [0, 0, 2], "tetra": [0, 0, 2]}.get(kind, [0, 0, 0])
    )
    if dimensions is not None:
        dims = np.asarray(dimensions, dtype=float)
        if (
            dims.shape != (3,)
            or not np.isfinite(dims).all()
            or min(dims) < gap
            or not np.array_equal(dims, dims[axes])
        ):
            raise ValueError(
                "box_dims must match the crystal symmetry and be at least twice cutoff"
            )
    # Use a bounded subset of real displacements only to skip impossible sizes.
    # A candidate always passes through the full atom tree before acceptance.
    sample = coords[:: math.ceil(len(coords) / 256)]
    pairs = KDTree((sample[:, None] - sample).reshape(-1, 3))
    tree = KDTree(coords)
    rotations = (
        list(_rotations(kind, search and dimensions is None)) if orient else [np.eye(3)]
    )
    frames = _frame(kind) @ np.transpose(rotations, (0, 2, 1))
    lengths = np.full((len(frames), 3), gap) if dimensions is None else dims[None, :]
    queue = [(np.prod(d), i) for i, d in enumerate(lengths)]
    # Every rejected trial is either resized and requeued or raises.
    while True:
        _, i = heapq.heappop(queue)
        dims = lengths[i]
        lattice = dims[:, None] * frames[i]
        clash = _image_clash(coords, lattice, gap, pairs, tree)
        if clash is None:
            return tuple(dims), rotations[i]
        index, delta = clash
        if dimensions is not None:
            raise ValueError("box_dims violate the minimum periodic solute separation")
        # Move the offending translation to the surface of the gap sphere.
        # For independent lengths, try each group and keep the cheapest increase.
        choices = []
        for axis in np.unique(axes[index != 0]):
            group = axes == axis
            direction = (index * group) @ frames[i]
            q = delta @ direction
            norm = direction @ direction
            step = (
                q + math.sqrt(max(0.0, q * q + norm * (gap**2 - delta @ delta)))
            ) / norm
            trial = dims.copy()
            trial[group] += step + 1e-6
            choices.append(trial)
        lengths[i] = min(choices, key=np.prod)
        heapq.heappush(queue, (np.prod(lengths[i]), i))


class Solvator:
    """Solvates a Structure, Model, or Chain level entity with water molecules.
    The solvated entity will be returned as a Model level entity.
    The initial distance between the solute and its periodic copies is at
    least twice cutoff. Water oxygens closer than solvcut to any copy are
    removed. The solute can extend beyond the primary cell.
    The selected alternate locations determine the fit and water placement.
    All alternate locations move with the solute.

    Parameters
    ----------
    entity : Structure, Model, or Chain level entity
        The entity to solvate. If a Structure level entity is provided, the
        first Model will be solvated. If a Model level entity is provided, all
        chains in the model will be solvated. If a Chain level entity is
        provided, the chain will be solvated. The entity is modified in place.

    Examples
    --------
    >>> from crimm import fetch_rcsb
    >>> from crimm.Modeller.Solvator import Solvator

    >>> solvator = Solvator(fetch_rcsb("5igv"))
    >>> waters = solvator.solvate()  # orient the solute and build a cube (CUBI)

    To compare shapes before adding water, call suggest_optimal_crystal().
    """

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    available_ions = CHARMM_PDB_ION_NAMES

    def __init__(self, entity) -> None:
        if entity.level == "S":
            self.model = entity.models[0]
        elif entity.level == "M":
            self.model = entity
        elif entity.level == "C":
            self.model = Model(1)
            self.model.add(entity)
        else:
            raise ValueError(
                "Solvator can only take Structure, Model, or Chain level entities"
            )

        self.cutoff = None
        self.solvcut = None
        self.coords = None
        self.box_center = np.zeros(3)
        self.box_dim = None
        self.box_dims = None  # For orthorhombic: (a, b, c)
        self.water_box_coords = None
        # unit of pre-equilibrated cube of water molecules (18.662 A each side)
        self.water_unit_coords = np.load(WATER_COORD_PATH)
        self._topo_loader = getattr(self.model, "topology_loader", None)
        self.box_type = None
        self.orient_method = None
        self.crystal_type = None  # CrystalType object

    def get_model(self):
        return self.model

    def _solute_pca(self):
        """Use the same solute axes for comparison and placement, excluding water and ions."""
        coords = self._extract_coords(self.model, non_solvent_only=True)
        if len(coords) == 0:
            raise ValueError("No solute atoms to orient")
        center = coords.mean(axis=0)
        centered = coords - center
        axes = np.linalg.svd(centered, full_matrices=len(coords) < 3)[2]
        if np.linalg.det(axes) < 0:
            axes[-1] *= -1
        return centered @ axes.T, center, axes.T

    def suggest_optimal_crystal(
        self, cutoff: float = 9.0, candidates: list = None
    ) -> dict:
        """Compare fitted crystal volumes without modifying the model.

        Return the smallest sampled box for the default solute orientation
        search. The recommendation does not change the default cubic box.

        Parameters
        ----------
        cutoff : float, optional
            Half the minimum solute-image distance in Å (default: 9.0).
        candidates : list, optional
            Shapes to compare. Defaults to all six supported solvation shapes.

        Returns
        -------
        dict
            Dictionary with:
            - 'recommended': str, the optimal crystal type
            - 'reason': str, explanation for the recommendation
            - 'volumes': dict, volume comparison for all candidates (in Å³)
            - 'molecule_shape': str, 'globular', 'elongated', or 'intermediate'
            - 'extents': tuple, molecule dimensions after orientation (sorted: largest first)
            - 'aspect_ratios': dict, shape descriptors

        Examples
        --------
        >>> solvator = Solvator(model)
        >>> result = solvator.suggest_optimal_crystal(cutoff=10.0)
        >>> print(f"Recommended: {result['recommended']}")
        >>> print(f"Reason: {result['reason']}")
        >>> solvator.solvate(cutoff=10.0, box_type=result['recommended'])
        """
        if candidates is None:
            candidates = [
                key for key, cell in CRYSTAL_TYPES.items() if cell.supports_solvation
            ]

        if not candidates:
            raise ValueError("Provide at least one candidate crystal type")

        for c in candidates:
            if c not in CRYSTAL_TYPES:
                raise ValueError(f"Unknown crystal type: {c}")
            if not CRYSTAL_TYPES[c].supports_solvation:
                raise ValueError(f"Crystal type '{c}' does not support solvation")

        oriented_coords, _, _ = self._solute_pca()
        sorted_extents = np.sort(np.ptp(oriented_coords, axis=0))[::-1]

        # Calculate aspect ratios
        aspect_xy = (
            sorted_extents[0] / sorted_extents[1] if sorted_extents[1] > 0 else 1.0
        )
        aspect_xz = (
            sorted_extents[0] / sorted_extents[2] if sorted_extents[2] > 0 else 1.0
        )

        # Classify molecule shape
        if aspect_xy < 1.3 and aspect_xz < 1.5:
            shape = "globular"
        elif aspect_xz > 2.5:
            shape = "elongated"
        else:
            shape = "intermediate"

        volumes = {}
        for kind in candidates:
            dims, _ = _fit_cell(oriented_coords, kind, cutoff)
            volumes[kind] = math.prod(dims) * BOX_VOLUME_FACTORS[kind]
        recommended = min(volumes, key=volumes.get)
        reason = f"{CRYSTAL_TYPES[recommended].name} has the smallest sampled volume at {2 * cutoff:g} Å image separation."

        return {
            "recommended": recommended,
            "reason": reason,
            "volumes": volumes,
            "molecule_shape": shape,
            "extents": tuple(sorted_extents),
            "aspect_ratios": {"xy": aspect_xy, "xz": aspect_xz},
        }

    def solvate(
        self,
        cutoff=9.0,
        solvcut=2.10,
        remove_existing_water=True,
        remove_existing_ions=False,
        orient_coords=True,
        box_type="cube",
        orient_method=None,
        box_dims=None,
    ) -> list:
        """Solvate the entity with a water box.

        By default, orient the solute and build a cubic box (CHARMM CUBI).
        With orient_coords=False, move the water box to the solute instead.

        The solute and its periodic copies are at least 2 * cutoff apart
        in the starting orientation. Rotation during dynamics can reduce
        this distance. Increase cutoff for unrestrained MD of non-spherical
        solutes.

        The model is modified in place - water chains are added directly to the
        model. The returned list contains the added water chains.
        All shapes use CHARMM's crystal axes.

        Parameters
        ----------
        cutoff : float, optional
            Half the minimum initial solute-image distance (default: 9.0 Å).
            The solute may extend beyond the primary cell.
        solvcut : float, optional
            Exclude new water oxygens within this distance of any solute
            atom, retained ion or periodic copy (default: 2.10 Å).
            Retained water oxygens have a minimum exclusion of 2.4 Å.
            A clash between a retained site and a periodic image of the
            solute or another retained site raises ValueError.
        remove_existing_water : bool, optional
            If True, remove existing water molecules from the entity (default: True)
        remove_existing_ions : bool, optional
            If True, remove existing ions from the entity (default: False)
        orient_coords : bool, optional
            If True, orient coordinates before solvation (default: True).
            If False, preserve input coordinates and center the water box
            on the midpoint of the solute bounds. The center in Å is
            available as box_center.
        box_type : str, optional
            The shape of the water box. Supported types:
            - 'cube': Cubic box (default)
            - 'octa': Truncated octahedron
            - 'rhdo': Rhombic dodecahedron
            - 'ortho': Orthorhombic box
            - 'tetra': Tetragonal (a=b, c variable)
            - 'hexa': Hexagonal prism
            Use suggest_optimal_crystal() to get recommendations.
        orient_method : str, optional
            The method to orient the coordinates before solvation:
            None samples orientations from the solute principal axes.
            An explicit 'default', 'octa', 'ortho' or 'hexa' uses that
            alignment without searching. Ignored if orient_coords=False.
        box_dims : tuple, optional
            Fixed (a, b, c) lengths in Å, checked against the requested gap.
            By default, sample orientations and fit lengths to the solute.

        Returns
        -------
        list
            List of Solvent chains added to the model.

        See Also
        --------
        suggest_optimal_crystal : Recommend optimal crystal type based on geometry
        CRYSTAL_TYPES : Dictionary of all supported crystal types
        """
        # Validate crystal type
        if box_type not in CRYSTAL_TYPES:
            raise ValueError(
                f"Unknown box_type '{box_type}'. "
                f"Supported types: {list(CRYSTAL_TYPES.keys())}"
            )

        self.crystal_type = CRYSTAL_TYPES[box_type]

        if not self.crystal_type.supports_solvation:
            raise ValueError(
                f"Crystal type '{box_type}' does not support water box generation. "
                f"Solvation-compatible types: "
                f"{[k for k, v in CRYSTAL_TYPES.items() if v.supports_solvation]}"
            )

        if not np.isfinite(solvcut) or solvcut < 0:
            raise ValueError("solvcut must be finite and nonnegative")
        self.cutoff = cutoff
        self.solvcut = solvcut
        self.box_type = box_type
        self.orient_method = orient_method

        # Initialize solvation info storage
        if not hasattr(self.model, "_solvation_info"):
            self.model._solvation_info = {}

        if remove_existing_water:
            self.remove_existing_water(self.model)
            self.model._solvation_info["preserved_waters"] = 0
        else:
            # Convert existing waters to TIP3 format for CHARMM compatibility
            n_preserved_waters = self._convert_existing_waters_to_tip3(self.model)
            self.model._solvation_info["preserved_waters"] = n_preserved_waters

        if remove_existing_ions:
            self.remove_existing_ions(self.model)
            self.model._solvation_info["preserved_ions"] = 0
        else:
            # preserve existing ions (convert names if needed)
            n_preserved_ions = self._convert_existing_ions(self.model)
            self.model._solvation_info["preserved_ions"] = n_preserved_ions

        if len(self.model.chains) == 0:
            raise ValueError("No chains in model to solvate")
        if orient_coords and orient_method is None:
            self.coords, center, axes = self._solute_pca()
        else:
            if orient_coords:
                coorman = CoordManipulator()
                coorman.load_entity(self.model)
                orient = {
                    "octa": coorman.orient_coords_octa,
                    "ortho": coorman.orient_coords_ortho,
                    "hexa": coorman.orient_coords_hexa,
                }.get(orient_method, coorman.orient_coords)
                orient(apply_to_parent=self.model.parent is not None)
            self.coords = self._extract_coords(self.model, non_solvent_only=True)

        self.box_dims, rotation = _fit_cell(
            self.coords,
            box_type,
            cutoff,
            orient=orient_coords,
            search=orient_method is None,
            dimensions=box_dims,
        )
        self.box_dim = max(self.box_dims)
        if orient_coords:
            # Fit only the solute, then move all retained sites with it.
            if orient_method is None:
                rotation = axes @ rotation
                translation = -center @ rotation
            else:
                translation = np.zeros(3)
            target = self.model.parent if self.model.parent is not None else self.model
            # Expand alternate residues as well as alternate atom locations.
            for atom in target.get_atoms(include_alt=True):
                atom.transform(rotation, translation)
            self.coords = self._extract_coords(self.model, non_solvent_only=True)
            self.box_center = np.zeros(3)
        else:
            self.box_center = (self.coords.min(axis=0) + self.coords.max(axis=0)) / 2
        return self._solvate_model()

    def _extract_coords(self, entity, non_solvent_only: bool = False) -> np.ndarray:
        """Extract coordinates using the selected alternate locations.
        Parameters
        ----------
        entity : Structure, Model, or Chain level entity
            The entity from which to extract coordinates.
        non_solvent_only : bool, optional
            If True and entity is Model level, exclude water and ion chains.
            Default is False.
        Returns
        -------
        np.ndarray
            Array of coordinates.
        """
        # get non-solvent atoms only if specified
        if non_solvent_only and entity.level == "M":
            atoms = []
            for chain in entity:
                chain_type = getattr(chain, "chain_type", None)
                # Skip water and ion chains
                if chain_type in ("Solvent", "Ion"):
                    continue
                for atom in chain.get_atoms(include_alt=False):
                    atoms.append(atom)
        else:
            # get all atoms
            atoms = entity.get_atoms(include_alt=False)

        coords = [atom.coord for atom in atoms]
        return np.array(coords)

    def remove_existing_water(self, model: Model) -> Model:
        """Removes existing water molecules from the model."""
        remove_list = []
        for chain in model.chains:
            if chain.chain_type == "Solvent":
                remove_list.append(chain.id)
            elif chain.chain_type == "Ion" and chain.source == "generated":
                # Also remove generated ions (not crystallographic)
                remove_list.append(chain.id)
        for chain_id in remove_list:
            warnings.warn(
                f"Removing existing water chain {chain_id} from model", UserWarning
            )
            model.detach_child(chain_id)

    def remove_existing_ions(self, model: Model) -> Model:
        """Removes existing ions from the model."""
        remove_list = []
        for chain in model.chains:
            if chain.chain_type == "Ion":
                remove_list.append(chain.id)
        for chain_id in remove_list:
            warnings.warn(
                f"Removing existing ion chain {chain_id} from model", UserWarning
            )
            model.detach_child(chain_id)

    def _build_water_hydrogens(self, oxygen_coord: np.ndarray) -> tuple:
        """Build hydrogen positions for a water molecule from oxygen position.

        Uses TIP3P geometry:
        - O-H bond length: 0.9572 Å
        - H-O-H angle: 104.52°

        Parameters
        ----------
        oxygen_coord : np.ndarray
            Oxygen atom coordinates (x, y, z).

        Returns
        -------
        tuple
            (h1_coord, h2_coord) as numpy arrays.
        """
        # TIP3P geometry
        oh_bond = 0.9572  # Å
        hoh_angle = 104.52 * np.pi / 180  # radians

        # Generate random orientation
        # Create a random unit vector for first O-H bond
        random_vec = np.random.randn(3)
        random_vec /= np.linalg.norm(random_vec)

        # First hydrogen
        h1_coord = oxygen_coord + oh_bond * random_vec

        # Second hydrogen: rotate around a perpendicular axis
        # Find a perpendicular vector
        perp = np.cross(random_vec, np.array([1, 0, 0]))
        if np.linalg.norm(perp) < 0.1:
            perp = np.cross(random_vec, np.array([0, 1, 0]))
        perp /= np.linalg.norm(perp)

        # Rotate random_vec by HOH angle around perpendicular axis
        cos_a = np.cos(hoh_angle)
        sin_a = np.sin(hoh_angle)
        # Rodrigues rotation formula
        h2_vec = (
            random_vec * cos_a
            + np.cross(perp, random_vec) * sin_a
            + perp * np.dot(perp, random_vec) * (1 - cos_a)
        )
        h2_coord = oxygen_coord + oh_bond * h2_vec

        return h1_coord, h2_coord

    def _convert_existing_waters_to_tip3(self, model: Model) -> int:
        """Convert existing water molecules (HOH/WAT) to CHARMM TIP3 format.

        This:
        - Renames residue: HOH/WAT -> TIP3
        - Renames oxygen: O/OW -> OH2
        - Builds missing hydrogens for crystallographic waters

        Returns
        -------
        int
            Number of crystal waters preserved/converted
        """
        # Standard atom name mappings for water oxygen
        oxygen_names = {"O", "OW", "OH2"}

        n_converted = 0
        n_hydrogens_built = 0

        for chain in model.chains:
            if chain.chain_type != "Solvent":
                continue
            chain.source = "crystallographic"  # mark as original waters
            for residue in chain.get_residues():
                if residue.resname in ("HOH", "WAT", "SOL", "TIP3"):
                    atoms = list(residue.get_atoms())

                    # Find oxygen atom
                    oxygen_atom = None
                    hydrogen_atoms = []
                    for atom in atoms:
                        if atom.name in oxygen_names or atom.element == "O":
                            oxygen_atom = atom
                        elif atom.element == "H":
                            hydrogen_atoms.append(atom)

                    if oxygen_atom is None:
                        # No oxygen found - skip this residue
                        continue

                    # Build missing hydrogens if needed
                    if len(hydrogen_atoms) < 2:
                        h1_coord, h2_coord = self._build_water_hydrogens(
                            oxygen_atom.coord
                        )
                        n_hydrogens_built += 2 - len(hydrogen_atoms)

                        if len(hydrogen_atoms) == 0:
                            # Build both hydrogens
                            h1 = H1.copy()
                            h2 = H2.copy()
                            h1.coord = h1_coord
                            h2.coord = h2_coord
                            residue.add(h1)
                            residue.add(h2)
                        elif len(hydrogen_atoms) == 1:
                            h2 = H2.copy()
                            h2.coord = h2_coord
                            residue.add(h2)

                    # Convert residue name to TIP3
                    if residue.resname != "TIP3":
                        residue.resname = "TIP3"
                        n_converted += 1

                    # Rename oxygen atom and set topology definition
                    if oxygen_atom.name != "OH2":
                        oxygen_atom.name = "OH2"
                        oxygen_atom.fullname = " OH2"
                    # Ensure oxygen has proper topology definition (charge=-0.834, type=OT)
                    oxygen_atom.topo_definition = OH2.topo_definition

        # Count total preserved waters (converted + already TIP3)
        n_preserved = 0
        for chain in model.chains:
            if chain.chain_type == "Solvent":
                n_preserved = len(list(chain.get_residues()))
                break

        if n_converted > 0:
            warnings.warn(
                f"Converted {n_converted} existing water molecules to TIP3 format",
                UserWarning,
            )
        if n_hydrogens_built > 0:
            warnings.warn(
                f"Built {n_hydrogens_built} missing hydrogens for crystallographic waters",
                UserWarning,
            )

        return n_preserved

    def _convert_existing_ions(self, model: Model) -> int:
        """Convert existing ions to CHARMM-compatible names.

        Only converts ions that are defined in crimm/Data/toppar/water_ions.str.
        Maps common PDB ion names to CHARMM residue names.

        Returns
        -------
        int
            Number of crystal ions preserved
        """
        # Map PDB ion names to CHARMM names (only toppar-defined ions)
        ion_name_map = {
            # Alkali metals
            "LI": "LIT",
            "LI+": "LIT",
            "NA": "SOD",
            "NA+": "SOD",
            "NAI": "SOD",
            "K": "POT",
            "K+": "POT",
            "RB": "RUB",
            "RB+": "RUB",
            "CS": "CES",
            "CS+": "CES",
            # Alkaline earth
            "MG": "MG",
            "MG2+": "MG",
            "MG2": "MG",
            "CA": "CAL",
            "CA2+": "CAL",
            "CA2": "CAL",
            "BA": "BAR",
            "BA2+": "BAR",
            "BA2": "BAR",
            # Transition metals (defined in toppar)
            "ZN": "ZN2",
            "ZN2+": "ZN2",
            "CD": "CD2",
            "CD2+": "CD2",
            # Anions
            "CL": "CLA",
            "CL-": "CLA",
        }

        n_converted = 0
        n_preserved = 0
        for chain in model.chains:
            if chain.chain_type != "Ion":
                continue
            for residue in chain.get_residues():
                n_preserved += 1
                orig_name = residue.resname.strip().upper()
                if orig_name in ion_name_map:
                    new_name = ion_name_map[orig_name]
                    if residue.resname != new_name:
                        residue.resname = new_name
                        # Also rename the atom to match residue
                        for atom in residue.get_atoms():
                            atom.name = new_name
                            atom.fullname = f" {new_name:<3s}"
                        n_converted += 1

        if n_converted > 0:
            warnings.warn(
                f"Converted {n_converted} existing ions to CHARMM format", UserWarning
            )

        return n_preserved

    def create_water_box_coords(self) -> np.ndarray:
        """
        Creates a water box grid based on the chosen box type.

        Supported box types:
          - 'cube': Cubic grid with side length = box_dim
          - 'octa': Truncated octahedron (bounding cube = box_dim * sqrt(4/3))
          - 'rhdo': Rhombic dodecahedron (bounding cube = box_dim * sqrt(2))
          - 'ortho': Orthorhombic box with dimensions box_dims = (a, b, c)
          - 'tetra': Tetragonal box (a=b, c different)
          - 'hexa': Hexagonal prism

        Returns water molecules as array of shape (N_waters, 3, 3).
        """
        # Determine grid dimensions based on crystal type
        if self.box_type == "cube":
            grid_dims = self.box_dims
        elif self.box_type == "octa":
            # Bounding cube for truncated octahedron
            grid_length = self.box_dim * math.sqrt(4 / 3)
            grid_dims = (grid_length, grid_length, grid_length)
        elif self.box_type == "rhdo":
            # Bounding cube for rhombic dodecahedron
            grid_length = self.box_dim * math.sqrt(2)
            grid_dims = (grid_length, grid_length, grid_length)
        elif self.box_type in ("ortho", "tetra"):
            grid_dims = self.box_dims
        elif self.box_type == "hexa":
            # Flat sides along x, vertices along y.
            a, _, c = self.box_dims
            grid_dims = (a, 2 * a / math.sqrt(3), c)
        else:
            grid_dims = self.box_dims

        # Build water grid
        n_units = [int(math.ceil(d / BOXWIDTH)) for d in grid_dims]
        water_coords_expanded = self.water_unit_coords.reshape(-1, 3)

        # Generate grid points
        water_points = []
        for i in range(n_units[0]):
            for j in range(n_units[1]):
                for k in range(n_units[2]):
                    translation = np.array([i * BOXWIDTH, j * BOXWIDTH, k * BOXWIDTH])
                    for atom in water_coords_expanded:
                        water_points.append(atom + translation)

        water_points = np.array(water_points)

        # Recenter grid at origin
        translation_vec = -np.ptp(water_points, axis=0) / 2 - water_points.min(0)
        water_points += translation_vec

        # Reshape into water molecules (each with 3 atoms: O, H1, H2)
        water_box = water_points.reshape(-1, 3, 3)

        waters = self._pack_faces(water_box)
        if self.box_type in _TO_CHARMM:
            waters = waters @ _TO_CHARMM[self.box_type]
        return waters + self.box_center

    def _pack_faces(self, water_box):
        """Keep the original interior and fill gaps at periodic faces without O-O clashes."""
        kind = self.box_type
        a, _, c = self.box_dims
        if kind in ("ortho", "tetra"):
            sdf, args = SDF_FUNCTIONS_BATCH["ortho"], (self.box_dims,)
        elif kind == "hexa":
            sdf, args = SDF_FUNCTIONS_BATCH[kind], (a, c)
        else:
            sdf, args = SDF_FUNCTIONS_BATCH[kind], (a,)

        cutoff = MIN_OO_DISTANCE
        distance = sdf(water_box[:, 0], *args)
        core = water_box[distance < -cutoff]
        # Prefer the original sites. Try shifted copies only to replace rejected waters.
        sites = [water_box[(distance >= -cutoff) & (distance <= 0)]]
        for offset in np.eye(3) * BOXWIDTH / 3:
            for shift in (offset, -offset):
                d = sdf(water_box[:, 0] + shift, *args)
                sites.append(water_box[(d >= -cutoff) & (d <= 0)] + shift)
        sites = np.concatenate(sites)
        if not len(sites):
            return core
        oxygen = sites[:, 0]
        keep = KDTree(core[:, 0]).query(oxygen)[0] >= cutoff
        tree = KDTree(oxygen)

        # Opposite RHDO vertices can meet across translation (1, -2, 1).
        lattice = np.diag(self.box_dims) @ _LATTICES.get(kind, np.eye(3))
        # All water sites are in one cell, so reuse its small neighbor list.
        shifts = np.array([np.zeros(3), *_image_shifts(oxygen, lattice, cutoff)])
        tile_count = len(self.water_unit_coords.reshape(-1, 3, 3))
        target = round(self._calculate_solvent_volume() * tile_count / BOXWIDTH**3)
        chosen = []
        for i in np.flatnonzero(keep):
            if len(core) + len(chosen) >= target:
                break
            if keep[i]:
                chosen.append(i)
                for hits in tree.query_ball_point(oxygen[i] + shifts, cutoff):
                    keep[hits] = False
        return np.concatenate((core, sites[chosen]))

    def get_expelled_water_box_coords(self) -> np.ndarray:
        """Exclude new waters near the solute, retained sites and their periodic copies."""
        if self.box_type not in ("cube", "octa", "rhdo", "ortho", "tetra", "hexa"):
            raise ValueError(f"Unsupported box type: {self.box_type}")

        ions, retained = [], []
        for chain in self.model:
            if chain.chain_type == "Ion":
                ions.extend(atom.coord for atom in chain.get_atoms(include_alt=False))
            elif chain.chain_type == "Solvent" and chain.source == "crystallographic":
                retained.extend(
                    atom.coord
                    for atom in chain.get_atoms(include_alt=False)
                    if atom.element == "O"
                )

        lattice = np.diag(self.box_dims) @ _frame(self.box_type)
        if ions or retained:
            # Keep native contacts such as bound ions. Only check other cells.
            sites = np.asarray(ions + retained)
            coords = np.vstack((self.coords, sites))
            gap = max(MIN_OO_DISTANCE, self.solvcut)
            tree = KDTree(coords)
            water = KDTree(retained) if retained else None
            for shift in _image_shifts(coords, lattice, gap):
                if tree.query(sites + shift)[0].min() < self.solvcut or (
                    water is not None
                    and water.query(water.data + shift)[0].min() < MIN_OO_DISTANCE
                ):
                    raise ValueError(
                        "A retained ion or water oxygen is too close to a "
                        "periodic image. Increase cutoff or box_dims."
                    )

        water_box = self.create_water_box_coords()
        if not len(water_box):
            return water_box

        inverse = np.linalg.inv(lattice)
        oxygen = (water_box[:, 0] @ inverse) % 1
        solute = np.vstack((self.coords, ions)) if ions else self.coords
        clashes = self._periodic_clashes(oxygen, solute, lattice, inverse, self.solvcut)
        if retained:
            clashes |= self._periodic_clashes(
                oxygen,
                np.asarray(retained),
                lattice,
                inverse,
                max(MIN_OO_DISTANCE, self.solvcut),
            )
        return water_box[~clashes]

    @staticmethod
    def _periodic_clashes(oxygen, coords, lattice, inverse, cutoff):
        """Check fractional oxygen sites against Cartesian coordinates and their images."""
        solute = (coords @ inverse) % 1
        margin = cutoff * np.linalg.norm(inverse, axis=0)
        ranges = [range(-int(np.ceil(m)), int(np.ceil(m)) + 1) for m in margin]
        copies = []
        for shift in product(*ranges):
            shifted = solute + shift
            near = np.all((shifted >= -margin) & (shifted <= 1 + margin), axis=1)
            copies.append(shifted[near])
        tree = KDTree(np.concatenate(copies) @ lattice)
        distances, _ = tree.query(oxygen @ lattice, distance_upper_bound=cutoff)
        return np.isfinite(distances)

    def _create_new_water_chain(self, alphabet_index) -> Solvent:
        chain_id = "W" + self.alphabet[alphabet_index]
        water_chain = Solvent(chain_id)
        water_chain.pdbx_description = "water"
        water_chain.source = "generated"
        return water_chain

    def _solvate_model(self):
        self.water_box_coords = self.get_expelled_water_box_coords()
        if self.water_box_coords.shape[1:] != (3, 3):
            raise RuntimeError(
                f"Invalid water box coords shape {self.water_box_coords.shape}; "
                "expected (N waters, 3 atoms, 3 coords)"
            )

        # Create single water chain (PSF/CRD extended format supports large residue numbers)
        cur_water_chain = self._create_new_water_chain(0)
        water_chains = [cur_water_chain]
        segid = "SOLV"

        for i, res_coords in enumerate(self.water_box_coords):
            resseq = i + 1  # Sequential residue numbering starting at 1

            water_res = Residue((" ", resseq, " "), "TIP3", segid)

            cur_oxygen = OH2.copy()
            cur_h1 = H1.copy()
            cur_h2 = H2.copy()

            OH2_coord, H1_coord, H2_coord = res_coords
            cur_oxygen.coord = OH2_coord
            cur_h1.coord = H1_coord
            cur_h2.coord = H2_coord

            water_res.add(cur_oxygen)
            water_res.add(cur_h1)
            water_res.add(cur_h2)
            cur_water_chain.add(water_res)

        for water_chain in water_chains:
            self.model.add(water_chain)
            if self._topo_loader is not None:
                self._topo_loader.generate_solvent(water_chain, solvent_model="TIP3")

        # Store box/crystal information for PSF/CRD title generation
        if not hasattr(self.model, "_solvation_info"):
            self.model._solvation_info = {}
        self.model._solvation_info["box_type"] = self.box_type
        self.model._solvation_info["box_dim"] = self.box_dim
        # Store box_dims for orthorhombic and related types
        if hasattr(self, "box_dims") and self.box_dims is not None:
            self.model._solvation_info["box_dims"] = self.box_dims
            self.model._solvation_info["box_center"] = tuple(self.box_center)
        # Store crystal type info for output writers
        if self.box_type in CRYSTAL_TYPES:
            crystal_info = CRYSTAL_TYPES[self.box_type]
            self.model._solvation_info["charmm_name"] = crystal_info.charmm_name
            self.model._solvation_info["angles"] = crystal_info.angles

        return water_chains

    def _remove_generated_ions(self):
        """Removes any previously generated ion chains from the model."""
        remove_list = []
        for chain in self.model.chains:
            if chain.chain_type == "Ion" and chain.source == "generated":
                remove_list.append(chain.id)
        for chain_id in remove_list:
            self.model.detach_child(chain_id)
        if len(remove_list) > 0:
            warnings.warn(
                f"Removed {len(remove_list)} previously generated ion chains",
                UserWarning,
            )

    def add_balancing_ions(
        self,
        present_charge=None,
        cation="SOD",
        anion="CLA",
        skip_undefined=True,
        remove_generated_ions=True,
    ) -> Ion:
        """DEPRECATED: Use add_ions(concentration=0.0) instead.

        Add balancing ions to the solvated entity to bring total charge to zero.
        The default cation is Na+ and the default anion is Cl-. If the entity is
        not a solvated entity, a ValueError will be raised. A random selection of
        water molecules in the water box will be replaced with balancing ions.
        Returns a chain containing the balancing ions.

        Parameters
        ----------
        entity : Structure, Model, or Chain level entity
            The solvated entity to add balancing ions to.
        present_charge : int, optional
            The present charge of the solvated entity. If None, the charge will be
            calculated from the entity. The default is None. If for any reason you
            want to balance the charge to a non-zero value, you can specify it here.
        cation : str, optional
            The cation to use. The default is 'SOD' (Na+).
        anion : str, optional
            The anion to use. The default is 'CLA' (Cl-).
        skip_undefined : bool, optional
            If True, chains without defined topology will be assumed to have zero
            charge. If False, a ValueError will be raised if any chain has undefined
            charge. The default is True.
        remove_generated_ions : bool, optional
            If True, any previously generated balancing ion chains will be removed
            before adding new ions. The default is True.

        Returns
        -------
        ion_chain : Chain
            A chain containing the balancing ions.
        """
        warnings.warn(
            "add_balancing_ions() is deprecated. Use add_ions(concentration=0.0) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if remove_generated_ions:
            self._remove_generated_ions()
        solvents = [chain for chain in self.model if chain.chain_type == "Solvent"]
        if len(solvents) == 0:
            raise ValueError("Entity must be a solvated Structure or Model")

        if present_charge is None:
            charge_dict = {}
            total_charges = 0
            for chain in self.model:
                if chain.chain_type == "Solvent":
                    continue
                if chain.total_charge is None:
                    if not skip_undefined:
                        raise ValueError(
                            f"Chain {chain.id} has no topology definition for atom charge! "
                            "Cannot calculate total charge."
                        )

                    warnings.warn(
                        f"Chain {chain.id} has no topology definition for atom charge! "
                        "Assume zero charge.",
                    )
                charge_dict[chain.id] = chain.total_charge
                total_charges += chain.total_charge
            print(f"Total charges before adding ions: {total_charges}")
            for chain_id, charge in charge_dict.items():
                print(f"  [Chain {chain_id}] {charge}")
        else:
            total_charges = present_charge
            print(f"Total charges before adding ions: {total_charges}")

        if total_charges == 0:
            warnings.warn("No balancing ions needed", UserWarning)
            return None

        if abs(int(total_charges) - total_charges) > 1e-2:
            raise ValueError(
                f"Invalid total charge {total_charges} for balancing ions! "
                "Total charge must be an integer."
            )

        if total_charges > 0:
            ion_list = [anion for i in range(int(total_charges))]
        else:
            ion_list = [cation for i in range(int(-total_charges))]

        new_ion_chain = self._create_ion_chain(solvents, ion_list)
        self.model.add(new_ion_chain)
        if self._topo_loader is not None:
            self._topo_loader.generate(new_ion_chain)

        return new_ion_chain

    def _create_ion_chain(self, solvents, ion_list):

        water_res = [res for chain in solvents for res in chain]
        chosen_waters = choices(water_res, k=len(ion_list))

        new_ion_chain = Ion("IA")
        new_ion_chain.source = "generated"
        ion_names = ", ".join(set(ion_list))
        new_ion_chain.pdbx_description = f"balancing ions ({ion_names})"
        for i, (chosen_water, ion_name) in enumerate(
            zip(chosen_waters, ion_list), start=1
        ):
            if "OH2" in chosen_water:
                oxy_coord = chosen_water["OH2"].coord
            elif "O" in chosen_water:
                oxy_coord = chosen_water["O"].coord
            else:
                raise KeyError(f"No oxygen atom present in water {chosen_water}")
            if ion_name not in _topo_def.res_defs:
                raise ValueError(
                    f"Ion {ion_name} not exist in water_ions.rtf. Ion names must be "
                    f"in {CHARMM_PDB_ION_NAMES.keys()}"
                )
            ion_res = _topo_def.res_defs[ion_name].create_residue(resseq=i)
            ion_res.atoms[0].coord = oxy_coord
            new_ion_chain.add(ion_res)
            if (water_chain := chosen_water.parent) is not None:
                water_chain.detach_child(chosen_water.id)

        return new_ion_chain

    # =========================================================================
    # New Ion Calculation Methods (SPLIT, SLTCAP, Add-Neutralize)
    # =========================================================================
    # TODO(#67): Move this inside of the `get_charge` function in Utils
    def _get_ion_chain_charge(self, chain) -> float:
        """Calculate total charge of an ion chain from known ion valences.

        Since ion chains typically don't have topology, we calculate their
        charge from the ION_VALENCES table based on residue names.

        Parameters
        ----------
        chain : Ion
            An ion chain.

        Returns
        -------
        float
            Total charge of all ions in the chain.
        """
        total = 0.0
        for res in chain.get_residues():
            name = res.resname.strip().upper()
            if name in ION_VALENCES:
                total += ION_VALENCES[name]
            else:
                warnings.warn(
                    f"Unknown ion '{name}' in chain {chain.id}, assuming charge 0. "
                    f"Add to ION_VALENCES if needed.",
                    UserWarning,
                )
        return total

    def _calculate_system_charge(self, skip_undefined: bool = True) -> float:
        """Calculate total system charge from all non-solvent chains.

        Includes:
        - Protein/nucleic acid chains (from topology)
        - Existing ion chains (from ION_VALENCES table)

        Parameters
        ----------
        skip_undefined : bool
            If True, assume zero charge for chains without topology.
            If False, raise ValueError.

        Returns
        -------
        float
            Total system charge in electron units.
        """
        total_charge = 0.0
        for chain in self.model:
            if chain.chain_type == "Solvent":
                continue
            if chain.chain_type == "Ion":
                # Include existing ion charges (e.g., Zn2+, Mg2+, Ca2+)
                ion_charge = self._get_ion_chain_charge(chain)
                total_charge += ion_charge
                continue
            if chain.total_charge is None:
                if not skip_undefined:
                    raise ValueError(
                        f"Chain {chain.id} has no topology definition for atom charge! "
                        "Cannot calculate total charge."
                    )
                warnings.warn(
                    f"Chain {chain.id} has no topology definition for atom charge! "
                    "Assuming zero charge.",
                    UserWarning,
                )
                continue
            total_charge += chain.total_charge
        return total_charge

    def _count_waters(self) -> int:
        """Count total number of water molecules in solvent chains."""
        n_water = 0
        for chain in self.model:
            if chain.chain_type == "Solvent":
                n_water += len(list(chain.get_residues()))
        return n_water

    def _calculate_solvent_volume(self) -> float:
        """Calculate solvent volume in Å³ based on box geometry.

        Returns
        -------
        float
            Solvent volume in Å³.
        """
        if self.box_dim is None:
            raise ValueError("Box dimensions not set. Run solvate() first.")

        volume_factor = BOX_VOLUME_FACTORS.get(self.box_type, 1.0)
        return volume_factor * math.prod(self.box_dims)

    def _calculate_n0(self, n_water: int, concentration: float) -> float:
        """Calculate N₀ (number of neutral ion pairs) for target concentration.

        Parameters
        ----------
        n_water : int
            Number of water molecules.
        concentration : float
            Target salt concentration in Molar.

        Returns
        -------
        float
            Number of neutral ion pairs (may be fractional).
        """
        return n_water * concentration / WATER_MOLARITY

    def _select_ion_method(
        self, n_water: int, charge: float, concentration: float
    ) -> tuple:
        """Auto-select best ion calculation method based on N₀/|Q| ratio.

        Parameters
        ----------
        n_water : int
            Number of water molecules.
        charge : float
            System charge in electron units.
        concentration : float
            Target salt concentration in Molar.

        Returns
        -------
        tuple
            (method_name, explanation_string)
        """
        n0 = self._calculate_n0(n_water, concentration)

        if charge == 0:
            return "split", "Neutral system - all methods equivalent"

        if n0 == 0:
            return "add_neutralize", "No salt concentration - neutralization only"

        ratio = n0 / abs(charge)

        if ratio >= 2.0:
            return "split", f"N₀/|Q| = {ratio:.1f} ≥ 2: SPLIT excellent (<1% error)"
        elif ratio >= 1.0:
            return "split", f"N₀/|Q| = {ratio:.1f} ≥ 1: SPLIT acceptable (~7% error)"
        elif ratio >= 0.5:
            return (
                "sltcap",
                f"N₀/|Q| = {ratio:.2f} < 1: Using SLTCAP (SPLIT error ~17%)",
            )
        else:
            return "sltcap", f"N₀/|Q| = {ratio:.2f} << 1: SLTCAP required (high charge)"

    def _adjust_for_neutralization(
        self, n_cation: float, n_anion: float, charge: float
    ) -> tuple:
        """Adjust rounded ion counts to ensure exact charge neutralization.

        Parameters
        ----------
        n_cation : float
            Calculated cation count (may be fractional).
        n_anion : float
            Calculated anion count (may be fractional).
        charge : float
            System charge in electron units.

        Returns
        -------
        tuple
            (n_cation, n_anion) as integers, adjusted for exact neutralization.
        """
        # Ensure non-negative and round
        n_cation = max(0, round(n_cation))
        n_anion = max(0, round(n_anion))

        # Adjust for exact neutralization
        # Net ion charge = n_cation - n_anion (assumes monovalent ions)
        # For neutralization: n_cation - n_anion = -charge
        net_ion_charge = n_cation - n_anion
        target_ion_charge = -int(round(charge))

        if net_ion_charge != target_ion_charge:
            diff = target_ion_charge - net_ion_charge
            if diff > 0:
                n_cation += 1
            else:
                n_anion += 1

        return int(n_cation), int(n_anion)

    def _ions_split(self, charge: float, n_water: int, concentration: float) -> tuple:
        """Calculate ion counts using SPLIT method.

        SPLIT: N± = N₀ ∓ Q/2

        Reference: Machado & Pantano (2020) J. Chem. Theory Comput. 16:1367-1372

        Parameters
        ----------
        charge : float
            System charge in electron units.
        n_water : int
            Number of water molecules.
        concentration : float
            Target salt concentration in Molar.

        Returns
        -------
        tuple
            (n_cation, n_anion) as integers.
        """
        n0 = self._calculate_n0(n_water, concentration)
        n_cation = n0 - charge / 2.0
        n_anion = n0 + charge / 2.0
        return self._adjust_for_neutralization(n_cation, n_anion, charge)

    def _ions_sltcap(self, charge: float, n_water: int, concentration: float) -> tuple:
        """Calculate ion counts using SLTCAP method.

        SLTCAP: N± = N₀ × [√(1 + (Q/(2N₀))²) ∓ Q/(2N₀)]

        Reference: Schmit et al. (2018) J. Chem. Theory Comput. 14:1823-1827

        Parameters
        ----------
        charge : float
            System charge in electron units.
        n_water : int
            Number of water molecules.
        concentration : float
            Target salt concentration in Molar.

        Returns
        -------
        tuple
            (n_cation, n_anion) as integers.
        """
        n0 = self._calculate_n0(n_water, concentration)

        if n0 == 0:
            # No salt - just neutralization
            if charge > 0:
                return 0, int(abs(charge))
            elif charge < 0:
                return int(abs(charge)), 0
            else:
                return 0, 0

        ratio = charge / (2 * n0)
        sqrt_term = math.sqrt(1 + ratio**2)

        n_cation = n0 * (sqrt_term - ratio)
        n_anion = n0 * (sqrt_term + ratio)

        return self._adjust_for_neutralization(n_cation, n_anion, charge)

    def _ions_add_neutralize(
        self, charge: float, n_water: int, concentration: float
    ) -> tuple:
        """Calculate ion counts using Add-Neutralize (AN) method.

        AN method: Add N₀ pairs, then add |Q| counterions.

        WARNING: This method overestimates effective salt concentration
        for charged systems. Use SPLIT or SLTCAP for better accuracy.

        Parameters
        ----------
        charge : float
            System charge in electron units.
        n_water : int
            Number of water molecules.
        concentration : float
            Target salt concentration in Molar.

        Returns
        -------
        tuple
            (n_cation, n_anion) as integers.
        """
        n0 = self._calculate_n0(n_water, concentration)
        n0_int = round(n0)

        if charge > 0:
            n_cation = n0_int
            n_anion = n0_int + int(abs(charge))
        elif charge < 0:
            n_cation = n0_int + int(abs(charge))
            n_anion = n0_int
        else:
            n_cation = n0_int
            n_anion = n0_int

        return int(n_cation), int(n_anion)

    def _place_ions_monte_carlo(
        self,
        solvents: list,
        ion_list: list,
        min_dist_solute: float = 5.0,
        min_dist_ion: float = 5.0,
        max_attempts: int = 1000,
    ) -> list:
        """Place ions using Monte-Carlo with distance constraints.

        Parameters
        ----------
        solvents : list
            List of Solvent chain objects.
        ion_list : list
            List of ion names to place (e.g., ['SOD', 'SOD', 'CLA']).
        min_dist_solute : float
            Minimum distance from solute atoms in Å.
        min_dist_ion : float
            Minimum distance between placed ions in Å.
        max_attempts : int
            Maximum attempts to place each ion before giving up.

        Returns
        -------
        list
            List of (water_residue, ion_name) tuples for successful placements.
        """
        # Get all water residues and their oxygen coordinates
        water_residues = []
        water_coords = []
        for chain in solvents:
            for res in chain.get_residues():
                if "OH2" in res:
                    water_residues.append(res)
                    water_coords.append(res["OH2"].coord)
                elif "O" in res:
                    water_residues.append(res)
                    water_coords.append(res["O"].coord)

        if len(water_residues) == 0:
            raise ValueError("No water molecules found for ion placement")

        water_coords = np.array(water_coords)

        # Build KDTree of solute atoms
        solute_coords = []
        for chain in self.model:
            if chain.chain_type not in ("Solvent", "Ion"):
                for atom in chain.get_atoms():
                    solute_coords.append(atom.coord)

        if len(solute_coords) > 0:
            solute_coords = np.array(solute_coords)
            solute_tree = KDTree(solute_coords)
        else:
            solute_tree = None

        # Track placed ion positions and used water indices
        placed_ion_coords = []
        used_water_indices = set()
        placements = []

        for ion_name in ion_list:
            placed = False
            attempts = 0

            # Shuffle water indices for random selection
            available_indices = [
                i for i in range(len(water_residues)) if i not in used_water_indices
            ]
            random.shuffle(available_indices)

            for idx in available_indices:
                if attempts >= max_attempts:
                    break
                attempts += 1

                coord = water_coords[idx]

                # Check distance from solute
                if solute_tree is not None:
                    dist_to_solute = solute_tree.query(coord)[0]
                    if dist_to_solute < min_dist_solute:
                        continue

                # Check distance from other placed ions
                if len(placed_ion_coords) > 0:
                    ion_coords_array = np.array(placed_ion_coords)
                    dists = np.linalg.norm(ion_coords_array - coord, axis=1)
                    if np.min(dists) < min_dist_ion:
                        continue

                # Accept this placement
                placements.append((water_residues[idx], ion_name))
                placed_ion_coords.append(coord)
                used_water_indices.add(idx)
                placed = True
                break

            if not placed:
                warnings.warn(
                    f"Could not place ion {ion_name} after {max_attempts} attempts. "
                    f"Consider reducing min_dist_solute or min_dist_ion.",
                    UserWarning,
                )

        return placements

    def add_ions(
        self,
        concentration: float = 0.15,
        method: str = "auto",
        cation: str = "SOD",
        anion: str = "CLA",
        min_dist_solute: float = 5.0,
        min_dist_ion: float = 5.0,
        skip_undefined: bool = True,
        remove_generated_ions: bool = True,
    ) -> Optional[Ion]:
        """Add ions to achieve target salt concentration.

        Supports three calculation methods:
        - 'split': SPLIT method (Machado & Pantano, 2020) - good for N₀/|Q| ≥ 1
        - 'sltcap': SLTCAP method (Schmit et al., 2018) - accurate for any system
        - 'add_neutralize': Simple add-neutralize (may overestimate concentration)
        - 'auto': Automatically select best method based on N₀/|Q| ratio

        Parameters
        ----------
        concentration : float
            Target salt concentration in Molar. Default 0.15 M (150 mM).
            Use concentration=0 to only neutralize without adding salt.
        method : str
            Ion calculation method: 'auto', 'split', 'sltcap', or 'add_neutralize'.
        cation : str
            CHARMM ion name for cation. Default 'SOD' (Na+).
            Note: Only monovalent ions (SOD, POT, LIT, etc.) are supported.
        anion : str
            CHARMM ion name for anion. Default 'CLA' (Cl-).
            Note: Only monovalent ions (CLA) are supported.
        min_dist_solute : float
            Minimum distance from solute for ion placement in Å. Default 5.0.
        min_dist_ion : float
            Minimum distance between ions in Å. Default 5.0.
        skip_undefined : bool
            If True, assume zero charge for chains without topology. Default True.
        remove_generated_ions : bool
            If True, any previously generated ion chains will be removed. Default True.

        Returns
        -------
        Ion or None
            Chain containing the added ions, or None if no ions needed.

        References
        ----------
        - Schmit et al. (2018) J. Chem. Theory Comput. 14:1823-1827 (SLTCAP)
        - Machado & Pantano (2020) J. Chem. Theory Comput. 16:1367-1372 (SPLIT)
        """
        # Remove previously generated ions
        if remove_generated_ions:
            self._remove_generated_ions()

        # Verify system is solvated
        solvents = [c for c in self.model if c.chain_type == "Solvent"]
        if len(solvents) == 0:
            raise ValueError(
                "Entity must be solvated before adding ions. Run solvate() first."
            )

        # Calculate system properties
        charge = self._calculate_system_charge(skip_undefined)
        n_water = self._count_waters()

        # Select method if auto
        if method == "auto":
            method, method_reason = self._select_ion_method(
                n_water, charge, concentration
            )
        else:
            method_reason = f"User-selected method: {method.upper()}"

        # Calculate ion counts
        if method == "split":
            n_cation, n_anion = self._ions_split(charge, n_water, concentration)
        elif method == "sltcap":
            n_cation, n_anion = self._ions_sltcap(charge, n_water, concentration)
        elif method == "add_neutralize":
            n_cation, n_anion = self._ions_add_neutralize(
                charge, n_water, concentration
            )
            # Warn about AN method limitations
            if charge != 0 and concentration > 0:
                n0 = self._calculate_n0(n_water, concentration)
                c_eff = concentration * math.sqrt(1 + abs(charge) / (n0 + 1e-10))
                warnings.warn(
                    f"Add-Neutralize method may overestimate effective salt concentration.\n"
                    f"For system charge Q={charge:.0f}, effective concentration ≈ {c_eff * 1000:.0f} mM "
                    f"vs target {concentration * 1000:.0f} mM.\n"
                    f"Consider using method='split' or method='sltcap' for better accuracy.",
                    UserWarning,
                )
        else:
            raise ValueError(
                f"Unknown method: {method}. Use 'auto', 'split', 'sltcap', or 'add_neutralize'."
            )

        # Build ion list
        ion_list = [cation] * n_cation + [anion] * n_anion

        if len(ion_list) == 0:
            print("No ions needed for this system.")
            return None

        # Calculate N₀ for reporting
        n0 = self._calculate_n0(n_water, concentration)
        ratio = n0 / abs(charge) if charge != 0 else float("inf")

        # Print informative message
        print(f"\nIon calculation using {method.upper()} method:")
        print(f"  {method_reason}")
        print(f"  System charge: {charge:+.0f} e")
        print(f"  Water molecules: {n_water:,}")
        print(f"  Target concentration: {concentration * 1000:.0f} mM")
        print(f"  N₀ (neutral pairs): {n0:.1f}")
        if charge != 0:
            print(f"  N₀/|Q| ratio: {ratio:.2f}")
        print("\n  Adding ions:")
        print(f"    {cation}: {n_cation}")
        print(f"    {anion}: {n_anion}")

        # Place ions using Monte-Carlo
        placements = self._place_ions_monte_carlo(
            solvents, ion_list, min_dist_solute, min_dist_ion
        )

        if len(placements) == 0:
            warnings.warn("No ions could be placed!", UserWarning)
            return None

        # Create ion chain
        new_ion_chain = Ion("IA")
        new_ion_chain.source = "generated"
        segid = "IONS"
        ion_names_str = ", ".join(sorted(set(ion_list)))
        new_ion_chain.pdbx_description = (
            f"ions ({ion_names_str}) at {concentration * 1000:.0f} mM"
        )

        for i, (water_res, ion_name) in enumerate(placements, start=1):
            if "OH2" in water_res:
                oxy_coord = water_res["OH2"].coord
            else:
                oxy_coord = water_res["O"].coord

            ion_res = _topo_def.res_defs[ion_name].create_residue(resseq=i)
            ion_res.atoms[0].coord = oxy_coord
            ion_res.segid = segid
            new_ion_chain.add(ion_res)

            # Remove water
            if (water_chain := water_res.parent) is not None:
                water_chain.detach_child(water_res.id)

        self.model.add(new_ion_chain)
        if self._topo_loader is not None:
            self._topo_loader.generate(new_ion_chain)

        # Report final charge
        ion_charge = n_cation - n_anion
        final_charge = charge + ion_charge
        print(f"\n  Final system charge: {final_charge:+.0f} e")
        if abs(final_charge) > 0.5:
            warnings.warn(
                f"System is not fully neutralized (charge = {final_charge:+.0f} e). "
                f"This may cause issues with PME.",
                UserWarning,
            )

        # Store solvation metadata for PSF/CRD title generation
        if not hasattr(self.model, "_solvation_info"):
            self.model._solvation_info = {}
        self.model._solvation_info["concentration"] = concentration
        self.model._solvation_info["n_cation"] = n_cation
        self.model._solvation_info["n_anion"] = n_anion
        self.model._solvation_info["cation"] = cation
        self.model._solvation_info["anion"] = anion
        self.model._solvation_info["method"] = method

        return new_ion_chain
