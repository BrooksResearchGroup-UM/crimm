import warnings
from typing import List, Tuple

import numpy as np
from Bio.PDB.Atom import Atom
from numpy.linalg import norm
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.spatial.transform import Rotation as R


class CoordManipulator:
    def __init__(self) -> None:
        self.entity = None
        self.include_alt = None
        self._atoms = None
        self.coords = None
        # coordinates as loaded, and the farthest pair found in them; both
        # computed lazily by the `end_i`, `end_j` and `dist_matrix` properties
        self._loaded_coords = None
        self._farthest_pair = None
        self._dist_matrix = None
        self.op_mat = None
        self._convex_hull = None

    def load_entity(self, entity, include_alt=False) -> None:
        """Load a structure entity to find translation and rotation operations to
        orient the structure such that the major axis is along the x-axis, and the
        farthest point from the major axis is along the y-axis."""
        self.entity = entity
        self.include_alt = include_alt
        self._atoms, self.coords = self._extract_atoms_and_coords(
            self.entity, include_alt=self.include_alt
        )
        # The farthest atom pair is found only when first needed (#52).
        # Orientation replaces self.coords with a rigidly moved copy, so keep the
        # loaded array: the pair is defined on it.
        self._loaded_coords = self.coords
        self._farthest_pair = None
        self._dist_matrix = None
        self.m_translation, self.m_rotation = None, None

    def _extract_atoms_and_coords(
        self, entity, include_alt
    ) -> Tuple[List[Atom], np.array]:
        coords = []
        atoms = []
        for atom in entity.get_atoms(include_alt=include_alt):
            coords.append(atom.coord)
            atoms.append(atom)
        return atoms, np.asarray(coords)

    @property
    def end_i(self):
        """Index of the first atom of the farthest pair (None if nothing is loaded)."""
        pair = self._get_farthest_pair()
        return None if pair is None else pair[0]

    @property
    def end_j(self):
        """Index of the second atom of the farthest pair (None if nothing is loaded)."""
        pair = self._get_farthest_pair()
        return None if pair is None else pair[1]

    @property
    def dist_matrix(self):
        """Full N by N distance matrix of the loaded coordinates.

        Built on first access only: it takes quadratic memory (about 20 GB at
        50,000 atoms), and nothing in crimm needs it.
        """
        if self._dist_matrix is None and self._loaded_coords is not None:
            self._dist_matrix = squareform(pdist(self._loaded_coords))
        return self._dist_matrix

    def _get_farthest_pair(self):
        if self._farthest_pair is None and self._loaded_coords is not None:
            self._farthest_pair = self._find_farthest_atom_indices()
        return self._farthest_pair

    def _find_farthest_atom_indices(self) -> Tuple[int, int]:
        """Return the indices (i, j), i <= j, of the farthest pair of loaded atoms.

        Both atoms of a farthest pair are extreme points of the point set, so
        only the convex-hull vertices (plus the points Qhull reports as lying on
        the hull, and duplicates of either) are compared. The result is the
        pair the full distance matrix gives: same distances, and among equal
        maxima the first pair in row-major order.
        """
        coords = self._loaded_coords
        candidates = np.arange(len(coords))
        if len(coords) > 4:
            try:
                hull = ConvexHull(coords)
            except QhullError:
                # flat (coplanar or collinear) input: compare every point
                pass
            else:
                on_hull = np.union1d(hull.vertices, hull.coplanar[:, 0])
                # keep atoms that duplicate a hull point: Qhull lists one of them
                _, point_id = np.unique(coords, axis=0, return_inverse=True)
                point_id = point_id.ravel()
                candidates = np.flatnonzero(np.isin(point_id, point_id[on_hull]))
        return self._farthest_pair_among(coords, candidates)

    @staticmethod
    def _farthest_pair_among(coords, candidates, block=1024) -> Tuple[int, int]:
        """First farthest pair, in row-major order, among `candidates` (sorted
        indices into `coords`), with at most `block` rows of distances in memory."""
        points = coords[candidates]
        best, best_pair = -1.0, (0, 0)
        for start in range(0, len(points), block):
            dists = cdist(points[start : start + block], points)
            r, c = np.unravel_index(np.argmax(dists), dists.shape)
            if dists[r, c] > best:
                best = dists[r, c]
                best_pair = (int(candidates[start + r]), int(candidates[c]))
        return best_pair

    def get_transformation_matrix(self) -> Tuple[np.array, np.array]:
        """Return the 4x4 transformation matrix as numpy arrays."""
        if self.op_mat is None:
            self.op_mat = self._find_transformation_operators()
        return self.op_mat

    def find_max_dim(self) -> float:
        """Return the largest dimension of the loaded system, in Å.

        This is the distance between the farthest pair of atoms (the major
        axis), which `load_entity` has already found. Nothing is modified.

        Raises
        ------
        ValueError
            If no entity has been loaded.
        """
        if self.entity is None:
            raise ValueError("No structure entity loaded!")
        coords = self._loaded_coords
        return float(pdist(coords[[self.end_i, self.end_j]])[0])

    def _find_transformation_operators(self) -> None:
        a1, a2 = self.end_i, self.end_j
        # coordinates of the farthest atom pair
        o1, o2 = self.coords[a1], self.coords[a2]
        # Translation operator move the center of structure to the origin
        # the center is defined by the midpoint of the major axis
        # (the line between farthest atoms)
        translation = -(o1 + o2) / 2
        major_axis = o1 - o2
        # Translate the structure to the origin
        temp_coords = self.coords + translation
        # coordinates of the farthest atom pair after translation
        c1, c2 = temp_coords[a1], temp_coords[a2]
        # Find the third atom that is the farthest from the major axis
        dist_yz = np.abs(
            norm(np.cross(major_axis, temp_coords), axis=1) / norm(major_axis)
        )
        # coordinates of the third atom after translation but before rotation
        a3 = dist_yz.argmax()
        c3 = temp_coords[a3]

        # coordinates of the third atom after rotation
        c3_y = dist_yz.max()
        # Find the sign of the x-coordinate of the third atom
        sign = np.sign(norm(c3 - c1) - norm(c3 - c2))
        c3_x = sign * np.sqrt(np.sum(c3**2) - c3_y**2)

        vec_translated = np.vstack([c1, c2, c3])
        vec_rotated = np.array([[-norm(c1), 0, 0], [norm(c2), 0, 0], [c3_x, c3_y, 0]])
        # Estimate the rotation by Kabsch algorithm implemented in scipy
        rot_obj, rssd = R.align_vectors(vec_rotated, vec_translated)
        # Get the rotation operator as a numpy array
        rotation = rot_obj.as_matrix()
        # Test if the rotation operators can be applied to the translated vectors
        if not np.allclose(vec_translated @ rotation.T, vec_rotated):
            raise RuntimeError(
                "The rotation found by the Kabsch fit does not map the reference "
                "atoms onto the target axes; cannot orient the structure."
            )
        # combine the translation and rotation operators
        combined = np.eye(4)
        # since we translate first, the rotation needs to be applied to the translation vector too
        combined[:3, 3] = translation @ rotation.T
        combined[:3, :3] = rotation

        # find the final translation to recenter the structure
        temp_coords = temp_coords @ rotation.T
        recenter = -(temp_coords.max(0) + temp_coords.min(0)) / 2
        combined[:3, 3] += recenter

        return combined

    @property
    def coord_center(self):
        """Return the center of the coordinates (N, 3). The center is defined as
        the midpoint of the maximum and minimum coordinates of each dimension.
        Should be (0, 0, 0) after the transformation by `orient_coords`.
        """
        return (self.coords.max(0) + self.coords.min(0)) / 2

    @property
    def box_dim(self):
        """Return the dimensions of the bounding box of the coordinates (N, 3).
        The three sides of the box are parallel to the x, y, and z axes.
        """
        return np.ptp(self.coords, axis=0)

    def apply_coords(self, coords) -> np.array:
        """Apply the transformation to the coordinates (N, 3). Specifically, the
        transformation is applied as `(coords + translation) @ rotation`, where
        the results are rounded to 4 decimal places."""
        operator = self.get_transformation_matrix()
        homo_coords = np.column_stack((coords, np.ones(len(coords))))
        new_coords = (homo_coords @ operator.T)[:, :3]
        # round the coordinates to 4 decimal places
        new_coords = np.around(new_coords, decimals=4, out=None)
        return new_coords

    def apply_entity(self, other_entity) -> None:
        """Apply the same transfermation to another structure entity."""
        atoms, coords = self._extract_atoms_and_coords(other_entity, self.include_alt)
        new_coords = self.apply_coords(coords)
        for i, atom in enumerate(atoms):
            atom.coord = new_coords[i]

    def _apply_to_loaded_entity(self) -> None:
        self.coords = self.apply_coords(self.coords)
        for i, atom in enumerate(self._atoms):
            atom.coord = self.coords[i]

    def orient_coords(self, apply_to_parent=False) -> None:
        """Apply translation and rotation operations to orient the structure
        such that the major axis of the structure is placed  along the x-axis,
        and the farthest point from the major axis is along the y-axis.
        If apply_to_parent, the same transformation will also be applied to the
        parent structure entity.
        """
        if self.entity is None:
            raise ValueError("No structure entity loaded!")
        self._find_transformation_operators()
        if not apply_to_parent:
            self._apply_to_loaded_entity()
        elif self.entity.parent is not None:
            self.apply_entity(self.entity.parent)
            # update the coordinates and atoms
            self._atoms, self.coords = self._extract_atoms_and_coords(
                self.entity, self.include_alt
            )
        else:
            self._apply_to_loaded_entity()
            warnings.warn("No parent structure entity exists!")

    def orient_coords_octa(self, apply_to_parent=False) -> None:
        """
        Apply an alternative orientation aimed at minimizing the bounding
        truncated octahedron. This implementation uses a PCA-based approach to
        align the principal axes with the coordinate axes.

        Note: If apply_to_parent=True, the transformation is applied to the
        parent entity's atoms. Since atoms are shared objects in the Biopython
        hierarchy (model atoms ARE structure atoms), modifying the loaded
        entity's atoms already updates the parent. The apply_to_parent flag
        is kept for API consistency but the transformation is only applied once.
        """
        if self.entity is None:
            raise ValueError("No structure entity loaded!")
        # Center the coordinates
        center = self.coords.mean(axis=0)
        centered_coords = self.coords - center
        # Compute PCA (using SVD)
        U, S, Vt = np.linalg.svd(centered_coords, full_matrices=False)
        rotation = Vt.T  # principal axes
        # Ensure right-handed coordinate system: the SVD axes form a reflection
        # (det = -1) for about half of all inputs, which would invert chirality
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        new_coords = centered_coords @ rotation
        # Re-center the new coordinates around the origin
        new_center = new_coords.mean(axis=0)
        new_coords -= new_center

        # Build the 4x4 transformation matrix for potential external use
        # The transformation is: (coords - center) @ rotation - new_center
        # Which equals: coords @ rotation - center @ rotation - new_center
        translation = -center @ rotation - new_center
        self.op_mat = np.eye(4)
        self.op_mat[:3, :3] = rotation
        self.op_mat[3, :3] = translation

        self.coords = new_coords
        # Update atoms - since atoms are shared between model and parent structure,
        # this single update affects both. No need to call apply_entity separately.
        for i, atom in enumerate(self._atoms):
            atom.coord = new_coords[i]

    def orient_coords_ortho(self, apply_to_parent=False) -> None:
        """
        Orient coordinates for orthorhombic box - align principal axes and sort by extent.

        Uses PCA to find principal axes, then sorts them so:
        - Largest extent → X axis (box dimension 'a')
        - Medium extent → Y axis (box dimension 'b')
        - Smallest extent → Z axis (box dimension 'c')

        This orientation minimizes box volume for orthorhombic geometry by ensuring
        that box dimensions match the molecule's extent ordering.

        Note: Same parent/child sharing behavior as orient_coords_octa.
        """
        if self.entity is None:
            raise ValueError("No structure entity loaded!")

        # Center the coordinates
        center = self.coords.mean(axis=0)
        centered_coords = self.coords - center

        # Compute PCA using SVD
        U, S, Vt = np.linalg.svd(centered_coords, full_matrices=False)

        # S contains singular values proportional to extents along each principal axis
        # Sort principal components by decreasing extent (largest first → X axis)
        sort_idx = np.argsort(S)[::-1]  # Indices for descending order
        rotation = Vt[sort_idx].T

        # Ensure right-handed coordinate system
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1

        # Apply rotation
        new_coords = centered_coords @ rotation

        # Re-center the new coordinates around the origin
        new_center = new_coords.mean(axis=0)
        new_coords -= new_center

        # Build the 4x4 transformation matrix
        translation = -center @ rotation - new_center
        self.op_mat = np.eye(4)
        self.op_mat[:3, :3] = rotation
        self.op_mat[3, :3] = translation

        self.coords = new_coords
        for i, atom in enumerate(self._atoms):
            atom.coord = new_coords[i]

    def orient_coords_hexa(self, apply_to_parent=False) -> None:
        """
        Orient coordinates for hexagonal box - align smallest extent with Z.

        The hexagonal prism has its base in the XY plane (γ=120°).
        For optimal packing, orient molecule so its flattest dimension
        aligns with Z (the prism height), while the two larger dimensions
        span the hexagonal base.

        Axis ordering after orientation:
        - Two largest extents → XY plane (hexagonal base)
        - Smallest extent → Z axis (prism height)

        Note: Same parent/child sharing behavior as orient_coords_octa.
        """
        if self.entity is None:
            raise ValueError("No structure entity loaded!")

        # Center the coordinates
        center = self.coords.mean(axis=0)
        centered_coords = self.coords - center

        # Compute PCA using SVD
        U, S, Vt = np.linalg.svd(centered_coords, full_matrices=False)

        # S contains singular values proportional to extents
        # We want: largest two extents in XY, smallest in Z
        # Sort indices by S value
        sort_idx = np.argsort(S)  # Ascending order (smallest first)

        # Reorder: [largest, medium, smallest] → [X, Y, Z]
        # sort_idx[2] is largest, sort_idx[1] is medium, sort_idx[0] is smallest
        reorder = [sort_idx[2], sort_idx[1], sort_idx[0]]
        rotation = Vt[reorder].T

        # Ensure right-handed coordinate system
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1

        # Apply rotation
        new_coords = centered_coords @ rotation

        # Re-center the new coordinates around the origin
        new_center = new_coords.mean(axis=0)
        new_coords -= new_center

        # Build the 4x4 transformation matrix
        translation = -center @ rotation - new_center
        self.op_mat = np.eye(4)
        self.op_mat[:3, :3] = rotation
        self.op_mat[3, :3] = translation

        self.coords = new_coords
        for i, atom in enumerate(self._atoms):
            atom.coord = new_coords[i]
