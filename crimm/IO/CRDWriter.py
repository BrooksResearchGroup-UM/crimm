"""
Module for writing CHARMM CARD coordinate files (CRD).

This module provides functions to write coordinate data from crimm entities
to CHARMM CRD format files. The CRD format stores atomic coordinates along
with residue and segment information.

Format specification (from CHARMM source io/coorio.F90):
- Extended format: 2I10, 2X,A8, 2X,A8, 3F20.10, 2X,A8, 2X,A8, F20.10
- Standard format: 2I5, 1X,A4, 1X,A4, 3F10.5, 1X,A4, 1X,A4, F10.5
"""

from typing import List, Union

from crimm.IO._segids import require_segids
from crimm.IO._untyped_chains import check_untyped_chains
from crimm.StructEntities.Atom import Atom
from crimm.StructEntities.Chain import Chain
from crimm.StructEntities.Model import Model
from crimm.StructEntities.Residue import Residue
from crimm.StructEntities.Structure import Structure

# Extended format (EXT) - for systems with >99999 atoms
_EXT_HEADER_FORMAT = "{:>10d}  EXT\n"
_EXT_ATOM_FORMAT = (
    "{serial:>10d}{resno:>10d}  {resname:<8s}  {atomname:<8s}"
    "{x:>20.10f}{y:>20.10f}{z:>20.10f}  {segid:<8s}  {resid:<8s}{weight:>20.10f}\n"
)

# Standard format - for smaller systems
_STD_HEADER_FORMAT = "{:>5d}\n"
_STD_ATOM_FORMAT = (
    "{serial:>5d}{resno:>5d} {resname:<4s} {atomname:<4s}"
    "{x:>10.5f}{y:>10.5f}{z:>10.5f} {segid:<4s} {resid:<4s}{weight:>10.5f}\n"
)


def _get_residue_atoms(residue) -> List[Atom]:
    """Get atoms from a residue in RTF group order when available.

    Uses atom_groups (RTF order) so that CRD atom ordering matches
    the PSFWriter, which also iterates atom_groups. Falls back to
    child_list order for residues without topology.
    """
    if hasattr(residue, "atom_groups") and residue.atom_groups:
        return [atom for group in residue.atom_groups for atom in group]
    return list(residue.get_atoms())


def _extend_unique_atoms(atoms: List[Atom], new_atoms, seen_atom_ids: set) -> None:
    """Append atoms while preserving order and object uniqueness."""
    for atom in new_atoms:
        atom_id = id(atom)
        if atom_id in seen_atom_ids:
            continue
        atoms.append(atom)
        seen_atom_ids.add(atom_id)


def _get_atoms_from_entity(entity, include_lonepairs: bool = True) -> List[Atom]:
    """Get all atoms from an entity, optionally including lone pairs.

    Parameters
    ----------
    entity : Model, Structure, Chain, or Residue
        The entity to extract atoms from
    include_lonepairs : bool
        Whether to include lone pair pseudo-atoms for CGENFF ligands

    Returns
    -------
    List[Atom]
        List of atoms in order, using RTF group order when available
    """
    atoms = []
    seen_atom_ids = set()

    if hasattr(entity, "get_residues"):
        for residue in entity.get_residues():
            _extend_unique_atoms(atoms, _get_residue_atoms(residue), seen_atom_ids)
            if include_lonepairs:
                lp_dict = getattr(residue, "lone_pair_dict", None)
                if lp_dict:
                    _extend_unique_atoms(atoms, lp_dict.values(), seen_atom_ids)
    elif isinstance(entity, Residue):
        _extend_unique_atoms(atoms, _get_residue_atoms(entity), seen_atom_ids)
        lp_dict = getattr(entity, "lone_pair_dict", None)
        if include_lonepairs and lp_dict:
            _extend_unique_atoms(atoms, lp_dict.values(), seen_atom_ids)
    elif hasattr(entity, "get_atoms"):
        _extend_unique_atoms(atoms, entity.get_atoms(), seen_atom_ids)
    elif isinstance(entity, Atom):
        _extend_unique_atoms(atoms, [entity], seen_atom_ids)

    return atoms


def _wrap_title_line(text, max_len=78):
    """Wrap a title line to fit within CHARMM's 80-character limit.

    CHARMM uses Fortran fixed-width reads that truncate at 80 characters.
    Since title lines are prefixed with "* " (2 chars), content must be
    at most max_len (default 78) characters per line.

    Splits at ", " boundaries first (natural for chain/solvation lists),
    then at spaces. Returns a list of wrapped line segments.

    Parameters
    ----------
    text : str
        The title line content (without "* " prefix)
    max_len : int, optional
        Maximum content length per line, default 78

    Returns
    -------
    list of str
        Wrapped line segments, each <= max_len characters
    """
    if len(text) <= max_len:
        return [text]

    lines = []
    remaining = text

    while len(remaining) > max_len:
        # Try to split at ", " boundary (natural for lists like chain info)
        split_pos = remaining.rfind(", ", 0, max_len)
        if split_pos > 0:
            # Include the comma in this line, continue after ", "
            lines.append(remaining[: split_pos + 1])
            remaining = remaining[split_pos + 2 :]
            continue

        # Fall back to splitting at space
        split_pos = remaining.rfind(" ", 0, max_len)
        if split_pos > 0:
            lines.append(remaining[:split_pos])
            remaining = remaining[split_pos + 1 :]
            continue

        # No good break point — hard break (safety fallback)
        lines.append(remaining[:max_len])
        remaining = remaining[max_len:]

    if remaining:
        lines.append(remaining)

    return lines


def _generate_system_info(entity) -> list:
    """Generate informative title lines from entity metadata.

    Extracts useful information about the system:
    - Structure/PDB ID
    - Chain IDs and types
    - Disulfide bonds
    - CGenFF usage for ligands
    - Total atom count

    Parameters
    ----------
    entity : Model, Structure, Chain, or Residue
        The entity to extract information from

    Returns
    -------
    list
        List of title lines describing the system
    """
    import datetime
    import getpass

    lines = []

    # Get timestamp and user
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        user = getpass.getuser()
    except Exception:
        user = "unknown"

    # Get structure ID (PDB ID)
    structure_id = None
    model = None

    if hasattr(entity, "level"):
        if entity.level == "M":  # Model
            model = entity
            if hasattr(entity, "parent") and entity.parent is not None:
                structure_id = entity.parent.id
        elif entity.level == "S":  # Structure
            structure_id = entity.id
            models = list(entity.get_models())
            if models:
                model = models[0]
        elif entity.level == "C":  # Chain
            model = entity.parent
            if model and hasattr(model, "parent") and model.parent:
                structure_id = model.parent.id

    # Build first line
    if structure_id:
        lines.append(f"Structure: {structure_id} | Generated by crimm")
    else:
        lines.append("Generated by crimm")

    # Get chain info
    chain_info = []
    disu_count = 0
    has_cgenff = False
    ion_types = set()

    # Chains left out of the files (drop_untyped_chains=True) are not described
    written_chains = []
    if model is not None:
        written_chains = list(model)
        if any(getattr(c, "topology", None) is not None for c in written_chains):
            written_chains = [
                c for c in written_chains if getattr(c, "topology", None) is not None
            ]

    if model is not None:
        for chain in written_chains:
            chain_id = chain.id
            chain_type = getattr(chain, "chain_type", "Unknown")

            # Count disulfide bonds from patches
            if hasattr(chain, "topology") and chain.topology is not None:
                topo = chain.topology
                if hasattr(topo, "inter_res_patches"):
                    for patch in topo.inter_res_patches:
                        if hasattr(patch, "name") and "DISU" in patch.name.upper():
                            disu_count += 1
                # Check for CGenFF
                if hasattr(topo, "source") and topo.source:
                    if "cgenff" in str(topo.source).lower():
                        has_cgenff = True

            # Categorize chains
            if chain_type in ("Polypeptide(L)", "Protein"):
                n_res = len(list(chain.get_residues()))
                chain_info.append(f"{chain_id}(protein,{n_res}res)")
            elif chain_type == "Solvent":
                pass  # Solvent counted separately below via n_waters
            elif chain_type == "Ion":
                for res in chain.get_residues():
                    ion_types.add(res.resname.strip())
            elif chain_type == "Ligand":
                chain_info.append(f"{chain_id}(ligand)")
            elif chain_type in ("Polyribonucleotide", "RNA"):
                chain_info.append(f"{chain_id}(RNA)")
            elif chain_type in ("Polydeoxyribonucleotide", "DNA"):
                chain_info.append(f"{chain_id}(DNA)")

    # Add chain summary
    if chain_info:
        lines.append(f"Chains: {', '.join(chain_info)}")

    # Count waters and ions
    n_waters = 0
    n_ions = 0
    if model is not None:
        for chain in written_chains:
            chain_type = getattr(chain, "chain_type", "Unknown")
            if chain_type == "Solvent":
                n_waters = len(list(chain.get_residues()))
            elif chain_type == "Ion":
                n_ions = len(list(chain.get_residues()))

    # Check for solvation metadata (salt concentration, preserved waters)
    solvation_info = []
    if model is not None and hasattr(model, "_solvation_info"):
        sol_info = model._solvation_info
        if "concentration" in sol_info:
            solvation_info.append(f"{sol_info['concentration'] * 1000:.0f} mM salt")
        if sol_info.get("preserved_waters", 0) > 0:
            solvation_info.append(f"{sol_info['preserved_waters']} crystal waters kept")
        if sol_info.get("preserved_ions", 0) > 0:
            solvation_info.append(f"{sol_info['preserved_ions']} crystal ions kept")

    # Add solvation summary
    if n_waters > 0 or n_ions > 0:
        solv_parts = []
        if n_waters > 0:
            solv_parts.append(f"{n_waters} waters")
        if n_ions > 0:
            solv_parts.append(f"{n_ions} ions ({','.join(sorted(ion_types))})")
        if solvation_info:
            solv_parts.extend(solvation_info)
        lines.append(f"Solvation: {', '.join(solv_parts)}")

    # Add crystal/box information
    if model is not None and hasattr(model, "_solvation_info"):
        sol_info = model._solvation_info
        box_type = sol_info.get("box_type")
        box_dim = sol_info.get("box_dim")
        if box_type and box_dim:
            box_type_names = {
                "cube": "Cubic",
                "octa": "Truncated Octahedron",
                "rhdo": "Rhombic Dodecahedron",
                "ortho": "Orthorhombic",
                "tetra": "Tetragonal",
                "hexa": "Hexagonal",
                "mono": "Monoclinic",
                "tric": "Triclinic",
                "rhomb": "Rhombohedral",
            }
            box_name = box_type_names.get(box_type, box_type.capitalize())
            # Handle orthorhombic with different a, b, c dimensions
            box_dims = sol_info.get("box_dims")
            if box_type == "ortho" and box_dims is not None:
                a, b, c = box_dims
                lines.append(f"Crystal: {box_name} box, {a:.2f} x {b:.2f} x {c:.2f} A")
            else:
                lines.append(f"Crystal: {box_name} box, {box_dim:.2f} A")

    # Add special features
    features = []
    if disu_count > 0:
        features.append(f"{disu_count} DISU")
    if has_cgenff:
        features.append("CGenFF")

    if features:
        lines.append(f"Features: {' | '.join(features)}")

    # Add timestamp
    lines.append(f"Created: {timestamp} by {user}")

    return lines


def _format_title_lines(title: str = "", entity=None) -> str:
    """Format title lines with asterisk prefix.

    CHARMM CRD format requires title section to have at least two lines:
    one or more content lines starting with "* " followed by a terminating "*".

    Parameters
    ----------
    title : str, optional
        Title text (can be multiline). If empty and entity is provided,
        system info is extracted from the entity. Otherwise a basic
        default title is used.
    entity : Model, Structure, Chain, or Residue, optional
        Entity to extract system information from for auto-generated title.

    Returns
    -------
    str
        Formatted title lines with asterisk prefix
    """
    import datetime
    import getpass

    lines = []
    if title:
        # User-provided title
        raw_lines = title.strip().split("\n")
    elif entity is not None:
        # Auto-generate informative title from entity
        raw_lines = _generate_system_info(entity)
    else:
        # Basic default title
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            user = getpass.getuser()
        except Exception:
            user = "unknown"
        raw_lines = [
            "CRD file generated by crimm",
            f"Created: {timestamp} by {user}",
        ]

    # Wrap lines to respect CHARMM's 80-character line limit
    for raw_line in raw_lines:
        for segment in _wrap_title_line(raw_line):
            lines.append(f"* {segment}\n")
    # Terminating asterisk (required by CHARMM format)
    lines.append("*\n")
    return "".join(lines)


def get_crd_str(
    entity: Union[Model, Structure, Chain, Residue],
    extended: bool = True,
    title: str = "",
    include_lonepairs: bool = True,
    reset_serial: bool = True,
    drop_untyped_chains: bool = False,
) -> str:
    """Get CHARMM CRD format string from a crimm entity.

    Parameters
    ----------
    entity : Model, Structure, Chain, or Residue
        The entity to write coordinates from
    extended : bool, default True
        Use extended format (I10/A8/F20.10) for large systems
    title : str, default ""
        Title line(s) to include in the header
    include_lonepairs : bool, default True
        Include lone pair pseudo-atoms for CGENFF ligands
    reset_serial : bool, default True
        Reset atom serial numbers starting from 1
    drop_untyped_chains : bool, default False
        A chain without topology (e.g. a ligand without CGenFF) raises
        ValueError, since the PSF cannot hold its atoms. If True, such chains
        are left out of the CRD; pass the same flag to ``write_psf``.

    Returns
    -------
    str
        CRD format string
    """
    dropped = check_untyped_chains(entity, drop_untyped_chains, "CRD")

    # Get atoms
    atoms = _get_atoms_from_entity(entity, include_lonepairs)
    if dropped:
        dropped_ids = {id(chain) for chain in dropped}
        atoms = [
            atom
            for atom in atoms
            if atom.parent is None
            or atom.parent.parent is None
            or id(atom.parent.parent) not in dropped_ids
        ]
    require_segids(atoms, "CRD")
    natom = len(atoms)

    if natom == 0:
        raise ValueError("No atoms found in entity")

    # Select format based on extended flag and atom count
    if extended or natom >= 100000:
        header_fmt = _EXT_HEADER_FORMAT
        atom_fmt = _EXT_ATOM_FORMAT
        str_width = 8
    else:
        header_fmt = _STD_HEADER_FORMAT
        atom_fmt = _STD_ATOM_FORMAT
        str_width = 4

    # Build output
    lines = []

    # Title section (pass entity for auto-generated system info)
    lines.append(_format_title_lines(title, entity=entity))

    # Atom count header
    lines.append(header_fmt.format(natom))

    # Build global residue numbering map
    # RESNO in CRD format must be sequential across the entire system (1, 2, 3...)
    # while RESID is the segment-local residue identifier
    resno_map = {}  # Maps residue object to global resno
    global_resno = 1
    last_residue = None

    for atom in atoms:
        residue = atom.parent
        if residue is not last_residue and residue is not None:
            if residue not in resno_map:
                resno_map[residue] = global_resno
                global_resno += 1
            last_residue = residue

    # Atom lines
    for idx, atom in enumerate(atoms, start=1):
        serial = idx if reset_serial else (atom.serial_number or idx)

        # Get parent residue info
        residue = atom.parent
        if residue is not None:
            resname = residue.resname[:str_width]
            topo_def = getattr(residue, "topo_definition", None)
            if resname == "HIS" and topo_def is not None:
                # Use residue definition resname for HIS variants
                resname = topo_def.resname
            segid = (residue.segid or "")[:str_width]
            # Use global sequential RESNO for CHARMM compatibility
            resno = resno_map.get(residue, 1)
            # RESID is the segment-local residue ID as string
            resid = str(residue.id[1])[:str_width]
        else:
            resname = "UNK"[:str_width]
            segid = ""[:str_width]
            resno = 1
            resid = "1"[:str_width]

        atomname = atom.name[:str_width]

        # Get coordinates
        if atom.coord is None:
            raise ValueError(f"Atom {atom.name} (serial {serial}) has no coordinates")
        x, y, z = atom.coord

        # Validate coordinates are finite numbers
        import numpy as np

        if not all(np.isfinite([x, y, z])):
            raise ValueError(
                f"Atom {atom.name} (serial {serial}) has invalid coordinates: "
                f"({x}, {y}, {z}). Coordinates must be finite numbers."
            )

        # Weight/temperature factor
        weight = atom.bfactor if atom.bfactor is not None else 0.0

        lines.append(
            atom_fmt.format(
                serial=serial,
                resno=resno,
                resname=resname,
                atomname=atomname,
                x=x,
                y=y,
                z=z,
                segid=segid,
                resid=resid,
                weight=weight,
            )
        )

    return "".join(lines)


def write_crd(
    entity: Union[Model, Structure, Chain, Residue],
    filepath: str,
    extended: bool = True,
    title: str = "",
    include_lonepairs: bool = True,
    reset_serial: bool = True,
    drop_untyped_chains: bool = False,
) -> None:
    """Write CHARMM CRD format file from a crimm entity.

    Parameters
    ----------
    entity : Model, Structure, Chain, or Residue
        The entity to write coordinates from
    filepath : str
        Path to output file
    extended : bool, default True
        Use extended format (I10/A8/F20.10) for large systems
    title : str, default ""
        Title line(s) to include in the header
    include_lonepairs : bool, default True
        Include lone pair pseudo-atoms for CGENFF ligands
    reset_serial : bool, default True
        Reset atom serial numbers starting from 1
    drop_untyped_chains : bool, default False
        A chain without topology (e.g. a ligand without CGenFF) raises
        ValueError, since the PSF cannot hold its atoms. If True, such chains
        are left out of the CRD; pass the same flag to ``write_psf``.
    """
    crd_str = get_crd_str(
        entity,
        extended=extended,
        title=title,
        include_lonepairs=include_lonepairs,
        reset_serial=reset_serial,
        drop_untyped_chains=drop_untyped_chains,
    )

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(crd_str)
