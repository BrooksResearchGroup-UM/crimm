import os
import subprocess
import warnings
from copy import copy, deepcopy
from itertools import permutations
from typing import List, Tuple

import numpy as np
from Bio.Data.PDBData import protein_letters_1to3, protein_letters_3to1_extended
from Bio.Seq import Seq

from crimm.Data.cgenff_mass_dict import CGENFF_MASS_TABLE
from crimm.IO.PRMParser import categorize_lines, parse_line_dict
from crimm.IO.RTFParser import RTFParser
from crimm.Modeller import ResidueFixer
from crimm.Modeller.TopoFixer import fix_chain
from crimm.StructEntities.Atom import Atom
from crimm.StructEntities.Chain import Chain, PolymerChain
from crimm.StructEntities.Model import Model
from crimm.StructEntities.OrganizedModel import OrganizedModel
from crimm.StructEntities.Residue import Heterogen, Residue
from crimm.StructEntities.TopoDefinitions import PatchDefinition, ResidueDefinition
from crimm.StructEntities.TopoElements import Angle, Bond, Dihedral, Improper
from crimm.Utils.StructureUtils import get_altloc_entities

toppar_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../Data/toppar"))

# Core topology types - commonly used, typically loaded by default in pyCHARMM
CORE_TOPOLOGY_TYPES = [
    "protein",
    "nucleic",
    "lipid",
    "carb",
    "ethers",
    "cgenff",
    "water_ions",
]

# Extended topology types - less common, loaded on demand for specific use cases
# These correspond to CHARMM stream files that are not part of the default toppar
EXTENDED_TOPOLOGY_TYPES = [
    "synthetic_polymer",  # PEG/PEO polymers
    "moreions",  # Additional ions (PO4, HPO4, etc.)
    "prot_heme",  # Heme group for hemoproteins
    "prot_modify_res",  # Modified amino acids (phosphorylation, methylation, etc.)
    "na_rna_modified",  # Modified RNA nucleotides
    "carb_glycopeptide",  # Glycopeptide linkages
    "label_fluorophore",  # Fluorescent labels
    "label_spin",  # Spin labels for EPR
    "lipid_cholesterol",  # Cholesterol
    "lipid_sphingo",  # Sphingolipids
    "polymer_solvent",  # Polymer solvents
]

rtf_path_dict = {
    # Core topologies
    "protein": os.path.join(toppar_dir, "prot.rtf"),
    "nucleic": os.path.join(toppar_dir, "na.rtf"),
    "lipid": os.path.join(toppar_dir, "lipid.rtf"),
    "carb": os.path.join(toppar_dir, "carb.rtf"),
    "ethers": os.path.join(toppar_dir, "ethers.rtf"),
    "cgenff": os.path.join(toppar_dir, "cgenff.rtf"),
    "water_ions": os.path.join(toppar_dir, "water_ions.rtf"),
    # Extended topologies
    "synthetic_polymer": os.path.join(toppar_dir, "synthetic_polymer.rtf"),
    "moreions": os.path.join(toppar_dir, "moreions.rtf"),
    "prot_heme": os.path.join(toppar_dir, "prot_heme.rtf"),
    "prot_modify_res": os.path.join(toppar_dir, "prot_modify_res.rtf"),
    "na_rna_modified": os.path.join(toppar_dir, "na_rna_modified.rtf"),
    "carb_glycopeptide": os.path.join(toppar_dir, "carb_glycopeptide.rtf"),
    "label_fluorophore": os.path.join(toppar_dir, "label_fluorophore.rtf"),
    "label_spin": os.path.join(toppar_dir, "label_spin.rtf"),
    "lipid_cholesterol": os.path.join(toppar_dir, "lipid_cholesterol.rtf"),
    "lipid_sphingo": os.path.join(toppar_dir, "lipid_sphingo.rtf"),
    "polymer_solvent": os.path.join(toppar_dir, "polymer_solvent.rtf"),
}

prm_path_dict = {
    # Core topologies
    "protein": os.path.join(toppar_dir, "prot.prm"),
    "nucleic": os.path.join(toppar_dir, "na.prm"),
    "lipid": os.path.join(toppar_dir, "lipid.prm"),
    "carb": os.path.join(toppar_dir, "carb.prm"),
    "ethers": os.path.join(toppar_dir, "ethers.prm"),
    "cgenff": os.path.join(toppar_dir, "cgenff.prm"),
    "water_ions": os.path.join(toppar_dir, "water_ions.prm"),
    # Extended topologies
    "synthetic_polymer": os.path.join(toppar_dir, "synthetic_polymer.prm"),
    "moreions": os.path.join(toppar_dir, "moreions.prm"),
    "prot_heme": os.path.join(toppar_dir, "prot_heme.prm"),
    "prot_modify_res": os.path.join(toppar_dir, "prot_modify_res.prm"),
    "na_rna_modified": os.path.join(toppar_dir, "na_rna_modified.prm"),
    "carb_glycopeptide": os.path.join(toppar_dir, "carb_glycopeptide.prm"),
    "label_fluorophore": os.path.join(toppar_dir, "label_fluorophore.prm"),
    "label_spin": os.path.join(toppar_dir, "label_spin.prm"),
    "lipid_cholesterol": os.path.join(toppar_dir, "lipid_cholesterol.prm"),
    "lipid_sphingo": os.path.join(toppar_dir, "lipid_sphingo.prm"),
    "polymer_solvent": os.path.join(toppar_dir, "polymer_solvent.prm"),
}

chain_type_def_lookup = {
    "Polypeptide(L)": "protein",
    "Polyribonucleotide": "nucleic",
    "Polydeoxyribonucleotide": "nucleic",
    "Polynucleotide": "nucleic",
    "Solvent": "water_ions",
    "Ion": "water_ions",
    "Polymer": "synthetic_polymer",
    "CoSolvent": "synthetic_polymer",
}

# The N-terminal patch PRO and GLY need in place of the one requested, following
# the CHARMM36m RTF: PRO has no HN, so it takes its own patches; GLY has HA1 and
# HA2 instead of HA, so it takes its own charged and neutral termini and the
# acetyl caps as they are (#183).
protein_n_term_patch_correction = {
    "PRO": {"NTER": "PROP", "ACE": "ACP", "ACED": "ACPD"},
    "GLY": {"NTER": "GLYP", "NNEU": "NGNE"},
}
_DNA_PDB_RESNAME_MAP = {"DA": "ADE", "DC": "CYT", "DG": "GUA", "DT": "THY"}


def _find_atom_in_residue(residue: Residue, atom_name: str) -> Atom:
    if atom_name.startswith("+") or atom_name.startswith("-"):
        return None
    if atom_name in residue:
        return residue[atom_name]
    if atom_name.startswith("H"):
        return residue.missing_hydrogens.get(atom_name)
    return residue.missing_atoms.get(atom_name)


def _find_atom_from_neighbor(cur_residue: Residue, atom_name: str) -> Atom:
    """Get atom from neighbor residue. (Private function)"""
    resseq = cur_residue.id[1]
    chain = cur_residue.parent
    if atom_name.startswith("-") and resseq - 1 in chain:
        atom_name = atom_name[1:]
        neighbor_residue = chain[resseq - 1]
        return _find_atom_in_residue(neighbor_residue, atom_name)
    elif atom_name.startswith("+") and resseq + 1 in chain:
        atom_name = atom_name[1:]
        neighbor_residue = chain[resseq + 1]
        return _find_atom_in_residue(neighbor_residue, atom_name)
    return None


def get_bonds_within_residue(residue: Residue) -> List[Bond]:
    """Return a list of bonds within the residue (peptide bonds linking neighbor
    residues are excluded). Raise ValueError if the topology definition is
    not loaded."""
    if residue.topo_definition is None:
        raise ValueError("Topology definition is not loaded for this residue!")
    bonds = []
    bond_dict = residue.topo_definition.bonds
    for bond_type, bond_list in bond_dict.items():
        for atom_name1, atom_name2 in bond_list:
            atom1 = _find_atom_in_residue(residue, atom_name1)
            atom2 = _find_atom_in_residue(residue, atom_name2)
            if atom1 is None or atom2 is None:
                # one of the atoms has to be in the neighbor residue
                continue
            bonds.append(Bond(atom1, atom2, bond_type))
    return bonds


def atom_add_neighbors(atom1: Atom, atom2: Atom):
    """Add atom2 to atom1's neighbors and vice versa"""
    atom1.neighbors.add(atom2)
    atom2.neighbors.add(atom1)


def residue_trace_atom_neigbors(residue: Residue) -> List[Bond]:
    """Trace all bonds within the residue and add the atoms to each other's
    neighbors list. Return a list of bonds within the residue."""
    bonds = get_bonds_within_residue(residue)
    for bond in bonds:
        a1, a2 = bond
        atom_add_neighbors(a1, a2)
    return bonds


def clear_atom_neighbors(entity):
    """Clear all neighbors of atoms in an entity"""
    if isinstance(entity, Atom):
        entity.neighbors = set()
        return
    elif not hasattr(entity, "get_atoms"):
        raise ValueError(
            "Entity does not have get_atoms method, cannot clear neighbors."
        )
    for atom in entity.get_atoms():
        atom.neighbors = set()


# N-terminal patch PRO and GLY take in place of the one requested, from the
# CHARMM36m RTF (the same table #198 puts in protein_n_term_patch_correction)
_N_TERM_CORRECTION_BY_PATCH = {
    "PRO": {"NTER": "PROP", "ACE": "ACP", "ACED": "ACPD"},
    "GLY": {"NTER": "GLYP", "NNEU": "NGNE"},
}


def _corrected_n_term_patch(resname, first):
    """The N-terminal patch for a segment starting with ``resname`` when ``first``
    is requested. No patch requested stays no patch."""
    if first is None:
        return None
    table = protein_n_term_patch_correction.get(resname)
    if isinstance(table, dict):
        return table.get(first, first)
    return _N_TERM_CORRECTION_BY_PATCH.get(resname, {}).get(first, first)


# First letter of a segid: the kind of chain, so a CHARMM user can tell the
# segments apart in the console output. Any other heterogen chain (ligand,
# co-solvent, glycan, ...) is L.
_SEGID_PREFIX = {
    "Polypeptide(L)": "P",
    "Polyribonucleotide": "N",
    "Polydeoxyribonucleotide": "N",
    "Solvent": "S",
    "Ion": "I",
}
_MAX_SEGID_LENGTH = 4  # CHARMM's standard PSF/CRD and PDB formats


def chain_segid(chain, segment_number=1) -> str:
    """Return the segid of segment ``segment_number`` of a chain: a letter for
    the chain type (P protein, N nucleic acid, L ligand, S solvent, I ion), the
    chain id, and the segment number, e.g. PA1, PA2, SB1. Chains that
    ``Solvator`` adds (``source == "generated"``) take no type letter: WA1, IA1.

    Raises ValueError for a chain id that ends in a digit (``A1`` segment 1 would
    be read as ``A`` segment 11) or a segid longer than 4 characters.
    """
    chain_id = str(chain.id)
    if getattr(chain, "source", None) == "generated":
        prefix = ""
    else:
        prefix = _SEGID_PREFIX.get(getattr(chain, "chain_type", None), "L")
    if chain_id[-1:].isdigit():
        raise ValueError(
            f"Chain id {chain_id!r} ends in a digit, so its segids would be "
            "ambiguous (A1 segment 1 and A segment 11 are both ...A11). Rename "
            "the chain, e.g. with crimm.Utils.StructureUtils.rename_chains_by_order."
        )
    segid = f"{prefix}{chain_id}{segment_number}"
    if len(segid) > _MAX_SEGID_LENGTH:
        raise ValueError(
            f"Segid {segid!r} for chain {chain_id!r} is longer than "
            f"{_MAX_SEGID_LENGTH} characters, which CHARMM's standard formats "
            "cannot hold. Use a shorter chain id (e.g. "
            "crimm.Utils.StructureUtils.rename_chains_by_order)."
        )
    return segid


def topology_segments(chain) -> List[List[Residue]]:
    """Return the chain's residues grouped by topology segment, in order.

    A chain whose topology was generated with ``allow_segments=True`` and that
    has missing residues is ``segmented``: each unbroken stretch is a segment
    whose residues share one ``segid``, and no bond links two segments. Any
    other chain is one segment.
    """
    residues = list(chain.residues)
    if not getattr(chain, "segmented", False):
        return [residues]
    segments = []
    for residue in residues:
        if segments and segments[-1][-1].segid == residue.segid:
            segments[-1].append(residue)
        else:
            segments.append([residue])
    return segments


def assign_chain_segids(chain) -> None:
    """Give the chain's residues their segid once its topology is generated:
    one segment per chain, named by :func:`chain_segid` (PA1, SB1, LC1, ...).
    A chain generated as several segments (``allow_segments=True``) already has
    one segid per segment and is left alone."""
    if getattr(chain, "segmented", False):
        return
    segid = chain_segid(chain, 1)
    for residue in chain:
        residue.segid = segid


def chain_trace_atom_neighbors(
    chain: PolymerChain, inter_res_bonding_atoms: Tuple[str], bond_type="single"
) -> List[Bond]:
    """Trace all bonds within the chain and add the atoms to each other's
    neighbors list. Return a list of bonds within the chain. Consecutive
    residues of different segments of a segmented chain are not bonded."""
    end_atom, start_atom = inter_res_bonding_atoms
    # e.g. this would be C-N for peptide,
    # thus end_atom is C and start_atom is N
    chain.sort_residues()
    # Clearing neighbors is needed for patching and regenerating topology
    clear_atom_neighbors(chain)
    segmented = getattr(chain, "segmented", False)
    all_bonds = []
    for i, cur_res in enumerate(chain.residues[:-1]):
        next_res = chain.residues[i + 1]
        bonds = residue_trace_atom_neigbors(cur_res)
        all_bonds.extend(bonds)
        if segmented and cur_res.segid != next_res.segid:
            # missing residues between two segments: no bond
            continue
        # add inter-residue neigbors from peptide/nucleotide bond

        a1 = _find_atom_in_residue(cur_res, end_atom)
        a2 = _find_atom_in_residue(next_res, start_atom)
        atom_add_neighbors(a1, a2)
        inter_res_bond = Bond(a1, a2, bond_type)
        all_bonds.append(inter_res_bond)

    last_res = chain.residues[-1]
    bonds = residue_trace_atom_neigbors(last_res)
    all_bonds.extend(bonds)
    return all_bonds


def _add_dihedral(cur_atom, nei_atom, second_nei_atom, dihedral_set):
    """Add dihedral angle to the dihedral set. (Private function)"""
    for third_nei_atom in second_nei_atom.neighbors:
        if third_nei_atom == nei_atom:
            continue
        dihe = Dihedral(cur_atom, nei_atom, second_nei_atom, third_nei_atom)
        dihedral_set.add(dihe)


def _add_angle_and_dihedral(cur_atom, nei_atom, angle_set, dihedral_set):
    """Add angle and dihedral angle to the angle and dihedral sets. (Private function)"""
    for second_nei_atom in nei_atom.neighbors:
        if second_nei_atom == cur_atom:
            continue
        angle = Angle(cur_atom, nei_atom, second_nei_atom)
        angle_set.add(angle)
        _add_dihedral(cur_atom, nei_atom, second_nei_atom, dihedral_set)


def traverse_graph(cur_atom, angle_set, dihedral_set, visited_set):
    """Traverse the graph of atoms and add all angles and dihedral angles to the
    angle and dihedral sets."""
    visited_set.add(cur_atom)

    for nei_atom in cur_atom.neighbors:
        _add_angle_and_dihedral(cur_atom, nei_atom, angle_set, dihedral_set)
        if nei_atom in visited_set:
            continue
        traverse_graph(nei_atom, angle_set, dihedral_set, visited_set)


def _atom_order(residues) -> Tuple[dict, list]:
    """Number the atoms of the residues in the order the PSF writer numbers them:
    residue by residue, topology groups first, then any other atom.

    Return a dict from ``id(atom)`` to position, and the atoms by position. Keyed by
    ``id`` because hashing an atom builds its full id, which is slow.
    (Private function)
    """
    order, atoms = {}, []
    for residue in residues:
        for group in getattr(residue, "atom_groups", None) or ():
            for atom in group:
                if id(atom) not in order:
                    order[id(atom)] = len(atoms)
                    atoms.append(atom)
        for atom in residue.get_atoms():
            if id(atom) not in order:
                order[id(atom)] = len(atoms)
                atoms.append(atom)
    return order, atoms


def _find_angles_and_dihedrals(seed_atom, residues) -> Tuple[list, list, list]:
    """Find the angles and dihedrals of the bonded graph that contains ``seed_atom``.

    Return ``(angles, dihedrals, atoms)``, all in a defined order: atoms are
    numbered as the PSF writer numbers them (see ``_atom_order``), every term starts
    from its end atom with the lower number (``a-b-c`` and ``c-b-a`` are one CHARMM
    term, as are ``a-b-c-d`` and ``d-c-b-a``), and the terms are sorted by their
    atom numbers. ``traverse_graph`` collects the same terms in sets, whose order
    depends on atom hashes and so changes from run to run (#120).
    """
    order, atoms = _atom_order(residues)

    def position(atom):
        # An atom outside the residues gets the next number when first reached.
        key = id(atom)
        if key not in order:
            order[key] = len(atoms)
            atoms.append(atom)
        return order[key]

    angle_keys, dihedral_keys = set(), set()
    visited = {position(seed_atom)}
    stack = [seed_atom]
    while stack:
        atom_a = stack.pop()
        pos_a = position(atom_a)
        for atom_b in atom_a.neighbors:
            pos_b = position(atom_b)
            for atom_c in atom_b.neighbors:
                if atom_c is atom_a:
                    continue
                pos_c = position(atom_c)
                angle_keys.add(min((pos_a, pos_b, pos_c), (pos_c, pos_b, pos_a)))
                for atom_d in atom_c.neighbors:
                    if atom_d is atom_b:
                        continue
                    dihe = (pos_a, pos_b, pos_c, position(atom_d))
                    dihedral_keys.add(min(dihe, dihe[::-1]))
            if pos_b not in visited:
                visited.add(pos_b)
                stack.append(atom_b)

    angles = [Angle(*(atoms[i] for i in key)) for key in sorted(angle_keys)]
    dihedrals = [Dihedral(*(atoms[i] for i in key)) for key in sorted(dihedral_keys)]
    visited_atoms = [atoms[i] for i in sorted(visited)]
    return angles, dihedrals, visited_atoms


def _get_improper_from_atom_names(residue: Residue, atom_names: Tuple[str]) -> Improper:
    """Get improper from atom names. (Private function)"""
    atoms = []
    for atom_name in atom_names:
        if atom_name.startswith("-") or atom_name.startswith("+"):
            atom = _find_atom_from_neighbor(residue, atom_name)
        else:
            atom = _find_atom_in_residue(residue, atom_name)
        if atom is None:
            return None
        atoms.append(atom)
    a1, a2, a3, a4 = atoms
    for atom in (a2, a3, a4):
        if atom not in a1.neighbors:
            raise ValueError(
                "Improper angle definition is incorrect: "
                f"Atom {atom} is not neighbor of atom {a1}!"
            )
    return Improper(a1, a2, a3, a4)


def _is_terminal_or_orphan_residue(residue: Residue) -> bool:
    """Check if the residue is a terminal residue or does not belong to a chain.
    (Private function)"""
    chain: PolymerChain = residue.parent
    if chain is None:
        # orphan residue
        return True
    return residue in (chain.residues[0], chain.residues[-1])


def residue_get_impropers(residue: Residue) -> List[Improper]:
    """Return a list of improper angles within the residue. Raise ValueError if the
    topology definition is not loaded."""
    if residue.topo_definition is None:
        raise ValueError("Topology definition is not loaded for this residue!")
    impropers = []
    for impr_atom_names in residue.topo_definition.impropers:
        improper = _get_improper_from_atom_names(residue, impr_atom_names)
        if improper is None:
            if not _is_terminal_or_orphan_residue(residue):
                warnings.warn(
                    f"Cannot find improper {impr_atom_names} in residue {residue}"
                )
            continue
        impropers.append(improper)
    return impropers


def get_impropers(chain: PolymerChain) -> List[Improper]:
    """Return a list of improper angles within the chain. Raise ValueError if the
    topology definition is not loaded."""
    impropers = []
    for res in chain.residues:
        impropers.extend(residue_get_impropers(res))
    return impropers


def _get_cmap_from_atom_names(res, cmap_atom_names):
    """Get cmap from atom names. (Private function)"""
    raise NotImplementedError


def get_cmap(chain: PolymerChain):
    """Return a list of CMap terms within the chain. Raise ValueError if the
    topology definition is not loaded."""
    cmaps = []
    for res in chain.residues:
        if res.topo_definition is None:
            raise ValueError("Topology definition is not loaded for this residue!")
        for cmap_atom_names in res.topo_definition.cmaps:
            cmap = _get_cmap_from_atom_names(res, cmap_atom_names)
            if cmap is None:
                if not _is_terminal_or_orphan_residue(res):
                    warnings.warn(
                        f"Cannot find cmap {cmap_atom_names} in residue {res}"
                    )
                continue
            cmaps.append(cmap)
    return cmaps


def _altloc_label(entity):
    """'A:SER12' for a residue, 'A:SER12:CB' for an atom."""
    if entity.level == "A":
        res = entity.parent
        return f"{_altloc_label(res)}:{entity.get_id()}"
    chain = entity.parent
    chain_id = chain.id if chain is not None else "?"
    return f"{chain_id}:{entity.resname}{entity.id[1]}{entity.id[2].strip()}"


def require_single_locations(entity):
    """Raise ValueError if ``entity`` still holds alternate locations.

    Topology needs one location per atom and one residue per position; the choice
    is the user's, made with ``crimm.Utils.StructureUtils.resolve_altlocs`` (#153).
    """
    found = get_altloc_entities(entity)
    if not found:
        return
    n_res = sum(1 for e in found if e.level == "R")
    n_atoms = len(found) - n_res
    examples = ", ".join(_altloc_label(e) for e in found[:5])
    more = ", ..." if len(found) > 5 else ""
    raise ValueError(
        f"{entity!r} has alternate locations: {n_atoms} atom(s) with several positions"
        f" and {n_res} position(s) with alternative residues ({examples}{more}). "
        "Topology needs one location per atom. Choose them first with "
        "crimm.Utils.StructureUtils.resolve_altlocs(entity, altloc='first'), "
        "or altloc='occupancy' or a label such as 'B'."
    )


def execute_cgenff(cgenff_path, input_mol2_block):
    """Excute cgenff to generate topology and parameter files for a given molecule.
    Takes mol2 block as input and return the output as string."""
    completed = subprocess.run(
        # -a is needed for CGenFF to generate the full topology and parameter files
        # instead of just the missing parameters
        [cgenff_path, "-a"],
        input=input_mol2_block,
        encoding="ascii",
        capture_output=True,
        check=False,
    )

    if completed.returncode != 0:
        raise ValueError(f"CGENFF Error:\n{completed.stderr}\n{completed.stdout}")

    return completed.stdout


class BaseTopology:
    topo_types = [
        "bonds",
        "angles",
        "dihedrals",
        "impropers",  # 'cmap'
    ]

    def __init__(self):
        self.bonds = None
        self.angles = None
        self.dihedrals = None
        self.impropers = None
        self.atom_lookup = None
        self.missing_param_dict = None
        self.containing_entity = None
        self._visited_atoms = None
        self.containing_entity = None

    def __iter__(self):
        for topo_type_name in self.topo_types:
            yield topo_type_name, getattr(self, topo_type_name)

    def __repr__(self) -> str:
        if self.containing_entity is None:
            return "<EmptyTopology>"
        s = f"<Topology of {self.containing_entity} with "
        for attr, value in self:
            if value is None:
                n = 0
            else:
                n = len(value)
            s += f"{attr}={n}, "
        s = s[:-2] + ">"
        return s

    def delete_atom_related_elements(self, atom: Atom):
        """Delete all topology elements related to the atom"""
        for _topo_type_name, topo_list in self:
            if topo_list is None:
                continue
            remove_list = []
            for topo in topo_list:
                if atom in topo:
                    remove_list.append(topo)
            for topo in remove_list:
                topo_list.remove(topo)

    def update(self):
        """Update the topology elements"""
        self.find_topo_elements(self.containing_entity)
        self.create_atom_lookup_table()

    def create_atom_lookup_table(self) -> dict:
        """Create a lookup table for all topology elements for a given atom in the chain"""
        atom_lookup = {
            atom: {"bonds": [], "angles": [], "dihedrals": [], "impropers": []}
            for atom in self._visited_atoms
        }

        for bond in self.bonds:
            for atom in bond:
                atom_lookup[atom]["bonds"].append(bond)

        for angle in self.angles:
            for atom in angle:
                atom_lookup[atom]["angles"].append(angle)

        for dihedral in self.dihedrals:
            for atom in dihedral:
                atom_lookup[atom]["dihedrals"].append(dihedral)

        for improper in self.impropers:
            for atom in improper:
                atom_lookup[atom]["impropers"].append(improper)

        self.atom_lookup = atom_lookup

    def find_topo_elements(self, entity):
        """Find all topology elements in the entity"""
        raise NotImplementedError


class DisulfideTopology:
    """A class object that stores disulfide bonds for a model."""

    topo_types = ["bonds", "angles", "dihedrals"]

    def __init__(self, model):
        """Find all disulfide bonds from the model"""
        if not isinstance(model, Model):
            raise ValueError(
                f"Model is not an instance of Model! {type(model)} is provided."
            )
        self.bonds = []
        self.angles = []
        self.dihedrals = []
        self.containing_entity = model
        self._create_disulfide(model)

    def __iter__(self):
        for topo_type_name in self.topo_types:
            yield topo_type_name, getattr(self, topo_type_name)

    def __repr__(self) -> str:
        repr_str = "<DisulfideTopology with "
        for attr in self.topo_types:
            value = getattr(self, attr)
            if value is None:
                n = 0
            else:
                n = len(value)
            repr_str += f"{attr}={n}, "
        repr_str = repr_str[:-2] + ">"
        return repr_str

    def _disu_patch_applied(self, res) -> bool:
        """Check if disulfide patch has already been applied"""
        if res.topo_definition is None:
            return False
        topo_def = res.topo_definition
        return getattr(topo_def, "disulfide", False) or (
            getattr(topo_def, "patch_with", None) == "DISU"
        )

    def _generate_disulide_bond_angles(self, SG1, SG2):
        """Generate angles for the disulfide bond"""
        res1 = SG1.parent
        res2 = SG2.parent
        bond = Bond(SG1, SG2, "single")
        angle1 = Angle(res1["CB"], SG1, SG2)
        angle2 = Angle(res2["CB"], SG2, SG1)
        return bond, angle1, angle2

    def _generate_disulide_dihedrals(self, SG1, SG2):
        """Generate the dihedrals across the disulfide bond, as CHARMM's
        AUTOgenerate DIHEdrals does after the DISU patch: X-CB-SG-SG' for every
        atom X bonded to each CB (CA, HB1, HB2), and CB-SG-SG'-CB'. The N- and
        C-CA-CB-SG dihedrals lie within one cysteine and are already in the
        chain's topology (#112)."""
        dihedrals = []
        for SG, other_SG in ((SG1, SG2), (SG2, SG1)):
            res = SG.parent
            for name in ("CA", "HB1", "HB2"):
                if name in res:
                    dihedrals.append(Dihedral(res[name], res["CB"], SG, other_SG))
        dihedrals.append(Dihedral(SG1.parent["CB"], SG1, SG2, SG2.parent["CB"]))
        return dihedrals

    def _remove_CYS_HG1(self, res):
        """Remove HG1 and associated records from the residue"""
        if "HG1" not in res:
            return
        HG1 = res["HG1"]
        chain = res.parent
        if chain.topology is not None:
            chain.topology.delete_atom_related_elements(HG1)
        res.detach_child("HG1")
        for atom_group in res.atom_groups:
            if HG1 in atom_group:
                atom_group.remove(HG1)
        warnings.warn(f"Removing HG1 from residue {res} for disulfide bond formation.")

    def _create_disulfide(self, model: Model):
        if "disulf" not in model.connect_atoms:
            return
        patcher = ResiduePatcher()
        for SG1, SG2 in model.connect_atoms["disulf"]:
            res1 = SG1.parent
            res2 = SG2.parent
            chain1 = res1.parent
            chain2 = res2.parent
            if chain1.topology is None or chain2.topology is None:
                warnings.warn(
                    f"Disulfide bond found between {res1} and {res2}! "
                    "But topology not generated for the chains."
                )
                continue

            # Check if disulfide patch has already been applied
            # (e.g., if ModelTopology was already created earlier)
            # DISU goes on top of each cysteine's own definition, which may
            # carry a terminal patch, as CHARMM's PATCH DISU does (#208)
            for res in (res1, res2):
                self._remove_CYS_HG1(res)
                if self._disu_patch_applied(res):
                    continue
                ## TODO(#87): apply DISU from its RTF patch definition
                cys_def = patcher.patch_disulfide_residue(res.topo_definition)
                res.topo_definition = cys_def
                res["SG"].topo_definition = cys_def["SG"]
                res["CB"].topo_definition = cys_def["CB"]

            chain1.topology.update()
            chain2.topology.update()
            bond, angle1, angle2 = self._generate_disulide_bond_angles(SG1, SG2)
            self.bonds.append(bond)
            self.angles.append(angle1)
            self.angles.append(angle2)
            self.dihedrals.extend(self._generate_disulide_dihedrals(SG1, SG2))


class ModelTopology:
    """A class object that stores topology elements (bond, angles, dihe, etc)
    for a model."""

    topo_types = ["bonds", "angles", "dihedrals", "impropers", "cmap"]

    def __init__(self, model):
        """Find all topology elements from the model"""
        self.containing_entity = model
        self.disulfide_topology = None
        if isinstance(model, Model):
            self.disulfide_topology = DisulfideTopology(model)
            # raise ValueError(
            #     'Entity provided is not an instance of Model!'
            #     f' {type(model)} is provided.'
            # )

    def __iter__(self):
        for topo_type_name in self.topo_types:
            yield topo_type_name, getattr(self, topo_type_name)

    def _gather_topo(self, element_name):
        elements = []
        for chain in self.containing_entity:
            if chain.topology is None:
                warnings.warn(f"Topology not generated for chain {chain}!")
                continue
            if hasattr(chain.topology, element_name):
                chain_elements = getattr(chain.topology, element_name)
                if chain_elements is not None:
                    elements.extend(chain_elements)

        if self.disulfide_topology is not None:
            disu_elements = getattr(self.disulfide_topology, element_name, None)
            if disu_elements is not None:
                elements.extend(disu_elements)
        return elements

    @property
    def bonds(self):
        return self._gather_topo("bonds")

    @property
    def angles(self):
        return self._gather_topo("angles")

    @property
    def dihedrals(self):
        return self._gather_topo("dihedrals")

    @property
    def impropers(self):
        return self._gather_topo("impropers")

    @property
    def cmap(self):
        return self._gather_topo("cmap")

    # @property
    # def nonbonded(self):
    #     return self._gather_topo('nonbonded')

    def __repr__(self):
        repr_str = ""
        if self.containing_entity is None:
            return "<EmptyTopology>"
        s = f"<Topology of {self.containing_entity} with "
        for attr, value in self:
            if value is None:
                n = 0
            else:
                n = len(value)
            s += f"{attr}={n}, "
        if self.disulfide_topology is not None:
            s += "including " + repr(self.disulfide_topology)[1:-1] + ", "
        s = s[:-2] + ">"
        repr_str += s + "\nTopology by Chains:\n"

        for chain in self.containing_entity:
            if chain.topology is None:
                repr_str += f"<Topology of {chain} not generated!>\n"
            else:
                repr_str += repr(chain.topology) + "\n"
        return repr_str


class HeterogenTopology(BaseTopology):
    """A class object that stores topology elements (bond, angles, dihe, etc)
    for a heterogen residue, e.g. ligand, water, ions, etc."""

    def __init__(self):
        super().__init__()

    def load_chain(self, heterogen_chain):
        """Find all topology elements from the heterogen chain"""
        self.containing_entity = heterogen_chain
        self.find_topo_elements(heterogen_chain)
        self.create_atom_lookup_table()
        return self

    def find_topo_elements(self, heterogen_chain: Chain):
        """Find all topology elements in the chain"""
        self.bonds = []
        self.angles = []
        self.dihedrals = []
        self.impropers = []
        self._visited_atoms = []
        for residue in heterogen_chain:
            cur_bonds = residue_trace_atom_neigbors(residue)
            if len(cur_bonds) == 0:
                continue
            self.bonds.extend(cur_bonds)
            seed_atom = self._find_seeding_atom(residue)
            angles, dihedrals, visited_atoms = _find_angles_and_dihedrals(
                seed_atom, (residue,)
            )
            self._visited_atoms.extend(visited_atoms)
            self.angles.extend(angles)
            self.dihedrals.extend(dihedrals)
            self.impropers.extend(residue_get_impropers(residue))

    def _find_seeding_atom(self, residue):
        """Find the first atom to start the search"""
        for atom in residue.get_atoms():
            if len(atom.neighbors) > 0:
                return atom
        raise ValueError(
            f"No seeding atom found in residue {residue}!"
            "This is possibly due to the heterogen residue "
            "not being defined in the topology file."
        )


class ChainTopology(BaseTopology):
    """A class object that stores topology elements (bond, angles, dihe, etc)
    of bio-polymer chains, e.g. Protein, RNA, DNA."""

    topo_types = ["bonds", "angles", "dihedrals", "impropers", "cmap"]

    def __init__(self):
        super().__init__()
        self.cmap = None

    def load_chain(self, chain):
        """Find all topology elements from the chain"""
        self.containing_entity = chain
        self.find_topo_elements(chain)
        self.create_atom_lookup_table()
        return self

    def _find_seeding_atom(self):
        """Find the first atom to start the search"""
        for atom in self.containing_entity.get_atoms():
            if len(atom.neighbors) > 0:
                return atom

    ## TODO(#87): get Cmap from the topology rtf file
    def find_topo_elements(self, chain: Chain):
        """Find all topology elements in the chain"""
        if chain.undefined_res:
            raise ValueError(
                "Cannot find topology elements for a chain with undefined residues! "
                f"Undefined residues: {chain.undefined_res}. This is possibly due "
                "to heterogen residues. Use TopologyGenerator.generate() "
                "with coerce=True to coerce the heterogen name into canoncal residue "
                "if necessary."
            )

        segmented = getattr(chain, "segmented", False)
        if not segmented and not chain.is_continuous():
            raise ValueError(
                "Cannot generate topology elements for a chain with "
                f"discontinuous backbone! Missing residues: {chain.gaps}. Use "
                "loop modeling tool to construct the missing residues first, "
                "or, for a protein chain, pass allow_segments=True to "
                "TopologyGenerator.generate (or generate_model) to generate each "
                "unbroken stretch as its own segment, with terminal patches at "
                "its ends."
            )

        if chain.chain_type == "Polypeptide(L)":
            inter_res_bond = ("C", "N")  # peptide bond
        elif chain.chain_type in ("Polyribonucleotide", "Polydeoxyribonucleotide"):
            inter_res_bond = ("O3'", "P")  # phosphodiester bond
        else:
            raise NotImplementedError("Chain type not supported!")

        self.bonds = chain_trace_atom_neighbors(chain, inter_res_bond)
        self.angles, self.dihedrals, self._visited_atoms = [], [], []
        # A segmented chain is several bonded graphs: walk each one
        for segment in topology_segments(chain):
            seed_atom = next(
                (a for res in segment for a in res.get_atoms() if a.neighbors), None
            )
            if seed_atom is None:
                continue
            angles, dihedrals, visited = _find_angles_and_dihedrals(seed_atom, segment)
            self.angles.extend(angles)
            self.dihedrals.extend(dihedrals)
            self._visited_atoms.extend(visited)
        self.impropers = get_impropers(chain)


class ParameterLoader:
    ic_position_dict = {
        "R(I-J)": (0, 1),
        "T(I-J-K)": (0, 1, 2),
        "T(J-K-L)": (1, 2, 3),
        "R(K-L)": (2, 3),
        "T(I-K-J)": (0, 2, 1),
        "R(I-K)": (0, 2),
    }
    """A dictionary that stores parameters for CHARMM force field."""

    def __init__(self, entity_type=None):
        self.param_dict = {}
        self._raw_data_strings = []
        if entity_type is not None:
            self.load_type(entity_type=entity_type)

    def load_type(self, entity_type: str):
        """Load parameters from a CHARMM prm file."""
        entity_type = entity_type.lower()
        if entity_type not in prm_path_dict:
            raise ValueError(f"No parameter file for {entity_type}")
        filename = prm_path_dict[entity_type]
        with open(filename, encoding="utf-8") as f:
            self._raw_data_strings = f.read().splitlines()
            param_line_dict = categorize_lines(self._raw_data_strings)
        self.param_dict.update(parse_line_dict(param_line_dict))

    def __repr__(self):
        n_bonds = len(self.param_dict["bonds"])
        n_angles = len(self.param_dict["angles"])
        n_urey_bradley = len(self.param_dict["urey_bradley"])
        n_dihedrals = len(self.param_dict["dihedrals"])
        n_impropers = len(self.param_dict["improper"])
        n_cmaps = len(self.param_dict["cmap"])
        n_nonbonds = len(self.param_dict["nonbonded"])
        n_nonbond14s = len(self.param_dict["nonbonded14"])
        n_nbfixes = len(self.param_dict["nbfix"])
        return (
            f"<ParameterDict Bond: {n_bonds}, Angle: {n_angles}, "
            f"Urey Bradley: {n_urey_bradley}, Dihedral: {n_dihedrals}, "
            f"Improper: {n_impropers}, CMAP: {n_cmaps}, "
            f"Nonbond: {n_nonbonds}, Nonbond14: {n_nonbond14s}, "
            f"NBfix: {n_nbfixes}>"
        )

    def __str__(self):
        return self.__repr__()

    def __getitem__(self, key):
        return self.param_dict[key]

    def _get_param(self, param_dict: dict, key):
        return param_dict.get(key) or param_dict.get(tuple(reversed(key)))

    def _get_from_choices(self, param_dict: dict, matching_orders: tuple):
        for choice in matching_orders:
            if value := self._get_param(param_dict, choice):
                return value

    def get_bond(self, key):
        """Get bond parameters for a given bond instance."""
        bond_dict = self.param_dict["bonds"]
        return self._get_param(bond_dict, key)

    def get_angle(self, key):
        """Get angle parameters for a given angle instance."""
        angle_dict = self.param_dict["angles"]
        return self._get_param(angle_dict, key)

    def get_dihedral(self, key):
        """Get dihedral parameters for a given dihedral instance."""
        A, B, C, D = key
        matching_orders = (
            (A, B, C, D),
            ("X", B, C, "X"),
        )
        dihedral_dict = self.param_dict["dihedrals"]
        return self._get_from_choices(dihedral_dict, matching_orders)

    def get_improper(self, key):
        """Get improper parameters for a given improper instance."""
        A, B, C, D = key
        matching_orders = (
            (A, B, C, D),
            (A, "X", "X", D),
            ("X", B, C, D),
            ("X", B, C, "X"),
            ("X", "X", C, D),
        )
        improper_dict = self.param_dict["improper"]
        return self._get_from_choices(improper_dict, matching_orders)

    def get_nonbonded(self, key):
        """Get nonbonded parameters for a given atom type."""
        nonbonded_param = self.param_dict["nonbonded"][key]
        return nonbonded_param

    def get_from_topo_element(self, topo_element):
        """Get the parameter for a given topology element"""
        if isinstance(topo_element, Bond):
            return self.get_bond(topo_element.atom_types)
        elif isinstance(topo_element, Angle):
            return self.get_angle(topo_element.atom_types)
        elif isinstance(topo_element, Dihedral):
            return self.get_dihedral(topo_element.atom_types)
        elif isinstance(topo_element, Improper):
            return self.get_improper(topo_element.atom_types)
        else:
            raise ValueError("Invalid topology element type")

    def _apply_to_element_list(self, topo_type, topo_element_list):
        """Apply the parameter for a list of topology element"""
        if topo_type == "bonds":
            param_get_func = self.get_bond
        elif topo_type == "angles":
            param_get_func = self.get_angle
        elif topo_type == "dihedrals":
            param_get_func = self.get_dihedral
        elif topo_type == "impropers":
            param_get_func = self.get_improper
        else:
            raise ValueError("Invalid topology element type")
        no_param_list = []
        for topo_element in topo_element_list:
            param = param_get_func(topo_element.atom_types)
            if param is None:
                no_param_list.append(topo_element)
            else:
                topo_element.param = param
        return no_param_list

    def apply(self, topo_element_container: ChainTopology):
        """Apply the parameter for a list of topology element"""
        if not isinstance(topo_element_container, (ChainTopology, HeterogenTopology)):
            raise TypeError(
                "Invalid argument type provided! Topology"
                f" is expected. {type(topo_element_container)} is provided."
            )
        missing_param_dict = {}

        for topo_type, topo_element_list in topo_element_container:
            if topo_element_list is None:
                warnings.warn(
                    f"No {topo_type} found in "
                    f"{topo_element_container.containing_entity}."
                )
                continue
            no_param_list = self._apply_to_element_list(topo_type, topo_element_list)
            if no_param_list:
                warnings.warn(
                    f"{len(no_param_list)} {topo_type} failed to find parameters."
                )
                missing_param_dict[topo_type] = no_param_list
        topo_element_container.missing_param_dict = missing_param_dict

    @staticmethod
    def _find_atom_type(atom_name_list, residue_definition):
        """Find the atom type for a given atom name list."""
        atom_type_list = []
        for atom in atom_name_list:
            if atom in residue_definition:
                atom_type = residue_definition[atom].atom_type
            elif atom in residue_definition.removed_atom_dict:
                atom_type = residue_definition.removed_atom_dict[atom].atom_type
            elif atom == "BLNK":
                ## TODO(#77): use logging to log this
                return None  # ic containing BLNK atom should be ignored
            else:
                raise ValueError(
                    f"Atom {atom} not found in residue definition: {residue_definition}"
                )
            atom_type_list.append(atom_type)
        return atom_type_list

    def res_def_fill_ic(self, residue_definition, preserve):
        """Fill in the missing parameters for the internal coordinates table
        of a residue definition."""
        for atom_key, ic_table in residue_definition.ic.items():
            atom_key = [atom.lstrip("+").lstrip("-") for atom in atom_key]
            atom_types = self._find_atom_type(atom_key, residue_definition)
            if atom_types is None:
                # ic containing BLNK atom should be ignored
                continue
            for ic_type in ic_table:
                if ic_type == "Phi" or ic_type == "improper":
                    continue
                if (ic_table[ic_type] is not None) and preserve:
                    continue
                ids = self.ic_position_dict[ic_type]
                cur_ic_atom_types = tuple(atom_types[i] for i in ids)
                ic_param = self._find_ic_param(cur_ic_atom_types)
                if ic_param is not None:
                    ic_table[ic_type] = ic_param

    def _find_ic_param(self, key):
        if len(key) == 2:
            bond_param = self.get_bond(key)
            if bond_param is not None:
                return bond_param.b0
            return None
        else:
            angle_param = self.get_angle(key)
            if angle_param is not None:
                return angle_param.theta0
            return None

    def fill_ic(self, topology_loader, preserve):
        """Fill in the missing parameters for the internal coordinates table
        of a topology."""
        for residue_definition in topology_loader.residues:
            self.res_def_fill_ic(residue_definition, preserve)
        # Also fill in the patched residue definitions
        for residue_definition in topology_loader.patched_defs.values():
            self.res_def_fill_ic(residue_definition, preserve)


class ResidueTopologySet:
    """Class for loading topology definition to the residue and find any missing atoms.
    Any HIS will be renamed as HSD for protein."""

    def __init__(self, entity_type=None, rtf_parser=None):
        self.rtf_version = None
        self.res_defs = {}
        self.residues = []
        self.patches = []
        self.patched_defs = {}
        self._raw_data_strings = []
        self.entity_type = entity_type.lower()

        if rtf_parser is not None:
            self.load_data_dict(rtf_parser.topo_dict, rtf_parser.rtf_version)
            return
        if self.entity_type not in rtf_path_dict:
            raise ValueError(f"Unknown entity type: {entity_type}")
        self.is_hetero = self.entity_type not in ("protein", "nucleic")

        rtf = RTFParser(file_path=rtf_path_dict[self.entity_type])
        self._raw_data_strings = rtf.lines
        self.load_data_dict(rtf.topo_dict, rtf.rtf_version)

    def load_data_dict(self, topo_data_dict: dict, rtf_version: str = None):
        """Load topology data from a dictionary. The dictionary should be parsed
        from a RTF file."""
        self.rtf_version = rtf_version
        for resname, res_topo_dict in topo_data_dict.items():
            # if resname in ResidueDefinition.na_3to1:
            #     # Map 3-letter residue name to 1-letter residue name for nucleic
            #     # acids, since biopython uses 1-letter residue name for them.
            #     resname = ResidueDefinition.na_3to1[resname]

            if res_topo_dict["is_patch"]:
                res_def = PatchDefinition(
                    self.rtf_version, resname, res_topo_dict, is_hetero=self.is_hetero
                )
                self.patches.append(res_def)
            else:
                res_def = ResidueDefinition(
                    self.rtf_version, resname, res_topo_dict, is_hetero=self.is_hetero
                )
                self.residues.append(res_def)

            self.res_defs[resname] = res_def

        if "HIS" not in self.res_defs and "HSD" in self.res_defs:
            # Map all histidines HIS to HSD
            self.res_defs["HIS"] = self.res_defs["HSD"]

    def __repr__(self):
        return (
            f"<TopologyDefinitions for {self.entity_type.upper()} Ver={self.rtf_version} "
            f"Contains {len(self.residues)} RESIDUE and "
            f"{len(self.patches)} PATCH definitions>"
        )

    def __getitem__(self, __key: "str"):
        if __key in ResidueDefinition.na_1to3:
            __key = ResidueDefinition.na_1to3[__key]
        return self.res_defs[__key]

    def __contains__(self, __key: "str"):
        if __key in ResidueDefinition.na_1to3:
            __key = ResidueDefinition.na_1to3[__key]
        return __key in self.res_defs

    def defines_residue(self, name: str) -> bool:
        """Whether ``name`` is a residue (not a patch) of this set. Residues and
        patches share one namespace (``in`` and ``[]``), and a residue named
        like a patch, e.g. ACE, must not get the patch as its definition (#214)."""
        return name in self and not isinstance(self[name], PatchDefinition)

    def __iter__(self):
        return iter(self.res_defs.values())


class CGENFFTopologySet:
    """Class for loading topology definition to the heterogen residues where
    the topology and parameters are generated by cgenff."""

    def __init__(self):
        self.rtf_version = "36.1"
        self.mass_dict = CGENFF_MASS_TABLE
        self.res_defs = {}
        self.residues = []
        self.patches = []
        self.patched_defs = {}
        self._raw_data_strings = []
        self.entity_type = "cgenff"

    def load_rtf_block(self, rtf_block: str):
        """Load topology data from a dictionary. The dictionary should be parsed
        from a RTF file."""
        rtf = RTFParser(rtf_block=rtf_block)
        self._raw_data_strings.extend(rtf.lines)
        if len(rtf.topo_dict) == 0:
            return False
        for resname, res_atom_dict in rtf.topo_dict.items():
            for info_dict in res_atom_dict["atoms"][0].values():
                atype = info_dict["atom_type"]
                info_dict["mass"], info_dict["desc"], info_dict["element"] = (
                    self.mass_dict[atype]
                )

            res_def = ResidueDefinition(
                rtf.rtf_version, resname, res_atom_dict, is_hetero=True
            )
            self.residues.append(res_def)
            self.res_defs[resname] = res_def
        return True

    def __repr__(self):
        return (
            f"<TopologyDefinitions for {self.entity_type.upper()} Ver={self.rtf_version} "
            f"Contains {len(self.residues)} MOLECULE definitions>"
        )

    def __getitem__(self, __key: "str"):
        return self.res_defs[__key]

    def __contains__(self, __key: "str"):
        return __key in self.res_defs

    def defines_residue(self, name: str) -> bool:
        """Whether ``name`` is a molecule of this set (it has no patches)."""
        return name in self

    def __iter__(self):
        return iter(self.residues)


class CGENFFTopologyLoader:
    """Class for loading topology definition to the heterogen residues where
    the topology and parameters are generated by cgenff."""

    def __init__(self, cgenff_path=None, save_path=None):
        # rdkit is an optional extra; import it only when CGenFF is used (#58)
        from crimm.Adaptors.RDKitConverter import RDKitHetConverter

        self.cgenff_path = cgenff_path
        self.rdconvert = RDKitHetConverter()
        self.cgenff_topo_set = CGENFFTopologySet()
        self.toppar_blocks = {}
        self.mol2_blocks = {}
        self.save_path = save_path
        if self.save_path is not None and not os.path.exists(self.save_path):
            warnings.warn(f"Path does not exist: {self.save_path}, creating...")
            os.makedirs(self.save_path)
        self.rdkit_mols = {}
        if self.save_path is None:
            self.save_path = os.getcwd()

    ## TODO(#87): parse parameters from the toppar block as well
    def _get_cgenff_topology(self, input_mol2_block, resname, ligand_toppar_file=None):
        """Load mol2 block and generate topology definition."""

        if ligand_toppar_file is not None:
            with open(ligand_toppar_file, encoding="utf-8") as f:
                toppar_block = f.read()
        else:
            toppar_block = execute_cgenff(self.cgenff_path, input_mol2_block)
        toppar_lines = toppar_block.split("\n")
        rtf_end = toppar_lines.index("END") + 1

        rtf_block = "\n".join(toppar_lines[:rtf_end])
        success = self.cgenff_topo_set.load_rtf_block(rtf_block)
        if not success:
            raise ValueError(
                f"Failed to generate parameters for ligand {resname}! "
                "Either CGENFF fail to generate the topology (check the CGENFF log) "
                "or the user supplied RTF file does not match the ligand supplied."
            )

        return toppar_block

    @staticmethod
    def _apply_ligand_topology_definition(
        lig_res: Heterogen,
        residue_definition: ResidueDefinition,
    ) -> None:
        """Apply a CGenFF residue definition without inventing missing real atoms."""
        from crimm.Modeller.LonePairBuilder import build_lonepair_coords

        for atom_def in residue_definition:
            atom_name = atom_def.name
            if atom_name.startswith("LP"):
                continue
            if atom_name not in lig_res:
                raise ValueError(
                    f"Atom {atom_name} not found in the residue {lig_res}!"
                    "If generating topology using a provided ligand_toppar_file, "
                    "make sure the file matches the ligand."
                )

        lig_res.topo_definition = residue_definition
        lig_res.impropers = residue_definition.impropers
        lig_res.cmap = residue_definition.cmap
        lig_res.H_donors = residue_definition.H_donors
        lig_res.H_acceptors = residue_definition.H_acceptors
        lig_res.param_desc = residue_definition.desc
        lig_res.atom_groups = []
        lig_res.missing_atoms, lig_res.missing_hydrogens = {}, {}
        lig_res.undefined_atoms = []
        lig_res.lone_pair_dict = {}

        for atom_names in residue_definition.atom_groups:
            cur_group = []
            for atom_name in atom_names:
                if atom_name.startswith("LP"):
                    cur_atom = residue_definition[atom_name].create_new_atom()
                    cur_atom.set_parent(lig_res)
                    lig_res.lone_pair_dict[atom_name] = cur_atom
                else:
                    cur_atom = lig_res[atom_name]
                cur_atom.topo_definition = residue_definition[atom_name]
                cur_group.append(cur_atom)
            lig_res.atom_groups.append(cur_group)

        for atom in lig_res:
            if atom.name not in residue_definition:
                lig_res.undefined_atoms.append(atom)

        build_lonepair_coords(lig_res)

    ## TODO(#87): need to find topology element from rtf. Currently only add
    ## topology definition to the atom
    def generate(self, lig_res: Heterogen, ligand_toppar_file=None):
        """Generate topology definition for the ligand residue using cgenff.

        Parameters
        ----------

        lig_res: Heterogen
            The ligand residue object.

        ligand_toppar_file: str, optional
            The path to the ligand topology file. If not provided, the topology
            will be generated by cgenff.
        """
        require_single_locations(lig_res)
        from crimm.Adaptors.RDKitConverter import MolToMol2Block

        rdk_mol = lig_res.rdkit_mol
        if rdk_mol is None:
            self.rdconvert.load_heterogen(lig_res)
            rdk_mol = self.rdconvert.get_mol()
            lig_res._rdkit_mol = rdk_mol
            mol2_block = self.rdconvert.get_mol2_block()

        self.rdkit_mols[lig_res.resname] = rdk_mol
        mol2_block = MolToMol2Block(rdk_mol, ligname=lig_res.resname)
        self.mol2_blocks[lig_res.resname] = mol2_block
        toppar_block = self._get_cgenff_topology(
            mol2_block, lig_res.resname, ligand_toppar_file
        )
        self.toppar_blocks[lig_res.resname] = toppar_block
        residue_definition = self.cgenff_topo_set.res_defs[lig_res.resname]
        self._apply_ligand_topology_definition(lig_res, residue_definition)

    def generate_from_rdkit(self, rdkit_mol, resname, ligand_toppar_file=None):
        """Generate topology definition for the ligand residue using cgenff. A
        ligand Residue object will be returned"""
        resname = resname.upper()
        self.rdconvert.load_rdkit_mol(rdkit_mol, ligand_resname=resname)
        self.rdkit_mols[resname] = rdkit_mol
        ligand = self.rdconvert.get_ligand()
        mol2_block = self.rdconvert.get_mol2_block()
        self.mol2_blocks[resname] = mol2_block
        toppar_block = self._get_cgenff_topology(
            mol2_block, resname, ligand_toppar_file
        )
        self.toppar_blocks[resname] = toppar_block
        residue_definition = self.cgenff_topo_set.res_defs[resname]
        self._apply_ligand_topology_definition(ligand, residue_definition)
        return ligand

    def write_all(self, pathname=None):
        """Write all the generated files to the specified directory."""
        filenames = []
        filenames.extend(self._write_data_dict(self.mol2_blocks, "mol2", pathname))
        filenames.extend(self._write_data_dict(self.toppar_blocks, "str", pathname))
        return filenames

    def write_mol2(self, ligname, filename=None):
        """Write the ligand mol2 file. Only path to the directory is needed. If
        path name is not provided, current working directory will be used.
        The file name will be the ligand residue name."""
        if filename is None:
            pathname = self.save_path
            filename = f"{pathname}/{ligname}.mol2"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(self.mol2_blocks[ligname])
        return filename

    def write_ligand_str(self, ligname, filename=None):
        """Write the content of cgenff rtf block to a file. Only path to the
        directory is needed. If path name is not provided, current working
        directory will be used. The file name will be the ligand residue name."""
        if filename is None:
            pathname = self.save_path
            filename = f"{pathname}/{ligname}.str"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(self.toppar_blocks[ligname])
        return filename

    def _write_data_dict(self, data_dict, extension, pathname):
        """(PRIVATE) Write the content of data dict to a file. Only path to the
        directory is needed. The file name will be the ligand residue name."""
        if pathname is None:
            pathname = self.save_path
        if pathname is None:
            raise ValueError("Pathname is not provided!")
        if not os.path.exists(pathname):
            warnings.warn(f"Path does not exist: {pathname}, creating...")
            os.makedirs(pathname)
        filenames = []
        for ligname, data_block in data_dict.items():
            filename = f"{pathname}/{ligname}.{extension}"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(data_block)
                f.write("\n")
            filenames.append(filename)
        return filenames


class TopologyGenerator:
    """Class for generating topology elements from the topology definition
    and parameters.
    The topology definition the parameters are loaded from the CHARMM 36 RTF and
    PRM files.
    If the cgenff_excutable_path is provided, the topology definition and
    parameters for the heterogen residues are generated by cgenff, and ligand mol2
    file and cgenff rtf file will be saved if cgenff_output_path is specified."""

    def __init__(self, cgenff_excutable_path=None, cgenff_output_path=None):
        """Initialize the topology generator."""
        self.res_def_dict = {}
        self.param_dict = {}
        self.cur_defs: ResidueTopologySet = None
        self.cur_param: ParameterLoader = None
        # Patched definitions tried while inferring the patches of a loaded PSF,
        # per topology set; kept out of ``patched_defs`` (see load_psf_crd).
        self._inference_trials = {}
        if cgenff_excutable_path is not None:
            self.save_cgenff_output = cgenff_output_path is not None
            self.cgenff_loader = CGENFFTopologyLoader(
                cgenff_excutable_path, cgenff_output_path
            )
            self.res_def_dict["cgenff"] = self.cgenff_loader.cgenff_topo_set
        else:
            self.save_cgenff_output = False
            self.cgenff_loader = None

    def load_residue_definitions(self, chain_type: str, preserve=False):
        """Load topology definition from the RTF file
        Argument:
            chain_type: the type of the chain, e.g. Polypeptide(L), Polyribonucleotide
            preserve: if True, preserve the existing internal coordinate parameters
                      in the residue definitions, do not overwrite them from the prm file
        Return:
            cur_defs: the ResidueTopologySet object for the chain type
            cur_param: the ParameterLoader object for the chain type"""

        if chain_type not in self.res_def_dict:
            self._load_residue_definitions(chain_type, preserve)
        else:
            self.cur_defs = self.res_def_dict[chain_type_def_lookup[chain_type]]
            self.cur_param = self.param_dict[chain_type_def_lookup[chain_type]]
        return self.cur_defs, self.cur_param

    def _load_residue_definitions(self, chain_type: str, preserve):
        """Load topology definition from the RTF file"""
        entity_type = chain_type_def_lookup.get(chain_type)
        if entity_type is None:
            raise NotImplementedError(
                f"Topology generation on Chain type: {chain_type} is not supported yet!"
            )
        if entity_type not in self.res_def_dict:
            self.res_def_dict[entity_type] = ResidueTopologySet(entity_type)
        if entity_type not in self.param_dict:
            self.param_dict[entity_type] = ParameterLoader(entity_type)

        self.cur_defs = self.res_def_dict[entity_type]
        self.cur_param = self.param_dict[entity_type]
        self.cur_param.fill_ic(self.cur_defs, preserve=preserve)

    def _generate_residue_topology(self, residue: Residue, coerce=False, QUIET=False):
        """Load topology definition into the residue and find any missing atoms.
        Argument:
            residue: the Residue object whose topology is to be defined
            coerce: if True, try to coerce the modified residue name to the canonical name
                    and load the canonical residue topology definition
            QUIET: if True, suppress all warnings

        Return:
            True if the residue is defined, False otherwise"""

        if not self.cur_defs.defines_residue(residue.resname):
            if not QUIET:
                warnings.warn(
                    f"Residue {residue.resname} is not defined in the topology file!"
                )
            if residue.topo_definition is not None:
                return True
            if not coerce:
                return False
            success = self.coerce_resname(residue, QUIET=QUIET)
            if not success:
                return False

        if residue.topo_definition is not None and not QUIET:
            warnings.warn("Topology definition already exists! Overwriting...")

        res_definition = self.cur_defs[residue.resname]
        self.apply_topo_def_on_residue(residue, res_definition, QUIET=QUIET)
        return True

    @staticmethod
    def _update_chain_reported_res(chain, resseq, old_resname, new_resname):
        if not hasattr(chain, "reported_res"):
            return
        reported_res = chain.reported_res
        if (resseq, old_resname) in reported_res:
            reported_res.remove((resseq, old_resname))
            reported_res.append((resseq, new_resname))
        chain.reported_res = sorted(reported_res)

    def _canonicalize_dna_resname(self, residue: Residue, QUIET=False):
        new_resname = _DNA_PDB_RESNAME_MAP.get(residue.resname.upper())
        if new_resname is None or residue.resname == new_resname:
            return False
        if not QUIET:
            warnings.warn(
                f"Canonicalized DNA residue {residue.resname} to {new_resname}"
            )
        old_resname = residue.resname
        residue.original_resname = old_resname
        residue.resname = new_resname
        if residue.parent is not None:
            _, resseq, _ = residue.id
            self._update_chain_reported_res(
                residue.parent, resseq, old_resname, new_resname
            )
        return True

    @staticmethod
    def _is_terminal_nh2_cap(residue: Residue) -> bool:
        if residue.resname != "NH2":
            return False
        if not residue.id[0].startswith("H_"):
            return False
        atom_names = {atom.name for atom in residue.get_atoms()}
        if "N" not in atom_names:
            return False
        allowed_names = {"N", "H", "HN", "H1", "H2", "HT1", "HT2"}
        if not atom_names.issubset(allowed_names):
            return False
        heavy_atoms = [
            atom
            for atom in residue.get_atoms()
            if getattr(atom, "element", None) != "H" and not atom.name.startswith("H")
        ]
        return len(heavy_atoms) == 1 and heavy_atoms[0].name == "N"

    def _normalize_terminal_nh2_cap(
        self, chain: PolymerChain, last_patch: str, QUIET=False
    ) -> str:
        if chain.chain_type != "Polypeptide(L)" or len(chain.residues) < 2:
            return last_patch
        chain.sort_residues()
        terminal_residue = chain.residues[-1]
        if not self._is_terminal_nh2_cap(terminal_residue):
            return last_patch

        capped_residue = chain.residues[-2]
        if capped_residue.resname not in protein_letters_3to1_extended:
            return last_patch

        effective_last_patch = "CT2" if last_patch in (None, "CT3") else last_patch
        if not QUIET:
            warnings.warn(
                f"Normalized terminal NH2 cap in chain {chain.id}; "
                f"removing residue {terminal_residue.resname}{terminal_residue.id[1]} "
                f"and applying {effective_last_patch} to "
                f"{capped_residue.resname}{capped_residue.id[1]}"
            )
        chain.truncate(end=len(chain) - 1)
        return effective_last_patch

    @staticmethod
    def apply_topo_def_on_residue(residue, res_definition, QUIET=False):
        """Apply the topology definition to the residue"""
        residue.topo_definition = res_definition
        residue.impropers = res_definition.impropers
        residue.cmap = res_definition.cmap
        residue.H_donors = res_definition.H_donors
        residue.H_acceptors = res_definition.H_acceptors
        residue.param_desc = res_definition.desc
        TopologyGenerator._load_atom_groups(residue)
        residue.undefined_atoms = []
        for atom in residue:
            if atom.name not in res_definition:
                residue.undefined_atoms.append(atom)
                if not QUIET:
                    parent_id = (atom.parent.id[1], atom.parent.resname)
                    warnings.warn(
                        f"Atom {atom.name} from {parent_id} is not defined in "
                        "the topology file!"
                    )

    @staticmethod
    def _apply_topo_def_for_loading(residue, res_definition, QUIET=False):
        """Apply topology definition for PSF/CRD loading (no missing atoms).

        Unlike apply_topo_def_on_residue, this only assigns definitions to
        atoms that actually exist in the residue.  Atoms removed by patches
        (e.g. HG1 from DISU) won't be recreated as phantom missing atoms.
        """
        residue.topo_definition = res_definition
        residue.impropers = res_definition.impropers
        residue.cmap = res_definition.cmap
        residue.H_donors = res_definition.H_donors
        residue.H_acceptors = res_definition.H_acceptors
        residue.param_desc = res_definition.desc
        # Build atom_groups from only present atoms
        residue.atom_groups = []
        residue.missing_atoms, residue.missing_hydrogens = {}, {}
        for atom_names in res_definition.atom_groups:
            group = []
            for atom_name in atom_names:
                if atom_name in residue:
                    atom = residue[atom_name]
                    atom.topo_definition = res_definition[atom_name]
                    group.append(atom)
            if group:
                residue.atom_groups.append(group)
        residue.undefined_atoms = []
        for atom in residue:
            if atom.name not in res_definition:
                residue.undefined_atoms.append(atom)
                if not QUIET:
                    parent_id = (atom.parent.id[1], atom.parent.resname)
                    warnings.warn(
                        f"Atom {atom.name} from {parent_id} is not defined in "
                        "the topology file!"
                    )

    @staticmethod
    def _create_missing_atom(residue: Residue, atom_name: str) -> list:
        """Create and separate missing heavy atoms and missing hydrogen atom by atom name"""
        missing_atom: Atom = residue.topo_definition[atom_name].create_new_atom()
        missing_atom.set_parent(residue)
        if atom_name.startswith("LP"):
            residue.lone_pair_dict[atom_name] = missing_atom
        elif atom_name.startswith("H"):
            residue.missing_hydrogens[atom_name] = missing_atom
        else:
            residue.missing_atoms[atom_name] = missing_atom
        return missing_atom

    @staticmethod
    def _load_group_atom_topo_definition(
        residue: Residue, atom_name_list: list
    ) -> tuple:
        """Load topology definition to each atom in the residue and find any missing
        atoms.
        Argument:
            atom_name_list: list of atom names that are in the same group
        Return:
            atom_group: the Atom object in the group
        """
        atom_group = []
        for atom_name in atom_name_list:
            if atom_name not in residue:
                cur_atom = TopologyGenerator._create_missing_atom(residue, atom_name)
            else:
                cur_atom = residue[atom_name]
                cur_atom.topo_definition = residue.topo_definition[atom_name]
            atom_group.append(cur_atom)
        return atom_group

    @staticmethod
    def _load_atom_groups(residue: Residue):
        residue.atom_groups = []
        residue.missing_atoms, residue.missing_hydrogens = {}, {}
        atom_group_lists = residue.topo_definition.atom_groups
        for atom_names in atom_group_lists:
            cur_group = TopologyGenerator._load_group_atom_topo_definition(
                residue, atom_names
            )
            residue.atom_groups.append(cur_group)

    def coerce_resname(self, residue: Residue, QUIET=False) -> bool:
        """Coerce the name of modified residue to reconstruct it as the canonical
        one that it is based on.

        Argument:
            residue: the residue whose name is to be coerced
        Return:
            True if the residue is a known modified residue and is successfully coerced
            False otherwise"""
        ## TODO(#70): add examples to the docstring
        if residue.resname not in protein_letters_3to1_extended:
            return False
        # if the residue is a known modified residue,
        # coerce the residue name to reconstruct it as the
        # canonical one
        code = protein_letters_3to1_extended[residue.resname]
        new_resname = protein_letters_1to3[code]
        if not QUIET:
            warnings.warn(f"Coerced Residue {residue.resname} to {new_resname}")
        old_resname = residue.resname
        residue.resname = new_resname
        _, resseq, icode = residue.id
        residue.id = (" ", resseq, icode)

        if residue.parent is None:
            return True

        chain = residue.parent
        if resseq in chain.het_resseq_lookup:
            chain.het_resseq_lookup.pop(resseq)

        self._update_chain_reported_res(chain, resseq, old_resname, new_resname)

        return True

    def generate_solvent(self, solvent, solvent_model, QUIET=False):
        """Generate topology elements for solvent molecules.

        For crystallographic waters (HOH/WAT) that only have oxygen atoms,
        this method builds the missing hydrogens using TIP3P geometry before
        assigning topology definitions.
        """
        require_single_locations(solvent)
        chain_segid(
            solvent
        )  # raises before anything changes if the id cannot name a segid
        solvent.undefined_res = []
        self._load_residue_definitions("Solvent", preserve=False)
        if solvent_model not in self.cur_defs:
            raise ValueError(f"Unknown solvent model: {solvent_model}")

        # Map HOH/WAT to the solvent model (e.g., TIP3)
        self.cur_defs.res_defs["HOH"] = self.cur_defs[solvent_model]
        self.cur_defs.res_defs["WAT"] = self.cur_defs[solvent_model]
        self.cur_defs.res_defs["SOL"] = self.cur_defs[solvent_model]

        # Get atom definitions from solvent model for building hydrogens
        solvent_def = self.cur_defs[solvent_model]

        n_hydrogens_built = 0
        for residue in solvent:
            # Build missing hydrogens for crystallographic waters
            n_hydrogens_built += self._build_missing_water_hydrogens(
                residue, solvent_def
            )

            is_defined = self._generate_residue_topology(
                residue, coerce=False, QUIET=QUIET
            )
            if not is_defined:
                solvent.undefined_res.append(residue)
            residue.resname = (
                solvent_model  # set resname to solvent model for consistency
            )
        if n_hydrogens_built > 0 and not QUIET:
            warnings.warn(
                f"Built {n_hydrogens_built} missing hydrogens for crystallographic waters"
            )
        if (n_undefined := len(solvent.undefined_res)) > 0 and not QUIET:
            warnings.warn(f"{n_undefined} residue(s) not defined in the chain!")

        self.cur_param.fill_ic(self.cur_defs, False)
        topology = HeterogenTopology()
        solvent.topology = topology.load_chain(solvent)
        self.cur_param.apply(solvent.topology)
        assign_chain_segids(solvent)
        return topology

    def _build_missing_water_hydrogens(self, residue, solvent_def):
        """Build missing hydrogens for crystallographic water molecules.

        Returns the number of hydrogens built.
        """
        if residue.resname not in ("HOH", "WAT", "SOL", "TIP3"):
            return 0

        oxygen_names = {"O", "OW", "OH2"}
        oxygen_atom = None
        n_hydrogens = 0

        for atom in residue.get_atoms():
            if atom.name in oxygen_names or atom.element == "O":
                oxygen_atom = atom
            elif atom.element == "H":
                n_hydrogens += 1

        if oxygen_atom is None or n_hydrogens >= 2:
            return 0

        if oxygen_atom.name != "OH2":
            oxygen_atom.name = "OH2"
            oxygen_atom.fullname = " OH2"

        h1_coord, h2_coord = self._compute_water_hydrogen_coords(oxygen_atom.coord)

        if n_hydrogens == 0:
            h1 = solvent_def["H1"].create_new_atom()
            h1.coord = h1_coord
            residue.add(h1)

        h2 = solvent_def["H2"].create_new_atom()
        h2.coord = h2_coord
        residue.add(h2)

        return 2 - n_hydrogens

    @staticmethod
    def _compute_water_hydrogen_coords(oxygen_coord):
        """Compute hydrogen positions for water using TIP3P geometry.

        TIP3P: O-H bond = 0.9572 A, H-O-H angle = 104.52 degrees.
        """
        oh_bond = 0.9572
        hoh_angle = np.radians(104.52)

        random_vec = np.random.randn(3)
        random_vec /= np.linalg.norm(random_vec)
        h1_coord = oxygen_coord + oh_bond * random_vec

        ref_axis = (
            np.array([0, 1, 0]) if abs(random_vec[0]) > 0.9 else np.array([1, 0, 0])
        )
        perp = np.cross(random_vec, ref_axis)
        perp /= np.linalg.norm(perp)

        cos_a, sin_a = np.cos(hoh_angle), np.sin(hoh_angle)
        h2_vec = (
            random_vec * cos_a
            + np.cross(perp, random_vec) * sin_a
            + perp * np.dot(perp, random_vec) * (1 - cos_a)
        )
        h2_coord = oxygen_coord + oh_bond * h2_vec

        return h1_coord, h2_coord

    def generate(
        self,
        chain: Chain,
        coerce: bool = False,
        first_patch: str = None,
        last_patch: str = None,
        auto_correct_first_patch=True,
        preserve_ic=True,
        QUIET=False,
        allow_segments=False,
    ):
        """Load topology definition into the chain and find any missing atoms.
        Argument:
            chain: the Chain object whose topology is to be defined
            auto_correct_first_patch: if True, automatically correct the first patch
                of polypeptide chains. Since PRO or GLY needs special treatment when
                patched at the N-terminus, the first patch will be corrected to PROP
                or GLYP respectively.
            coerce: if True, try to coerce the modified residue name to the canonical name
                    and load the canonical residue topology definition
            QUIET: if True, suppress all warnings
            allow_segments: if True, a protein chain whose missing residues break
                it is not rejected: each unbroken stretch becomes a segment with
                ``first_patch`` and ``last_patch`` at its ends, no bond across the
                gaps, and segid ``P<chain id><n>`` on its residues (PA1, PA2, ...).
                Default False: such a chain raises ValueError, and the missing
                residues have to be built first (loop modeling).

        Raises ValueError if the chain has alternate locations; settle them first
        with ``crimm.Utils.StructureUtils.resolve_altlocs``.
        """
        require_single_locations(chain)
        chain_segid(
            chain
        )  # raises before anything changes if the id cannot name a segid
        chain.sort_residues()
        if chain.residues[0].resname == "ACE":
            # if the first residue is ACE, remove it
            chain.truncate(start=1)
        last_patch = self._normalize_terminal_nh2_cap(chain, last_patch, QUIET=QUIET)
        chain.undefined_res = []
        self._load_residue_definitions(chain.chain_type, preserve_ic)
        for residue in chain:
            if chain.chain_type == "Polydeoxyribonucleotide":
                self._canonicalize_dna_resname(residue, QUIET=QUIET)
            is_defined = self._generate_residue_topology(
                residue, coerce=coerce, QUIET=QUIET
            )
            if not is_defined:
                chain.undefined_res.append(residue)
        if (n_undefined := len(chain.undefined_res)) > 0 and not QUIET:
            warnings.warn(f"{n_undefined} residue(s) not defined in the chain!")
        segments = self._assign_topology_segments(chain, allow_segments, QUIET=QUIET)
        if chain.segmented:
            for segment in segments:
                self._patch_segment_termini(
                    chain,
                    segment,
                    first_patch,
                    last_patch,
                    auto_correct_first_patch,
                    QUIET=QUIET,
                )
        elif first_patch is not None or last_patch is not None:
            self.patch_termini(
                chain, first_patch, last_patch, auto_correct_first_patch, QUIET=QUIET
            )
        if chain.chain_type == "Polydeoxyribonucleotide":
            self._apply_deoxyribose_patches(chain, QUIET=QUIET)

        self.cur_param.fill_ic(self.cur_defs, preserve_ic)
        if chain.chain_type in (
            "Polypeptide(L)",
            "Polyribonucleotide",
            "Polydeoxyribonucleotide",
        ):
            topology = ChainTopology()
        else:
            topology = HeterogenTopology()
        chain.topology = topology.load_chain(chain)
        self.cur_param.apply(chain.topology)
        assign_chain_segids(chain)
        return topology

    @staticmethod
    def _split_at_missing_residues(chain) -> List[List[Residue]]:
        """Split the chain's residues (sorted) wherever residues reported in the
        sequence are missing between two present ones. Missing terminal residues
        do not split the chain."""
        missing = {resseq for resseq, _ in chain.missing_res}
        segments = []
        for residue in chain.residues:
            if segments:
                prev_resseq = segments[-1][-1].id[1]
                if any(k in missing for k in range(prev_resseq + 1, residue.id[1])):
                    segments.append([residue])
                    continue
                segments[-1].append(residue)
            else:
                segments.append([residue])
        return segments

    def _assign_topology_segments(self, chain, allow_segments, QUIET=False):
        """Mark the chain ``segmented`` and give each unbroken stretch its segid
        when ``allow_segments`` is set and missing residues break a protein chain.
        Return the segments, or None when the chain stays one piece."""
        chain.segmented = False
        if not allow_segments or chain.chain_type != "Polypeptide(L)":
            return None
        # From the reported gaps, not is_continuous(): Biopython's peptide
        # builder drops an isolated residue, so a chain broken next to one can
        # look continuous.
        segments = self._split_at_missing_residues(chain)
        if len(segments) < 2:
            return None
        segids = [chain_segid(chain, i) for i in range(1, len(segments) + 1)]
        for segid, segment in zip(segids, segments):
            for residue in segment:
                residue.segid = segid
        chain.segmented = True
        if not QUIET:
            spans = ", ".join(
                f"{seg[0].segid} ({seg[0].id[1]}-{seg[-1].id[1]})" for seg in segments
            )
            warnings.warn(
                f"Chain {chain.id} has missing residues {chain.gaps}; its topology "
                f"is generated as {len(segments)} segments: {spans}."
            )
        return segments

    def _patch_segment_termini(
        self,
        chain,
        segment,
        first: str,
        last: str,
        auto_correct_first_patch=True,
        QUIET=False,
    ):
        """Patch the first and last residue of one segment of a segmented chain."""
        first_res, last_res = segment[0], segment[-1]
        if auto_correct_first_patch:
            corrected_first = _corrected_n_term_patch(first_res.resname, first)
            if corrected_first != first and not QUIET:
                warnings.warn(
                    f"Corrected first patch from {first} to {corrected_first}"
                    f" for the N-terminal residue {first_res.resname}"
                    f" of segment {first_res.segid} in chain {chain.id}"
                )
            first = corrected_first
        if first_res is last_res and first is not None and last is not None:
            # after the correction: PRO's PROP fits CT3 where NTER does not
            self._check_single_residue_patches(first_res, first, last)
        if first is not None:
            self.patch_residue(first_res, first, patch_loc="NTER", QUIET=QUIET)
        if last is not None:
            self.patch_residue(last_res, last, patch_loc="CTER", QUIET=QUIET)

    def _check_single_residue_patches(self, residue, first, last):
        """A segment of one residue takes both terminal patches. Refuse a pair
        that adds atoms of the same name (NTER and CT3 both add HT1-HT3): the
        second would redefine the first's atoms."""
        container = next(
            (c for c in self.res_def_dict.values() if residue.resname in c), None
        )
        if container is None or first not in container or last not in container:
            return
        shared = set(container[first].atom_dict) & set(container[last].atom_dict)
        shared -= set(residue.topo_definition.atom_dict)
        if shared:
            raise ValueError(
                f"Segment {residue.segid} is the single residue "
                f"{residue.resname} {residue.id[1]}, which cannot take both {first} "
                f"and {last}: both add {sorted(shared)}. Use other terminal patches "
                "(e.g. ACE with CT3), or remove the residue."
            )

    def patch_termini(
        self,
        chain: PolymerChain,
        first: str,
        last: str,
        auto_correct_first_patch=True,
        QUIET=False,
    ):
        """Patch the terminal residues of the chain"""
        if chain.chain_type not in (
            "Polypeptide(L)",
            "Polyribonucleotide",
            "Polydeoxyribonucleotide",
        ):
            raise NotImplementedError(
                "Only polypeptide and polynucleotide chains are supported "
                f"for patching! Got {chain.chain_type}"
            )
        chain.sort_residues()
        if auto_correct_first_patch:
            corrected_first = protein_n_term_patch_correction.get(
                chain.residues[0].resname, {}
            ).get(first, first)
            if corrected_first != first and not QUIET:
                warnings.warn(
                    f"Corrected first patch from {first} to {corrected_first}"
                    f" for the N-terminal residue {chain.residues[0].resname}"
                    f" in chain {chain.id}"
                )
            first = corrected_first

        if first is not None:
            self.patch_residue(
                chain.child_list[0], first, patch_loc="NTER", QUIET=QUIET
            )
        if last is not None:
            self.patch_residue(
                chain.child_list[-1], last, patch_loc="CTER", QUIET=QUIET
            )
        if chain.topology is not None:
            # Update topology elements if they are already defined
            chain.topology.update()

    def _apply_deoxyribose_patches(self, chain, QUIET=False):
        residues = chain.child_list
        if not residues:
            return
        self.patch_residue(residues[0], "DEO5", patch_loc="NTER", QUIET=QUIET)
        for residue in residues[1:]:
            self.patch_residue(residue, "DEOX", QUIET=QUIET)

    @staticmethod
    def _patched_definition_cache_key(res_def, patch, patch_loc):
        key_parts = [res_def.resname]
        history = getattr(res_def, "patch_history", None)
        if history:
            # every patch so far, not only the last: ACE -> CNEU and NTER -> CNEU
            # give different definitions
            key_parts.extend(f"{name}@{loc}" for name, loc in history)
        else:
            if getattr(res_def, "patch_with", None) is not None:
                key_parts.append(res_def.patch_with)
            if getattr(res_def, "patch_loc", None) is not None:
                key_parts.append(res_def.patch_loc)
        key_parts.extend([patch_loc.upper(), patch])
        return "__".join(key_parts)

    def patch_residue(
        self, residue: Residue, patch: str, patch_loc="MIDCHAIN", QUIET=False
    ):
        """Patch the residue with the patch definition"""
        if residue.topo_definition is None:
            raise ValueError(
                f"Cannot patch residue {residue.resname} {residue.id[1]} with "
                f"{patch} because it is undefined (no topology definition exists)!"
            )
        res_def = residue.topo_definition
        patched_def_name = self._patched_definition_cache_key(res_def, patch, patch_loc)
        # if patched_def_name in self.cur_defs.patched_defs:
        #     patched_res_def = self.cur_defs.patched_defs[patched_def_name]
        # else:
        #     patcher = ResiduePatcher()
        #     patch_def = self.cur_defs[patch]
        #     patched_res_def = patcher.patch_residue_definition(
        #         res_def, patch_def, patch_loc=patch_loc
        #     )
        #     self.cur_defs.patched_defs[patched_def_name] = patched_res_def

        # find the right residue definition set ('protein', 'nucleic', 'water_ions', etc)
        for res_def_container in self.res_def_dict.values():
            if residue.resname in res_def_container:
                break
        is_new = patched_def_name not in res_def_container.patched_defs
        if not is_new:
            # if the patched residue definition already exists, use it
            patched_res_def = res_def_container.patched_defs[patched_def_name]
        else:
            # otherwise, create a new patched residue definition
            patcher = ResiduePatcher()
            patch_def = res_def_container[patch]
            patched_res_def = patcher.patch_residue_definition(
                res_def, patch_def, patch_loc=patch_loc
            )

        self.apply_topo_def_on_residue(residue, patched_res_def, QUIET=QUIET)
        if is_new:
            # Stored only once applied: every later call fills its ICs (fill_ic),
            # so a definition that cannot be used would break them all (#214).
            res_def_container.patched_defs[patched_def_name] = patched_res_def
        fixer = ResidueFixer()
        fixer.load_residue(residue)
        fixer.remove_undefined_atoms()

    def generate_model(
        self,
        model: OrganizedModel,
        coerce: bool = False,
        prot_first_patch: str = "ACE",
        prot_last_patch: str = "CT3",
        na_first_patch: str = "5TER",
        na_last_patch: str = "3TER",
        auto_correct_first_patch=True,
        build_coords=True,
        preserve_ic=True,
        solvent_model="TIP3",
        QUIET=False,
        allow_segments=False,
    ):
        """Generate topology for a organized model. Protein, nucleic acid, ion and solvent will
        be generated separately. If cgenff executable path is provided, cgenff will be used to
        generate topology for the ligand, nucleoside phosphate, and co-solvent residues.
        Argument:
            model: the OrganizedModel object whose topology is to be defined
            coerce: if True, try to coerce the modified residue name to the canonical name
                    and load the canonical residue topology definition
            prot_first_patch: the patch to be applied to the N-terminal residue of the protein.
                Default is ACE (acetylated N-terminus)
            prot_last_patch: the patch to be applied to the C-terminal residue of the protein.
                Default is CT3 (N-Methylamide C-terminus)
            na_first_patch: the patch to be applied to the 5' terminal residue of the nucleic acid
                Default is 5TER (5'-terminal HYDROXYL)
            na_last_patch: the patch to be applied to the 3' terminal residue of the nucleic acid
                Default is 3TER (3'-terminal hydroxyl, as in deposited structures);
                3PHO adds a 3'-terminal phosphate
            auto_correct_first_patch: if True, automatically correct the first patch
                of polypeptide chains. Since PRO or GLY needs special treatment when
                patched at the N-terminus, the first patch will be corrected to PROP
                or GLYP respectively.
            build_coords: if True, build the coordinates of the missing atoms
            preserve_ic: if True, preserve the internal coordinates of the residue
            solvent_model: the solvent model to be used for the solvent molecules.
                default is TIP3
            QUIET: if True, suppress all warnings
            allow_segments: passed to ``generate`` for the protein chains: a chain
                broken by missing residues is generated as segments PA1, PA2, ...
                with terminal patches at each segment's ends. Default False.

        Raises ValueError, before changing anything, if any chain has alternate
        locations; settle them first with ``crimm.Utils.StructureUtils.resolve_altlocs``.
        """
        if not isinstance(model, OrganizedModel):
            raise TypeError(
                "Invalid argument type provided! OrganizedModel"
                f" is expected. {type(model)} is provided."
            )
        require_single_locations(model)
        # every chain that gets topology gets a segid: check them all first
        named = model.protein + model.RNA + model.DNA + model.ion + model.solvent
        if self.cgenff_loader is not None:
            named += model.ligand + model.co_solvent + model.phos_ligand
        for chain in named:
            chain_segid(chain)
        for chain in model.protein:
            self.generate(
                chain,
                coerce=coerce,
                first_patch=prot_first_patch,
                last_patch=prot_last_patch,
                auto_correct_first_patch=auto_correct_first_patch,
                preserve_ic=preserve_ic,
                QUIET=QUIET,
                allow_segments=allow_segments,
            )
            if build_coords:
                fix_chain(chain)
        for chain in model.RNA + model.DNA:
            self.generate(
                chain,
                coerce=coerce,
                first_patch=na_first_patch,
                last_patch=na_last_patch,
                auto_correct_first_patch=False,
                preserve_ic=preserve_ic,
                QUIET=QUIET,
            )
            if build_coords:
                fix_chain(chain)
        for chain in model.ion:
            self.generate(
                chain,
                coerce=coerce,
                first_patch=None,
                last_patch=None,
                auto_correct_first_patch=False,
                preserve_ic=False,
                QUIET=QUIET,
            )
        for chain in model.solvent:
            self.generate_solvent(chain, solvent_model, QUIET=QUIET)

        if self.cgenff_loader is not None:
            for chain in model.ligand + model.co_solvent + model.phos_ligand:
                for lig_residue in chain:
                    self.cgenff_loader.generate(lig_residue)
                # Create chain topology after all residues are processed
                topology = HeterogenTopology()
                chain.topology = topology.load_chain(chain)
                assign_chain_segids(chain)
            if self.save_cgenff_output:
                self.cgenff_loader.write_all()
        else:
            # Warn if ligands exist but CGENFF not configured
            ligand_chains = model.ligand + model.co_solvent + model.phos_ligand
            if ligand_chains and not QUIET:
                chain_info = [
                    f"{c.id}({len(list(c.get_residues()))})" for c in ligand_chains
                ]
                warnings.warn(
                    f"Ligand/co-solvent chains found but CGENFF is not configured: {chain_info}. "
                    "Topology will not be generated for these chains. "
                    "To generate ligand topology, initialize TopologyGenerator with the "
                    "cgenff_excutable_path parameter."
                )
        model.topology_loader = self
        model.topology = ModelTopology(model)

    def load_psf_crd(
        self,
        psf_path: str,
        crd_path: str,
        QUIET: bool = False,
    ):
        """Load a PSF/CRD file pair into a fully manipulable OrganizedModel.

        Produces a model equivalent to one created via the PDB workflow
        (fetch_pdb + OrganizedModel + generate_model). Topology definitions
        come from bundled CHARMM36m toppar files; charges and masses are
        overridden from the PSF to reflect any patches applied.

        Parameters
        ----------
        psf_path : str
            Path to CHARMM PSF file
        crd_path : str
            Path to CHARMM CRD file
        QUIET : bool, default False
            Suppress warnings

        Returns
        -------
        OrganizedModel
            Fully topology-populated model
        """
        from crimm.IO.CRDParser import CRDParser
        from crimm.IO.PSFReader import read_psf

        # 1. Parse CRD → Structure hierarchy with coordinates
        parser = CRDParser(include_solvent=True, QUIET=QUIET)
        structure = parser.get_structure(crd_path)
        model = structure.models[0]

        # 2. Parse PSF → atom metadata (charges, masses, types)
        psf_data = read_psf(psf_path)

        # 2a. Validate PSF/CRD atom count consistency
        crd_atom_count = sum(1 for _ in model.get_atoms())
        psf_atom_count = len(psf_data.atoms)
        if crd_atom_count != psf_atom_count:
            raise ValueError(
                f"PSF/CRD atom count mismatch: CRD has {crd_atom_count} atoms, "
                f"PSF has {psf_atom_count} atoms."
            )

        # 3. Wrap in OrganizedModel for chain classification
        organized = OrganizedModel(model, fetch_web_data=False)

        # 3a. The sequence records of the polymer chains come from the files:
        # a CRD has no SEQRES, and an empty reported_res breaks masked_seq (#182)
        self._set_reported_residues(organized, psf_data, QUIET=QUIET)

        # 4. Apply topology definitions from bundled toppar
        self._apply_topology_from_toppar(organized, psf_data, QUIET=QUIET)

        return organized

    # CHARMM names of the nucleobases; HSD/HSE/HSP are read as HIS
    _CHARMM_SEQ_NAMES = {"HSD": "HIS", "HSE": "HIS", "HSP": "HIS"}
    _CHARMM_NUCLEIC_LETTERS = {
        "ADE": "A",
        "CYT": "C",
        "GUA": "G",
        "THY": "T",
        "URA": "U",
    }

    @classmethod
    def _set_reported_residues(cls, model, psf_data, QUIET=False):
        """Fill ``reported_res``, ``can_seq`` and ``known_seq`` of each polymer chain
        from the residues the PSF lists for the chain's segment, and check them
        against the residues read from the CRD.

        HSD, HSE and HSP are reported as HIS, as ``Chain.missing_res`` reads
        them. A residue named in only one of the two files is reported in a
        warning; the PSF's list is kept.
        """
        psf_residues = {}
        for psf_atom in psf_data.atoms:
            segid = psf_atom.segid.strip()
            entry = (psf_atom.resid.strip(), psf_atom.resname.strip())
            seg_residues = psf_residues.setdefault(segid, [])
            if not seg_residues or seg_residues[-1] != entry:
                seg_residues.append(entry)

        for chain in model:
            if not isinstance(chain, PolymerChain) or len(chain) == 0:
                continue
            segid = getattr(chain.child_list[0], "segid", "").strip()
            if segid not in psf_residues:
                continue
            reported_res = []
            for resid, resname in psf_residues[segid]:
                try:
                    resseq = int(resid)
                except ValueError:
                    # insertion codes (e.g. 27A) have no place in reported_res
                    continue
                reported_res.append(
                    (resseq, cls._CHARMM_SEQ_NAMES.get(resname, resname))
                )
            letters = {**chain.letter_3to1_dict, **cls._CHARMM_NUCLEIC_LETTERS}
            seq = "".join(letters.get(resname, "X") for _, resname in reported_res)
            chain.reported_res = reported_res
            chain.can_seq = Seq(seq)
            chain.known_seq = Seq(seq)

            crd_residues = {
                (res.id[1], cls._CHARMM_SEQ_NAMES.get(res.resname, res.resname))
                for res in chain
            }
            only_psf = sorted(set(reported_res) - crd_residues)
            only_crd = sorted(crd_residues - set(reported_res))
            if (only_psf or only_crd) and not QUIET:
                warnings.warn(
                    f"Segment {segid} (chain {chain.id}): residues in the PSF but "
                    f"not the CRD: {only_psf[:5]}; in the CRD but not the PSF: "
                    f"{only_crd[:5]}"
                )

    def _apply_topology_from_toppar(self, model, psf_data, QUIET=False):
        """Apply topology definitions to all residues and override from PSF.

        For each chain:
        1. Load the appropriate toppar (protein, nucleic, water_ions, etc.)
        2. Apply ResidueDefinition to each residue
        3. Override atom charges/masses from PSF data
        4. Build ChainTopology

        Parameters
        ----------
        model : OrganizedModel
            The model to populate with topology
        psf_data : PSFData
            Parsed PSF data for charge/mass overrides
        QUIET : bool
            Suppress warnings
        """
        # Build a lookup: (segid, resid, atomname) → PSFAtom
        psf_atom_map = {}
        for psf_atom in psf_data.atoms:
            key = (
                psf_atom.segid.strip(),
                psf_atom.resid.strip(),
                psf_atom.atomname.strip(),
            )
            psf_atom_map[key] = psf_atom
        psf_lonepair_map = self._build_psf_lonepair_map(psf_data)

        # A CRD has no connectivity: the disulfides come from the PSF bonds (#162)
        disulfides = self._disulfides_from_psf(model, psf_data)
        self._disulfide_residues = {
            id(atom.parent) for pair in disulfides for atom in pair
        }

        # Process each chain
        for chain in model:
            chain_type = getattr(chain, "chain_type", "")

            # Determine which toppar to load
            entity_type = self._chain_type_to_entity_type(chain_type)
            if entity_type is None:
                if not QUIET:
                    warnings.warn(
                        f"No toppar mapping for chain type '{chain_type}', "
                        f"skipping chain {chain.id}"
                    )
                continue

            # Load residue definitions for this entity type
            if entity_type not in self.res_def_dict:
                self.res_def_dict[entity_type] = ResidueTopologySet(entity_type)
            if entity_type not in self.param_dict:
                self.param_dict[entity_type] = ParameterLoader(entity_type)
            self.cur_defs = self.res_def_dict[entity_type]
            self.cur_param = self.param_dict[entity_type]
            # Only fill IC once per entity type (shared across chains)
            if not getattr(self, "_ic_filled", set()):
                self._ic_filled = set()
            if entity_type not in self._ic_filled:
                self.cur_param.fill_ic(self.cur_defs, preserve=False)
                self._ic_filled.add(entity_type)

            # Handle solvent name mapping (HOH/WAT → TIP3)
            if entity_type == "water_ions" and chain_type.lower() == "solvent":
                if "TIP3" in self.cur_defs:
                    self.cur_defs.res_defs["HOH"] = self.cur_defs["TIP3"]
                    self.cur_defs.res_defs["WAT"] = self.cur_defs["TIP3"]
                    self.cur_defs.res_defs["SOL"] = self.cur_defs["TIP3"]

            # Apply topo_definition to each residue (loading-safe: no
            # missing atoms created, since the PSF/CRD is the ground truth)
            chain.undefined_res = []
            is_polymer = entity_type in ("protein", "nucleic")
            residues = list(chain.get_residues())
            for i_res, residue in enumerate(residues):
                residue_key = (
                    (getattr(residue, "segid", "") or "").strip(),
                    str(residue.id[1]).strip(),
                )
                lonepair_names = psf_lonepair_map.get(residue_key)
                if lonepair_names:
                    self._restore_residue_lonepairs(
                        residue, lonepair_names, QUIET=QUIET
                    )
                resname = residue.resname
                if self.cur_defs.defines_residue(resname):
                    res_def = self.cur_defs[resname]
                    if is_polymer:
                        if len(residues) == 1:
                            # alone in its chain: capped at both ends (#182)
                            patch_loc = "BOTH"
                        elif i_res == 0:
                            patch_loc = "NTER"
                        elif i_res == len(residues) - 1:
                            patch_loc = "CTER"
                        else:
                            patch_loc = "MIDCHAIN"
                        res_def = self._infer_patched_definition(
                            residue, res_def, patch_loc, psf_atom_map, QUIET=QUIET
                        )
                    self._apply_topo_def_for_loading(residue, res_def, QUIET=QUIET)
                else:
                    chain.undefined_res.append(residue)
                    if not QUIET:
                        warnings.warn(
                            f"No topology definition for residue {resname} "
                            f"in {entity_type} toppar"
                        )

            # Override charges/masses from PSF
            self._override_from_psf(chain, psf_atom_map, QUIET=QUIET)

            # Build chain topology
            if chain_type in (
                "Polypeptide(L)",
                "Polyribonucleotide",
                "Polydeoxyribonucleotide",
            ):
                topology = ChainTopology()
            else:
                topology = HeterogenTopology()
            chain.topology = topology.load_chain(chain)

        self._disulfide_residues = set()
        if disulfides:
            model.connect_atoms["disulf"] = disulfides
            # the records too: patch_disu_from_model reads connect_dict
            model.connect_dict["disulf"] = [
                tuple(
                    {
                        "chain": atom.parent.parent.id,
                        "resname": atom.parent.resname,
                        "resseq": atom.parent.id[1],
                        "atom_id": atom.name,
                        "altloc": None,
                    }
                    for atom in pair
                )
                for pair in disulfides
            ]
        # Build model topology
        model.topology = ModelTopology(model)
        model.topology_loader = self

    @staticmethod
    def _disulfides_from_psf(model, psf_data):
        """Pairs of model atoms for the PSF bonds between the SG atoms of two
        cysteines (the bond DISU adds)."""
        atoms = {
            (
                (getattr(atom.parent, "segid", "") or "").strip(),
                str(atom.parent.id[1]).strip(),
                atom.name.strip(),
            ): atom
            for atom in model.get_atoms()
        }
        by_serial = {}
        for psf_atom in psf_data.atoms:
            if psf_atom.atomname.strip() == "SG" and psf_atom.resname.strip() == "CYS":
                key = (psf_atom.segid.strip(), psf_atom.resid.strip(), "SG")
                if key in atoms:
                    by_serial[psf_atom.serial] = atoms[key]
        pairs = []
        for i, j in psf_data.bonds:
            if i in by_serial and j in by_serial:
                pairs.append((by_serial[i], by_serial[j]))
        return pairs

    # Most patches a loaded residue can carry: a terminal patch plus one more
    # (5TER + DEO5 on the first DNA residue, 3PHO + DEOX on the last).
    _MAX_INFERRED_PATCHES = 2

    def _infer_patched_definition(
        self, residue, res_def, patch_loc, psf_atom_map, QUIET=False
    ):
        """Find the patches a loaded residue carries; return its patched definition.

        A PSF does not record which patches built it, so they are read off the
        residue: a candidate is a sequence of patches whose patched definition
        has exactly the residue's atoms, and the candidate whose charges and
        atom types disagree with the PSF on the fewest atoms wins (fewer
        patches first, then RTF order). A candidate whose bonds, impropers or
        CMAP terms name an atom the residue lacks is rejected, as CHARMM would
        reject the patch. ``res_def`` is returned unchanged when it already
        fits, or when no candidate fits better; a warning says when none fits.

        Parameters
        ----------
        residue : Residue
            Residue as parsed from the CRD
        res_def : ResidueDefinition
            Unpatched definition for the residue name
        patch_loc : str
            'NTER', 'CTER' or 'MIDCHAIN', from the residue's place in its chain,
            or 'BOTH' for a residue alone in its chain: the first patch of a
            candidate is then placed at NTER and the second at CTER, as
            ``patch_chain`` applies them (RTFs list N-terminal patches first)
        psf_atom_map : dict
            Mapping of (segid, resid, atomname) to PSFAtom
        QUIET : bool
            Suppress the warning given when no candidate fits

        Candidates are built in a cache of their own: only the chosen
        definition joins ``patched_defs``, which ``fill_ic`` walks, and its IC
        table is filled here because ``fill_ic`` ran before it existed.
        """
        segid = (getattr(residue, "segid", "") or "").strip()
        resid = str(residue.id[1]).strip()
        psf_atoms = {
            atom.name: psf_atom_map.get((segid, resid, atom.name.strip()))
            for atom in self._iter_residue_atoms_for_psf(residue)
        }
        present = set(psf_atoms)

        def n_mismatches(definition):
            if set(definition.atom_dict) != present:
                return None
            if self._names_missing_atoms(definition):
                return None
            n = 0
            for name, psf_atom in psf_atoms.items():
                if psf_atom is None:
                    continue
                atom_def = definition[name]
                if (
                    abs(atom_def.charge - psf_atom.charge) > 1e-4
                    or atom_def.atom_type != psf_atom.atomtype.strip()
                ):
                    n += 1
            return n

        best_def, best_score = res_def, n_mismatches(res_def)
        if best_score == 0:
            return res_def
        best_key = None
        trials = self._inference_trials.setdefault(id(self.cur_defs), {})

        candidates = self._candidate_patches(res_def, present)
        # A cysteine the PSF bonds to another by SG carries DISU (#162); with
        # numeric atom types a patch that only deletes HG1 (CYSD) could tie
        in_disulfide = id(residue) in getattr(self, "_disulfide_residues", ())
        # a residue alone in its chain can carry both terminal patches and DISU
        max_patches = self._MAX_INFERRED_PATCHES + (1 if patch_loc == "BOTH" else 0)
        for n_patches in range(1, max_patches + 1):
            for combo in permutations(candidates, n_patches):
                # DISU goes last, on top of a terminal patch if any (#208)
                if "DISU" in combo[:-1]:
                    continue
                if in_disulfide and "DISU" in candidates and combo[-1] != "DISU":
                    continue
                definition = res_def
                for i_patch, patch in enumerate(combo):
                    loc = patch_loc
                    if patch_loc == "BOTH":
                        loc = "NTER" if i_patch == 0 else "CTER"
                    if patch == "DISU" and "HG1" not in definition.atom_dict:
                        definition = None  # an earlier patch deleted HG1
                        break
                    key = self._patched_definition_cache_key(
                        definition, patch, "MIDCHAIN" if patch == "DISU" else loc
                    )
                    definition = self._get_patched_definition(
                        definition, patch, loc, cache=trials
                    )
                if definition is None:
                    continue
                score = n_mismatches(definition)
                if score is not None and (best_score is None or score < best_score):
                    best_def, best_score, best_key = definition, score, key
            if best_score == 0:
                break
        if best_key is not None:
            patched_defs = self.cur_defs.patched_defs
            if best_key not in patched_defs:
                patched_defs[best_key] = best_def
                if self.cur_param is not None:
                    self.cur_param.res_def_fill_ic(best_def, preserve=False)
            best_def = patched_defs[best_key]
        if best_score is None and not QUIET:
            warnings.warn(
                f"No patch combination fits residue {residue.resname} {resid} "
                f"(segid {segid!r}); it keeps its unpatched definition"
            )
        return best_def

    @staticmethod
    def _names_missing_atoms(definition):
        """True if a bond, improper or CMAP term names an atom the definition lacks.

        Atoms of a neighbouring residue (``+N``, ``-C``) are not checked. CHARMM
        refuses such a patch (ACE on a proline, whose ``N CY CA HN`` improper
        names the absent HN; ACP is the proline patch), so a candidate that
        does it cannot be the patch that built the residue, even when its atoms,
        charges and types tie with the right one.
        """
        atoms = definition.atom_dict
        terms = []
        bonds = definition.bonds or {}
        for bond_list in bonds.values() if isinstance(bonds, dict) else [bonds]:
            terms.extend(bond_list)
        terms.extend(definition.impropers or ())
        for pair in definition.cmap or ():
            terms.extend(pair)
        return any(
            name not in atoms for term in terms for name in term if name[0] not in "+-"
        )

    def _candidate_patches(self, res_def, present):
        """Names of the patches that can apply to a residue with these atoms.

        A patch qualifies when every atom it defines is present and no atom it
        deletes is. Patches between residues (atom names such as ``1SG`` or
        ``+P``) and patches without atoms are left out; DISU, which crimm
        applies through ``ResiduePatcher.patch_disulfide_residue``, is added for
        a CYS without HG1.
        """
        names = []
        for patch_def in self.cur_defs.patches:
            atoms = set(patch_def.atom_dict)
            deleted = {
                name for kind, name in (patch_def.delete or ()) if kind == "ATOM"
            }
            if not atoms and not deleted:
                continue
            if any(not name[0].isalpha() for name in atoms | deleted):
                continue
            if atoms <= present and not deleted & present:
                names.append(patch_def.resname)
        if (
            res_def.resname == "CYS"
            and "HG1" in res_def.atom_dict
            and "HG1" not in present
        ):
            names.append("DISU")
        return names

    def _get_patched_definition(self, res_def, patch, patch_loc, cache=None):
        """Patched definition from the current topology set, built once and cached.

        ``cache`` defaults to the topology set's ``patched_defs``.
        """
        if patch == "DISU":
            patch_loc = "MIDCHAIN"
        key = self._patched_definition_cache_key(res_def, patch, patch_loc)
        patched_defs = self.cur_defs.patched_defs if cache is None else cache
        if key not in patched_defs:
            patcher = ResiduePatcher()
            if patch == "DISU":
                patched_defs[key] = patcher.patch_disulfide(res_def, res_def)
            else:
                patched_defs[key] = patcher.patch_residue_definition(
                    res_def, self.cur_defs[patch], patch_loc=patch_loc
                )
        return patched_defs[key]

    @staticmethod
    def _chain_type_to_entity_type(chain_type):
        """Map chain_type string to toppar entity type.

        Parameters
        ----------
        chain_type : str
            Chain type from OrganizedModel (e.g. 'Polypeptide(L)', 'Solvent')

        Returns
        -------
        str or None
            Entity type for toppar loading, or None if unmapped
        """
        ct = chain_type.lower()
        if "polypeptide" in ct:
            return "protein"
        if "polyribonucleotide" in ct or "polydeoxyribonucleotide" in ct:
            return "nucleic"
        if ct == "solvent":
            return "water_ions"
        if ct == "ion":
            return "water_ions"
        if ct == "ligand":
            return "cgenff"
        if ct in ("co_solvent", "cosolvent"):
            return "synthetic_polymer"
        return None

    @staticmethod
    def _build_psf_lonepair_map(psf_data):
        """Build a lookup of lone-pair atom names keyed by (segid, resid)."""
        lonepair_map = {}
        for lp_entry in psf_data.lonepairs:
            host_indices = lp_entry.get("host_indices", ())
            if not host_indices:
                continue
            lp_index = host_indices[0] - 1
            if lp_index < 0 or lp_index >= len(psf_data.atoms):
                continue
            lp_atom = psf_data.atoms[lp_index]
            key = (lp_atom.segid.strip(), lp_atom.resid.strip())
            lonepair_map.setdefault(key, set()).add(lp_atom.atomname.strip())
        return lonepair_map

    @staticmethod
    def _restore_residue_lonepairs(residue, lonepair_names, QUIET=False):
        """Move LP atoms parsed from CRD into the residue lone-pair dictionary."""
        residue.lone_pair_dict = getattr(residue, "lone_pair_dict", {}) or {}

        for lp_name in lonepair_names:
            if lp_name in residue.lone_pair_dict:
                residue.lone_pair_dict[lp_name].set_parent(residue)
                continue

            lp_atom = residue.child_dict.get(lp_name)
            if lp_atom is None:
                if not QUIET:
                    warnings.warn(
                        f"Lone-pair atom {lp_name} not found in residue "
                        f"{residue.resname} {residue.id[1]} during PSF/CRD load."
                    )
                continue

            residue.child_dict.pop(lp_name, None)
            if lp_atom in residue.child_list:
                residue.child_list.remove(lp_atom)
            lp_atom.set_parent(residue)
            residue.lone_pair_dict[lp_name] = lp_atom

    @staticmethod
    def _iter_residue_atoms_for_psf(residue):
        """Yield residue atoms plus lone pairs exactly once."""
        seen_atom_ids = set()

        for atom in residue.get_atoms():
            atom_id = id(atom)
            if atom_id in seen_atom_ids:
                continue
            seen_atom_ids.add(atom_id)
            yield atom

        lp_dict = getattr(residue, "lone_pair_dict", None)
        if not lp_dict:
            return

        for atom in lp_dict.values():
            atom_id = id(atom)
            if atom_id in seen_atom_ids:
                continue
            seen_atom_ids.add(atom_id)
            yield atom

    @staticmethod
    def _override_from_psf(chain, psf_atom_map, QUIET=False):
        """Override atom charges and masses from PSF data.

        PSF values reflect the actual system (including patches), so they
        take precedence over the base RTF values.

        Parameters
        ----------
        chain : Chain
            Chain whose atoms to override
        psf_atom_map : dict
            Mapping of (segid, resid, atomname) → PSFAtom
        QUIET : bool
            Suppress warnings
        """
        for residue in chain.get_residues():
            segid = (getattr(residue, "segid", "") or "").strip()
            resid = str(residue.id[1]).strip()
            for atom in TopologyGenerator._iter_residue_atoms_for_psf(residue):
                key = (segid, resid, atom.name.strip())
                psf_atom = psf_atom_map.get(key)
                if psf_atom is not None:
                    if atom.topo_definition is not None:
                        # Copy before mutating — AtomDefinition instances are
                        # shared across residues via ResidueTopologySet
                        atom.topo_definition = copy(atom.topo_definition)
                        atom.topo_definition.charge = psf_atom.charge
                        atom.topo_definition.mass = psf_atom.mass
                        atom.topo_definition.atom_type = psf_atom.atomtype
                elif not QUIET:
                    warnings.warn(
                        f"Atom {atom.name} in {residue.resname} {residue.id} "
                        f"not found in PSF data (segid={segid}, resid={resid})"
                    )

    def write_toppar(
        self,
        path: str = ".",
        toppar_folder: str = "toppar",
        load_script: str = "load_toppar.str",
        include_water_ions: bool = True,
    ) -> list:
        """Export all loaded topology/parameter files for standalone CHARMM use.

        Creates a toppar directory with RTF, PRM, and STR files based on what
        topology has been loaded. Optionally generates a load script that can
        be streamed to load all files in the correct order.
        Existing output files with the same names are overwritten. The loaded
        topology and parameters are unchanged.

        Parameters
        ----------
        path : str
            Base directory where toppar folder and load script will be created
            (default: current directory).
        toppar_folder : str
            Name of the topology folder (default: 'toppar').
        load_script : str or None
            Name of the load script file (default: 'load_toppar.str').
            If None, no load script is generated.
        include_water_ions : bool
            Whether to include water_ions.str (default: True).
            Set to True if your system contains water or ions.

        Returns
        -------
        list
            List of written file paths

        Raises
        ------
        ValueError
            If no topology has been loaded

        Examples
        --------
        >>> topo_gen = TopologyGenerator()
        >>> topo_gen.generate(protein_chain)
        >>> topo_gen.write_toppar(path='output', toppar_folder='toppar')
        # Creates: output/toppar/protein.rtf, output/toppar/protein.prm,
        #          output/toppar/water_ions.str, output/load_toppar.str
        """
        import shutil

        if not self.res_def_dict:
            raise ValueError("No topology loaded. Call generate() on chains first.")

        # Create output directory
        output_dir = os.path.join(path, toppar_folder)
        os.makedirs(output_dir, exist_ok=True)

        written_files = []
        rtf_files = []  # Track for load script generation
        prm_files = []
        stream_files = []

        # Determine which types to export (exclude cgenff and water_ions - handled separately)
        biopolymer_types = [
            t for t in self.res_def_dict.keys() if t not in ("cgenff", "water_ions")
        ]

        # Write biopolymer RTF files
        for topo_type in biopolymer_types:
            topo_loader = self.res_def_dict[topo_type]
            rtf_path = os.path.join(output_dir, f"{topo_type}.rtf")
            with open(rtf_path, "w", encoding="utf-8") as f:
                f.write(f"* {topo_type.upper()} RTF exported by crimm\n")
                f.write("*\n")
                for line in topo_loader._raw_data_strings:
                    if line.upper().startswith("RESI") or line.upper().startswith(
                        "PRES"
                    ):
                        line = "\n" + line
                    f.write(line + "\n")
                f.write("\nEND\n")
            written_files.append(rtf_path)
            rtf_files.append(f"{topo_type}.rtf")

        # Write biopolymer PRM files
        for topo_type in biopolymer_types:
            if topo_type in self.param_dict:
                param_loader = self.param_dict[topo_type]
                prm_path = os.path.join(output_dir, f"{topo_type}.prm")
                with open(prm_path, "w", encoding="utf-8") as f:
                    # The parameter file already includes its title and END.
                    f.write("\n".join(param_loader._raw_data_strings) + "\n")
                written_files.append(prm_path)
                prm_files.append(f"{topo_type}.prm")

        # Handle CGenFF if ligands were parameterized
        if "cgenff" in self.res_def_dict and self.cgenff_loader is not None:
            # CGenFF NBFIX terms reference types from all four preceding tables.
            for name in ("protein", "nucleic", "carb", "lipid", "cgenff"):
                if name in biopolymer_types:
                    continue
                for ext, sources, files in (
                    ("rtf", rtf_path_dict, rtf_files),
                    ("prm", prm_path_dict, prm_files),
                ):
                    filename = f"{name}.{ext}"
                    dest = os.path.join(output_dir, filename)
                    written_files.append(shutil.copy2(sources[name], dest))
                    files.append(filename)

            # Write individual ligand STR files
            for resname, toppar_block in self.cgenff_loader.toppar_blocks.items():
                str_path = os.path.join(output_dir, f"{resname}.str")
                with open(str_path, "w", encoding="utf-8") as f:
                    f.write(toppar_block)
                    if not toppar_block.endswith("\n"):
                        f.write("\n")
                written_files.append(str_path)
                stream_files.append(f"{resname}.str")

        # Handle water_ions
        if include_water_ions:
            src_str = os.path.join(toppar_dir, "water_ions.str")
            dst_str = os.path.join(output_dir, "water_ions.str")
            shutil.copy2(src_str, dst_str)
            written_files.append(dst_str)
            stream_files.append("water_ions.str")

        # Generate load script if requested
        if load_script is not None:
            load_script_path = os.path.join(path, load_script)
            with open(load_script_path, "w", encoding="utf-8") as f:
                f.write("* Toppar loader script generated by crimm\n")
                f.write("*\n\n")

                # Write RTF read commands
                for i, rtf_file in enumerate(rtf_files):
                    append = " append" if i > 0 else ""
                    f.write(
                        f'read rtf card{append} name "{toppar_folder}/{rtf_file}"\n'
                    )

                if rtf_files:
                    f.write("\n")

                # Write PRM read commands
                for i, prm_file in enumerate(prm_files):
                    append = " append" if i > 0 else ""
                    f.write(
                        f'read param card flex{append} name "{toppar_folder}/{prm_file}"\n'
                    )

                if prm_files:
                    f.write("\n")

                # Write stream commands
                for str_file in stream_files:
                    f.write(f'stream "{toppar_folder}/{str_file}"\n')

                f.write("\n")

            written_files.append(load_script_path)

        return written_files


##TODO(#87): Rewrite TopoDef and this class to use the Topology instead
## of removing entries one by one here
class ResiduePatcher:
    """Class Object for patching a residue with a patch definition"""

    def __init__(self):
        self.res: ResidueDefinition = None
        self.patch: PatchDefinition = None
        # for marking the ic entry to be removed from terminal residue during
        # patching, either '+' or '-' depending on the patch location
        self.remove_nei_ic_prefix: str = None

    def _remove_atom_from_bonds(self, atom_name: str):
        """Remove the atom from the bonds"""
        for bonds in self.res.bonds.values():
            remove_list = []
            for bond in bonds:
                if atom_name in bond:
                    remove_list.append(bond)
            for bond in remove_list:
                bonds.remove(bond)

    def _remove_neighbor_atom_from_ic(self):
        remove_keys = set()
        for ic_key in self.res.ic:
            for atom in ic_key:
                if atom.startswith(self.remove_nei_ic_prefix):
                    remove_keys.add(ic_key)
        for ic_key in remove_keys:
            self.res.ic.pop(ic_key)

    def _remove_neighbor_atom_from_cmap(self):
        remove_keys = set()
        for cmap in self.res.cmap:
            for dihe in cmap:
                for atom in dihe:
                    if atom.startswith(self.remove_nei_ic_prefix):
                        remove_keys.add(cmap)

        for cmap in remove_keys:
            self.res.cmap.remove(cmap)

    def _remove_neighbor_atom_from_improper(self):
        remove_keys = set()
        for improper in self.res.impropers:
            for atom in improper:
                if atom.startswith(self.remove_nei_ic_prefix):
                    remove_keys.add(improper)

        for improper in remove_keys:
            self.res.impropers.remove(improper)

    def _remove_atom_from_ic(self, atom_name: str):
        """Remove the atom from the ic table dictionary"""
        remove_keys = []
        for ic_atom_names in self.res.ic:
            if atom_name in ic_atom_names:
                remove_keys.append(ic_atom_names)
        for key in remove_keys:
            self.res.ic.pop(key)

    def _remove_atom_from_param(self, param_attr, atom_name: str):
        """Remove the residue from the parameter attribute of the residue"""
        remove_keys = set()
        for iterable in param_attr:
            if atom_name in iterable:
                remove_keys.add(iterable)

        for iterable in remove_keys:
            param_attr.remove(iterable)

    def _remove_atom_from_groups(self, atom_name: str):
        """Remove an atom from atom_groups, keeping the remaining group members."""
        new_groups = []
        for group in self.res.atom_groups:
            if atom_name in group:
                remaining = tuple(a for a in group if a != atom_name)
                if remaining:
                    new_groups.append(remaining)
            else:
                new_groups.append(group)
        self.res.atom_groups = new_groups

    def _remove_atom_from_cmap(self, cmaps, atom_name: str):
        """Remove the residue from the parameter attribute of the residue"""
        remove_keys = set()
        for cmap in cmaps:
            for dihe in cmap:
                if atom_name in dihe:
                    remove_keys.add(cmap)

        for cmap in remove_keys:
            cmaps.remove(cmap)

    def _delete_atom_params(self):
        """Delete the parameters of the atoms that are deleted in the patch"""
        if self.patch.delete is None:
            return
        delete_atom_names = []
        for entity_type, entity_name in self.patch.delete:
            if entity_type == "ATOM" and entity_name in self.res:
                delete_atom_names.append(entity_name)
        for atom_name in delete_atom_names:
            self.res.removed_atom_dict[atom_name] = self.res.atom_dict.pop(atom_name)
            self._remove_atom_from_bonds(atom_name)
            self._remove_atom_from_ic(atom_name)
            for param_attr in (
                self.res.impropers,
                self.res.H_donors,
                self.res.H_acceptors,
            ):
                self._remove_atom_from_param(param_attr, atom_name)
            self._remove_atom_from_groups(atom_name)
            self._remove_atom_from_cmap(self.res.cmap, atom_name)

    def _apply_patch_groups(self, existing_atoms):
        """Merge the patch's atom groups into the residue's, as CHARMM does.

        Atoms inside a patch GROUP move to that group. Patch atoms listed
        before any GROUP keep the group of the atom they modify; new ones join
        the residue's last group (CHARMM struct.doc, PATCH rules 4 and 5).
        """
        ungrouped = set(getattr(self.patch, "ungrouped_atoms", ()))
        new_groups = []
        added_ungrouped = []
        for group in self.patch.atom_groups:
            if ungrouped and set(group) <= ungrouped:
                added_ungrouped.extend(a for a in group if a not in existing_atoms)
            else:
                if group:
                    new_groups.append(tuple(group))
        regrouped = {atom_name for group in new_groups for atom_name in group}
        res_groups = []
        for group in self.res.atom_groups:
            remaining = tuple(a for a in group if a not in regrouped)
            if remaining:
                res_groups.append(remaining)
        if added_ungrouped:
            if res_groups:
                res_groups[-1] = res_groups[-1] + tuple(added_ungrouped)
            else:
                res_groups.append(tuple(added_ungrouped))
        self.res.atom_groups = res_groups + new_groups

    def _apply_patch(self):
        """Apply the patch on the residue definition"""
        self._delete_atom_params()
        existing_atoms = set(self.res.atom_dict)
        self.res.atom_dict.update(self.patch.atom_dict)
        for bond_type in self.res.bonds:
            self.res.bonds[bond_type].extend(self.patch.bonds[bond_type])

        self._apply_patch_groups(existing_atoms)
        self.res.H_donors.extend(self.patch.H_donors)
        self.res.H_acceptors.extend(self.patch.H_acceptors)
        self.res.impropers.extend(self.patch.impropers)
        self.res.cmap.extend(self.patch.cmap)

        self.res.ic = {**self.res.ic, **self.patch.ic}
        if self.remove_nei_ic_prefix is not None:
            self._remove_neighbor_atom_from_ic()
            self._remove_neighbor_atom_from_improper()
            self._remove_neighbor_atom_from_cmap()

        self.res.is_modified = True

    def patch_residue_definition(
        self,
        residue_definition,
        patch_definition,
        patch_loc: str = "MIDCHAIN",
    ):
        """Patch a residue definition with a patch definition. Return the patched residue definition"""
        patch_loc = patch_loc.upper()
        if patch_loc not in ("MIDCHAIN", "NTER", "CTER"):
            raise ValueError("Patch type must be 'MIDCHAIN', 'NTER' or 'CTER'")
        if patch_loc == "NTER":
            self.remove_nei_ic_prefix = "-"
        elif patch_loc == "CTER":
            self.remove_nei_ic_prefix = "+"

        # need to make a copy of the patch definition
        # to avoid modifying the original patch definition
        self.res = deepcopy(residue_definition)
        # remove the standard residue coordinates
        self.res.standard_coord_dict = None
        self.res._standard_res = None
        self.patch = deepcopy(patch_definition)
        self._apply_patch()
        self.res.assign_donor_acceptor()
        self.res.create_atom_lookup_dict()
        self.res.patch_history = [
            *getattr(residue_definition, "patch_history", []),
            (self.patch.resname, patch_loc),
        ]
        self.res.patch_with = self.patch.resname
        self.res.patch_loc = patch_loc
        return self.res

    def patch_disulfide(self, res1: ResidueDefinition, res2: ResidueDefinition):
        """Patch the disulfide bond between two cysteine residues. Return the
        patched definition of ``res1``; use ``patch_disulfide_residue`` for each
        residue, since each keeps its own (possibly terminal) patches."""
        if not isinstance(res2, ResidueDefinition) or res2.resname != "CYS":
            raise ValueError("res1 and res2 must be CYS residue definitions")
        return self.patch_disulfide_residue(res1)

    def patch_disulfide_residue(self, res_def: ResidueDefinition):
        """Return a copy of a cysteine definition with DISU applied: HG1 deleted,
        SG typed SM (-0.08), CB charged -0.10. A terminal patch on ``res_def``
        is kept, since DISU changes only the side chain (#208)."""
        ## Disulfide bond patching is hard coded. The residue and atom definitions
        ## are modified here directly without using the DISU patch definition.
        if not isinstance(res_def, ResidueDefinition):
            raise TypeError("res_def must be a ResidueDefinition object")
        if res_def.resname != "CYS":
            raise ValueError("res_def must be a CYS residue definition")
        if getattr(res_def, "disulfide", False):
            raise ValueError("DISU is already applied to this definition")

        self.res = deepcopy(res_def)
        remove_name = "HG1"
        if remove_name in self.res.atom_dict:  # a patch may have deleted it
            self.res.removed_atom_dict[remove_name] = self.res.atom_dict.pop(
                remove_name
            )
        self._remove_atom_from_bonds(remove_name)
        self._remove_atom_from_ic(remove_name)
        for param_attr in (
            self.res.impropers,
            self.res.H_donors,
            self.res.H_acceptors,
        ):
            self._remove_atom_from_param(param_attr, remove_name)
        self._remove_atom_from_groups(remove_name)
        self._remove_atom_from_cmap(self.res.cmap, remove_name)
        self.res.assign_donor_acceptor()
        self.res.create_atom_lookup_dict()
        if self.res.patch_with is None:
            self.res.patch_with = "DISU"
        self.res.disulfide = True
        self.res.patch_history = [
            *getattr(res_def, "patch_history", []),
            ("DISU", "MIDCHAIN"),
        ]
        # Modify atom types and charges for disulfide bond
        sulfur_def = self.res["SG"]
        sulfur_def.atom_type = "SM"
        sulfur_def.charge = -0.08
        CB_def = self.res["CB"]
        CB_def.charge = -0.10
        self.res.is_modified = True

        return self.res
