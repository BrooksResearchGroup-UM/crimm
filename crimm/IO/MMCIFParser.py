# Copyright (C) 2023, Truman Xu, Brooks Lab at the University of Michigan
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Module containing the parser class for constructing structures from mmCIF
files from PDB"""

import re
import warnings
from copy import deepcopy
from itertools import product

import numpy as np
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB.PDBExceptions import PDBConstructionWarning

from crimm.IO.MMCIF2Dict import MMCIF2Dict
from crimm.IO.StructureBuilder import StructureBuilder
from crimm.StructEntities.Atom import Atom
from crimm.StructEntities.Chain import (
    Chain,
    Heterogens,
    Macrolide,
    Oligosaccharide,
    PolymerChain,
    Solvent,
    nucleic_letters_3to1_stripped,
)
from crimm.StructEntities.Model import Model
from crimm.Utils.StructureUtils import get_coords, index_to_letters, letters_to_index


def _one_letter_seq(reported_res, entity_type):
    """One-letter sequence from (num, mon_id) pairs; unknown monomers become X."""
    if str(entity_type).lower().startswith("polypeptide"):
        lookup = protein_letters_3to1_extended
    else:
        lookup = {
            **{v: v for v in nucleic_letters_3to1_stripped.values()},
            **nucleic_letters_3to1_stripped,
        }
    return "".join(lookup.get(mon_id, "X") for _num, mon_id in reported_res)


def expand_oper_expression(expression):
    """Expand an ``oper_expression`` of ``pdbx_struct_assembly_gen``.

    Returns a list with one tuple of operator ids per copy. The ids of a tuple are
    applied from right to left: ``(1-60)(61-88)`` means that operators 61 to 88 are
    applied first, and 1 to 60 to each result.
    """
    text = re.sub(r"\s", "", str(expression))
    if re.fullmatch(r"[^()]+|(\([^()]+\))+", text) is None:
        raise ValueError(f"Cannot read assembly operator expression {expression!r}")
    factors = []
    for group in re.findall(r"[^()]+", text):
        ids = []
        for item in group.split(","):
            limits = re.fullmatch(r"(\d+)-(\d+)", item)
            if limits:
                first, last = map(int, limits.groups())
                ids.extend(str(i) for i in range(first, last + 1))
            else:
                ids.append(_oper_id(item))
        factors.append(ids)
    return list(product(*factors))


def _oper_id(value):
    """An operator id as a string. MMCIF2Dict turns numeric ids into integers."""
    text = str(value)
    return str(int(text)) if text.isdecimal() else text


def _is_identity(matrix, vector):
    return np.allclose(matrix, np.eye(3)) and np.allclose(vector, 0)


def _detached_copy(chain):
    """Deep copy of a chain without its parent, which deepcopy would copy as well"""
    parent = chain.parent
    chain.detach_parent()
    try:
        return deepcopy(chain)
    finally:
        chain.set_parent(parent)


def _transform(chain, matrix, vector):
    """Rotate and translate a chain, all alternate locations included"""
    if _is_identity(matrix, vector):
        return
    # coordinates are rows, so the matrix is transposed
    new_coords = get_coords(chain, include_alt=True) @ matrix.T + vector
    for atom, coord in zip(chain.get_atoms(include_alt=True), new_coords):
        atom.coord = coord.astype("f")


def _links_symmetry_copies(connect):
    """Whether a struct_conn record joins atoms under different symmetry
    operators, i.e. links to a crystallographic copy (#223)."""
    first = getattr(connect, "ptnr1_symmetry", None)
    second = getattr(connect, "ptnr2_symmetry", None)
    if first in (None, "?", ".") or second in (None, "?", "."):
        return False
    return str(first) != str(second)


def _map_records_to_copies(conn_dict, chain_map):
    """Apply each connection record to every assembly copy that holds both of
    its partners under the same operators, with the copies' chain ids (#256).
    A record whose partners are never placed together is left out."""
    mapped = {}
    for conn_type, records in conn_dict.items():
        new_records = []
        seen = set()
        for record in records:
            for chain_ids in chain_map.values():
                if not all(partner["chain"] in chain_ids for partner in record):
                    continue
                new_record = tuple(
                    {**partner, "chain": chain_ids[partner["chain"]]}
                    for partner in record
                )
                # by record and copy: two water records can read alike (#256)
                key = (id(record), tuple(p["chain"] for p in new_record))
                if key not in seen:
                    seen.add(key)
                    new_records.append(new_record)
        mapped[conn_type] = new_records
    return mapped


class MMCIFParser:
    """Parser class for standard mmCIF files from PDB"""

    def __init__(
        self,
        first_model_only=True,
        use_bio_assembly=True,
        include_solvent=True,
        include_hydrogens=False,
        strict_parser=True,
        QUIET=False,
    ):
        self._structure_builder = StructureBuilder()
        self.QUIET = QUIET
        self.first_model_only = first_model_only
        self.use_bio_assembly = use_bio_assembly
        self.include_solvent = include_solvent
        self.include_hydrogens = include_hydrogens
        self.strict_parser = strict_parser
        self.cifdict = None
        self.model_template = None
        self._auth_chain_ids = {}  # label_asym_id: auth_asym_id
        self._missing_res_by_auth_chain = {}
        self._assembly_chain_maps = {}  # model id: {transform: {chain: copy}}
        self.structure_id = None
        self.assembly_dict = None
        self.symmetry_ops = None
        self.skipped_chain_id = []

    @staticmethod
    def _cif_find_resolution(cifdict):
        """Find structure resolution information from the parsed mmCIF dictionary"""
        resolution_keys = [
            ("refine", "ls_d_res_high"),
            ("refine_hist", "d_res_high"),
            ("em_3d_reconstruction", "resolution"),
        ]
        for key, subkey in resolution_keys:
            resolution = cifdict.level_two_get(key, subkey)
            if resolution is not None and (value := resolution[0]) is not None:
                return value

    @staticmethod
    def _cif_get_header(cifdict):
        """Get header information from the parsed mmCIF dictionary"""
        date = cifdict.level_two_get(
            "pdbx_database_status", "recvd_initial_deposition_date"
        )
        if date is not None:
            date = date[0]
        else:
            date = None
        header = {
            "name": cifdict.get("data"),
            "keywords": cifdict.retrieve_single_value_dict("struct_keywords"),
            "citation": cifdict.get("citation"),
            "idcode": cifdict.retrieve_single_value_dict("struct"),
            "deposition_date": date,
        }

        return header

    def get_structure(self, filepath, structure_id=None):
        """Return the structure.

        Arguments:
         :structure_id: string, the id that will be used for the structure
         :filepath: path to mmCIF file, OR an open text mode file handle

        """
        with warnings.catch_warnings():
            if self.QUIET:
                warnings.filterwarnings("ignore", category=PDBConstructionWarning)
            # mmCIF will be parsed into dictionary first and then namedtuples
            # to gather all the necessary info to construct the structure
            self.cifdict = MMCIF2Dict(filepath)
            self.structure_id = structure_id
            self.model_template = self.create_model_template()
            # get bioassembly info
            self.assembly_dict = self.create_assembly_dict()
            # find crystal symmetry operation
            self.symmetry_ops = self._cif_find_symmetry_info()
            self._build_structure(structure_id)
            # set additional info on the structure
            structure_method = None
            struct_method_list = self.cifdict.level_two_get("exptl", "method")
            if struct_method_list is not None:
                structure_method = struct_method_list[0]

            self._structure_builder.set_structure_method(structure_method)
            resolution = self._cif_find_resolution(self.cifdict)
            self._structure_builder.set_resolution(resolution)
            header = self._cif_get_header(self.cifdict)
            self._structure_builder.set_header(header)

        return self._structure_builder.get_structure()

    def create_polymer_chain_dict(self):
        """Create a dictionary for the PolymerChain object from mmCIF. Empty
        PolymerChain classes will be created, and information on entity id,
        author chain id, reported sequence, and reported missing residues will
        be assigned. Return a dictionary with empty PolymerChain objects keyed
        by entity id (int)"""
        zero_occupancy_residues = self.cifdict.create_namedtuples(
            "pdbx_unobs_or_zero_occ_residues"
        )
        missing_res_dict = dict()
        for res in zero_occupancy_residues:
            if res.auth_asym_id not in missing_res_dict:
                missing_res_dict[res.auth_asym_id] = []
            missing_res_dict[res.auth_asym_id].append(
                (res.label_seq_id, res.label_comp_id)
            )

        entity_poly = self.cifdict.create_namedtuples("entity_poly")
        entity_poly_dict = dict()
        for entity in entity_poly:
            auth_chain_ids = str(entity.pdbx_strand_id).split(",")
            for chain_id in auth_chain_ids:
                entity_poly_dict[chain_id] = entity

        entity_poly_seq = self.cifdict.create_namedtuples("entity_poly_seq")
        reported_res_dict = dict()
        for res in entity_poly_seq:
            if res.entity_id not in reported_res_dict:
                reported_res_dict[res.entity_id] = []
            reported_res_dict[res.entity_id].append((res.num, res.mon_id))

        # Each chain of an entity is a copy of the entity's template; its own
        # author chain id and missing residues are set when it is built (#224).
        self._missing_res_by_auth_chain = missing_res_dict
        polymer_dict = dict()
        for auth_chain_id, entity_info in entity_poly_dict.items():
            entity_id = entity_info.entity_id
            reported_res = reported_res_dict[entity_info.entity_id]
            known_seq = getattr(entity_info, "pdbx_seq_one_letter_code", None)
            can_seq = getattr(entity_info, "pdbx_seq_one_letter_code_can", None)
            if known_seq is None or can_seq is None:
                # Some files, e.g. AlphaFold Server models, omit the one-letter
                # codes; rebuild them from _entity_poly_seq.
                seq_from_res = _one_letter_seq(reported_res, entity_info.type)
                known_seq = seq_from_res if known_seq is None else known_seq
                can_seq = seq_from_res if can_seq is None else can_seq
            chain = PolymerChain(
                None,
                entity_id,
                auth_chain_id,
                entity_info.type,
                known_seq,
                can_seq,
                reported_res,
                missing_res_dict.get(auth_chain_id),
            )
            polymer_dict[entity_id] = chain
        return polymer_dict

    def _set_chain_attr(self, entity, chain):
        """Set the info from mmcif as attribute for the chain"""
        for k, v in entity._asdict().items():
            if k != "id" and k != "type" and v is not None:
                setattr(chain, k, v)

    def create_model_template(self):
        """Set up empty templates for the chains in a template model. The chain
        types are determined based on the entity type in mmCIF, and a model object
        containing the empty chains will be returned."""
        model_temp = Model("template")

        poly_dict = self.create_polymer_chain_dict()
        entity_info = self.cifdict.create_namedtuples("entity")

        for entity in entity_info:
            if entity.type == "polymer":
                cur_chain = poly_dict[entity.id]
            elif entity.type == "non-polymer":
                cur_chain = Heterogens(entity.id)
            elif entity.type == "water":
                cur_chain = Solvent(entity.id)
            elif entity.type == "branched":
                cur_chain = Oligosaccharide(entity.id)
            elif entity.type == "macrolide":
                cur_chain = Macrolide(entity.id)
            elif not self.strict_parser:
                cur_chain = Chain(entity.id)
            else:
                raise TypeError(f"Unknown Chain Type: {entity.type}")
            self._set_chain_attr(entity, cur_chain)
            model_temp.add(cur_chain)
        return model_temp

    def create_atom_from_namedtuple(self, atom_entry):
        """Create an Atom object from the namedtuple of an "atom_site" entry
        from the mmCIF dict

        Arguments:
         :param atom_entry: A namedtuple created from mmCIF "atom_site" entries
                           with field names as attributes in the tuple
         :type atom_entry: namedtuple
        """
        coord = np.array([atom_entry.Cartn_x, atom_entry.Cartn_y, atom_entry.Cartn_z])
        altloc = atom_entry.label_alt_id
        if altloc is None:
            altloc = " "
        else:
            altloc = str(atom_entry.label_alt_id)

        atom = Atom(
            name=atom_entry.label_atom_id,
            fullname=atom_entry.label_atom_id,
            coord=coord,
            bfactor=atom_entry.B_iso_or_equiv,
            occupancy=atom_entry.occupancy,
            altloc=altloc,
            serial_number=atom_entry.id,
            element=atom_entry.type_symbol,
        )
        return atom

    @staticmethod
    def _assign_hetflag(fieldname, resname):
        if fieldname != "HETATM":
            return " "
        if resname in ("HOH", "WAT"):
            return "W"
        return "H"

    def _create_residue_dict_entry(self, atom_entry, resseq):
        """Create a residue dictionary entry with empty atom list"""
        resname = str(atom_entry.label_comp_id)
        hetatm_flag = self._assign_hetflag(atom_entry.group_PDB, resname)
        icode = atom_entry.pdbx_PDB_ins_code
        if icode is None:
            icode = " "
        res_id = (hetatm_flag, resseq, icode)
        res_dict_entry = {
            "resname": resname,
            "res_id": res_id,
            "author_seq_id": atom_entry.auth_seq_id,
            "atom_list": [],
        }
        return res_dict_entry

    def create_atom_site_entry_dict(self):
        """Create a dictionary containing structured data from all "atom_site"
        fields in mmCIF. Return a dictionary that contains four levels, which
        are keyed by [model_id,[chain_id,[resseq]]].

        The dictionary adopt the strucuture as following.
        structure_dict : {
            model_dict[model_id] : {
                chain_dict[chain_id] : {
                    res_dict[(resseq, resname)] : {
                        "resname": str,
                        "res_id": Tuple[hetflag: str, resseq: int, icode: str],
                        "atom_list": List[atoms: Atom]
                    }
                }
            }
        }
        """
        atom_site = self.cifdict.create_namedtuples("atom_site")
        model_dict = dict()
        self._auth_chain_ids = {}  # label_asym_id: auth_asym_id

        for atom_entry in atom_site:
            if not self.include_hydrogens and atom_entry.type_symbol == "H":
                continue
            model_num = atom_entry.pdbx_PDB_model_num
            if model_num not in model_dict:
                if self.first_model_only and len(model_dict) > 0:
                    break
                model_dict[model_num] = dict()
            entity_dict = model_dict[model_num]
            entity_id = atom_entry.label_entity_id
            if entity_id not in entity_dict:
                entity_dict[entity_id] = dict()
            chain_dict = entity_dict[entity_id]
            chain_id = atom_entry.label_asym_id
            auth_chain_id = getattr(atom_entry, "auth_asym_id", None)
            if auth_chain_id is not None:
                self._auth_chain_ids.setdefault(chain_id, str(auth_chain_id))
            if chain_id not in chain_dict:
                last_auth_seq = None
                het_chain_resseq = 0
                chain_dict[chain_id] = dict()
            res_dict = chain_dict[chain_id]

            resseq = atom_entry.label_seq_id
            auth_seq_id = atom_entry.auth_seq_id
            if resseq is None:
                # The residue sequence for HETATOM is not defined in mmCIF,
                # we need to manually increment it from the last sequence number
                if auth_seq_id != last_auth_seq:
                    het_chain_resseq += 1
                    last_auth_seq = auth_seq_id
                resseq = het_chain_resseq

            # Keyed by name too: at a position with sequence heterogeneity
            # (two residue names, e.g. 1EJG Pro22/Ser22) each name is its own
            # residue, so that StructureBuilder makes a DisorderedResidue (#189).
            res_key = (resseq, str(atom_entry.label_comp_id))
            if res_key not in res_dict:
                res_dict[res_key] = self._create_residue_dict_entry(atom_entry, resseq)
            atom = self.create_atom_from_namedtuple(atom_entry)
            res_dict[res_key]["atom_list"].append(atom)

        return model_dict

    def create_assembly_dict(self):
        """Return a dictionary of chains grouped by mmcif assembly ids under
        "pdbx_struct_assembly_gen". If no assembly info available, None is
        returned.
        """
        self.structure_id = self.cifdict.get("data")
        if self.structure_id.startswith("AF-"):
            # AF-xxxxx is AlphaFold Structure, which does not have assembly
            return

        if "pdbx_struct_assembly_gen" not in self.cifdict:
            warnings.warn(f"No structure assembly info in {self.structure_id}")
            return

        if self.use_bio_assembly:
            entries = self._first_assembly_entries()
        else:
            entries = self.cifdict.create_namedtuples("pdbx_struct_assembly_gen")
        assemblies = dict()
        for entry in entries:
            # an assembly has one entry for each group of chains with its own operators
            chain_ids = assemblies.setdefault(entry.assembly_id, [])
            for chain_id in entry.asym_id_list.split(","):
                if chain_id not in chain_ids:
                    chain_ids.append(chain_id)

        return assemblies

    def _first_assembly_entries(self):
        """The ``pdbx_struct_assembly_gen`` entries of the first assembly listed."""
        entries = self.cifdict.create_namedtuples("pdbx_struct_assembly_gen")
        return [e for e in entries if e.assembly_id == entries[0].assembly_id]

    def _cif_find_symmetry_info(self):
        """Return the operators of ``pdbx_struct_oper_list`` by their id"""
        if "pdbx_struct_oper_list" not in self.cifdict or self.assembly_dict is None:
            return
        operation_dict = {}
        for entry in self.cifdict.create_namedtuples("pdbx_struct_oper_list"):
            operation_dict[_oper_id(entry.id)] = {
                "type": getattr(entry, "type", None),
                "matrix": np.array(
                    [[getattr(entry, f"matrix{i}{j}") for j in "123"] for i in "123"],
                    dtype=float,
                ),
                "vector": np.array(
                    [getattr(entry, f"vector{i}") for i in "123"], dtype=float
                ),
            }
        return operation_dict

    def _compose_operators(self, op_ids):
        """Return the rotation matrix and the translation vector of operators applied
        from right to left"""
        matrix, vector = np.eye(3), np.zeros(3)
        for op_id in reversed(op_ids):
            if op_id not in self.symmetry_ops:
                raise ValueError(
                    f"Operation id {op_id} not found in listed symmetry ops"
                )
            operation = self.symmetry_ops[op_id]
            matrix = operation["matrix"] @ matrix
            vector = operation["matrix"] @ vector + operation["vector"]
        return matrix, vector

    def _find_chain_placements(self, model):
        """Return (chain, matrix, vector, transform key) for every copy of a chain
        in the first assembly, in the order of the assembly entries. Copies made
        with the same transform share the key."""
        placements = []
        for entry in self._first_assembly_entries():
            entry_chain_ids = entry.asym_id_list.split(",")
            chains = [chain for chain in model if chain.id in entry_chain_ids]
            for op_ids in expand_oper_expression(entry.oper_expression):
                matrix, vector = self._compose_operators(op_ids)
                # by the transform itself: two operator expressions can compose
                # to the same transform
                # (mmCIF gives operators to 10 decimals; 1e-6 tells real
                # rotations apart and absorbs rounding)
                key = tuple(np.round(np.append(np.ravel(matrix), vector), 6))
                placements.extend((chain, matrix, vector, key) for chain in chains)
        return placements

    def _execute_symmetry_operations(self, model):
        """Turn the deposited chains into the first biological assembly.

        One copy of each chain keeps the chain id: the one at the deposited position,
        or the first one if the assembly does not include that position. The other
        copies get new ids.
        """
        if not self.symmetry_ops:
            return
        placements = []
        seen = set()
        for placement in self._find_chain_placements(model):
            chain, _matrix, _vector, key = placement
            # two operators that compose to one transform would stack a second
            # copy on the first, and lose the first from the chain map (#256)
            if (chain.id, key) in seen:
                warnings.warn(
                    f"Chain {chain.id} is placed twice by the same transform in "
                    "the assembly; the second copy is left out."
                )
                continue
            seen.add((chain.id, key))
            placements.append(placement)
        kept = {}
        for i, (chain, matrix, vector, _key) in enumerate(placements):
            if _is_identity(matrix, vector):
                kept.setdefault(chain.id, i)
        for i, (chain, _matrix, _vector, _key) in enumerate(placements):
            kept.setdefault(chain.id, i)

        last_idx = max(letters_to_index(chain.id) for chain in model)
        copies = []
        # transform key: {deposited label chain id: id of its copy in the model},
        # so connection records can be applied to each copy (#256)
        chain_map = {}
        for i, (chain, matrix, vector, key) in enumerate(placements):
            if kept[chain.id] == i:
                chain_map.setdefault(key, {})[chain.id] = chain.id
                continue
            last_idx += 1
            chain_copy = _detached_copy(chain)
            chain_copy.id = index_to_letters(last_idx)
            _transform(chain_copy, matrix, vector)
            copies.append(chain_copy)
            chain_map.setdefault(key, {})[chain.id] = chain_copy.id
        self._assembly_chain_maps[model.get_id()] = chain_map
        # the originals move last, after all copies are made from them
        for i in kept.values():
            _transform(*placements[i][:3])
        for chain_copy in copies:
            model.add(chain_copy)
        if copies:
            warnings.warn(
                f"Added {len(copies)} chain copies of the biological assembly as "
                "specified in mmCIF file."
            )

        model.reset_atom_serial_numbers()

    def _build_structure(self, structure_id):
        """build the structure with structure builder object and mmcif dict"""
        sb = self._structure_builder
        self.model_template = self.create_model_template()
        self._assembly_chain_maps = {}  # model id: {transform: {chain: copy}}

        all_anisou = self.cifdict.create_namedtuples("atom_site_anisotrop")
        if structure_id is None:
            structure_id = self.cifdict["data"]
        sb.init_structure(structure_id)
        sb.init_seg(" ")
        if "cell" in self.cifdict:
            cell_info = self.cifdict.create_namedtuples("cell")[0]
            sb.structure.cell_info = cell_info._asdict()

        selected_chains = None
        if self.assembly_dict is not None:
            sb.structure.assemblies = self.assembly_dict
        if self.assembly_dict is not None and self.use_bio_assembly:
            selected_chains = []
            for chain_list in self.assembly_dict.values():
                selected_chains.extend(chain_list)

        atom_site = self.create_atom_site_entry_dict()
        ##TODO(#68): refactor these nested for loops
        for model_id, entity_dict in atom_site.items():
            model = Model(model_id)
            sb.structure.add(model)
            sb.model = model
            for entity_id, chain_dict in entity_dict.items():
                for chain_id, res_dict in chain_dict.items():
                    if (selected_chains is not None) and (
                        chain_id not in selected_chains
                    ):
                        self.skipped_chain_id.append(chain_id)
                        continue
                    chain = self.model_template[entity_id].copy()
                    if isinstance(chain, PolymerChain):
                        self._set_author_chain(chain, chain_id)
                    if isinstance(chain, Solvent):
                        if not self.include_solvent:
                            self.skipped_chain_id.append(chain_id)
                            continue
                        chain.source = "PDB"
                    sb.model.add(chain)
                    sb.chain = chain
                    # This is the mmCIF label chain id
                    sb.chain.id = chain_id
                    for res_info in res_dict.values():
                        resname = res_info["resname"]
                        res_id = res_info["res_id"]
                        author_seq_id = res_info["author_seq_id"]
                        atoms = res_info["atom_list"]
                        sb.init_residue(resname, *res_id, author_seq_id=author_seq_id)
                        for atom in atoms:
                            sb.add_atom(atom, sb.residue)
                            if atom.orig_serial_number <= len(all_anisou):
                                anisou = all_anisou[atom.orig_serial_number - 1]
                                u = (
                                    anisou.U11,
                                    anisou.U12,
                                    anisou.U13,
                                    anisou.U22,
                                    anisou.U23,
                                    anisou.U33,
                                )
                                atom.set_anisou(np.array(u, "f"))
            if self.use_bio_assembly:
                self._execute_symmetry_operations(sb.model)

        for model in sb.structure:
            for chain in model:
                if isinstance(chain, PolymerChain):
                    chain.reset_disordered_residues()
                    chain.sort_residues()
                elif isinstance(chain, Heterogens):
                    chain.update()
        sb.structure.set_pdb_id(structure_id)
        self.add_cell_and_symmetry_info()
        self.add_connect_record()

    def _set_author_chain(self, chain, label_chain_id):
        """Give a chain copied from its entity's template its own author chain
        id and reported missing residues (#224)."""
        auth_chain_id = self._auth_chain_ids.get(label_chain_id)
        if auth_chain_id is None:
            return
        chain.author_chain_id = auth_chain_id
        chain.reported_missing_res = list(
            self._missing_res_by_auth_chain.get(auth_chain_id) or []
        )

    def add_cell_and_symmetry_info(self):
        cell = self.cifdict.create_namedtuples("cell", single_value=True)
        symmetry = self.cifdict.create_namedtuples("symmetry", single_value=True)

        if not (cell and symmetry and hasattr(symmetry, "space_group_name_H_M")):
            return

        a = float(cell.length_a)
        b = float(cell.length_b)
        c = float(cell.length_c)
        alpha = float(cell.angle_alpha)
        beta = float(cell.angle_beta)
        gamma = float(cell.angle_gamma)
        cell_data = np.array((a, b, c, alpha, beta, gamma), "f")
        spacegroup = symmetry.space_group_name_H_M  # Hermann-Mauguin space-group symbol
        self._structure_builder.set_symmetry(spacegroup, cell_data)

    def add_connect_record(self):
        if "struct_conn" not in self.cifdict:
            return
        struct_conn = self.cifdict.create_namedtuples("struct_conn")
        label_dict = {
            "chain": "ptnr{}_label_asym_id",
            "resname": "ptnr{}_label_comp_id",
            "resseq": "ptnr{}_label_seq_id",
            "atom_id": "ptnr{}_label_atom_id",
            "altloc": "pdbx_ptnr{}_label_alt_id",
        }

        conn_dict = {}
        to_symmetry_copy = {}
        for connect in struct_conn:
            conn_type = connect.conn_type_id
            if conn_type not in conn_dict:
                conn_dict[conn_type] = []
            if _links_symmetry_copies(connect):
                # The partner is a crystallographic copy the model does not hold;
                # applied inside the model it would bond the wrong atoms (#223).
                to_symmetry_copy[conn_type] = to_symmetry_copy.get(conn_type, 0) + 1
                continue
            cur_connect = []
            for i in (1, 2):
                cur_label_dict = {k: v.format(i) for k, v in label_dict.items()}
                record_dict = {
                    k: getattr(connect, v) for k, v in cur_label_dict.items()
                }
                if record_dict["chain"] in self.skipped_chain_id:
                    break
                cur_connect.append(record_dict)
            else:
                conn_dict[conn_type].append(tuple(cur_connect))
        if to_symmetry_copy:
            counts = ", ".join(f"{n} {kind}" for kind, n in to_symmetry_copy.items())
            warnings.warn(
                f"Left out {counts} connection record(s) to a symmetry copy "
                "(ptnr1_symmetry and ptnr2_symmetry differ): the partner is not "
                "in the deposited model."
            )
        if not self._assembly_chain_maps:
            self._structure_builder.set_connect(conn_dict)
            return
        # Each model has its own copies (#256)
        self._structure_builder.share_blank_atoms()
        for model in self._structure_builder.structure:
            chain_map = self._assembly_chain_maps.get(model.get_id())
            if chain_map is None:
                model.set_connect(conn_dict)
            else:
                model.set_connect(_map_records_to_copies(conn_dict, chain_map))
