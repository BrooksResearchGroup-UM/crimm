import warnings
from copy import copy as _shallow_copy
from typing import Dict, List, Tuple

from Bio.Data.PDBData import (
    nucleic_letters_3to1,
    nucleic_letters_3to1_extended,
    protein_letters_3to1_extended,
)
from Bio.PDB import PPBuilder
from Bio.PDB.Chain import Chain as _Chain
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.Seq import Seq

from crimm.StructEntities.Residue import DisorderedResidue

# Biopython pads nucleic residue names to three characters ("DA ", "A  "), but
# residue names in a parsed structure are stripped ("DA", "A").
nucleic_letters_3to1_stripped = {
    k.strip(): v for k, v in nucleic_letters_3to1_extended.items()
}


class BaseChain(_Chain):
    """Base class derived from and Biopython chain object and compatible with
    Biopython's functions"""

    chain_type = "Base Chain"
    _res_repr_str = "Residues"

    def __init__(self, chain_id):
        super().__init__(chain_id)
        # the following attributes are used for topology definitions
        # instantiated but not initiated
        self.undefined_res = None
        self.topo_definitions = None
        self.topology = None
        self.pdbx_description = None

    @property
    def segids(self):
        """Return the list of segids in this chain."""
        segid_set = set()
        for res in self:
            if res.segid is not None and (res.segid not in ("", " ")):
                segid_set.add(res.segid)
        return list(segid_set)

    @property
    def residues(self):
        """Alias for child_list. Returns the list of residues in this chain."""
        return self.child_list

    @property
    def total_charge(self):
        """Return the total charge of the chain."""
        total_charge = 0
        for res in self:
            if res.total_charge is None:
                return None
            total_charge += res.total_charge
        return round(total_charge, 2)

    def sort_residues(self):
        """Update the ordering of the residues in child list by resseq"""
        self.child_list = sorted(self.child_list, key=lambda x: x.id[1:])
        self.child_dict = {res.id: res for res in self.child_list}

    def truncate(self, start=None, end=None):
        """Truncate the chain to the specified start and end residue id in the
        residue list (0-indexed). If start is None, the first residue will be used.
        If end is None, the last residue will be used."""
        if start is None:
            start = 0
        if end is None:
            end = len(self)
        self.sort_residues()
        remove_list = []
        remove_list.extend(self.child_list[:start])
        remove_list.extend(self.child_list[end:])
        for res in remove_list:
            res.detach_parent()
            self.detach_child(res.id)
            if hasattr(self, "het_resseq_lookup"):
                if res.id[1] in self.het_resseq_lookup:
                    self.het_resseq_lookup.pop(res.id[1])
        self.sort_residues()

    def truncate_by_seqid(self, start=None, end=None):
        """Truncate the chain to the specified start and end residue sequence number."""
        if start is None:
            start = self.residues[0].id[1]
        if end is None:
            end = self.residues[-1].id[1]
        start = self._translate_id(start)
        end = self._translate_id(end)
        if start not in self.child_dict:
            raise ValueError(f"Start residue {start} not found in the chain.")
        if end not in self.child_dict:
            raise ValueError(f"End residue {end} not found in the chain.")
        start = self.child_dict[start].id
        end = self.child_dict[end].id
        if start > end:
            raise ValueError(
                f"Start residue {start} is greater than end residue {end}."
            )
        remove_list = []
        for res in self.child_list:
            if res.id < start or res.id > end:
                remove_list.append(res)
        for res in remove_list:
            res.detach_parent()
            self.detach_child(res.id)
            if hasattr(self, "het_resseq_lookup"):
                if res.id[1] in self.het_resseq_lookup:
                    self.het_resseq_lookup.pop(res.id[1])
        self.sort_residues()

    def get_top_parent(self):
        if self.parent is None:
            return self
        return self.parent.get_top_parent()

    def reset_atom_serial_numbers(self, include_alt=True, reset_current_only=False):
        """Reset all atom serial numbers in the encompassing entity (the parent
        structure and/or model, if they exist) starting from 1. If include_alt
        is True, the disordered atoms will be expanded and the altloc will be
        included in the serial number. If reset_current_only is True, the serial
        numbers will be reset for the entity itself, otherwise, the top parent
        will be searched for the reset."""
        top_parent = self.get_top_parent()
        if top_parent is not self and not reset_current_only:
            top_parent.reset_atom_serial_numbers(include_alt=include_alt)
            return
        # no parent, reset the serial number for the entity itself
        i = 1
        for atom in self.get_atoms(include_alt=include_alt):
            atom.set_serial_number(i)
            i += 1

    ## TODO(#69): move this to the structure builder
    def _disordered_reset_residue(self, disordered_residue):
        """Select the alternative that holds the first altloc label (usually A).
        All alternatives share the wrapper's id, so the id cannot choose (#153)."""

        def first_label(child):
            labels = [
                atom.get_altloc()
                for atom in child.get_unpacked_list()
                if atom.get_altloc().strip()
            ]
            return min(labels) if labels else "~"

        resname = min(
            disordered_residue.child_dict,
            key=lambda name: first_label(disordered_residue.child_dict[name]),
        )
        disordered_residue.disordered_select(resname)
        self._disordered_reset_atom(disordered_residue.selected_child)

    def _disordered_reset_atom(self, residue):
        for atom in residue.get_unpacked_list():
            if atom.is_disordered() == 2:
                first_alt = sorted(atom.child_dict)[0]
                atom.disordered_select(first_alt)

    def reset_disordered_residues(self):
        """Reset the selected child of all disordered residues to the first
        residue (alt loc A) supplied by PDB."""
        for res in self:
            if isinstance(res, DisorderedResidue):
                self._disordered_reset_residue(res)
            elif res.disordered == 1:
                self._disordered_reset_atom(res)

    def __repr__(self):
        """Return the chain identifier."""
        segids = ", ".join(self.segids)
        if len(segids) == 0:
            return f"<{self.chain_type} id={self.get_id()} {self._res_repr_str}={len(self)}>"
        return f"<{self.chain_type} id={self.get_id()} {self._res_repr_str}={len(self)} segids={segids}>"

    def expanded_view(self):
        """Print the expanded view of the chain."""
        repr_str = repr(self)
        if (resnames := getattr(self, "resnames", None)) is not None:
            repr_str += f"\n  Residue ID(s): {resnames}"
        if (descr := getattr(self, "pdbx_description", None)) is not None:
            repr_str += f"\n  Description: {descr}"
        return repr_str

    def _ipython_display_(self):
        if len(self) != 0:
            from IPython.display import display

            from crimm.Visualization import show

            display(show(self))
        print(self.expanded_view())

    def get_atoms(self, include_alt=False):
        """Return a generator of all atoms from this chain. If include_alt is True, the
        disordered residues will be expanded and altloc of disordered atoms will be included."""
        if include_alt:
            all_res = self.get_unpacked_list()
        else:
            all_res = self.child_list
        for res in all_res:
            yield from res.get_atoms(include_alt=include_alt)

    def is_continuous(self):
        """Not implemented in BaseChain. Implementation varies depending on the
        child class"""
        raise NotImplementedError


class Chain(BaseChain):
    """
    General/Unspecified Chain object based on Biopython Chain
    """

    chain_type = "Chain"

    ## TODO(#76): Implement hetflag check for florescence proteins (chromophore residues)
    def __init__(self, chain_id: str):
        super().__init__(chain_id)
        self._ppb = PPBuilder()
        # There is no way to distinguish the type of the chain. Hence, the
        # nucleic letter codes are limited to the standard RNA and DNA names
        self.letter_3to1_dict = {
            **protein_letters_3to1_extended,
            **{v: v for v in nucleic_letters_3to1_extended.values()},
            **{k.strip(): v for k, v in nucleic_letters_3to1.items()},
        }
        self.het_resseq_lookup = {}

    # Mutable attributes that a copy gets its own shallow copy of (#213)
    _copied_attributes = ("undefined_res",)

    def copy(self):
        """Copy the chain and its residues.

        The copy gets its own residue lookup (``het_resseq_lookup``) and its own
        copies of the lists and dicts in ``_copied_attributes``, so adding a
        residue to one chain does not change residue lookup in the other (#213).
        """
        shallow = _shallow_copy(self)
        shallow.child_list = []
        shallow.child_dict = {}
        shallow.xtra = _shallow_copy(self.xtra)
        shallow.het_resseq_lookup = {}
        for name in self._copied_attributes:
            value = getattr(self, name, None)
            if value is not None:
                setattr(shallow, name, _shallow_copy(value))
        shallow.detach_parent()
        for child in self.child_list:
            shallow.add(child.copy())
        return shallow

    def add(self, residue):
        """Add a child to the Entity. Overwrite the Biopython Chain.add method"""
        entity_id = residue.get_id()
        hetflag, resseq, icode = entity_id
        if self.has_id(entity_id):
            raise PDBConstructionException(f"{entity_id} defined twice")
        residue.set_parent(self)
        self.child_list.append(residue)
        self.child_dict[entity_id] = residue
        if hetflag.startswith("H_"):
            self.het_resseq_lookup[resseq] = entity_id
        if icode != " ":
            self.het_resseq_lookup[resseq] = entity_id

    def _translate_id(self, id):
        """Translate sequence identifier to tuple form (PRIVATE).

        A residue id is normally a tuple (hetero flag, sequence identifier,
        insertion code). The _translate_id method first looks up if there is a
        heterogen residue with the resseq id, if not, it translates the
        sequence identifier to the (" ", sequence identifier, " ") tuple.

        Arguments:
         - id - int, residue resseq

        """
        if id in self.het_resseq_lookup:
            return self.het_resseq_lookup[id]
        if isinstance(id, int):
            id = (" ", id, " ")
        return id

    def get_disordered_res(self):
        disordered_res = []
        for res in self:
            if isinstance(res, DisorderedResidue):
                disordered_res.append(res)
        return disordered_res

    def get_segments(self):
        """
        Build polypeptide segments based on C-N distance criterion
        """
        # This will detect the gap in chain better than using residue sequence
        # numbering
        return self._ppb.build_peptides(self, aa_only=False)

    def extract_segment_seq(self):
        """
        Extract sequence from the residues that are present in chain. Residues that
        have missing C and N backbone atoms are skipped.
        """
        seq = Seq("")
        for segment in self.get_segments():
            seq += segment.get_sequence()
        return seq

    def extract_present_seq(self):
        """
        Extract sequence from the residues that are present in chain, regardless
        of any missing atom or even empty residues.
        """
        seq = Seq("")
        for res in sorted(self, key=lambda x: x.id[1:]):
            if len(res.child_list) == 0:
                continue
            if res.resname not in self.letter_3to1_dict:
                one_letter_code = "X"
            else:
                one_letter_code = self.letter_3to1_dict[res.resname]
            seq += one_letter_code
        return seq

    def is_continuous(self):
        """
        Check if the chain is continuous (no gaps). Missing segments on
        the C and N terminals will be ignored.
        """
        segments = self.get_segments()
        # If the strucutures C-N distance are all within the criterion,
        # it is continuous
        return len(segments) == 1


class PolymerChain(Chain):
    """
    A derived Chain class for holding only polypeptide or nucleotide residues with
    sequence id reset to be continuous and start from 1 (MMCIF standard).
    Author reported canonical sequence and missing residues are required for its
    construction.
    This is the default class for polypeptide and polynucleotide parsed from mmCIF.
    """

    _copied_attributes = (
        "undefined_res",
        "reported_res",
        "reported_missing_res",
        "seq_lookup",
    )

    def __init__(
        self,
        chain_id: str,
        entity_id: int,
        author_chain_id: str,
        chain_type: str,
        known_sequence: str,
        canon_sequence: str,
        reported_res: List[Tuple[int, str]],
        reported_missing_res: List[Tuple[int, str]] = None,
    ):
        """
        Attributes:
            instance_attribute (str): The instance attribute
        """
        if chain_id is None:
            chain_id = entity_id
        super().__init__(chain_id)
        self.entity_id = entity_id
        self.author_chain_id = author_chain_id
        self.chain_type = chain_type[0].upper() + chain_type[1:]
        self.reported_res = reported_res
        if reported_missing_res is None:
            reported_missing_res = []
        self.reported_missing_res = reported_missing_res
        self.known_seq = Seq(known_sequence)
        self.can_seq = Seq(canon_sequence)
        self.seq_lookup: Dict[int, Tuple[str, int, str]] = {}
        if len(self.reported_res) != len(self.can_seq):
            warnings.warn(
                "Total number of reported residues do not match with the "
                "length of reported canonical sequence."
            )
        if self.chain_type == "Polypeptide(L)":
            self.letter_3to1_dict = protein_letters_3to1_extended
        else:
            self.letter_3to1_dict = {
                **{v: v for v in nucleic_letters_3to1_stripped.values()},
                **nucleic_letters_3to1_stripped,
            }

    def __contains__(self, id):
        return super().__contains__(id) or id in self.het_resseq_lookup

    def __getitem__(self, id):
        # Translate the sequence id to the tuple form. We rely on the one-to-one
        # correspendence here
        if id in self.het_resseq_lookup:
            id = self.het_resseq_lookup[id]
        return super().__getitem__(id)

    @property
    def seq(self):
        """
        Get the current sequence from the present residues only
        """
        return self.extract_present_seq()

    @property
    def missing_res(self):
        """
        Get the current missing residues in the chain.
        Currently present residues will be compared to the the list of author-
        reported residues to determine the missing ones.
        """
        present_res = set()
        for res in self:
            if isinstance(res, DisorderedResidue):
                # Record both residues as present from the disordered residue
                for resname, child_res in res.child_dict.items():
                    _, resseq, _ = child_res.get_id()
                    present_res.add((resseq, resname))
            else:
                if res.resname in ("HSP", "HSE", "HSD"):
                    # HIS residues are reported as HSP, HSE, HSD in CHARMM force field
                    resname = "HIS"
                else:
                    resname = res.resname
                _, resseq, _ = res.get_id()
                present_res.add((resseq, resname))

        missing_res = []
        for i, reported in self.reported_res:
            if (i, reported) not in present_res:
                missing_res.append((i, reported))

        return missing_res

    @property
    def masked_seq(self):
        """
        Get a sequence masked with '-' for any residue that is missing CA and N
        backbone atoms
        """
        if len(self.missing_res) == 0:
            missing_res_ids = []
        else:
            missing_res_ids = list(zip(*self.missing_res))[0]
        return MaskedSeq(missing_res_ids, self.can_seq, self.reported_res[0][0])

    @property
    def gaps(self):
        """
        Group gap residues into sets for comparison purposes
        """
        missing_res = self.missing_res
        gaps = []
        if len(missing_res) == 0:
            return gaps

        prev_idx = missing_res[0][0]
        cur_set = set()
        for idx, _res_name in missing_res[1:]:
            cur_set.add(prev_idx)
            if idx - prev_idx > 1:
                gaps.append(cur_set)
                cur_set = set()
            prev_idx = idx
        cur_set.add(prev_idx)
        gaps.append(cur_set)
        return gaps

    def find_het_by_resseq(self, resseq):
        """Return a list of heterogens for a residue seq id."""
        modified_het_ids = []
        for res in self:
            if resseq == res.id[1]:
                modified_het_ids.append(res.id)
        return modified_het_ids

    def truncate_missing_terminal(self):
        """Remove the missing residues in reported_res list and the sequence info"""
        bg, end = 1, len(self.can_seq)
        keep_bg = None
        keep_end = None
        terminal_gaps = False
        for gap in self.gaps:
            if bg in gap:
                terminal_gaps = True
                keep_bg = len(gap)
            elif end in gap:
                terminal_gaps = True
                keep_end = -len(gap)
        if not terminal_gaps:
            return
        self.reported_res = sorted(self.reported_res)[keep_bg:keep_end]
        self.can_seq = self.can_seq[keep_bg:keep_end]
        known_seq = self.known_seq
        self.known_seq = known_seq.rstrip(known_seq[keep_end:]).lstrip(
            known_seq[:keep_bg]
        )

    def is_continuous(self):
        """
        Check if the chain is continuous (no gaps). Missing segments on
        the C and N terminals will be ignored.
        """
        segments = self.get_segments()
        if len(segments) == 1:
            # If the strucuture's C-N distances are all within the criterion,
            # it is continuous
            return True

        # If not, we also check the sequence here, because after copying gap residues, C-N
        # distance might be very large before structure minimizations.
        sequence_segments = [seq for seq in self.masked_seq.split("-") if len(seq) > 0]
        return len(sequence_segments) == 1


class Heterogens(BaseChain):
    """A chain of heterogens."""

    chain_type = "Heterogens"
    _res_repr_str = "Molecules"

    def __init__(self, chain_id):
        super().__init__(chain_id)
        self.resnames = None

    def update(self):
        """Update the pdbx_description if only one heterogen exists.
        The description will be assigned directly to that molecule"""
        if len(self) != 1 or self.pdbx_description is None:
            return
        self.child_list[0].pdbx_description = self.pdbx_description


class Ligand(Heterogens):
    """A chain of ligands."""

    chain_type = "Ligand"


class Macrolide(BaseChain):
    chain_type = "Macrolide"


class Oligosaccharide(BaseChain):
    chain_type = "Oligosaccharide"


class Solvent(BaseChain):
    chain_type = "Solvent"
    _res_repr_str = "Molecules"
    # The source of the solvent, e.g. PDB (crystallographic) or generated (modeled).
    source: str = None


class CoSolvent(Heterogens):
    chain_type = "CoSolvent"
    _res_repr_str = "Molecules"


class Ion(BaseChain):
    chain_type = "Ion"
    _res_repr_str = "Ions"
    source: str = None


class Glycosylation(BaseChain):
    chain_type = "Glycosylation"


class NucleosidePhosphate(Heterogens):
    chain_type = "NucleosidePhosphate"


class MaskedSeq(Seq):
    """
    A sequence masked with '-' for any missing residues for visualization purposes.
    The masked sequence is constructed from a PolymerChain class where missing
    residues are reported. The sequence that is missing will be printed in red
    if the show() method is called.
    """

    RED = "\033[91m"
    ENDC = "\033[0m"

    def __init__(self, missing_res_ids, can_seq, seq_start, length=None):
        self.color_coded_seq = ""
        masked_seq = ""
        for i, code in enumerate(can_seq, start=seq_start):
            if i in missing_res_ids:
                self.color_coded_seq += f"{self.RED}{code}{self.ENDC}"
                masked_seq += "-"
            else:
                self.color_coded_seq += code
                masked_seq += code
        super().__init__(masked_seq, length)
        self.is_matched = self.check_with_can_seq(can_seq)

    def check_with_can_seq(self, can_seq):
        """Check if the MaskedSequence matches with the canonical sequence for the
        present residues. Unidentified residues on canonical sequence will be
        skipped for the check."""
        msg = "Canonical sequence and masked sequence mismatch!"
        if len(self) != len(can_seq):
            warnings.warn(msg)
            return False
        for masked_char, char in zip(self, can_seq):
            if masked_char != char and masked_char != "-" and char != "X":
                warnings.warn(msg)
                return False
        return True

    def show(self):
        """Display the entire sequence where the missing residues are colored
        in red."""
        print(self.color_coded_seq)


def convert_chain(chain: _Chain):
    """Convert a Biopython Chain class to general Chain"""
    pchain = Chain(chain.id)
    pchain.set_parent(chain.parent)
    for res in chain:
        res = res.copy()
        pchain.add(res)
    chain.detach_parent()
    return pchain
