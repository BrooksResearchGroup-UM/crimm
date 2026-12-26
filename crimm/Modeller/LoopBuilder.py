import json
import warnings

import numpy as np
import requests
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq
from scipy.spatial import cKDTree

from crimm.Fetchers import fetch_alphafold, fetch_rcsb, uniprot_id_query
from crimm.Modeller.TopoLoader import ResidueTopologySet
from crimm.StructEntities.Chain import PolymerChain
from crimm.Superimpose.ChainSuperimposer import (
    ChainSuperimposer,
    set_internal_open_gap_score,
)


def find_gaps_within_range(gaps, segment):
    in_range = []
    for gap in gaps:
        if gap.issubset(segment):
            in_range.append(gap)
    return in_range


def find_gaps_range_overlap(gaps, segment):
    overlaps = []
    for gap in gaps:
        if segment.intersection(gap):
            overlaps.append(gap)
    return overlaps


def find_segment_offsets(chainA_seq, chainB_seq):
    aligner = PairwiseAligner()
    set_internal_open_gap_score(aligner, -100)
    align = aligner.align(chainA_seq, chainB_seq)[0]
    chainA_aligned, chainB_aligned = align.aligned + 1  # resseq is 1-indexed
    offsets = (chainB_aligned - chainA_aligned)[:, 0]
    offset_dict = {
        range(*segmentA): offset for segmentA, offset in zip(chainA_aligned, offsets)
    }
    return offset_dict


def find_gap_offsets(gaps, segment_offset_dict):
    gap_offset_dict = {}
    for segment, offset in segment_offset_dict.items():
        segment = set(segment)
        gaps_in_range = find_gaps_within_range(gaps, segment)
        gap_offset_dict.update({tuple(gap): offset for gap in gaps_in_range})
        for gap in gaps_in_range:
            gaps.remove(gap)
        if len(gaps) == 0:
            break
    return gap_offset_dict


def translate_gap_ids(chainA, chainB):
    """Translate gap ids from chainA to chainB based on their canonical sequences
    alignment"""
    if chainA.can_seq == chainB.can_seq:
        rp_gap = translate_gaps_with_identical_seqs(chainA, chainB)
        translated = {tuple(sorted(gap)): tuple(sorted(gap)) for gap in rp_gap}
        return translated

    segment_offsets = find_segment_offsets(chainA.can_seq, chainB.can_seq)
    gap_offsets = find_gap_offsets(chainA.gaps, segment_offsets)
    translated = {}
    for gap_A, offset in gap_offsets.items():
        translated_gap_A = {resseq + offset for resseq in gap_A}
        if find_gaps_range_overlap(chainB.gaps, translated_gap_A):
            continue
        translated[tuple(sorted(gap_A))] = tuple(sorted(translated_gap_A))
    return translated


def translate_gaps_with_identical_seqs(chainA, chainB):
    model_chain_gaps = chainA.gaps
    template_chain_gaps = chainB.gaps
    translated = []
    i, j = 0, 0

    while i < len(model_chain_gaps) and j < len(template_chain_gaps):
        # gap of the model chain
        m_gap = model_chain_gaps[i]
        # start idx of the gap
        m_start = min(m_gap)
        # gap of the template chain
        t_gap = template_chain_gaps[j]
        # end idx of the gap
        t_end = max(t_gap)

        ################# Possible Scenarios for t_gap and m_gap ###################
        #   ---------------[cur t_gap]------[next t_gap]-------  t_gap positions
        # 1 ---------[cur m_gap]-------------------------------  overlap
        # 2 --------------------[cur m_gap]--------------------  overlap
        # 3 ----------------------------[cur m_gap]------------  m_start > p_end
        # 4 ---[cur m_gap]---------[next m_gap]----------------  repair cur m_gap
        ############################################################################

        # If gaps overlap, move on to the next gap for both (e.g 1 and 2)
        if m_gap.intersection(t_gap):
            i += 1
            j += 1
        # If the p_gap ends before the current model_gap,
        # move on to the next t_gap (e.g 3)
        elif m_start > t_end:
            j += 1
        # Otherwise, current model_gap can be fixed by the template_chain,
        # and move on to the next m_gap (e.g. 4)
        else:
            translated.append(m_gap)
            i += 1

    # If there are left-over gaps from receiving chain after going over
    # the last gap of providing chain, these gaps can all be repaired.
    if i < len(model_chain_gaps):
        translated.extend(model_chain_gaps[i:])
    return translated


def report_loops(chain: PolymerChain):
    """Describe the internal gaps of a chain for :class:`ArcLoopBuilder`: the
    anchor (residue before the gap) and target (residue after it) backbone
    coordinates, the missing residue names and their resseqs. Missing termini
    have nothing to bridge and are left out."""
    res_dict = dict(chain.missing_res)
    loops = []
    for gap in chain.gaps:
        res_ids = sorted(gap)
        # by sequence number, so a modified (heterogen) neighbor is found too
        if res_ids[0] - 1 not in chain or res_ids[-1] + 1 not in chain:
            continue  # a missing terminus
        anchor, target = chain[res_ids[0] - 1], chain[res_ids[-1] + 1]
        for residue, names in ((anchor, ("C", "CA")), (target, ("N", "CA"))):
            absent = [name for name in names if name not in residue]
            if absent:
                raise ValueError(
                    f"Residue {residue.resname} {residue.id[1]} next to the gap "
                    f"{res_ids[0]}-{res_ids[-1]} lacks backbone atom(s) {absent}"
                )
        missing_res = [res_dict[res_id] for res_id in res_ids]
        loops.append(
            {
                "anchor": {"C": anchor["C"].coord, "CA": anchor["CA"].coord},
                "anchor_atoms": _heavy_atom_coords(anchor),
                "anchor_id": anchor.id,
                "loop_res_ids": res_ids,
                "loop": missing_res,
                "target": {"N": target["N"].coord, "CA": target["CA"].coord},
                "target_atoms": _heavy_atom_coords(target),
                "target_id": target.id,
            }
        )
    return loops


def _heavy_atom_coords(residue):
    """{atom name: coordinates} of a residue's heavy atoms."""
    return {
        atom.get_id(): atom.coord
        for atom in residue.get_atoms()
        if (atom.element or atom.get_id()[0]) != "H"
    }


def _clean_sequence(sequence):
    """One-letter sequence without whitespace, upper case; rejects other characters."""
    seq = "".join(str(sequence).split()).upper()
    if not seq or not seq.isalpha():
        raise ValueError(f"Not a one-letter sequence: {sequence!r}")
    return seq


def _parse_pdbids(pdbids):
    """{PDBID: [chain ids] or None} from "1ABC", "1ABC.A", "1ABC_A", a list or a dict."""
    if isinstance(pdbids, dict):
        return {
            str(k).upper(): (
                None if v is None else [v] if isinstance(v, str) else list(v)
            )
            for k, v in pdbids.items()
        }
    if isinstance(pdbids, str):
        pdbids = [pdbids]
    entries = {}
    for item in pdbids:
        item = str(item).strip()
        pdbid, _, chain_id = item.replace("_", ".").partition(".")
        pdbid = pdbid.upper()
        if len(pdbid) != 4:
            raise ValueError(f"Not a PDB ID: {item!r}")
        if not chain_id:
            entries[pdbid] = None
        elif entries.get(pdbid, []) is not None:
            entries.setdefault(pdbid, []).append(chain_id)
    return entries


def _load_template_chain(template):
    """Return (first polymer chain, structure id) from a file path or crimm entity."""
    import os

    from crimm.StructEntities.Chain import BaseChain

    if isinstance(template, (str, os.PathLike)):
        path = os.fspath(template)
        if not path.lower().endswith((".cif", ".mmcif")):
            raise ValueError(
                f"{path}: only mmCIF templates can be read directly, because the "
                "template needs a sequence. For a PDB file, load it, run "
                "crimm.Utils.StructureUtils.renumber_by_sequence and pass the chain."
            )
        from crimm.IO.MMCIFParser import MMCIFParser

        structure = MMCIFParser(QUIET=True).get_structure(path)
        entity, structure_id = structure, os.path.basename(path)
    else:
        entity = template
        top = template.get_top_parent() if hasattr(template, "get_top_parent") else None
        structure_id = getattr(top, "id", None) or getattr(template, "id", "template")
    if isinstance(entity, BaseChain):
        chains = [entity]
    else:
        level = getattr(entity, "level", None)
        if level == "S":
            entity = entity.child_list[0]
        chains = list(entity)
    for chain in chains:
        if isinstance(chain, PolymerChain) and chain.can_seq:
            return chain, structure_id
    raise ValueError(f"No polymer chain with a sequence found in {template}.")


class ChainLoopBuilder:
    """
    loop modeller for PDB protein structures by homology modeling
    """

    # C-N distance (Å) above which a copied gap is reported as not joined.
    junction_warn = 2.0

    def __init__(
        self,
        model_chain: PolymerChain,
        model_can_seq=None,
        pdbid=None,
        inplace=False,
        uniprot_id=None,
    ):
        """
        Args:
            model_chain: the chain to be repaired
            model_can_seq (optional): the canonical sequence of the chain.
                If not provided, it will be assumed to be the canonical sequence
                parsed from mmcif file.
            pdbid (optional): the PDB ID of the chain. If not provided, it will
                look up the PDB ID from the chain's top parent
                (model or structure containing the chain).
            inplace: if True, the model_chain will be modified in place. Default
                is False.
            uniprot_id (optional): UniProt accession of the chain, used by
                build_from_alphafold() instead of looking it up from the PDB ID.
                Give this for chains that do not come from the PDB.
        """
        if not inplace:
            self.model_chain = model_chain.copy()
        else:
            self.model_chain = model_chain
        if model_can_seq is not None:
            self.model_can_seq = model_can_seq
        else:
            self.model_can_seq = model_chain.can_seq
        self.repaired_gaps = []
        self.repaired_residues = {}
        self.imposer = ChainSuperimposer()
        self.template_chain = None
        self.template_can_seq = None
        self.translated_ids = None
        self.query_results = None
        self.uniprot_id = uniprot_id
        self.build_report = []
        self.pdbid = pdbid
        if self.pdbid is None:
            if (parent := (model_chain.get_top_parent())).level == "S":
                self.pdbid = parent.id
            elif (
                parent := model_chain.get_top_parent()
            ).level == "M" and parent.pdb_id is not None:
                self.pdbid = parent.pdb_id
            elif uniprot_id is None:
                warnings.warn(
                    f"PDB ID not set for {model_chain}! "
                    "Make sure the chain is loaded from a MMCIF file or from fetch() "
                    "to have the PDB ID correctly parsed, or set the PDB ID manually."
                )

        if self.model_can_seq is None:
            raise AttributeError("Canonical sequence is required to repair loops")

    def set_template_chain(self, template_chain: PolymerChain):
        """
        Set the template chain for copying the coordinates of loop residues from
        """
        self.template_chain = template_chain
        self.template_can_seq = template_chain.can_seq
        if self.template_can_seq is None:
            raise AttributeError(
                f"Canonical sequence does not exist for {template_chain}! "
                "Make sure the chain is loaded from a MMCIF file or from fetch() "
                "to have the canonical sequence correctly parsed."
            )

        self.translated_ids = translate_gap_ids(self.model_chain, self.template_chain)

    def superimpose_two_chains(self, on_atoms="backbone"):
        """
        Impose template chain onto modeling chain
        Return the RMSD value
        """

        if not hasattr(self, "template_chain"):
            raise AttributeError(
                "Template chain not set! Use set_template_chain() to load template first"
            )

        self.imposer.set_chains(
            self.model_chain, self.template_chain, on_atoms=on_atoms
        )
        self.imposer.apply_transform(self.template_chain)
        return self.imposer.rms

    def _copy_gap_residues(self, gap, residues):
        # gap is a set and has to be sorted before calculated the idx for
        # insertion. Otherwise, it would mess up the residue sequence in
        # the structure

        residues = sorted(residues, key=lambda x: x.id[1])
        gap = sorted(gap)

        for i, res in zip(gap, residues):
            hetflag = res.id[0]
            res.id = (hetflag, i, " ")
            # i in insert refer to child list index, thus use i-1 here
            self.model_chain.add(res)
        self.model_chain.sort_residues()
        self.repaired_gaps.append(tuple(gap))

    def get_repair_residues_from_template(
        self,
        rmsd_threshold=None,
    ):
        """
        Find repairable residue for model_chain from template_chain gaps.
        """
        if not hasattr(self, "template_chain"):
            raise AttributeError(
                "Template chain not set!Use set_template_chain() to load template first"
            )

        rmsd_qualified = {}
        self.unanchored_gaps = []
        for gap, template_resseqs in self.translated_ids.items():
            try:
                self.imposer.set_around_gap(
                    self.model_chain, self.template_chain, gap, cutoff=5
                )
            except ValueError:
                # no residue present in both chains to superimpose on
                self.unanchored_gaps.append(gap)
                continue
            self.imposer.apply_transform(self.template_chain)
            rmsd = self.imposer.rms
            if rmsd_threshold is not None and rmsd > rmsd_threshold:
                warnings.warn(
                    f"RMSD ({rmsd}) of superposition around gap {gap} is "
                    f"higher than the threshold {rmsd_threshold}. "
                    "Repair not applied!"
                )
                continue

            available_residues = []
            for i in template_resseqs:
                resseq = int(i)
                if resseq not in self.template_chain:
                    break
                available_residues.append(self.template_chain[resseq].copy())

            if len(available_residues) != len(template_resseqs):
                continue

            rmsd_qualified[gap] = {"residues": available_residues, "rmsd": rmsd}

        return rmsd_qualified

    def highlight_repaired_gaps(self, color="green", add_licorice=False):
        """
        Highlight the repaired gaps with color (default: cyan)
        """
        from crimm.Visualization import get_viewer

        fixed_res = []
        for res_list in self.repaired_gaps:
            for res_seq in res_list:
                fixed_res.append(self.model_chain[res_seq])
        if len(fixed_res) < 5:
            add_licorice = True  # cartoon will not render if there are too few residues
        view = get_viewer()
        view.load_entity(self.model_chain)
        view.highlight_residues(fixed_res, color=color, add_licorice=add_licorice)

        return view

    def show_gaps(self):
        """
        Highlight the residues on the gap edges with color (default: red)
        """
        if len(self.model_chain.gaps) == 0:
            warnings.warn(f"No gap found in {self.model_chain}!")
        from crimm.Visualization import get_viewer

        view = get_viewer()

        view.load_entity(self.model_chain)
        view.subdue_all_entities()
        rgb_red = [1, 0, 0]
        line_width = 0.5
        for gap in self.model_chain.gaps:
            # Center on the gap by selecting the terminal residues around the gap
            if (st := min(gap) - 1) in self.model_chain and (
                end := max(gap) + 1
            ) in self.model_chain:
                st_coord = self.model_chain[st]["CA"].coord
                end_coord = self.model_chain[end]["CA"].coord
                arrow_name = f"gap:{st + 1}-{end - 1}"
                view.add_arrow(st_coord, end_coord, rgb_red, line_width, arrow_name)

        return view

    def show(self, **kwargs):
        """Show the model and template chains with the active visualization backend.

        kwargs (``width``, ``height``) go to :func:`crimm.Visualization.show_multiple`.
        """
        from crimm.Visualization import show_multiple

        return show_multiple([self.model_chain, self.template_chain], **kwargs)

    @staticmethod
    def _build_seq_query(
        seq_string, max_num_match, identity_score_cutoff, uniprot_id=None
    ):
        """
        Args:
            seq_string: str
            max_num_match: int
            identity_score_cutoff: float (from 0 to 1)
            uniprot_id: if given, keep only polymer entities mapped to this
                UniProt accession
        """
        query = {
            "type": "terminal",
            "service": "sequence",
            "parameters": {
                "evalue_cutoff": 1,
                "identity_cutoff": identity_score_cutoff,
                "sequence_type": "protein",
                "value": seq_string,
            },
        }
        if uniprot_id is not None:
            accession = {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers."
                    "reference_sequence_identifiers.database_accession",
                    "operator": "exact_match",
                    "value": str(uniprot_id).strip().upper(),
                },
            }
            query = {
                "type": "group",
                "logical_operator": "and",
                "nodes": [query, accession],
            }
        query_dict = {
            "query": query,
            "request_options": {
                "scoring_strategy": "sequence",
                "paginate": {"start": 0, "rows": max_num_match},
            },
            "return_type": "polymer_instance",
        }

        return query_dict

    def query_seq_match(
        self, max_num_match, identity_score_cutoff, sequence=None, uniprot_id=None
    ):
        """
        Make RCSB PDB query for protein sequence

        :param max_num_match : maximum number of top matches returned.
        :param identity_score_cutoff: lowest identity score accepted
        :param sequence: one-letter query sequence; default: the chain's
            canonical sequence
        :param uniprot_id: keep only hits mapped to this UniProt accession
        :rtype retults : dict consists (sequence_matching_score, PDB_ID, entity_ID)
        """
        if sequence is None:
            seq_string = str(self.model_can_seq)
        else:
            seq_string = _clean_sequence(sequence)
        json_q = ChainLoopBuilder._build_seq_query(
            seq_string, max_num_match, identity_score_cutoff, uniprot_id=uniprot_id
        )
        # entry point of rcsb.org for advancced search
        url = "https://search.rcsb.org/rcsbsearch/v2/query?"
        response = requests.post(url, json=json_q, timeout=500)
        if getattr(response, "status_code", 200) == 204:
            # RCSB answers "204 No Content" when nothing matches
            return {}
        r_dict = json.loads(response.text)

        if "result_set" not in r_dict:
            raise ValueError(
                "Query on the sequence did not return "
                f"the requested information. {response}"
            )

        results = {}
        for entry in r_dict["result_set"]:
            pdb_id, chain_id = entry["identifier"].split(".")
            if pdb_id == self.pdbid:
                continue
            if entry["score"] not in results:
                results[entry["score"]] = {}
            if pdb_id not in results[entry["score"]]:
                results[entry["score"]][pdb_id] = []
            results[entry["score"]][pdb_id].append(chain_id)
        return results

    @staticmethod
    def get_templates(query_results: dict, local_entry_point: str):
        """
        Return a generator of all template chains from the query result dict
        """
        for entity_dict in query_results.values():
            yield from ChainLoopBuilder._iter_pdb_templates(
                entity_dict, local_entry_point
            )

    @staticmethod
    def _iter_pdb_templates(entries: dict, local_entry_point=None):
        """Yield (pdbid, chain) for {pdbid: [chain ids] or None}; None means
        every polypeptide chain of the first model. Entries or chains that
        cannot be loaded are skipped with a warning."""
        for pdbid, chain_ids in entries.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    first_model = fetch_rcsb(
                        pdbid,
                        use_bio_assembly=False,
                        include_solvent=False,
                        local_entry=local_entry_point,
                        first_model_only=True,
                    )
            except Exception as exc:  # network, missing file, parse error
                warnings.warn(f"Template {pdbid} skipped: could not load it ({exc}).")
                continue
            if chain_ids is None:
                chain_ids = [
                    chain.id
                    for chain in first_model
                    if getattr(chain, "chain_type", None) == "Polypeptide(L)"
                ]
            for chain_id in chain_ids:
                if chain_id not in first_model:
                    warnings.warn(
                        f"Template {pdbid} has no chain {chain_id}; chain IDs are "
                        "label_asym_id, as in RCSB polymer instance IDs "
                        f"(available: {[c.id for c in first_model]})."
                    )
                    continue
                yield (pdbid, first_model[chain_id])

    def _reject_by_rmsd(self, overall_rmsd_threshold):
        if overall_rmsd_threshold is not None:
            rms = self.superimpose_two_chains()
            if rms > overall_rmsd_threshold:
                return True
        return False

    def _update_candidates(self, cur_repairables, candidates, pdbid):
        for gap_key, info_dict in cur_repairables.items():
            if gap_key not in candidates or (
                candidates[gap_key]["rmsd"] > info_dict["rmsd"]
            ):
                info_dict["structure_id"] = pdbid
                candidates[gap_key] = info_dict

    def build_from_homology(
        self,
        max_num_match=10,
        identity_score_cutoff=0.95,
        rmsd_threshold=None,
        overall_rmsd_threshold=None,
        local_entry_point=None,
        sequence=None,
        uniprot_id=None,
        include_terminal=True,
        allow_mismatch=False,
    ):
        """Build the missing loops of the model chain from homology models from
        PDB. Seqeunce search query is performed first to find the closest homology
        models based on sequence identity scores.

        Args:
            max_num_match: number of top search hits (polymer instances) to try.
            identity_score_cutoff: lowest sequence identity of a hit (0 to 1).
            rmsd_threshold: skip a gap if the superposition RMSD of the residues
                around it is above this value (Å).
            overall_rmsd_threshold: skip a template whose whole-chain
                superposition RMSD is above this value (Å).
            local_entry_point: path of a local PDB mmCIF archive; default rcsb.org.
            sequence: one-letter sequence to search with instead of the chain's
                canonical sequence, e.g. a construct or a related sequence.
            uniprot_id: keep only hits whose PDB entity is mapped to this
                UniProt accession. The PDB often maps entries to a strain- or
                isoform-specific accession (e.g. viral polyproteins), so check
                the accession in the entries you expect if nothing is found.
                The ``uniprot_id`` given to the constructor is not used here.
            include_terminal: also copy missing terminal residues.
            allow_mismatch: copy a gap even if the template's residues there
                differ from the model chain's sequence. Default: such gaps
                are taken from another template or left unbuilt.

        For each gap, the template with the lowest local RMSD is used. Per-gap
        results are added to ``self.build_report``.
        """
        # if local_entry_point is None, rcsb.org will be used
        # is_continuous() ignores missing termini, which this method can build.
        if not self.model_chain.missing_res or (
            not include_terminal and self.model_chain.is_continuous()
        ):
            warnings.warn(f"{self.model_chain} does not have any missing loops")
            return

        self.query_results = self.query_seq_match(
            max_num_match,
            identity_score_cutoff,
            sequence=sequence,
            uniprot_id=uniprot_id,
        )

        if not self.query_results:
            hint = ""
            if uniprot_id is not None:
                hint = (
                    f" No hit is mapped to UniProt {uniprot_id}. The PDB often maps "
                    "entries to a strain- or isoform-specific accession; run without "
                    "uniprot_id, or check the accession of the entries you expect."
                )
            warnings.warn(
                f"No homology model found for {self.pdbid}-{self.model_chain.id} "
                f"from sequence search!{hint}"
            )
            return

        all_templates = self.get_templates(self.query_results, local_entry_point)
        self._build_from_pdb_templates(
            all_templates,
            include_terminal=include_terminal,
            rmsd_threshold=rmsd_threshold,
            overall_rmsd_threshold=overall_rmsd_threshold,
            allow_mismatch=allow_mismatch,
        )

    def build_from_pdbids(
        self,
        pdbids,
        rmsd_threshold=None,
        overall_rmsd_threshold=None,
        local_entry_point=None,
        include_terminal=True,
        allow_mismatch=False,
    ):
        """Build the missing loops of the model chain from PDB entries you choose.

        Args:
            pdbids: PDB IDs of the templates. Accepts "1ABC" (every polypeptide
                chain of the entry is tried), "1ABC.A" or "1ABC_A" (one chain),
                a list of these, or a dict {"1ABC": ["A", "B"]}. Chain IDs are
                label_asym_id, the same as RCSB polymer instance IDs.
            rmsd_threshold, overall_rmsd_threshold, local_entry_point,
            include_terminal, allow_mismatch: as in build_from_homology().

        For each gap, the template with the lowest local RMSD is used. Per-gap
        results are added to ``self.build_report``.
        """
        if len(self.model_chain.missing_res) == 0:
            warnings.warn(f"{self.model_chain} does not have any missing residues")
            return
        entries = _parse_pdbids(pdbids)
        templates = self._iter_pdb_templates(entries, local_entry_point)
        self._build_from_pdb_templates(
            templates,
            include_terminal=include_terminal,
            rmsd_threshold=rmsd_threshold,
            overall_rmsd_threshold=overall_rmsd_threshold,
            allow_mismatch=allow_mismatch,
        )

    def _build_from_pdb_templates(
        self,
        templates,
        include_terminal,
        rmsd_threshold,
        overall_rmsd_threshold,
        allow_mismatch,
    ):
        """Try each (pdbid, chain); fill each gap from the template with the
        lowest local RMSD."""
        repair_candidates, skipped = {}, {}
        tried = []
        for pdbid, template in templates:
            tried.append(f"{pdbid}.{template.id}")
            self.set_template_chain(template)
            if self._reject_by_rmsd(overall_rmsd_threshold):
                continue
            cur_repairables, cur_skipped = self._collect_repairables(
                structure_id=pdbid,
                include_terminal=include_terminal,
                rmsd_threshold=rmsd_threshold,
                allow_mismatch=allow_mismatch,
                bfactor_label="B-factor",
                warn_mismatch=False,
            )
            for gap, mismatches in cur_skipped.items():
                skipped.setdefault(gap, []).append(
                    (f"{pdbid}.{template.id}", mismatches)
                )
            if cur_repairables:
                self._update_candidates(cur_repairables, repair_candidates, pdbid)

        unfilled = {g: v for g, v in skipped.items() if g not in repair_candidates}
        for gap, per_template in sorted(unfilled.items()):
            label, mismatches = per_template[0]
            listed = ", ".join(f"{e}{i} (template: {t})" for i, e, t in mismatches)
            warnings.warn(
                f"Gap {min(gap)}-{max(gap)} not built: the residues there differ "
                f"from the sequence in every template that covers it "
                f"({len(per_template)}; e.g. {label} at {listed}). Use "
                "allow_mismatch=True to copy them anyway."
            )
        if not repair_candidates:
            warnings.warn(
                f"No repairable residues found for {self.model_chain} from "
                f"templates {tried}."
            )
            return
        self._apply_repairables(repair_candidates)

    def build_from_alphafold(self, include_terminal=False, uniprot_id=None):
        """Build the missing loops of the model chain from AlphaFold models.
        The AlphaFold models are downloaded from the AlphaFold database. If
        include_terminal is True, the missing terminal residues will be copied
        from the AlphaFold model.

        The UniProt accession is taken from ``uniprot_id`` if given, then from
        the ``uniprot_id`` given to the constructor, and otherwise looked up
        from the PDB ID. Per-gap results are added to ``self.build_report``.
        """

        if len(self.model_chain.missing_res) == 0:
            warnings.warn(f"{self.model_chain} does not have any missing residues")
            return

        uniprot_id = uniprot_id or self.uniprot_id
        if uniprot_id is None:
            if self.pdbid is None:
                warnings.warn(
                    "Missing looper not built due to no PDB ID or UniProt ID "
                    f"provided for {self.model_chain}."
                )
                return
            uniprot_id = uniprot_id_query(self.pdbid, self.model_chain.entity_id)
        af_struct = fetch_alphafold(uniprot_id)
        if af_struct is None:
            warnings.warn(
                "Missing looper not built due to no AlphaFold structure avaible "
                f"for {self.model_chain}."
            )
            return

        af_chain = af_struct.child_list[0].child_list[0]
        self._build_from_template_chain(
            af_chain,
            structure_id=af_struct.id,
            include_terminal=include_terminal,
            rmsd_threshold=None,
            allow_mismatch=False,
            bfactor_label="pLDDT",
        )

    def build_from_template(
        self,
        template,
        include_terminal=False,
        rmsd_threshold=None,
        allow_mismatch=False,
        bfactor_label=None,
    ):
        """Build the missing loops of the model chain from a template you provide.

        Use this when the template is not in the PDB or the AlphaFold database,
        e.g. an AlphaFold Server or other predicted model of the full sequence.

        Args:
            template: an mmCIF file path, or a PolymerChain, Model or Structure
                (the first polymer chain is used). The template needs a
                canonical sequence; for a PDB file, load it and run
                crimm.Utils.StructureUtils.renumber_by_sequence first.
            include_terminal: if True, also copy missing terminal residues.
            rmsd_threshold: skip a gap if the superposition RMSD of the residues
                around it is above this value (Å). Default: no limit.
            allow_mismatch: copy a gap even if the template's residue names
                there differ from the model chain's sequence. Default: such
                gaps are skipped with a warning.
            bfactor_label: name of the per-residue value in the template's
                B-factor column, reported per gap (e.g. "pLDDT"). Default:
                "pLDDT" for files whose name starts with "fold_" or "AF-",
                otherwise "B-factor".

        Per-gap results are added to ``self.build_report``; ``report()`` prints them.
        """
        if len(self.model_chain.missing_res) == 0:
            warnings.warn(f"{self.model_chain} does not have any missing residues")
            return
        template_chain, structure_id = _load_template_chain(template)
        # Superposition moves the template; work on a copy so the caller's
        # structure keeps its geometry.
        template_chain = template_chain.copy()
        if bfactor_label is None:
            name = str(structure_id).rsplit("/", 1)[-1]
            bfactor_label = "pLDDT" if name.startswith(("fold_", "AF-")) else "B-factor"
        self._build_from_template_chain(
            template_chain,
            structure_id=structure_id,
            include_terminal=include_terminal,
            rmsd_threshold=rmsd_threshold,
            allow_mismatch=allow_mismatch,
            bfactor_label=bfactor_label,
        )

    def _drop_occupied_positions(self, repairables, structure_id):
        """Remove gap positions the model chain already has a residue at.

        missing_res lists a present residue whose name differs from the
        sequence (ALA where GLY is expected) as missing, so its position can end
        up in a gap. Copying the template's residue there would add a second
        residue with the same ID; the present one is kept instead.
        """
        chain = self.model_chain
        out, kept = {}, []
        for gap, info in repairables.items():
            ids = sorted(gap)
            occupied = [i for i in ids if i in chain]
            if not occupied:
                out[gap] = info
                continue
            kept.extend(occupied)
            residues = sorted(info["residues"], key=lambda r: r.id[1])
            pairs = [(i, r) for i, r in zip(ids, residues) if i not in chain]
            if pairs:
                out[tuple(i for i, _ in pairs)] = {
                    **info,
                    "residues": [r for _, r in pairs],
                }
        if kept:
            expected = dict(chain.reported_res)
            listed = ", ".join(
                f"{chain[i].resname}{i} (sequence: {expected.get(i, '?')})"
                for i in sorted(set(kept))
            )
            warnings.warn(
                f"{listed} is present under another residue name and is not "
                f"replaced from template {structure_id}. To use the sequence's "
                "residue, renumber the chain with "
                'renumber_by_sequence(on_mismatch="substitute").'
            )
        return out

    def _gap_name_mismatches(self, gap, residues):
        """(resseq, model resname, template resname) where the names differ."""
        expected = dict(self.model_chain.missing_res)
        out = []
        for resseq, res in zip(sorted(gap), sorted(residues, key=lambda r: r.id[1])):
            exp = expected.get(resseq)
            name = "HIS" if res.resname in ("HSD", "HSE", "HSP") else res.resname
            if exp is not None and name != exp:
                out.append((resseq, exp, res.resname))
        return out

    def _build_from_template_chain(
        self,
        template_chain,
        structure_id,
        include_terminal,
        rmsd_threshold,
        allow_mismatch,
        bfactor_label,
    ):
        self.set_template_chain(template_chain)
        repairables, _ = self._collect_repairables(
            structure_id=structure_id,
            include_terminal=include_terminal,
            rmsd_threshold=rmsd_threshold,
            allow_mismatch=allow_mismatch,
            bfactor_label=bfactor_label,
            warn_mismatch=True,
        )
        if len(repairables) == 0:
            warnings.warn(
                f"No repairable residues found for {self.model_chain} "
                f"from template {structure_id}."
            )
            return
        self._apply_repairables(repairables)

    def _collect_repairables(
        self,
        structure_id,
        include_terminal,
        rmsd_threshold,
        allow_mismatch,
        bfactor_label,
        warn_mismatch,
    ):
        """Gaps the current template can fill, after the terminal and
        residue-name checks. Returns (repairables, skipped) where skipped maps
        each gap rejected for differing residue names to its mismatches."""
        repairables = self.get_repair_residues_from_template(
            rmsd_threshold=rmsd_threshold
        )
        if self.unanchored_gaps:
            listed = ", ".join(
                f"{min(g)}-{max(g)}" for g in sorted(self.unanchored_gaps, key=min)
            )
            warnings.warn(
                f"Template {structure_id}: no residues in common with the model "
                f"chain around gap {listed}; skipped for this template."
            )
        repairables = self._drop_occupied_positions(repairables, structure_id)
        seq_len = len(self.model_chain.can_seq)
        if not include_terminal:
            for gap in [g for g in repairables if 1 in g or seq_len in g]:
                repairables.pop(gap)
            self.model_can_seq = self.model_chain.can_seq

        skipped = {}
        for gap in list(repairables):
            info = repairables[gap]
            mismatches = self._gap_name_mismatches(gap, info["residues"])
            if mismatches and not allow_mismatch:
                skipped[gap] = mismatches
                repairables.pop(gap)
                if warn_mismatch:
                    listed = ", ".join(
                        f"{e}{i} (template: {t})" for i, e, t in mismatches
                    )
                    warnings.warn(
                        f"Gap {min(gap)}-{max(gap)} not built: the template's "
                        f"residues differ from the sequence at {listed}. Use "
                        "allow_mismatch=True to copy them anyway."
                    )
                continue
            bfactors = [
                res["CA"].get_bfactor()
                for res in info["residues"]
                if "CA" in res and res["CA"].get_bfactor() is not None
            ]
            info["name_mismatches"] = mismatches
            info["structure_id"] = structure_id
            info["template_chain"] = getattr(self.template_chain, "id", None)
            info["bfactor_label"] = bfactor_label
            info["mean_bfactor"] = (
                round(float(np.mean(bfactors)), 1) if bfactors else None
            )
        return repairables, skipped

    def _apply_repairables(self, repairables):
        """Copy the chosen gap residues into the model chain and report them."""
        new_items = []
        for gap_ids, info in sorted(repairables.items()):
            self._copy_gap_residues(gap=gap_ids, residues=info["residues"])
            self._accept_variants(info["name_mismatches"])
            template = info["structure_id"]
            if info.get("template_chain") and not str(template).endswith(".cif"):
                template = f"{template}.{info['template_chain']}"
            item = {
                "gap": (min(gap_ids), max(gap_ids)),
                "n_residues": len(gap_ids),
                "template": template,
                "local_rmsd": round(float(info["rmsd"]), 3),
                "bfactor_label": info["bfactor_label"],
                "mean_bfactor": info["mean_bfactor"],
                "junction_CN": self._junction_distances(gap_ids),
                "name_mismatches": info["name_mismatches"],
            }
            self.build_report.append(item)
            new_items.append(item)
        self.model_chain.reset_atom_serial_numbers()
        self.repaired_residues.update(repairables)
        stretched = [
            f"{item['gap'][0]}-{item['gap'][1]} ({side} {dist:.1f} Å)"
            for item in new_items
            for side, dist in item["junction_CN"].items()
            if dist > self.junction_warn
        ]
        if stretched:
            warnings.warn(
                "Copied gaps do not join the chain: C-N distance above "
                f"{self.junction_warn} Å at {', '.join(stretched)}. The template "
                "differs from the model around these gaps; the chain needs loop "
                "closure or restrained minimization before simulation."
            )

    def _accept_variants(self, name_mismatches):
        """Record copied residues whose names differ from the sequence (copied
        with allow_mismatch=True) in reported_res and can_seq, as merge_chains
        does for mismatches, so missing_res no longer lists them."""
        if not name_mismatches:
            return
        chain = self.model_chain
        # Entity.copy() shares this list with the chain the builder was given
        chain.reported_res = list(chain.reported_res)
        index = {resseq: i for i, (resseq, _) in enumerate(chain.reported_res)}
        can_seq = list(str(chain.can_seq))
        for resseq, _expected, resname in name_mismatches:
            name = "HIS" if resname in ("HSD", "HSE", "HSP") else resname
            chain.reported_res[index[resseq]] = (resseq, name)
            can_seq[resseq - 1] = chain.letter_3to1_dict.get(name, "X")
        chain.can_seq = Seq("".join(can_seq))
        self.model_can_seq = chain.can_seq

    def _junction_distances(self, gap_ids):
        """C-N distances (Å) at every join between copied and present residues.

        "before" and "after" are the joins at the ends of the gap. A gap can have
        holes where a residue was already present (see _drop_occupied_positions);
        the joins around a hole are labelled "i-j" by residue number.
        """
        out = {}
        copied = set(gap_ids)
        first, last = min(copied), max(copied)
        pairs = []
        for i in sorted(copied):
            if i - 1 not in copied:
                label = "before" if i == first else f"{i - 1}-{i}"
                pairs.append((label, i - 1, i))
            if i + 1 not in copied:
                label = "after" if i == last else f"{i}-{i + 1}"
                pairs.append((label, i, i + 1))
        for label, i, j in pairs:
            if i in self.model_chain and j in self.model_chain:
                res_i, res_j = self.model_chain[i], self.model_chain[j]
                if "C" in res_i and "N" in res_j:
                    dist = np.linalg.norm(res_i["C"].coord - res_j["N"].coord)
                    out[label] = round(float(dist), 2)
        return out

    def report(self, bond_warn=None):
        """Print one line per built gap; junctions longer than bond_warn (Å) are flagged."""
        if bond_warn is None:
            bond_warn = self.junction_warn
        if not self.build_report:
            print("No gaps built yet.")
            return
        for item in self.build_report:
            start, end = item["gap"]
            junctions = ", ".join(
                f"{side} {dist:.2f} Å" + (" (stretched)" if dist > bond_warn else "")
                for side, dist in item["junction_CN"].items()
            )
            bfac = (
                f"mean {item['bfactor_label']} {item['mean_bfactor']}"
                if item["mean_bfactor"] is not None
                else ""
            )
            print(
                f"{start}-{end} ({item['n_residues']} res) from {item['template']}: "
                f"local RMSD {item['local_rmsd']:.2f} Å, {bfac}; C-N junction {junctions}"
            )

    def get_chain(self, return_incomplete_chain=False):
        """If no missing loop exists or return_incomplete_chain is True, this
        function returns the chain that is being modelled. Otherwise,
        it raises an error."""
        if not self.model_chain.is_continuous() and not return_incomplete_chain:
            raise ValueError(
                "The chain being worked on remains broken! If you have tried to repair the missing loops, "
                "this means that the method(s) failed on at least one missing loops."
            )

        return self.model_chain


class ArcLoopBuilder:
    """Last-resort loop builder: bridges a gap with a circular arc of C-alphas.

    The C-alphas of the missing residues are placed on a circular arc from the
    anchor C-alpha (the residue before the gap) to the target C-alpha (the
    residue after it), 3.8 Å apart. N, C and O are placed in ideal trans peptide
    planes between consecutive C-alphas; the first and last planes contain the
    anchor's C and the target's N, so the loop is bonded to both, and the planes
    in between are turned to keep N-CA-C angles near 111 degrees. The arc is
    swung around the anchor-target axis, and the orientation with the fewest
    backbone atoms closer than ``CLASH_DIST`` to the rest of the protein (and
    N-CA-C angles off by more than 25 degrees) is kept. Side chains and
    hydrogens are not built: generate the topology and run
    :func:`crimm.Modeller.TopoFixer.fix_chain` afterwards, then minimise.

    The result is a crude placeholder for short loops, not a model of the loop.
    A loop longer than ``MAX_LOOP_LENGTH`` residues gets a warning; build those
    from a template or AlphaFold with :class:`ChainLoopBuilder` instead.

    Use :func:`build_arc_loops` to fill every internal gap of a chain.
    """

    CA_CA_DIST = 3.8  # distance between consecutive C-alphas (trans peptide)
    CLASH_DIST = 2.5  # heavy-atom distance below which a contact is a clash
    MAX_LOOP_LENGTH = 8  # longer loops get a warning
    N_ROTATIONS = 36  # arc orientations tried around the anchor-target axis
    BACKBONE = ("N", "CA", "C", "O")

    def __init__(self, loop, protein_atoms, topo=None):
        """
        Args:
            loop: dict for one gap, as returned by :func:`report_loops`:
                ``anchor`` {'C', 'CA'} and ``target`` {'N', 'CA'} coordinates of
                the residues before and after the gap, ``loop`` the residue names
                of the missing residues and ``loop_res_ids`` their resseqs.
                Optional ``anchor_atoms`` and ``target_atoms`` ({name: coordinates}
                of the anchor and target residues) make their atoms obstacles too,
                except the backbone atoms the loop's end residues bond to.
            protein_atoms: (N, 3) coordinates of the other atoms the loop should
                avoid (leave the anchor and target residues out).
            topo: ResidueTopologySet("protein") to take the residue definitions
                from; loaded if not given.
        """
        self.topo = topo if topo is not None else ResidueTopologySet("protein")
        self.start = loop["anchor"]
        self.end = loop["target"]
        self.loop = list(loop["loop"])
        self.res_ids = list(loop["loop_res_ids"])
        self.num_residues = len(self.loop)
        if self.num_residues == 0:
            raise ValueError("The loop has no residues to build")
        unknown = sorted({name for name in self.loop if name not in self.topo})
        if unknown:
            raise ValueError(
                f"No topology definition for loop residue(s) {unknown} "
                f"(resseq {self.res_ids[0]}-{self.res_ids[-1]}); ArcLoopBuilder "
                "builds standard amino acids only."
            )
        if self.num_residues > self.MAX_LOOP_LENGTH:
            warnings.warn(
                f"Loop of {self.num_residues} residues (resseq {self.res_ids[0]}-"
                f"{self.res_ids[-1]}) is longer than {self.MAX_LOOP_LENGTH}: "
                "ArcLoopBuilder is meant for short loops and only places a crude "
                "arc. Build it from a template or AlphaFold (ChainLoopBuilder) if "
                "you can."
            )
        protein_atoms = np.asarray(protein_atoms, dtype=float).reshape(-1, 3)
        self.protein_atoms = protein_atoms
        self._tree = cKDTree(protein_atoms) if len(protein_atoms) else None
        # atoms of the residues on either side, each with the loop atoms it is
        # (nearly) bonded to: (coordinates, loop residue index, loop atom names)
        self._endpoint_atoms = []
        last = self.num_residues - 1
        for key, res_index, near in (
            ("anchor_atoms", 0, _ANCHOR_NEAR),
            ("target_atoms", last, _TARGET_NEAR),
        ):
            for name, coord in loop.get(key, {}).items():
                self._endpoint_atoms.append(
                    (np.asarray(coord, dtype=float), res_index, near.get(name, ()))
                )
        self.n_clashes = None  # of the arc built, set by build()

    def _arc_angle(self, chord_len, n_steps):
        """Angle a circular arc subtends at its centre when ``n_steps`` chords of
        3.8 Å join two points ``chord_len`` apart, or None if they are too far
        apart to be joined."""
        ratio = chord_len / self.CA_CA_DIST
        if ratio >= n_steps:
            return None

        def span(theta):
            # end-to-end distance in units of 3.8 Å; falls from n_steps to 0
            return np.sin(theta / 2) / np.sin(theta / (2 * n_steps))

        low, high = 1e-9, 2 * np.pi - 1e-9
        for _ in range(60):
            mid = (low + high) / 2
            if span(mid) > ratio:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    def _arc(self, start, end, n_inner, direction):
        """``n_inner`` points 3.8 Å apart on the circular arc from ``start`` to
        ``end`` that bulges along ``direction``; evenly spaced on the straight
        line if the ends are too far apart."""
        chord = end - start
        chord_len = np.linalg.norm(chord)
        n_steps = n_inner + 1
        theta = self._arc_angle(chord_len, n_steps)
        if theta is None or chord_len < 1e-6:
            return [start + chord * i / n_steps for i in range(1, n_steps)]
        axis = chord / chord_len
        bulge = direction - np.dot(direction, axis) * axis
        bulge /= np.linalg.norm(bulge)
        radius = chord_len / (2 * np.sin(theta / 2))
        centre = start + chord / 2 - bulge * radius * np.cos(theta / 2)
        phis = np.linspace(-theta / 2, theta / 2, n_steps + 1)[1:-1]
        return [
            centre + radius * (np.cos(phi) * bulge + np.sin(phi) * axis) for phi in phis
        ]

    @staticmethod
    def _circle_points(centre_a, radius_a, centre_b, radius_b, near, n_points=12):
        """Points of the circle at ``radius_a`` from ``centre_a`` and ``radius_b``
        from ``centre_b``: the one closest to ``near`` first, then ``n_points``
        evenly spaced from it."""
        axis = centre_b - centre_a
        dist = np.linalg.norm(axis)
        axis = axis / dist
        along = (dist**2 + radius_a**2 - radius_b**2) / (2 * dist)
        rho = np.sqrt(max(radius_a**2 - along**2, 0.0))
        centre = centre_a + along * axis
        toward = near - centre
        toward = toward - np.dot(toward, axis) * axis
        if np.linalg.norm(toward) < 1e-6:
            toward = _perpendicular(axis)
        u = toward / np.linalg.norm(toward)
        v = np.cross(axis, u)
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        return [centre + rho * (np.cos(t) * u + np.sin(t) * v) for t in angles]

    @staticmethod
    def _virtual_angle_penalty(all_cas):
        """How far the CA-CA-CA angles of the loop C-alphas fall outside the
        range in which an N-CA-C angle near 111 degrees can be reached."""
        penalty = 0.0
        for i in range(1, len(all_cas) - 1):
            tau = _angle(all_cas[i - 1], all_cas[i], all_cas[i + 1])
            penalty += max(0.0, _VIRTUAL_MIN - tau) + max(0.0, tau - _VIRTUAL_MAX)
        return penalty

    def generate_ca_trace(self, direction):
        """The best C-alpha trace on the arc that bulges along ``direction``;
        see :meth:`generate_ca_traces`."""
        return self.generate_ca_traces(direction, keep=1)[0]

    def generate_ca_traces(self, direction, keep=4):
        """C-alphas of the loop residues on an arc that bulges along
        ``direction`` (a unit vector perpendicular to the anchor-target axis).

        The first C-alpha lies where an ideal peptide from the anchor's CA and C
        can put it (a circle), the last where an ideal peptide to the target's N
        and CA can; the others lie on the arc between them, 3.8 Å apart. Of the
        points tried on the two circles, the ``keep`` pairs whose CA-CA-CA angles
        best allow ideal backbone angles, and that stay closest to the arc, are
        returned, best first."""
        start, end = self.start["CA"], self.end["CA"]
        guide = self._arc(start, end, self.num_residues, direction)
        # one or two residues have no arc between the junctions to absorb an
        # unsuitable pair, so try the junction circles more finely
        n_points = {1: 72, 2: 36}.get(self.num_residues, 12)
        firsts = self._circle_points(
            start, _CA_CA, self.start["C"], _C_TO_NEXT_CA, guide[0], n_points
        )
        if self.num_residues == 1:
            lasts = [None]
        else:
            lasts = self._circle_points(
                end, _CA_CA, self.end["N"], _CA_TO_NEXT_N, guide[-1], n_points
            )
        candidates = []
        for first in firsts:
            for last in lasts:
                if last is None:
                    trace = [first]
                    # the one residue must also reach the target's peptide
                    stretch = abs(np.linalg.norm(end - first) - _CA_CA) + abs(
                        np.linalg.norm(self.end["N"] - first) - _CA_TO_NEXT_N
                    )
                else:
                    inner = self._arc(first, last, self.num_residues - 2, direction)
                    trace = [first, *inner, last]
                    span = np.linalg.norm(last - first)
                    if self.num_residues == 2:  # the two must be 3.8 Å apart
                        stretch = abs(span - self.CA_CA_DIST)
                    else:
                        stretch = max(
                            0.0, span - (self.num_residues - 1) * self.CA_CA_DIST
                        )
                cost = (
                    10 * stretch
                    + self._virtual_angle_penalty([start, *trace, end])
                    + 0.1 * np.linalg.norm(first - guide[0])
                    + (0.0 if last is None else 0.1 * np.linalg.norm(last - guide[-1]))
                )
                candidates.append((cost, len(candidates), trace))
        candidates.sort(key=lambda item: item[:2])
        return [trace for _, _, trace in candidates[:keep]]

    @staticmethod
    def _peptide_atoms(ca_i, ca_next, plane_dir):
        """C and O of residue i and N of residue i+1 in an ideal trans peptide
        plane between two C-alphas; ``plane_dir`` sets which side of the CA-CA
        axis the carbonyl C lies on."""
        axis = ca_next - ca_i
        dist = np.linalg.norm(axis)
        x = axis / dist
        y = plane_dir - np.dot(plane_dir, x) * x
        if np.linalg.norm(y) < 1e-6:
            y = _perpendicular(x)
        y /= np.linalg.norm(y)
        scale = dist / _CA_CA
        return {
            name: ca_i
            + _IDEAL_PEPTIDE[name][0] * scale * x
            + _IDEAL_PEPTIDE[name][1] * y
            for name in ("C", "O", "N+")
        }

    def _peptide_choices(self, ca_i, ca_next, n_turns=36):
        """The ideal peptides between two loop C-alphas turned to ``n_turns``
        positions about their axis: arrays of C, O and N+ coordinates."""
        x = (ca_next - ca_i) / np.linalg.norm(ca_next - ca_i)
        u = _perpendicular(x)
        v = np.cross(x, u)
        choices = [
            self._peptide_atoms(ca_i, ca_next, u * np.cos(t) + v * np.sin(t))
            for t in np.linspace(0, 2 * np.pi, n_turns, endpoint=False)
        ]
        return {name: np.array([c[name] for c in choices]) for name in ("C", "O", "N+")}

    def _turn_peptides(self, all_cas, first, last):
        """Turn the peptides between loop C-alphas so the N-CA-C angles are as
        close to 111 degrees as they can be (dynamic programming over the turns;
        the first and last peptides are fixed). Returns one dict of C, O, N+ per
        peptide."""
        n_planes = len(all_cas) - 1
        planes = [{name: first[name][None] for name in first}]
        for i in range(1, n_planes - 1):
            planes.append(self._peptide_choices(all_cas[i], all_cas[i + 1]))
        planes.append({name: last[name][None] for name in last})

        def angle_cost(n_coords, ca, c_coords):
            v1 = n_coords - ca
            v2 = c_coords - ca
            v1 = v1 / np.linalg.norm(v1, axis=1, keepdims=True)
            v2 = v2 / np.linalg.norm(v2, axis=1, keepdims=True)
            cos = np.clip(v1 @ v2.T, -1.0, 1.0)
            return (np.degrees(np.arccos(cos)) - _N_CA_C) ** 2

        # residue i (CA all_cas[i]) takes N from plane i-1 and C from plane i
        cost = np.zeros(1)
        back = []
        for i in range(1, n_planes):
            step = angle_cost(planes[i - 1]["N+"], all_cas[i], planes[i]["C"])
            total = cost[:, None] + step
            back.append(np.argmin(total, axis=0))
            cost = np.min(total, axis=0)
        choice = [0]  # the last plane has a single choice
        for pointers in reversed(back):
            choice.append(int(pointers[choice[-1]]))
        choice.reverse()
        return [
            {name: planes[i][name][k] for name in ("C", "O", "N+")}
            for i, k in enumerate(choice)
        ]

    def backbone_coords(self, ca_trace):
        """N, CA, C and O coordinates of each loop residue on the C-alpha trace.
        The first and last peptide planes contain the anchor's C and the
        target's N; the ones in between are turned to keep the N-CA-C angles
        near 111 degrees."""
        all_cas = [self.start["CA"], *ca_trace, self.end["CA"]]
        first = self._peptide_atoms(
            all_cas[0], all_cas[1], self.start["C"] - self.start["CA"]
        )
        # N+ lies on the -y side of the ideal plane
        last = self._peptide_atoms(
            all_cas[-2], all_cas[-1], -(self.end["N"] - self.end["CA"])
        )
        peptides = self._turn_peptides(all_cas, first, last)
        return [
            {
                "N": peptides[i]["N+"],
                "CA": np.array(all_cas[i + 1]),
                "C": peptides[i + 1]["C"],
                "O": peptides[i + 1]["O"],
            }
            for i in range(self.num_residues)
        ]

    def reconstruct_backbone(self, ca_trace):
        """Loop residues with backbone atoms (N, CA, C, O) on the C-alpha trace
        (see :meth:`backbone_coords`)."""
        return [
            self.topo[resname].create_residue_from_coord_dict(coords, resseq=resseq)
            for resname, resseq, coords in zip(
                self.loop, self.res_ids, self.backbone_coords(ca_trace)
            )
        ]

    def _score(self, backbone):
        """Score of a backbone (residues or coordinate dicts), lower is better:
        (backbone atoms closer than CLASH_DIST to the protein plus residues whose
        N-CA-C angle is off by more than 25 degrees, total angle deviation,
        minus the closest distance to the protein)."""
        coords = [
            {
                name: np.asarray(
                    res[name].coord if hasattr(res, "get_atoms") else res[name]
                )
                for name in self.BACKBONE
            }
            for res in backbone
        ]
        deviations = [
            abs(_angle(res["N"], res["CA"], res["C"]) - _N_CA_C) for res in coords
        ]
        n_clashes, closest = self._clashes(coords)
        n_bad = sum(dev > 25 for dev in deviations)
        return n_clashes + n_bad, round(sum(deviations)), -closest

    def _clashes(self, coords):
        """(number of backbone atoms closer than CLASH_DIST to the protein,
        closest distance)."""
        points = np.array([res[name] for res in coords for name in self.BACKBONE])
        if self._tree is not None:
            distances, _ = self._tree.query(points)
        else:
            distances = np.full(len(points), np.inf)
        n_names = len(self.BACKBONE)
        for coord, res_index, bonded in self._endpoint_atoms:
            to_atom = np.linalg.norm(points - coord, axis=1)
            for k, name in enumerate(self.BACKBONE):
                if name in bonded:
                    to_atom[res_index * n_names + k] = np.inf
            distances = np.minimum(distances, to_atom)
        return int(np.sum(distances < self.CLASH_DIST)), float(distances.min())

    def check_clashes(self, backbone):
        """Return True if any backbone atom is closer than CLASH_DIST to the
        protein."""
        coords = [
            {name: np.asarray(res[name].coord) for name in self.BACKBONE}
            for res in backbone
        ]
        return self._clashes(coords)[0] > 0

    def build(self):
        """Return the loop residues (backbone atoms only) on the least clashing
        arc. The residues are not added to any chain."""
        start, end = self.start["CA"], self.end["CA"]
        chord = end - start
        chord_len = np.linalg.norm(chord)
        if chord_len < 1e-6:
            raise ValueError("The anchor and target C-alphas coincide")
        too_far = self._arc_angle(chord_len, self.num_residues + 1) is None
        if too_far:
            warnings.warn(
                f"The anchor and target C-alphas of loop {self.res_ids[0]}-"
                f"{self.res_ids[-1]} are {chord_len:.1f} Å apart, more than "
                f"{self.num_residues} residues can span: the loop is placed on the "
                "straight line between them, with stretched bonds."
            )
        axis = chord / chord_len
        reference = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(axis, reference)) > 0.9:
            reference = np.array([1.0, 0.0, 0.0])
        v = np.cross(axis, reference)
        v /= np.linalg.norm(v)
        w = np.cross(axis, v)

        best, best_score = None, None
        for angle in np.linspace(0, 2 * np.pi, self.N_ROTATIONS, endpoint=False):
            direction = v * np.cos(angle) + w * np.sin(angle)
            for trace in self.generate_ca_traces(direction):
                coords = self.backbone_coords(trace)
                score = self._score(coords)
                if best_score is None or score < best_score:
                    best, best_score = (trace, coords), score
        trace, coords = best
        if not too_far:
            all_cas = [start, *trace, end]
            spacing = [
                float(np.linalg.norm(b - a)) for a, b in zip(all_cas, all_cas[1:])
            ]
            off = [d for d in spacing if abs(d - self.CA_CA_DIST) > 0.15]
            if off:
                warnings.warn(
                    f"Loop {self.res_ids[0]}-{self.res_ids[-1]} could not be "
                    "joined with ideal peptides: CA-CA distances "
                    f"{[round(d, 2) for d in spacing]} Å. Minimise before use."
                )
        self.n_clashes = self._clashes(coords)[0]
        if self.n_clashes:
            warnings.warn(
                f"No clash-free arc for loop {self.res_ids[0]}-{self.res_ids[-1]}: "
                f"{self.n_clashes} backbone atom(s) are closer than "
                f"{self.CLASH_DIST} Å to the protein. Minimise before use."
            )
        return self.reconstruct_backbone(trace)


def _ideal_peptide():
    """C, O, N(i+1) and CA(i+1) of an ideal trans peptide in the frame of CA(i):
    x along CA(i)->CA(i+1), y in the peptide plane on the side of C."""

    def rotate(vec, degrees):
        a = np.radians(degrees)
        return np.array(
            [
                vec[0] * np.cos(a) - vec[1] * np.sin(a),
                vec[0] * np.sin(a) + vec[1] * np.cos(a),
            ]
        )

    ca = np.zeros(2)
    c = np.array([1.52, 0.0])
    to_ca = (ca - c) / 1.52
    n = c + 1.33 * rotate(to_ca, 116.2)  # CA-C-N
    o = c + 1.23 * rotate(to_ca, -120.5)  # CA-C-O, opposite N
    to_c = (c - n) / 1.33
    ca_next = n + 1.46 * rotate(to_c, -121.7)  # C-N-CA, trans
    x = ca_next / np.linalg.norm(ca_next)
    y = np.array([-x[1], x[0]])
    if np.dot(c, y) < 0:
        y = -y
    return {
        name: (float(np.dot(pos, x)), float(np.dot(pos, y)))
        for name, pos in (("C", c), ("O", o), ("N+", n), ("CA+", ca_next))
    }


_IDEAL_PEPTIDE = _ideal_peptide()
_CA_CA = float(np.hypot(*_IDEAL_PEPTIDE["CA+"]))  # 3.80 Å
_C_TO_NEXT_CA = float(np.hypot(_CA_CA - _IDEAL_PEPTIDE["C"][0], _IDEAL_PEPTIDE["C"][1]))
_CA_TO_NEXT_N = float(np.hypot(*_IDEAL_PEPTIDE["N+"]))
_N_CA_C = 111.0  # degrees
# Loop atoms within about 2.5 Å of an atom of the residue before the gap (first
# loop residue) or after it (last loop residue) by bonding, not by clashing
_ANCHOR_NEAR = {"C": ("N", "CA"), "CA": ("N",), "O": ("N",)}
_TARGET_NEAR = {"N": ("C", "O", "CA"), "CA": ("C",), "CD": ("C", "O")}  # CD: proline
# CA-CA-CA angles from which ideal peptides reach an N-CA-C angle near 111
# degrees (reachable within about 36 degrees either side), kept a little inside
_VIRTUAL_MIN, _VIRTUAL_MAX = 85.0, 135.0


def _perpendicular(axis):
    """A unit vector perpendicular to ``axis``."""
    reference = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(axis, reference)) > 0.9 * np.linalg.norm(axis):
        reference = np.array([1.0, 0.0, 0.0])
    perp = np.cross(axis, reference)
    return perp / np.linalg.norm(perp)


def _angle(a, b, c):
    """Angle a-b-c in degrees."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _chain_heavy_coords(residues):
    return [
        atom.coord
        for residue in residues
        for atom in residue.get_atoms()
        if (atom.element or atom.get_id()[0]) != "H"
    ]


def build_arc_loops(chain: PolymerChain, inplace=False, topo=None) -> PolymerChain:
    """Fill every internal gap of a protein chain with :class:`ArcLoopBuilder`,
    the last resort when no template or AlphaFold model can supply the loop.

    Each gap is bridged by a circular arc of backbone atoms (N, CA, C, O) that
    avoids the rest of the model, the loops built before it included. Missing
    termini are left alone. A loop longer than 8 residues gets a warning. Generate
    the topology and run ``fix_chain`` afterwards to build side chains and
    hydrogens, then minimise.

    Args:
        chain: protein chain with ``reported_res`` (to know the missing residues)
        inplace: modify ``chain`` itself instead of a copy. Default is False.
        topo: ResidueTopologySet("protein"); loaded if not given

    Returns:
        The chain with the loops built.
    """
    if topo is None:
        topo = ResidueTopologySet("protein")
    model = chain.parent
    others = []
    if model is not None:
        others = _chain_heavy_coords(
            residue for other in model if other is not chain for residue in other
        )
    work = chain if inplace else chain.copy()
    for loop in report_loops(work):
        anchor_id, target_id = loop["anchor_id"], loop["target_id"]
        walls = others + _chain_heavy_coords(
            residue for residue in work if residue.id not in (anchor_id, target_id)
        )
        residues = ArcLoopBuilder(loop, walls, topo=topo).build()
        for residue in residues:
            work.add(residue)
        work.sort_residues()
    return work
