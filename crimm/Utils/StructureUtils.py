import warnings
from copy import copy
from string import ascii_uppercase, digits

import numpy as np
from Bio.Data.PDBData import (
    nucleic_letters_3to1_extended,
    protein_letters_1to3,
    protein_letters_3to1_extended,
)
from Bio.PDB.Atom import DisorderedAtom as _BioDisorderedAtom
from Bio.PDB.Residue import DisorderedResidue as _BioDisorderedResidue
from Bio.Seq import Seq

from crimm.Data.components_dict import nucleic_letters_1to3
from crimm.StructEntities.Chain import PolymerChain

_BASE36_ALPHABET = digits + ascii_uppercase


def index_to_letters(index, letter=""):
    """Enumerate a sequence of letters based on the alphabet from a integer number.
    The length of the sequence corresponds to the exponent of 26 from
    the given index, and the last letter is determined by (index % 26).
    e.g.
        index_to_letters(0) = 'A'
        index_to_letters(25) = 'Z'
        index_to_letters(26) = 'AA'
        index_to_letters(701) = 'ZZ'
        index_to_letters(702) = 'AAA'
    """
    if index < 26:
        letter = ascii_uppercase[index] + letter
        return letter

    letter = ascii_uppercase[index % 26] + letter
    index = index // 26 - 1
    return index_to_letters(index, letter)


def letters_to_index(letters):
    """For a given string enumerated from alphabet, return the associated index.
    This is the inverse function of `index_to_letters`
    e.g.
        letters_to_index('A') = 0
        letters_to_index('Z') = 25
        letters_to_index('AA') = 26
        letters_to_index('ZZ') = 701
        letters_to_index('AAA') = 702
    """
    index = -1
    for i, letter in enumerate(reversed(letters)):
        cur_index = ascii_uppercase.find(letter) + 1
        index += cur_index * (26**i)
    return index


def _to_base36(value: int) -> str:
    """Encode a non-negative integer as an uppercase base36 string."""
    if value < 0:
        raise ValueError("value must be non-negative")
    if value == 0:
        return "0"

    encoded = []
    while value:
        value, remainder = divmod(value, 36)
        encoded.append(_BASE36_ALPHABET[remainder])
    return "".join(reversed(encoded))


def compact_charmm_chain_id(chain_id: str, max_len: int = 3) -> str:
    """Return a compact uppercase token for CHARMM's 4-character SEGID limit."""
    chain_id = str(chain_id).upper()
    if len(chain_id) <= max_len and chain_id.isalnum():
        return chain_id
    if not chain_id.isalpha():
        raise ValueError(
            f"Cannot compact chain ID '{chain_id}' into a CHARMM SEGID token."
        )

    compact = _to_base36(letters_to_index(chain_id))
    if len(compact) > max_len:
        raise ValueError(
            f"Chain ID '{chain_id}' cannot be represented within CHARMM's "
            "4-character SEGID limit."
        )
    return compact


def polymer_chain_id_to_charmm_segid(chain_type: str, chain_id: str) -> str:
    """Map a polymer chain ID to a single CHARMM-safe 4-character SEGID policy.

    Rules:
        Protein A   -> PROA
        Protein AA  -> PRAA
        RNA A       -> RNAA
        RNA AA      -> RRAA
        DNA A       -> DNAA
        DNA AA      -> DRAA
        Longer IDs  -> type letter + compact token
    """
    chain_id = str(chain_id).upper()
    normalized_type = (chain_type or "").lower()

    if "polydeoxyribonucleotide" in normalized_type:
        full_prefix = "DNA"
        rollover_prefix = "DR"
        fallback_prefix = "D"
    elif "polyribonucleotide" in normalized_type:
        full_prefix = "RNA"
        rollover_prefix = "RR"
        fallback_prefix = "R"
    else:
        full_prefix = "PRO"
        rollover_prefix = "PR"
        fallback_prefix = "P"

    if len(chain_id) == 1 and chain_id.isalnum():
        return f"{full_prefix}{chain_id}"
    if len(chain_id) == 2 and chain_id.isalnum():
        return f"{rollover_prefix}{chain_id}"
    return f"{fallback_prefix}{compact_charmm_chain_id(chain_id)}"


def polymer_chain_to_charmm_segid(chain) -> str:
    """Return the CHARMM SEGID for a polymer chain object.

    The segid the chain's residues already share (assigned at topology
    generation, ``<chain id>1``) wins; otherwise one is derived from the chain
    type and id (PROA, DNAA, ...).
    """
    segids = {(getattr(res, "segid", None) or "").strip() for res in chain}
    if len(segids) == 1 and (segid := segids.pop()):
        return segid
    return polymer_chain_id_to_charmm_segid(chain.chain_type, chain.id)


def get_coords(entity, include_alt=False):
    """Get atom coordinates from any structure entity level or a list of entities.
    If a list of entity is provided, the coordinates will be an Nx3 array, where
    N is the total number of atoms in the list"""
    if isinstance(entity, list):
        return np.concatenate([get_coords(child) for child in entity])
    if not hasattr(entity, "level"):
        raise TypeError(
            "get_coord takes a Biopython/crimm structure object, "
            f"while {type(entity)} is provided"
        )
    if entity.level == "A":
        return entity.coord
    return np.array([a.coord for a in entity.get_atoms(include_alt)])


def _rename_chains_by_order(chains):
    for i, chain in enumerate(chains):
        chain.id = index_to_letters(i)


def rename_chains_by_order(entity):
    """Rename the chain IDs based on the order listed in the parent model so that
    the IDs start from 'A' and are continuous in the alphabetical order."""
    if entity.level not in ("S", "M"):
        raise ValueError(
            "Only Structure or Model level entities accepted! "
            f"While {entity.level} level entity {entity} is supplied. "
        )

    if entity.level == "S":
        for model in entity:
            _rename_chains_by_order(model.child_list)

    else:
        _rename_chains_by_order(entity.child_list)


def combine_hetero_chains(
    chains, new_chain_id, enforce_same_type=True, reset_resid=True
):
    """Combine a list of chains into a single chain with a specified chain ID."""
    parent = chains[0].parent
    # get an empty chain but retain the chain type of the first chain
    new_chain = copy(chains[0])
    new_chain.child_list = []
    new_chain.child_dict = {}
    new_chain.detach_parent()
    new_chain.id = new_chain_id
    all_residues = []
    all_description = []
    for chain in chains:
        if chain.chain_type in (
            "Polypeptide(L)",
            "Polyribonuleotide",
            "Polydeoxyribonucleotide",
        ):
            raise ValueError(
                f"Chain {chain.id} is a biopolymer chain and cannot be combined with "
                "other chains using this function."
            )
        if enforce_same_type and chain.chain_type != new_chain.chain_type:
            raise ValueError(
                f"Chain {chain.id} has a different chain type {chain.chain_type} "
                f"from the first chain {new_chain.id} with chain type {new_chain.chain_type}."
            )
        parent.detach_child(chain.id)
        all_residues.extend(chain.residues)

    for i, residue in enumerate(all_residues, start=1):
        residue.detach_parent()
        if reset_resid:
            het_flag, resseq, icode = residue.id
            residue.id = (het_flag, i, icode)
        if (
            hasattr(residue, "pdbx_description")
            and residue.pdbx_description not in all_description
        ):
            all_description.append(residue.pdbx_description)
        new_chain.add(residue)
    new_chain.pdbx_description = ", ".join(all_description)

    return new_chain


def get_charges(chain):
    """Get the total charge of a generated chain."""
    total_charge = 0
    for atom in chain.get_atoms():
        total_charge += atom.topo_definition.charge
    return round(total_charge, 3)


def chain_to_polymerchain(chain, reset_resid=True):
    """Convert a chain to a PolymerChain object. The chain type is determined based on
    the resnames of the residues in the chain. It will be assumed that no missing residues
    are present in the chain, and the canonical sequence will be generated based on the resnames.
    """
    resnames = set(res.resname for res in chain.residues)
    if resnames.issubset(protein_letters_3to1_extended):
        seq_dict = protein_letters_3to1_extended
        chain_type = "Polypeptide(L)"
    ## TODO(#63): Need to distinguish between DNA and RNA. It's all RNA for now.
    elif resnames.issubset(nucleic_letters_3to1_extended):
        seq_dict = nucleic_letters_3to1_extended
        chain_type = "Polyribonucleotide"
    elif resnames.issubset(nucleic_letters_1to3.values()):
        seq_dict = {k: k for k in nucleic_letters_1to3}
        chain_type = "Polyribonucleotide"
    else:
        all_names = (
            set(protein_letters_3to1_extended)
            | set(nucleic_letters_3to1_extended)
            | set(nucleic_letters_1to3.values())
        )
        unknown_resnames = resnames - all_names
        raise ValueError(
            f"Chain {chain.id} has residues with unknown resnames {unknown_resnames}. "
            "Cannot determine the chain type."
        )
    sequence = "".join(seq_dict[res.resname] for res in chain.residues)
    if not reset_resid:
        first_seq_num = chain.residues[0].id[1]
        # Fill in the missing residues at the beginning of the chain
        # with 'X' to match the sequence numbering. This is to ensure superimposition
        # is correct, which is based on the sequence alignment
        starting_seq = "X" * (first_seq_num - 1)
        sequence = starting_seq + sequence

    reported_res = [(res.id[1], res.resname) for res in chain.residues]
    polymer_chain = PolymerChain(
        chain.id,
        entity_id=1,
        author_chain_id=chain.id,
        chain_type=chain_type,
        known_sequence=sequence,
        canon_sequence=sequence,
        reported_missing_res=[],
        reported_res=reported_res,
    )
    for i, residue in enumerate(chain.residues, start=1):
        residue.detach_parent()
        if reset_resid:
            het_flag, resseq, icode = residue.id
            resseq = i
            residue.id = (het_flag, resseq, icode)
        polymer_chain.add(residue)
    return polymer_chain


_POLYMER_CHAIN_TYPES = (
    "Polypeptide(L)",
    "Polyribonucleotide",
    "Polydeoxyribonucleotide",
)
# Atoms kept when a residue is substituted; the topology generator rebuilds the rest.
_PEPTIDE_BACKBONE = ("N", "CA", "C", "O", "OXT")


def _one_letter(resname, chain_type):
    """One-letter code of a residue name; unknown names give 'X'."""
    if chain_type == "Polypeptide(L)":
        if resname in ("HSD", "HSE", "HSP"):
            return "H"
        return protein_letters_3to1_extended.get(resname, "X")
    lookup = {
        **{v: v for v in nucleic_letters_3to1_extended.values()},
        **nucleic_letters_3to1_extended,
    }
    # Biopython's nucleic keys are padded to three characters ("DA ").
    return lookup.get(resname, lookup.get(resname.ljust(3), "X"))


def _letters_match(observed, expected):
    return observed == expected or "X" in (observed, expected)


def merge_chains(chains, new_chain_id=None, sequence=None, **renumber_kwargs):
    """Merge polymer chains into one new PolymerChain, in the order given.

    Use this when separate chains in a file are pieces of one continuous
    polymer, e.g. the NS2B and NS3 chains of a single-chain NS2B-NS3 protease
    construct. The input chains are not modified; residues are copied.

    Residues are numbered 1, 2, 3, ... in the merged chain, so overlapping
    numbering in the input chains does not collide. Each residue records where
    it came from in ``residue.xtra["source_id"]`` as
    ``(author chain id, original residue id)``.

    Parameters
    ----------
    chains : list of PolymerChain
        Chains of the same polymer type, in sequence order.
    new_chain_id : str, optional
        ID of the merged chain. Default: ID of the first chain.
    sequence : str, optional
        Canonical sequence of the full polymer. If given, the merged chain is
        passed to :func:`renumber_by_sequence` and the result is returned, so
        residue numbers follow the sequence and missing residues become gaps.
        Without it, the merged chain knows only the residues present.
    **renumber_kwargs
        Passed to :func:`renumber_by_sequence` when ``sequence`` is given.

    Returns
    -------
    PolymerChain
    """
    if len(chains) == 0:
        raise ValueError("No chains to merge.")
    chain_types = {getattr(chain, "chain_type", None) for chain in chains}
    if len(chain_types) != 1 or not chain_types <= set(_POLYMER_CHAIN_TYPES):
        raise ValueError(
            f"Only polymer chains of one type can be merged; got {sorted(map(str, chain_types))}."
        )
    chain_type = chain_types.pop()
    first = chains[0]
    if new_chain_id is None:
        new_chain_id = first.id

    residues = []
    for chain in chains:
        source = getattr(chain, "author_chain_id", None) or chain.id
        for res in sorted(chain, key=lambda r: r.id[1:]):
            new_res = res.copy()
            new_res.xtra.setdefault("source_id", (source, res.id))
            _keep_author_seq_id(new_res, res.id[1])
            residues.append(new_res)

    seq = "".join(_one_letter(res.resname, chain_type) for res in residues)
    merged = PolymerChain(
        new_chain_id,
        entity_id=getattr(first, "entity_id", None) or 1,
        author_chain_id=new_chain_id,
        chain_type=chain_type,
        known_sequence=seq,
        canon_sequence=seq,
        # missing_res compares names with HSD/HSE/HSP read as HIS
        reported_res=[
            (i, "HIS" if res.resname in ("HSD", "HSE", "HSP") else res.resname)
            for i, res in enumerate(residues, start=1)
        ],
        reported_missing_res=[],
    )
    for i, res in enumerate(residues, start=1):
        res.id = (res.id[0], i, " ")
        merged.add(res)

    if sequence is not None:
        return renumber_by_sequence(merged, sequence, **renumber_kwargs)
    return merged


# Atoms of the bond between consecutive residues: (atom of i, atom of i + 1)
_LINK_ATOMS = {
    "Polypeptide(L)": ("C", "N"),
    "Polyribonucleotide": ("O3'", "P"),
    "Polydeoxyribonucleotide": ("O3'", "P"),
}


def _keep_author_seq_id(res, resseq):
    """Record the residue's number in the file as its author number, unless the
    parser already gave it one (mmCIF's auth_seq_id)."""
    targets = [res]
    if res.is_disordered() == 2:
        targets = list(res.child_dict.values())
    for target in targets:
        if getattr(target, "author_seq_id", None) is None:
            target.author_seq_id = resseq


def _split_at_breaks(residues, bond_cutoff, link_atoms=("C", "N")):
    """Split residues (in order) wherever the bond between consecutive residues,
    C(i)-N(i+1) for a peptide and O3'(i)-P(i+1) for a nucleic acid, is broken."""
    prev_atom, next_atom = link_atoms
    pieces = []
    for res in residues:
        if pieces:
            prev = pieces[-1][-1]
            if (
                prev_atom in prev
                and next_atom in res
                and np.linalg.norm(prev[prev_atom].coord - res[next_atom].coord)
                <= bond_cutoff
            ):
                pieces[-1].append(res)
                continue
        pieces.append([res])
    return pieces


def _source_resseq(res):
    source_chain, (_het, resseq, _icode) = res.xtra.get("source_id", (None, res.id))
    return source_chain, resseq


def _place_pieces(pieces, piece_seqs, sequence, min_identity):
    """Place each piece on the sequence without gaps, keeping the pieces in order.

    Returns one (start, n_identical) per piece, start 0-based. The best
    placement maximises the identical residues; ties are broken by how many
    consecutive pieces from the same input chain keep their original spacing.
    Raises ValueError if a piece cannot be placed or the best choice is not unique.
    """
    candidates = []
    for k, seq in enumerate(piece_seqs):
        n = len(seq)
        found, best_seen = [], 0
        for start in range(len(sequence) - n + 1):
            same = sum(
                _letters_match(a, b) for a, b in zip(seq, sequence[start : start + n])
            )
            best_seen = max(best_seen, same)
            if same >= min_identity * n:
                found.append((start, same))
        if not found:
            src = _source_resseq(pieces[k][0])
            raise ValueError(
                f"Piece {k} ({n} residues from chain {src[0]}, starting at residue "
                f"{src[1]}: {seq}) matches no stretch of the sequence with identity "
                f">= {min_identity} (best: {best_seen}/{n})."
            )
        candidates.append(found)

    def spacing_bonus(k, prev_start, start):
        src_prev, last_prev = _source_resseq(pieces[k - 1][-1])
        src_cur, first_cur = _source_resseq(pieces[k][0])
        if src_prev != src_cur:
            return 0
        seq_gap = start - (prev_start + len(piece_seqs[k - 1]) - 1)
        return int(seq_gap == first_cur - last_prev)

    # states: start of the current piece -> (score, n_paths, path)
    states = {start: ((same, 0), 1, [(start, same)]) for start, same in candidates[0]}
    for k in range(1, len(pieces)):
        new_states = {}
        for start, same in candidates[k]:
            best, n_paths = None, 0
            for prev_start, (score, count, path) in states.items():
                if prev_start + len(piece_seqs[k - 1]) > start:
                    continue
                total = (
                    score[0] + same,
                    score[1] + spacing_bonus(k, prev_start, start),
                )
                if best is None or total > best[0]:
                    best, n_paths = (total, path + [(start, same)]), count
                elif total == best[0]:
                    n_paths += count
            if best is not None:
                new_states[start] = (best[0], n_paths, best[1])
        if not new_states:
            raise ValueError(
                f"Piece {k} cannot be placed after piece {k - 1}; are the chains "
                "given in sequence order?"
            )
        states = new_states

    top = max(score for score, _, _ in states.values())
    winners = [(count, path) for score, count, path in states.values() if score == top]
    if sum(count for count, _ in winners) > 1:
        ambiguous = [
            f"piece {k} ({piece_seqs[k]}): starts {[s + 1 for s, _ in c]}"
            for k, c in enumerate(candidates)
            if len(c) > 1
        ]
        raise ValueError(
            "The placement of the pieces on the sequence is not unique. Candidates: "
            + "; ".join(ambiguous)
            + ". Remove or trim the short pieces, or raise min_identity."
        )
    return winners[0][1]


_ON_MISMATCH = ("raise", "keep", "substitute")
# Default largest link distance, in Å: C-N peptide bond 1.33, O3'-P 1.61
_DEFAULT_BOND_CUTOFF = {"Polypeptide(L)": 1.8, "nucleic": 2.0}
_DNA_RESNAMES = ("DA", "DC", "DG", "DT", "DU", "DI", "DN")


def renumber_by_sequence(
    chain,
    sequence,
    min_identity=0.8,
    substitute_mismatches=None,
    bond_cutoff=None,
    new_chain_id=None,
    *,
    on_mismatch="raise",
):
    """Number a polymer chain by its sequence, so missing residues become gaps.

    For structures without sequence information (PDB files) or with numbering
    that does not follow the sequence. The chain is cut into unbroken pieces
    wherever the bond between consecutive residues (C-N for a peptide, O3'-P
    for a nucleic acid) is longer than ``bond_cutoff``; each piece is placed on
    the sequence without gaps, in order, at the position with the most
    identical residues. No alignment parameters need tuning. The input chain is
    not modified.

    Each residue's number in the input becomes its ``author_seq_id`` (unless the
    parser already set one, as mmCIF does), and ``residue.xtra["source_id"]``
    records ``(author chain id, original residue id)``.

    Residues that differ from the sequence (mutations, engineered residues) are
    handled by ``on_mismatch``:

    - ``"raise"`` (default): raise ``ValueError`` listing them.
    - ``"keep"``: keep them; the chain's canonical sequence records the residue
      that is present, so they are never treated as missing. A warning lists them.
    - ``"substitute"``: rename them to the sequence's residue and reduce them to
      backbone atoms (plus CB unless the new residue is GLY); the topology
      generator rebuilds the side chain. A warning lists them. Polypeptides only.

    Parameters
    ----------
    chain : PolymerChain
        Polypeptide or nucleic acid chain to renumber, e.g. from :func:`merge_chains`.
    sequence : str
        One-letter sequence of the whole chain. ``X`` (``N`` for a nucleic
        acid) matches anything.
    min_identity : float
        Lowest fraction of identical residues for a piece to be placed.
    on_mismatch : {"raise", "keep", "substitute"}
        Keyword-only. What to do with residues that differ from the sequence
        (see above).
    bond_cutoff : float, optional
        Largest link distance, in Å, still treated as a bond. Default 1.8 for
        a peptide (C-N) and 2.0 for a nucleic acid (O3'-P).
    new_chain_id : str, optional
        ID of the new chain. Default: the input chain's ID.
    substitute_mismatches : bool, optional
        Deprecated; use ``on_mismatch``. True means ``"substitute"`` and False
        ``"keep"``.

    Returns
    -------
    PolymerChain
        New chain numbered 1..len(sequence). ``chain.sequence_mapping`` lists,
        for each piece, where it was placed, its identity and its mismatches.
    """
    if substitute_mismatches is not None:
        warnings.warn(
            "substitute_mismatches is deprecated; use "
            'on_mismatch="substitute" or on_mismatch="keep".',
            DeprecationWarning,
            stacklevel=2,
        )
        on_mismatch = "substitute" if substitute_mismatches else "keep"
    if on_mismatch not in _ON_MISMATCH:
        raise ValueError(
            f"on_mismatch must be one of {_ON_MISMATCH}, not {on_mismatch!r}."
        )
    chain_type = getattr(chain, "chain_type", None)
    if chain_type not in _LINK_ATOMS:
        raise NotImplementedError(
            "renumber_by_sequence supports polypeptide and nucleic acid chains, "
            f"not {chain_type}."
        )
    is_peptide = chain_type == "Polypeptide(L)"
    if on_mismatch == "substitute" and not is_peptide:
        raise NotImplementedError(
            'on_mismatch="substitute" supports polypeptide chains only.'
        )
    if bond_cutoff is None:
        bond_cutoff = _DEFAULT_BOND_CUTOFF[
            "Polypeptide(L)" if is_peptide else "nucleic"
        ]
    sequence = str(sequence).strip().upper()
    if not is_peptide:
        # N is the nucleic acids' "any"
        sequence = sequence.replace("N", "X")
    residues = sorted(chain, key=lambda r: r.id[1:])
    if len(residues) == 0:
        raise ValueError(f"{chain} has no residues.")
    source = getattr(chain, "author_chain_id", None) or chain.id
    copies = []
    for res in residues:
        new_res = res.copy()
        new_res.xtra.setdefault("source_id", (source, res.id))
        _keep_author_seq_id(new_res, _source_resseq(new_res)[1])
        copies.append(new_res)

    pieces = _split_at_breaks(copies, bond_cutoff, _LINK_ATOMS[chain_type])
    piece_seqs = [
        "".join(_one_letter(r.resname, chain_type) for r in p) for p in pieces
    ]
    placements = _place_pieces(pieces, piece_seqs, sequence, min_identity)

    is_dna = chain_type == "Polydeoxyribonucleotide" or any(
        res.resname in _DNA_RESNAMES for res in residues
    )

    def three_letter(letter):
        if is_peptide:
            return protein_letters_1to3.get(letter, "UNK").upper()
        if letter not in "ACGTUI":
            return "DN" if is_dna else "N"
        return f"D{letter}" if is_dna else letter

    canon = list(sequence)
    resnames = [three_letter(letter) for letter in sequence]
    mapping, mismatches, offsets = [], [], {}
    for k, (piece, seq, (start, same)) in enumerate(
        zip(pieces, piece_seqs, placements)
    ):
        piece_mismatches = []
        for i, (res, letter) in enumerate(zip(piece, seq)):
            pos = start + i + 1
            src_chain, src_resseq = _source_resseq(res)
            offsets.setdefault(src_chain, set()).add(pos - src_resseq)
            res.id = (res.id[0], pos, " ")
            matched = _matching_name(res, letter, sequence[pos - 1], chain_type)
            if matched is not None:
                # Keep the observed name (MSE for M, any name at an X), so
                # missing_res, which compares names, counts it as present.
                if matched not in ("HSD", "HSE", "HSP"):
                    resnames[pos - 1] = matched
                continue
            expected = resnames[pos - 1]
            piece_mismatches.append((pos, res.resname, expected))
            if on_mismatch == "substitute":
                _substitute_residue(res, expected)
            elif on_mismatch == "keep":
                canon[pos - 1] = letter
                resnames[pos - 1] = res.resname
        mismatches.extend(piece_mismatches)
        mapping.append(
            {
                "piece": k,
                "source_first": _res_source_label(piece[0]),
                "source_last": _res_source_label(piece[-1]),
                "start": start + 1,
                "end": start + len(piece),
                "identity": round(same / len(piece), 3),
                "mismatches": piece_mismatches,
            }
        )

    if mismatches:
        listed = ", ".join(
            f"{obs}{pos} (sequence: {exp})" for pos, obs, exp in mismatches
        )
        if on_mismatch == "raise":
            raise ValueError(
                f"Residues that differ from the sequence: {listed}. Pass "
                'on_mismatch="keep" to keep them, or on_mismatch="substitute" to '
                "replace them by the sequence's residue."
            )
        action = (
            "replaced by the sequence's residue; their side chains are rebuilt by the "
            "topology generator"
            if on_mismatch == "substitute"
            else 'kept as in the structure (on_mismatch="substitute" replaces them)'
        )
        warnings.warn(f"Residues that differ from the sequence, {action}: {listed}.")
    for src_chain, chain_offsets in offsets.items():
        if len(chain_offsets) > 1:
            warnings.warn(
                f"Pieces of chain {src_chain} were placed with different numbering "
                f"offsets {sorted(chain_offsets)}. Check chain.sequence_mapping."
            )

    canon_seq = "".join(canon)
    new_chain = PolymerChain(
        new_chain_id or chain.id,
        entity_id=getattr(chain, "entity_id", None) or 1,
        author_chain_id=getattr(chain, "author_chain_id", None) or chain.id,
        chain_type=chain_type,
        known_sequence=canon_seq,
        canon_sequence=canon_seq,
        reported_res=list(enumerate(resnames, start=1)),
        reported_missing_res=[],
    )
    for piece in pieces:
        for res in piece:
            new_chain.add(res)
    new_chain.sort_residues()
    new_chain.sequence_mapping = mapping
    return new_chain


def _matching_name(res, letter, expected, chain_type):
    """Name of the residue that matches the sequence's letter, or None.

    At a position with two residue names (a DisorderedResidue, #189) any
    alternative may match the sequence, not only the selected one.
    """
    if _letters_match(letter, expected):
        return res.resname
    if res.is_disordered() == 2:
        for name in res.child_dict:
            if _letters_match(_one_letter(name, chain_type), expected):
                return name
    return None


def _res_source_label(res):
    """'chain:resseq' of the residue in its original chain."""
    src_chain, resseq = _source_resseq(res)
    return f"{src_chain}:{resseq}"


def _substitute_residue(res, new_resname):
    """Rename a residue and keep only backbone atoms (and CB unless GLY)."""
    keep = set(_PEPTIDE_BACKBONE)
    if new_resname != "GLY":
        keep.add("CB")
    for atom in list(res.get_atoms()):
        if atom.get_id() not in keep:
            res.detach_child(atom.get_id())
    res.resname = new_resname
    het, resseq, icode = res.id
    if het.startswith("H_"):
        res.id = (" ", resseq, icode)


# Alternate locations (#153). Topology generation needs one location per atom, so the
# user settles them first with ``resolve_altlocs``; ``TopologyGenerator`` refuses an
# entity that still has any (``get_altloc_entities``).

_ALTLOC_STRATEGIES = ("first", "occupancy")


def _residues_of(entity):
    """Residues under a Structure, Model, Chain or Residue, alternative-name
    wrappers (``DisorderedResidue``) included as such."""
    level = entity.level
    if level == "R":
        return [entity]
    if level == "C":
        return list(entity.child_list)
    if level == "M":
        return [res for chain in entity for res in chain.child_list]
    if level == "S":
        return [res for model in entity for chain in model for res in chain.child_list]
    raise TypeError(
        "Expected a Structure, Model, Chain or Residue; "
        f"got {type(entity).__name__} (level {level!r})"
    )


def get_altloc_entities(entity):
    """Return the entities under ``entity`` that still hold alternate locations.

    The list contains each ``DisorderedResidue`` (one position with alternative
    residue names, e.g. a point mutation) and each ``DisorderedAtom`` (one atom
    with alternate positions) in a residue that is not itself disordered. An empty
    list means every atom has exactly one location.
    """
    found = []
    for res in _residues_of(entity):
        if isinstance(res, _BioDisorderedResidue):
            found.append(res)
            continue
        found.extend(a for a in res.child_list if isinstance(a, _BioDisorderedAtom))
    return found


def _label_occupancy(residues):
    """{altloc label: summed occupancy} over the atoms of ``residues``. A blank
    label counts when it is one location of a DisorderedAtom (an atom deposited
    with and without a label); ordinary atoms without a label do not."""
    occupancy = {}
    for res in residues:
        for atom in res.child_list:
            disordered = isinstance(atom, _BioDisorderedAtom)
            locations = atom.child_dict.values() if disordered else (atom,)
            for location in locations:
                label = location.get_altloc()
                if label and (label.strip() or disordered):
                    occupancy[label] = occupancy.get(label, 0.0) + (
                        location.occupancy or 0.0
                    )
    return occupancy


def _pick_label(occupancy, altloc):
    if not occupancy:
        return None
    if altloc == "first":
        return min(occupancy)
    if altloc == "occupancy":
        # max() keeps the first of equal values, so ties go to the earlier label
        return max(sorted(occupancy), key=occupancy.__getitem__)
    return altloc if altloc in occupancy else min(occupancy)


def _keep_residue_alternative(wrapper, label):
    """Replace a DisorderedResidue in its chain with the alternative holding
    ``label`` (the one with the most occupancy for it). Return the residue kept."""
    children = list(wrapper.child_dict.values())
    holding = [c for c in children if label in _label_occupancy([c])]
    if holding:
        keep = max(holding, key=lambda c: _label_occupancy([c])[label])
    else:
        keep = wrapper.selected_child
    chain = wrapper.parent
    if chain is not None:
        # by identity: Entity.__eq__ compares ids, which the alternatives share
        i = next(i for i, r in enumerate(chain.child_list) if r is wrapper)
        chain.child_list[i] = keep
        # The alternatives of a modified residue and its unmodified form differ
        # in hetero flag (#215): key the residue kept by its own id.
        del chain.child_dict[wrapper.id]
        chain.child_dict[keep.id] = keep
        lookup = getattr(chain, "het_resseq_lookup", None)
        if lookup is not None:
            if lookup.get(wrapper.id[1]) == wrapper.id:
                lookup.pop(wrapper.id[1])
            if keep.id[0].startswith("H_") or keep.id[2] != " ":
                lookup[keep.id[1]] = keep.id
        keep.set_parent(chain)
        _report_kept_residue(chain, wrapper.id[1], keep.resname)
    else:
        keep.detach_parent()
    return keep


def _report_kept_residue(chain, resseq, resname):
    """Make the chain's sequence record name ``resname`` at ``resseq``, so that
    ``missing_res`` does not list a discarded alternative as missing.

    ``reported_res`` may list several names at one position (sequence
    heterogeneity) while ``can_seq`` has one letter per position, so the letters
    are aligned by position, not by entry. Entries for other names at
    ``resseq`` are dropped; if ``resname`` is not among them, the first is renamed.
    """
    reported = getattr(chain, "reported_res", None)
    if not reported:
        return
    seq_name = "HIS" if resname in ("HSD", "HSE", "HSP") else resname
    placed = (resseq, seq_name) in reported
    new_reported = []
    for pos, name in reported:
        if pos == resseq and name != seq_name:
            if placed:
                continue
            name = seq_name
            placed = True
        new_reported.append((pos, name))
    can_seq = getattr(chain, "can_seq", None)
    positions = list(dict.fromkeys(pos for pos, _ in reported))
    chain.reported_res = new_reported
    if can_seq is None or len(can_seq) != len(positions) or resseq not in positions:
        return
    letters = list(str(can_seq))
    letters[positions.index(resseq)] = chain.letter_3to1_dict.get(seq_name, "X")
    chain.can_seq = Seq("".join(letters))


def _keep_atom_locations(residue, label, replaced, wanted=None):
    """Replace each DisorderedAtom of ``residue`` by its location ``label`` (or its
    first label if it has no such location). Record in ``replaced`` what became of
    the wrapper and each location. Return (atoms resolved, atoms lacking ``wanted``,
    the label the caller asked for, which defaults to ``label``)."""
    wanted = wanted or label
    n_atoms = n_fallback = 0
    for i, atom in enumerate(residue.child_list):
        if not isinstance(atom, _BioDisorderedAtom):
            continue
        if wanted not in atom.child_dict:
            n_fallback += 1
        keep = atom.child_dict.get(label)
        if keep is None:
            keep = atom.child_dict[min(atom.child_dict)]
        residue.child_list[i] = keep
        residue.child_dict[atom.get_id()] = keep
        keep.set_parent(residue)
        replaced[id(atom)] = (atom, keep)
        for child in atom.child_dict.values():
            replaced[id(child)] = (child, keep if child is keep else None)
        n_atoms += 1
    for atom in residue.child_list:
        atom.disordered_flag = 0
    residue.disordered = 0
    return n_atoms, n_fallback


def _discard_alternatives(wrapper, keep, replaced):
    """Record the atoms of the alternatives of ``wrapper`` other than ``keep`` as
    discarded in ``replaced``."""
    for child in wrapper.child_dict.values():
        if child is keep:
            continue
        for atom in child.child_list:
            replaced[id(atom)] = (atom, None)
            for loc in getattr(atom, "child_dict", {}).values():
                replaced[id(loc)] = (loc, None)


def _models_of(entity):
    if entity.level == "S":
        return list(entity)
    node = entity
    while node is not None and node.level != "M":
        node = node.parent
    return [] if node is None else [node]


def resolve_altlocs(entity, altloc="first", QUIET=False):
    """Keep one location for every atom and one residue at every position.

    Crystal structures record alternate locations: atoms with several positions
    (``DisorderedAtom``) and positions with several residue names, such as a point
    mutation (``DisorderedResidue``). CHARMM topology needs exactly one of each, so
    ``TopologyGenerator`` refuses an entity that still has them; call this first.
    The entity is modified in place.

    Parameters
    ----------
    entity : Structure, Model, Chain or Residue
        The entity to resolve; an ``OrganizedModel`` works too. A
        ``DisorderedResidue`` must be in a chain: it is replaced in that chain by
        the alternative kept.
    altloc : str, default "first"
        Which location to keep, chosen per residue so that the atoms of one
        residue come from the same conformer:

        - ``"first"``: the first label in alphabetical order (usually ``"A"``);
        - ``"occupancy"``: the label with the largest summed occupancy over the
          residue's atoms (ties go to the earlier label);
        - a label such as ``"B"``: that label wherever it exists; a residue or atom
          without it keeps its first label.

        At a position with alternative residue names, the residue that holds the
        chosen label is kept and the others are discarded.
    QUIET : bool, default False
        If True, do not warn about fallbacks or dropped connections.

    Returns
    -------
    dict
        Counts: ``"residues"`` (positions where alternative residue names were
        reduced to one), ``"atoms"`` (atoms reduced to one location) and
        ``"fallback"`` (atoms or residues that lacked the requested label and kept
        another one).

    Notes
    -----
    The atoms kept retain their deposited ``altloc`` label and occupancy. The
    matched connections of the models above ``entity`` (``Model.connect_atoms``:
    disulfide, covalent and metal bonds) are moved to the atoms kept; a connection
    to a discarded location or alternative residue is dropped with a warning.
    """
    if not isinstance(altloc, str) or not (
        altloc in _ALTLOC_STRATEGIES or (len(altloc) == 1 and altloc.strip())
    ):
        raise ValueError(
            f"altloc must be 'first', 'occupancy' or a one-character label; got {altloc!r}"
        )
    if isinstance(entity, _BioDisorderedResidue) and entity.parent is None:
        raise ValueError(
            "This DisorderedResidue is in no chain, so it cannot be replaced by the "
            "alternative kept; resolve the chain that holds it."
        )
    explicit = None if altloc in _ALTLOC_STRATEGIES else altloc
    counts = {"residues": 0, "atoms": 0, "fallback": 0}
    replaced = {}
    for res in _residues_of(entity):
        if isinstance(res, _BioDisorderedResidue):
            occupancy = _label_occupancy(res.child_dict.values())
            label = _pick_label(occupancy, altloc)
            if explicit and label != explicit:
                counts["fallback"] += 1
            wrapper = res
            res = _keep_residue_alternative(wrapper, label)
            _discard_alternatives(wrapper, res, replaced)
            counts["residues"] += 1
            wanted = None  # a missing label is counted once, for the residue
        else:
            if not any(isinstance(a, _BioDisorderedAtom) for a in res.child_list):
                continue
            label = _pick_label(_label_occupancy([res]), altloc)
            wanted = explicit
        n_atoms, n_fallback = _keep_atom_locations(res, label, replaced, wanted)
        counts["atoms"] += n_atoms
        counts["fallback"] += n_fallback
    if replaced:
        _move_connections(entity, replaced, QUIET)
    if counts["fallback"] and not QUIET:
        warnings.warn(
            f"{counts['fallback']} atom(s) or residue(s) had no location {altloc!r}"
            " and kept another label instead."
        )
    return counts


def _move_connections(entity, replaced, QUIET):
    """Point the matched connections of the models above ``entity`` at the atoms
    kept. Matches are updated in place rather than rebuilt from ``connect_dict``:
    records no longer match atoms that were renamed since parsing (e.g. ions by
    ``OrganizedModel``). The records of dropped connections are removed from
    ``connect_dict`` too, since some consumers (the pyCHARMM adaptor's DISU
    patches) read the records."""
    for model in _models_of(entity):
        lost = {}
        for kind, pairs in getattr(model, "connect_atoms", {}).items():
            kept, dropped = [], []
            for pair in pairs:
                moved = []
                for atom in pair:
                    old, new = replaced.get(id(atom), (atom, atom))
                    moved.append(new if old is atom else atom)
                if any(a is None for a in moved):
                    dropped.append(pair)
                else:
                    kept.append(tuple(moved))
            pairs[:] = kept
            if dropped:
                lost[kind] = len(dropped)
                _drop_connect_records(model, kind, dropped)
        if lost and not QUIET:
            warnings.warn(
                "Connections to a discarded alternate location were dropped from "
                f"model {model.id}: {lost}"
            )


def _record_names(record_atom, atom):
    """True if one atom entry of a connect record names ``atom``."""
    residue = atom.parent
    chain = residue.parent if residue is not None else None
    if chain is None:
        return False
    altloc = record_atom.get("altloc")
    resseq = record_atom.get("resseq")
    if resseq is None:  # heterogens are recorded by name, without a number
        same_residue = str(record_atom.get("resname")) == residue.resname
    else:
        same_residue = resseq == residue.id[1]
    return (
        record_atom.get("chain") == chain.id
        and same_residue
        and record_atom.get("atom_id") == atom.get_id()
        and (not altloc or not altloc.strip() or altloc == atom.get_altloc())
    )


def _drop_connect_records(model, kind, dropped_pairs):
    """Remove from ``model.connect_dict[kind]`` the records of ``dropped_pairs``.
    The dict and the list are replaced, not edited: models of one structure share
    the dict, and an ``OrganizedModel`` shares the parsed model's lists."""
    records = getattr(model, "connect_dict", {}).get(kind)
    if not records:
        return
    keep = []
    for record in records:
        a, b = record[0], record[1]
        if any(
            (_record_names(a, x) and _record_names(b, y))
            or (_record_names(a, y) and _record_names(b, x))
            for x, y in dropped_pairs
        ):
            continue
        keep.append(record)
    # StructureBuilder gives every model of a structure the same dict
    model.connect_dict = dict(model.connect_dict)
    model.connect_dict[kind] = keep
