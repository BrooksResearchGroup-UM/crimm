"""Chains without topology in PSF and CRD output.

A PSF and the CRD written with it must hold the same atoms, so both writers refuse
a chain that has no topology (e.g. a ligand without CGenFF) unless the caller asks
to leave such chains out of both files.
"""

import warnings
from typing import List


def _chains_of(entity) -> list:
    """The chains of a Model, Structure, Chain or list of chains; a Residue or
    Atom has none."""
    if isinstance(entity, (list, tuple)):
        return [chain for item in entity for chain in _chains_of(item)]
    if hasattr(entity, "get_chains"):
        return list(entity.get_chains())
    if hasattr(entity, "child_list") and hasattr(entity, "topology"):
        return [entity]  # a chain
    return []


def untyped_chains(entity) -> list:
    """The chains of ``entity`` whose topology has not been generated."""
    return [
        chain
        for chain in _chains_of(entity)
        if hasattr(chain, "topology") and chain.topology is None
    ]


def _describe(chains) -> str:
    descriptions = []
    for chain in chains:
        resnames = sorted({residue.resname for residue in chain})
        shown = ", ".join(resnames[:5]) + (", ..." if len(resnames) > 5 else "")
        kind = getattr(chain, "chain_type", None) or "chain"
        descriptions.append(f"{chain.id} ({kind}: {shown})")
    return "; ".join(descriptions)


def check_untyped_chains(
    entity, drop_untyped_chains: bool, file_kind: str, warn: bool = True
) -> List:
    """Return the chains of ``entity`` that have no topology.

    Raises ValueError if there are any and ``drop_untyped_chains`` is False. With
    ``drop_untyped_chains=True`` the caller leaves them out of the ``file_kind``
    ("PSF" or "CRD") file and, if ``warn``, says so.
    """
    chains = untyped_chains(entity)
    if not chains:
        return []
    if not drop_untyped_chains:
        raise ValueError(
            f"Chains without topology: {_describe(chains)}. The PSF and the CRD "
            "must hold the same atoms. Generate their topology first (for a "
            "ligand, TopologyGenerator(cgenff_excutable_path=...)), or pass "
            "drop_untyped_chains=True to leave them out of both the PSF and the CRD."
        )
    if warn:
        other = "CRD" if file_kind == "PSF" else "PSF"
        warnings.warn(
            f"Chains without topology left out of the {file_kind} "
            f"(drop_untyped_chains=True): {_describe(chains)}. Write the {other} "
            "with drop_untyped_chains=True too, so the files agree.",
            UserWarning,
            stacklevel=3,
        )
    return chains
