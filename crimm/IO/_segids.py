"""Segment ids in PSF and CRD output.

Segids are assigned when a chain's topology is generated (``chain_segid`` in
``crimm.Modeller.TopoLoader``: PA1, SB1, WA1, ...) or read from a PSF. The
writers write them as they are and never assign any, so a PSF and a CRD of the
same model agree whichever is written first.
"""


def require_segids(atoms, file_kind: str) -> None:
    """Raise ValueError if any residue of ``atoms`` has a blank segid."""
    blank = []
    seen = set()
    for atom in atoms:
        residue = atom.parent
        if residue is None or id(residue) in seen:
            continue
        seen.add(id(residue))
        if not (getattr(residue, "segid", None) or "").strip():
            blank.append(residue)
    if not blank:
        return
    chains = sorted({str(getattr(res.parent, "id", "?")) for res in blank})
    first = blank[0]
    raise ValueError(
        f"{len(blank)} residue(s) have no segid (chains {', '.join(chains)}; first: "
        f"{first.resname} {first.id[1]}), so the {file_kind} cannot name their "
        "segment. Segids are assigned when the topology is generated "
        "(TopologyGenerator.generate / generate_model); set residue.segid for "
        "residues added afterwards."
    )
