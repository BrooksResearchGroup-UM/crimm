"""ArcLoopBuilder: the last-resort loop builder that bridges a gap with an arc (#50).

Gaps are made by deleting residues from 1UBQ; its SEQRES keeps them in
``reported_res``, so they show up as missing.
"""

import warnings

import numpy as np
import pytest

from crimm.Modeller import TopologyGenerator
from crimm.Modeller.LoopBuilder import ArcLoopBuilder, build_arc_loops, report_loops
from crimm.Modeller.TopoFixer import fix_chain

BACKBONE = ("N", "CA", "C", "O")


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    return np.degrees(
        np.arccos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2))
    )


def _gapped_chain(organized_model, *gaps):
    model = organized_model("1ubq")
    chain = model.protein[0]
    for residue in list(chain):
        if any(first <= residue.id[1] <= last for first, last in gaps):
            chain.detach_child(residue.id)
    return model, chain


def _build(chain, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_arc_loops(chain, **options)


def test_short_loop_is_bridged_with_ideal_backbone(organized_model):
    _, chain = _gapped_chain(organized_model, (30, 32))
    built = _build(chain)
    assert built.missing_res == []
    for resseq in (30, 31, 32):
        assert {atom.get_id() for atom in built[resseq]} == set(BACKBONE)
        residue = built[resseq]
        assert residue["N"] - residue["CA"] == pytest.approx(1.46, abs=0.01)
        assert _angle(residue["N"].coord, residue["CA"].coord, residue["C"].coord) == (
            pytest.approx(111, abs=15)
        )
    for resseq in range(29, 33):  # from the anchor to the target
        assert built[resseq]["CA"] - built[resseq + 1]["CA"] == pytest.approx(
            3.8, abs=0.01
        )
        assert built[resseq]["C"] - built[resseq + 1]["N"] == pytest.approx(
            1.33, abs=0.1
        )


def test_the_chain_is_copied_unless_inplace(organized_model):
    _, chain = _gapped_chain(organized_model, (30, 32))
    built = _build(chain)
    assert built is not chain
    assert len(chain) == 73 and len(built) == 76
    assert _build(chain, inplace=True) is chain
    assert len(chain) == 76


# Atoms of the residues on either side that the loop's end residues bond to
BONDED_ANCHOR = ("C", "CA", "O")
BONDED_TARGET = ("N", "CA", "CD")


def test_loop_does_not_run_through_the_protein(organized_model):
    """Every atom counts, the side chains of the residues on either side
    included, except the backbone atoms the loop bonds to."""
    _, chain = _gapped_chain(organized_model, (8, 10))
    built = _build(chain)
    loop = np.array([built[r][name].coord for r in (8, 9, 10) for name in BACKBONE])
    rest = np.array(
        [
            atom.coord
            for residue in built
            if not 8 <= residue.id[1] <= 10
            for atom in residue
            if not (residue.id[1] == 7 and atom.get_id() in BONDED_ANCHOR)
            and not (residue.id[1] == 11 and atom.get_id() in BONDED_TARGET)
        ]
    )
    closest = np.min(np.linalg.norm(loop[:, None] - rest[None], axis=2))
    assert closest > ArcLoopBuilder.CLASH_DIST


def _bare_loop(n_residues=3):
    return {
        "anchor": {"CA": np.array([0.0, 0.0, 0.0]), "C": np.array([1.2, 0.9, 0.0])},
        "target": {"CA": np.array([7.0, 0.0, 0.0]), "N": np.array([5.8, 0.9, 0.0])},
        "loop": ["GLY", "ALA", "SER", "THR"][:n_residues],
        "loop_res_ids": list(range(2, 2 + n_residues)),
    }


def test_anchor_side_chain_is_an_obstacle():
    """From the Macroscope review of #220: an atom of the anchor residue other
    than the backbone the loop bonds to is avoided."""
    loop = _bare_loop()
    first = ArcLoopBuilder(loop, []).build()
    blocker = first[0]["CA"].coord.copy()
    loop["anchor_atoms"] = {**loop["anchor"], "CB": blocker}
    builder = ArcLoopBuilder(loop, [])
    second = builder.build()
    distances = [
        np.linalg.norm(res[name].coord - blocker) for res in second for name in BACKBONE
    ]
    assert min(distances) > ArcLoopBuilder.CLASH_DIST
    assert builder.n_clashes == 0  # the bonded anchor C and CA do not count


def test_gap_next_to_a_modified_residue_is_built(organized_model):
    """From the Macroscope review of #220: a heterogen neighbor (id 'H_...') is
    found by its sequence number."""
    _, chain = _gapped_chain(organized_model, (30, 32))
    residue = chain[29]
    chain.detach_child(residue.id)
    residue.id = ("H_MLY", 29, " ")
    chain.add(residue)
    chain.sort_residues()
    loops = report_loops(chain)
    assert [loop["anchor_id"] for loop in loops] == [("H_MLY", 29, " ")]
    assert _build(chain).missing_res == []


def test_two_residue_loop_keeps_ideal_spacing(organized_model):
    """From the Macroscope review of #220: with no arc between the junctions,
    the two C-alphas must still be 3.8 Å apart."""
    _, chain = _gapped_chain(organized_model, (31, 32))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing to warn about
        built = build_arc_loops(chain)
    for resseq in range(30, 33):
        assert built[resseq]["CA"] - built[resseq + 1]["CA"] == pytest.approx(
            3.8, abs=0.15
        )
        assert built[resseq]["C"] - built[resseq + 1]["N"] == pytest.approx(
            1.33, abs=0.1
        )


def test_one_residue_that_cannot_join_ideally_warns(organized_model):
    _, chain = _gapped_chain(organized_model, (31, 31))
    with pytest.warns(UserWarning, match="could not be joined with ideal peptides"):
        build_arc_loops(chain)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_arc_swings_away_from_the_walls(side):
    """Walls on one side of the anchor-target axis push the arc to the other."""
    loop = _bare_loop()
    grid = np.mgrid[-4:12:1.0, -8:9:1.0, 2:9:1.0].reshape(3, -1).T
    walls = grid * np.array([1.0, 1.0, side])
    residues = ArcLoopBuilder(loop, walls).build()
    mean_z = np.mean([res[name].coord[2] for res in residues for name in BACKBONE])
    assert np.sign(mean_z) == -side


def test_loops_longer_than_eight_residues_warn(organized_model):
    _, chain = _gapped_chain(organized_model, (50, 58))
    with pytest.warns(UserWarning, match="Loop of 9 residues .* longer than 8"):
        build_arc_loops(chain)


def test_eight_residue_loop_does_not_warn_about_length(organized_model):
    _, chain = _gapped_chain(organized_model, (51, 58))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        built = build_arc_loops(chain)
    assert built.missing_res == []
    assert not any("longer than" in str(w.message) for w in caught)


def test_topology_and_side_chains_follow(organized_model):
    """The workflow: arc loops, then topology without allow_segments, then
    fix_chain builds the side chains and hydrogens."""
    _, chain = _gapped_chain(organized_model, (30, 32), (50, 52))
    built = _build(chain)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate(
            built, first_patch="ACE", last_patch="CT3", QUIET=True
        )
        fix_chain(built)
    assert not getattr(built, "segmented", False)
    for residue in built:
        assert set(residue.topo_definition.atom_dict) == {a.get_id() for a in residue}


def test_missing_termini_are_left_alone(organized_model):
    _, chain = _gapped_chain(organized_model, (1, 2), (30, 32))
    loops = report_loops(chain)
    assert [loop["loop_res_ids"] for loop in loops] == [[30, 31, 32]]
    built = _build(chain)
    assert built.missing_res == [(1, "MET"), (2, "GLN")]


def test_anchor_without_backbone_is_refused(organized_model):
    _, chain = _gapped_chain(organized_model, (30, 32))
    chain[29].detach_child("C")
    with pytest.raises(ValueError, match=r"29 next to the gap 30-32 lacks .*'C'"):
        report_loops(chain)


def test_non_standard_residue_is_refused():
    loop = {
        "anchor": {"CA": np.zeros(3), "C": np.array([1.2, 0.9, 0.0])},
        "target": {"CA": np.array([7.0, 0.0, 0.0]), "N": np.array([5.8, 0.9, 0.0])},
        "loop": ["GLY", "MSE"],
        "loop_res_ids": [2, 3],
    }
    with pytest.raises(ValueError, match=r"\['MSE'\]"):
        ArcLoopBuilder(loop, [])


def test_ends_too_far_apart_are_joined_straight():
    loop = {
        "anchor": {"CA": np.zeros(3), "C": np.array([1.2, 0.9, 0.0])},
        "target": {"CA": np.array([30.0, 0.0, 0.0]), "N": np.array([28.8, 0.9, 0.0])},
        "loop": ["GLY", "GLY"],
        "loop_res_ids": [2, 3],
    }
    with pytest.warns(UserWarning, match="30.0 Å apart.*straight line"):
        residues = ArcLoopBuilder(loop, []).build()
    assert len(residues) == 2
