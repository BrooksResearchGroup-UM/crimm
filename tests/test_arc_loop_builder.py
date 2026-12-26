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


def test_loop_does_not_run_through_the_protein(organized_model):
    model, chain = _gapped_chain(organized_model, (8, 10))
    built = _build(chain)
    loop = np.array([built[r][name].coord for r in (8, 9, 10) for name in BACKBONE])
    rest = np.array(
        [
            atom.coord
            for residue in built
            if not 7 <= residue.id[1] <= 11
            for atom in residue
        ]
    )
    closest = np.min(np.linalg.norm(loop[:, None] - rest[None], axis=2))
    assert closest > ArcLoopBuilder.CLASH_DIST


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_arc_swings_away_from_the_walls(side):
    """Walls on one side of the anchor-target axis push the arc to the other."""
    loop = {
        "anchor": {"CA": np.array([0.0, 0.0, 0.0]), "C": np.array([1.2, 0.9, 0.0])},
        "target": {"CA": np.array([7.0, 0.0, 0.0]), "N": np.array([5.8, 0.9, 0.0])},
        "loop": ["GLY", "ALA", "SER"],
        "loop_res_ids": [2, 3, 4],
    }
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
