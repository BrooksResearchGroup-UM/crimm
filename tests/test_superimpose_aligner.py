"""The internal gap-open score reaches both sequences on every Biopython release
crimm supports (1.89 removed the target_/query_ attribute names)."""

from Bio.Align import PairwiseAligner

from crimm.Superimpose.ChainSuperimposer import set_internal_open_gap_score


def test_internal_open_gap_score_is_set_for_both_sequences():
    plain = PairwiseAligner(mismatch_score=-1000)
    penalized = PairwiseAligner(mismatch_score=-1000)
    set_internal_open_gap_score(penalized, -100)
    # the shorter sequence needs an internal gap, in either argument order
    longer, shorter = "ACDEFGHIKLMNPQ", "ACDEFGPQ"
    assert penalized.score(longer, shorter) < plain.score(longer, shorter)
    assert penalized.score(shorter, longer) < plain.score(shorter, longer)
