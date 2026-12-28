"""Known bug #229, not fixed yet: uniprot_id_query raises TypeError for an entity without an accession.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import warnings

import pytest

from crimm.Utils import query_db


class _NoAccession:
    """RCSB's answer for an entity without a UniProt accession (5G22, entity 1)."""

    status_code = 200

    @staticmethod
    def json():
        return [None]


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="#229: RCSB answers [null], and the accession is looked up in it",
)
def test_entity_without_uniprot_accession_gives_none(monkeypatch):
    monkeypatch.setattr(query_db.requests, "get", lambda *a, **k: _NoAccession())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert query_db.uniprot_id_query("5G22", 1) is None
