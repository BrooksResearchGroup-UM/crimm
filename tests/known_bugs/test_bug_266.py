"""Known bug #266, not fixed yet: A connection record to a heterogen the chain lacks raises UnboundLocalError.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import warnings

import pytest
from conftest import parse_structure


@pytest.mark.xfail(
    strict=True,
    raises=UnboundLocalError,
    reason="#266: residue is only assigned when a heterogen of the record's name is found",
)
def test_record_to_an_absent_heterogen_is_skipped():
    model = parse_structure("3ptb").models[0]  # chain B holds the calcium
    record = (
        {
            "chain": "B",
            "resname": "ZN",
            "resseq": None,
            "atom_id": "ZN",
            "altloc": None,
        },
        {
            "chain": "A",
            "resname": "GLU",
            "resseq": 52,
            "atom_id": "OE1",
            "altloc": None,
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.set_connect({"metalc": [record]})
    assert model.connect_atoms["metalc"] == []
