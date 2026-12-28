"""Known bug #234, not fixed yet: An ion without a CHARMM definition stops generate_model.

The test states the correct behaviour. The change that fixes the bug deletes this file
and moves the test, without its marker, to the module it belongs to. One file per bug,
so that fixes merged together (merge queue) do not edit the same lines.
"""

import warnings

import pytest

from crimm.Modeller import TopologyGenerator


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#234: an ion without a CHARMM definition stops the generation for the model",
)
def test_undefined_ion_does_not_stop_the_other_chains(organized_model):
    """3PTB with its calcium changed to nickel, which water_ions.str does not have."""
    model = organized_model("3ptb")
    (ion,) = model.ion[0].residues
    ion.resname = "NI"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TopologyGenerator().generate_model(model, QUIET=True)
    assert model.protein[0].topology is not None
    assert model.ion[0].topology is None  # as for a ligand that is not defined
