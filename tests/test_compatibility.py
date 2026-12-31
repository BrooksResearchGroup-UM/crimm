"""Legacy contracts must hold with or without crimm-core installed."""

import inspect
import io
import json
from pkgutil import resolve_name

import numpy as np
import pytest
from conftest import DATA_DIR

from crimm import TopologyGenerator, fetch_rcsb
from crimm.IO import MMCIFParser
from crimm.Modeller.Solvator import Solvator
from crimm.Modeller.TopoLoader import ChainTopology
from crimm.StructEntities.Model import Model
from crimm.StructEntities.OrganizedModel import OrganizedModel
from crimm.StructEntities.Structure import Structure
from crimm.Utils.StructureUtils import get_coords, resolve_altlocs

API = json.loads((DATA_DIR / "legacy_api.json").read_text())


@pytest.mark.parametrize("path", API)
def test_legacy_signature(path):
    # Annotations may improve without changing how callers bind arguments.
    sig = inspect.signature(resolve_name(path))
    params = [
        p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()
    ]
    assert (
        str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))
        == API[path]
    )


def test_local_fetch_return_types_and_missing_entry(tmp_path):
    with pytest.raises(ValueError, match="1crn"):
        fetch_rcsb("1crn", tmp_path)
    (tmp_path / "cr").mkdir()
    (tmp_path / "cr/1crn.cif").write_bytes((DATA_DIR / "1crn.cif").read_bytes())
    assert isinstance(fetch_rcsb("1crn", tmp_path), Model)
    assert isinstance(fetch_rcsb("1crn", tmp_path, False), Structure)
    assert isinstance(fetch_rcsb("1crn", tmp_path, organize=True), OrganizedModel)


def test_legacy_atom_write_is_visible_through_the_same_model():
    handle = io.StringIO((DATA_DIR / "1crn.cif").read_text())
    structure = MMCIFParser().get_structure(handle, "1crn")
    assert isinstance(structure, Structure)
    model = structure.models[0]
    first = next(model.get_atoms())
    before = get_coords(model).copy()
    first.coord[0] += 1
    before[0, 0] += 1
    np.testing.assert_array_equal(get_coords(model), before)
    assert next(structure.get_atoms()) is first
    assert first.parent.parent.parent is model


def test_invalid_location_does_not_mutate_the_chain():
    chain = MMCIFParser().get_structure(str(DATA_DIR / "1ejg.cif")).models[0]["A"]
    original = chain[22]
    with pytest.raises(ValueError, match="altloc"):
        resolve_altlocs(chain, "unknown")
    assert chain[22] is original
    assert set(original.child_dict) == {"PRO", "SER"}
    counts = resolve_altlocs(chain, "first", True)
    assert counts.keys() == {"residues", "atoms", "fallback"}
    assert chain[22].resname == "PRO"


def test_topology_and_solvation_preserve_the_input_chain():
    model = MMCIFParser().get_structure(str(DATA_DIR / "1crn.cif")).models[0]
    chain = model["A"]
    topology = TopologyGenerator().generate(chain)
    assert isinstance(topology, ChainTopology)
    assert chain.topology is topology
    solvator = Solvator(model)
    waters = solvator.solvate()
    assert solvator.get_model() is model and model["A"] is chain
    assert isinstance(waters, list) and waters
    assert all(w.parent is model and model[w.id] is w for w in waters)
