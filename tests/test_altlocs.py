"""Alternate locations are settled by the user before topology generation (#153).

2IGD has 37 atoms with two locations (A/B) in chain A; 1CRN has none, and stands in for
a structure with a disordered disulfide sulfur.
"""

import warnings

import pytest
from conftest import make_organized_model, parse_structure

from crimm.Modeller import TopologyGenerator
from crimm.StructEntities.Atom import DisorderedAtom
from crimm.Utils.StructureUtils import get_altloc_entities, resolve_altlocs


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _labels(residue):
    return {atom.get_altloc() for atom in residue if atom.get_altloc().strip()}


def test_get_altloc_entities_finds_disordered_atoms():
    found = get_altloc_entities(parse_structure("2igd").models[0])
    assert len(found) == 37
    assert all(e.level == "A" and e.is_disordered() == 2 for e in found)
    assert get_altloc_entities(parse_structure("1crn")) == []


def test_generate_model_refuses_altlocs_and_changes_nothing():
    model = make_organized_model("2igd")
    with pytest.raises(ValueError, match="resolve_altlocs") as err:
        _quiet(TopologyGenerator().generate_model, model, QUIET=True)
    assert "37 atom(s)" in str(err.value)
    assert "A:MET1:CB" in str(err.value)
    assert all(chain.topology is None for chain in model)
    assert len(get_altloc_entities(model)) == 37


def test_generate_refuses_a_chain_with_altlocs():
    chain = make_organized_model("2igd").protein[0]
    with pytest.raises(ValueError, match="alternate locations"):
        _quiet(TopologyGenerator().generate, chain, QUIET=True)


def test_generate_solvent_refuses_a_water_with_altlocs():
    model = make_organized_model("1ubq")
    water = model.solvent[0].child_list[0]
    oxygen = water["OH2"]
    _make_disordered(water, oxygen)
    with pytest.raises(ValueError, match="alternate locations"):
        _quiet(TopologyGenerator().generate_solvent, model.solvent[0], "TIP3")


def test_resolve_first_keeps_label_a_and_allows_topology():
    model = make_organized_model("2igd")
    n_atoms = len(list(model.get_atoms()))
    counts = resolve_altlocs(model)
    assert counts == {"residues": 0, "atoms": 37, "fallback": 0}
    assert get_altloc_entities(model) == []
    assert len(list(model.get_atoms())) == n_atoms
    met1 = model.protein[0][1]
    assert _labels(met1) == {"A"}
    assert all(atom.is_disordered() == 0 for atom in model.get_atoms())
    assert met1.is_disordered() == 0
    _quiet(TopologyGenerator().generate_model, model, QUIET=True)
    assert model.protein[0].topology is not None


def test_resolve_occupancy_picks_the_larger_label_per_residue():
    model = make_organized_model("2igd")
    met1, val5 = model.protein[0][1], model.protein[0][5]
    for atom in met1:  # deposited A 0.82 / B 0.18: make B the major one
        if atom.is_disordered() == 2:
            atom.child_dict["A"].occupancy = 0.3
            atom.child_dict["B"].occupancy = 0.7
    coords_b = {
        a.get_id(): a.child_dict["B"].coord.copy()
        for a in met1
        if a.is_disordered() == 2
    }
    resolve_altlocs(model, altloc="occupancy")
    assert _labels(met1) == {"B"}
    for name, coord in coords_b.items():
        assert (met1[name].coord == coord).all()
    assert _labels(val5) == {"A"}  # A 0.55 / B 0.45 as deposited


def test_resolve_occupancy_tie_goes_to_the_earlier_label():
    model = make_organized_model("2igd")
    val5 = model.protein[0][5]
    for atom in val5:
        if atom.is_disordered() == 2:
            atom.child_dict["A"].occupancy = atom.child_dict["B"].occupancy = 0.5
    resolve_altlocs(model, altloc="occupancy")
    assert _labels(val5) == {"A"}


def test_resolve_explicit_label_falls_back_and_warns():
    model = make_organized_model("2igd")
    met1, lys15 = model.protein[0][1], model.protein[0][15]
    # Lys15's five disordered atoms are deposited with location A only.
    assert {tuple(a.child_dict) for a in lys15 if a.is_disordered() == 2} == {("A",)}
    met1["CE"].disordered_remove("B")  # CE now has location A only
    with pytest.warns(UserWarning, match="6 atom"):
        counts = resolve_altlocs(model, altloc="B")
    assert counts["fallback"] == 6
    assert met1["CE"].get_altloc() == "A"
    assert {met1[n].get_altloc() for n in ("CB", "CG", "SD")} == {"B"}
    assert _labels(lys15) == {"A"}


def test_resolve_counts_a_label_missing_from_a_whole_residue():
    """A label that no atom of the residue has is still a fallback (#191 review)."""
    model = make_organized_model("2igd")
    with pytest.warns(UserWarning, match="37 atom"):
        counts = resolve_altlocs(model, altloc="C")
    assert counts == {"residues": 0, "atoms": 37, "fallback": 37}
    assert get_altloc_entities(model) == []


@pytest.mark.parametrize("bad", ["AB", "", " ", 1, None])
def test_resolve_rejects_an_invalid_choice(bad):
    with pytest.raises(ValueError, match="altloc must be"):
        resolve_altlocs(make_organized_model("2igd"), altloc=bad)


def test_resolve_a_single_chain_or_residue():
    model = make_organized_model("2igd")
    met1 = model.protein[0][1]
    assert resolve_altlocs(met1)["atoms"] == 4
    assert get_altloc_entities(met1) == []
    assert resolve_altlocs(model.protein[0])["atoms"] == 33
    assert get_altloc_entities(model) == []


def _make_disordered(residue, atom, shift=0.5, labels=("A", "B"), occ=(0.5, 0.5)):
    """Give ``atom`` a second location, ``shift`` angstrom along x."""
    alt = atom.copy()
    alt.coord = atom.coord + [shift, 0.0, 0.0]
    atom.altloc, alt.altloc = labels
    atom.occupancy, alt.occupancy = occ
    wrapper = DisorderedAtom(atom.get_id())
    wrapper.set_parent(residue)
    i = next(i for i, a in enumerate(residue.child_list) if a is atom)
    residue.child_list[i] = wrapper
    residue.child_dict[atom.get_id()] = wrapper
    wrapper.disordered_add(atom)
    wrapper.disordered_add(alt)
    residue.flag_disordered()
    return wrapper


def _crambin_with_disordered_sg(record_altloc=None):
    """1CRN model where Cys3 SG has locations A and B. ``record_altloc`` is the
    label the Cys3-Cys40 disulfide record names for that sulfur."""
    model = parse_structure("1crn").models[0]
    cys3 = model["A"][3]
    _make_disordered(cys3, cys3["SG"])
    for record in model.connect_dict["disulf"]:
        for atom_info in record:
            if atom_info["resseq"] == 3:
                atom_info["altloc"] = record_altloc
    _quiet(model.set_connect, model.connect_dict)
    return model, cys3


@pytest.mark.parametrize("keep", ["A", "B"])
def test_disulfide_records_follow_the_location_kept(keep):
    model, cys3 = _crambin_with_disordered_sg()
    n_disulf = len(model.connect_atoms["disulf"])
    resolve_altlocs(model, altloc=keep)
    assert len(model.connect_atoms["disulf"]) == n_disulf
    assert len(model.connect_dict["disulf"]) == n_disulf
    sg = cys3["SG"]
    assert sg.get_altloc() == keep
    pairs = [p for p in model.connect_atoms["disulf"] if any(a is sg for a in p)]
    assert len(pairs) == 1
    for a, b in model.connect_atoms["disulf"]:
        assert a.parent[a.get_id()] is a and b.parent[b.get_id()] is b


def test_record_naming_the_kept_location_still_matches():
    model, cys3 = _crambin_with_disordered_sg(record_altloc="A")
    resolve_altlocs(model, altloc="A")
    sg = cys3["SG"]
    assert any(a is sg for pair in model.connect_atoms["disulf"] for a in pair)


def test_record_naming_a_discarded_location_is_dropped_with_a_warning():
    model, cys3 = _crambin_with_disordered_sg(record_altloc="A")
    n_disulf = len(model.connect_atoms["disulf"])
    with pytest.warns(UserWarning, match="discarded alternate location"):
        resolve_altlocs(model, altloc="B")
    assert len(model.connect_atoms["disulf"]) == n_disulf - 1
    sg = cys3["SG"]
    assert not any(a is sg for pair in model.connect_atoms["disulf"] for a in pair)
    # The record goes too: the pyCHARMM adaptor builds DISU patches from records
    # (#191 review).
    records = model.connect_dict["disulf"]
    assert len(records) == n_disulf - 1
    assert not any(info["resseq"] == 3 for record in records for info in record)


def test_connections_survive_when_records_no_longer_match():
    """Matches are moved, not rebuilt from connect_dict: a residue renamed since
    parsing (as OrganizedModel renames ions) keeps its connections (#191 review)."""
    model, cys3 = _crambin_with_disordered_sg()
    model["A"][40].resname = "CYX"  # the record still says CYS 40
    n_disulf = len(model.connect_atoms["disulf"])
    resolve_altlocs(model, altloc="B")
    assert len(model.connect_atoms["disulf"]) == n_disulf
    sg = cys3["SG"]
    assert any(a is sg for pair in model.connect_atoms["disulf"] for a in pair)


def test_resolve_refuses_a_detached_disordered_residue():
    from crimm.StructEntities.Residue import DisorderedResidue

    with pytest.raises(ValueError, match="in no chain"):
        resolve_altlocs(DisorderedResidue((" ", 5, " ")))


def test_occupancy_counts_a_blank_location_of_a_disordered_atom():
    """An atom deposited without a label and with label B: the blank location
    is a location like any other (#191 review)."""
    residue = parse_structure("1crn").models[0]["A"][13]
    wrapper = _make_disordered(
        residue, residue["CB"], labels=(" ", "B"), occ=(0.7, 0.3)
    )
    blank = wrapper.child_dict[" "]
    resolve_altlocs(residue, altloc="occupancy")
    assert residue["CB"] is blank


def test_dropping_a_record_leaves_other_models_alone():
    """Models of one structure share connect_dict (StructureBuilder.set_connect);
    resolving one model must not edit the other's records (#191 review)."""
    from crimm.StructEntities.Model import Model

    model, _ = _crambin_with_disordered_sg(record_altloc="A")
    other = Model(1)
    other.connect_dict = model.connect_dict
    n_records = len(other.connect_dict["disulf"])
    _quiet(resolve_altlocs, model, altloc="B")
    assert len(model.connect_dict["disulf"]) == n_records - 1
    assert len(other.connect_dict["disulf"]) == n_records
