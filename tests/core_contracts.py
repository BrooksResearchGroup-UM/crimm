"""Explicit CI target, not auto-collected: missing core or gemmi must fail this job."""

import io

import crimm_core as cc
import gemmi
import numpy as np
import pytest
from conftest import DATA_DIR
from crimm_core.adaptors.crimm import to_crimm

from crimm.IO import MMCIFParser
from crimm.Utils.StructureUtils import get_coords, resolve_altlocs


@pytest.fixture
def block():
    return gemmi.cif.read_file(str(DATA_DIR / "1crn.cif")).sole_block()


def read_pair(block, *, assembly=False):
    text = block.as_string()
    legacy = MMCIFParser(False, assembly, QUIET=True).get_structure(
        io.StringIO(text), "1crn"
    )
    raw = cc.read(io.BytesIO(text.encode()))
    selected = raw.assembly() if assembly else raw
    return legacy, to_crimm(selected.topology())


def check_chain(chain, xyz):
    atoms = list(chain.get_atoms())
    np.testing.assert_allclose(get_coords(chain), xyz, rtol=0, atol=1e-5)
    for atom in atoms:
        assert atom.parent[atom.id] is atom
        assert atom.parent.parent is chain
        assert chain[atom.parent.id] is atom.parent


def deposited_xyz(block):
    return np.array(
        block.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z"]), dtype=float
    )


def test_disulfide_endpoints_are_live_atoms(block):
    for structure in read_pair(block):
        model = structure.models[0]
        assert model.parent is structure
        assert model["A"].parent is model
        check_chain(model["A"], deposited_xyz(block))
        pairs = model.connect_atoms["disulf"]
        assert sorted(
            tuple(sorted(a.parent.id[1] for a in pair)) for pair in pairs
        ) == [(3, 40), (4, 32), (16, 26)]
        for pair in pairs:
            for atom in pair:
                assert model["A"][atom.parent.id]["SG"] is atom


class ReadOnlyBridgeError(Exception):
    """Only this specific gap is expected; other conversion errors must fail CI."""


@pytest.mark.xfail(
    strict=True,
    raises=ReadOnlyBridgeError,
    reason="crimm#250: writable legacy coordinates",
)
def test_bridge_coordinate_writes_are_detached():
    source = cc.read(DATA_DIR / "1crn.cif")
    original = source.xyz.copy()
    model = to_crimm(source.topology()).models[0]
    atom = next(model.get_atoms())
    if not atom.coord.flags.writeable:
        raise ReadOnlyBridgeError
    atom.coord[0] += 1
    assert get_coords(model)[0, 0] == pytest.approx(original[0, 0, 0] + 1)
    np.testing.assert_array_equal(source.xyz, original)


def test_disordered_positions_before_and_after_first_selection():
    path = DATA_DIR / "1ejg.cif"
    native = (
        MMCIFParser(True, False, True, True, QUIET=True)
        .get_structure(str(path))
        .models[0]
    )
    raw = cc.read(path)
    assert raw.has_altlocs
    for pos, names in [(22, {"PRO", "SER"}), (25, {"ILE", "LEU"})]:
        assert set(native["A"][pos].child_dict) == names
        assert set(raw.residues.name[raw.residues.seq_id == pos]) == names
    summary = resolve_altlocs(native, "first", True)
    assert summary["residues"] == 2 and summary["atoms"] > 0
    bridged = to_crimm(raw.conformer("first").topology()).models[0]

    def positions(model):
        return {
            (a.parent.id, a.parent.resname, a.id): a.coord for a in model.get_atoms()
        }

    left, right = positions(native), positions(bridged)
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_allclose(left[key], right[key], atol=1e-5, rtol=0)


def test_assembly_rotation_and_distinct_copies(block):
    # A quarter turn catches transposition; translate far enough to separate copies.
    ops = block.get_mmcif_category("_pdbx_struct_oper_list.")
    for values in ops.values():
        values.append(values[0])
    ops["id"][1] = "2"
    ops["type"][1] = "point symmetry operation"
    ops["name"][1] = ops["symmetry_operation"][1] = None
    for i, row in enumerate([[0, -1, 0], [1, 0, 0], [0, 0, 1]], 1):
        for j, value in enumerate(row, 1):
            ops[f"matrix[{i}][{j}]"][1] = str(value)
    ops["vector[1]"][1] = "80"
    block.set_mmcif_category("_pdbx_struct_oper_list.", ops)
    block.find_values("_pdbx_struct_assembly_gen.oper_expression")[0] = "'(1,2)'"
    x, y, z = deposited_xyz(block).T
    legacy, bridged = read_pair(block, assembly=True)
    for structure in (legacy, bridged):
        first, second = structure.models[0].chains
        assert first.id != second.id
        assert first.parent is second.parent is structure.models[0]
        check_chain(first, deposited_xyz(block))
        check_chain(second, np.column_stack((80 - y, x, z)))
    # The native parser currently omits the copied chain's records (issue 256).
    model = bridged.models[0]
    expected = {
        frozenset((id(chain[i]["SG"]), id(chain[j]["SG"])))
        for chain in model
        for i, j in [(3, 40), (4, 32), (16, 26)]
    }
    pairs = model.connect_atoms["disulf"]
    assert len(pairs) == len(expected)
    assert {frozenset(map(id, pair)) for pair in pairs} == expected


def test_second_model_lacks_one_atom(block):
    rows = block.get_mmcif_category("_atom_site.")
    n = len(rows["id"])
    keep = np.arange(n) != 5
    for name, values in rows.items():
        if name == "pdbx_PDB_model_num":
            values.extend(["2"] * (n - 1))
        elif name == "id":
            values.extend(str(i) for i in range(n + 1, 2 * n))
        else:
            values.extend(np.asarray(values)[keep].tolist())
    xyz = deposited_xyz(block)
    block.set_mmcif_category("_atom_site.", rows)
    for structure in read_pair(block):
        first, second = structure.models
        check_chain(first["A"], xyz)
        check_chain(second["A"], xyz[keep])
        assert first["A"].parent is first and second["A"].parent is second
