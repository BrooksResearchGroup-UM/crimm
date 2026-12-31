"""Biological assemblies built by ``MMCIFParser`` (#212).

The operators are written into the fixture files, so each expected position follows from
the operator alone.
"""

import io
import re
import warnings

import numpy as np
import pytest
from conftest import DATA_DIR

from crimm.IO import MMCIFParser
from crimm.Utils.StructureUtils import get_coords

IDENTITY = (np.eye(3), np.zeros(3))
# a 4-fold and a 3-fold rotation: unlike a 2-fold, their matrices are not symmetric
FOURFOLD = (np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([10.0, 0, 5]))
THREEFOLD = (np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]), np.array([0, 20.0, 0]))


def parse(pdb_id, generators, operators, text=None, **options):
    """Parse a fixture with other assembly records. ``generators`` holds rows of
    (assembly id, operator expression, chain ids); ``operators`` maps ids to operators.
    ``text`` replaces the fixture's text."""
    if text is None:
        text = (DATA_DIR / f"{pdb_id}.cif").read_text()
    blocks = [
        block
        for block in re.split(r"(?m)^#\s*$\n?", text)
        if not re.search(r"(?m)^_pdbx_struct_(assembly_gen|oper_list)\.", block)
    ]
    records = ["loop_"]
    for name in ("assembly_id", "oper_expression", "asym_id_list"):
        records.append(f"_pdbx_struct_assembly_gen.{name}")
    records += [f"{a} '{expression}' {chains}" for a, expression, chains in generators]
    blocks.append("\n".join(records) + "\n")
    records = ["loop_", "_pdbx_struct_oper_list.id", "_pdbx_struct_oper_list.type"]
    for i in "123":
        records += [f"_pdbx_struct_oper_list.matrix[{i}][{j}]" for j in "123"]
        records.append(f"_pdbx_struct_oper_list.vector[{i}]")
    for op_id, (matrix, vector) in operators.items():
        numbers = np.column_stack([matrix, vector]).ravel()
        records.append(
            f"{op_id} 'an operation' " + " ".join(f"{x:.4f}" for x in numbers)
        )
    blocks.append("\n".join(records) + "\n")

    all_models = options.pop("all_models", False)
    parser = MMCIFParser(**{"QUIET": True, **options})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = parser.get_structure(io.StringIO("#\n".join(blocks) + "#\n"))
    return structure.models if all_models else structure.models[0]


def moved(coords, *operators):
    """Coordinates after the operators, applied from right to left."""
    for matrix, vector in reversed(operators):
        coords = np.array([matrix @ xyz + vector for xyz in coords])
    return coords


def assert_chains(model, expected):
    """The model has these chains, in this order, at these coordinates."""
    assert [chain.id for chain in model] == list(expected)
    for chain_id, coords in expected.items():
        np.testing.assert_allclose(get_coords(model[chain_id]), coords, atol=2e-3)


@pytest.fixture(scope="module")
def deposited():
    """Coordinates of ubiquitin (A) and its water (B) as in the file."""
    model = parse("1ubq", [(1, "1", "A,B")], {1: IDENTITY})
    return {chain.id: get_coords(chain) for chain in model}


def test_rotation_is_not_transposed(deposited):
    model = parse("1ubq", [(1, "1,2", "A,B")], {1: IDENTITY, 2: FOURFOLD})
    a, b = deposited["A"], deposited["B"]
    assert_chains(
        model, {"A": a, "B": b, "C": moved(a, FOURFOLD), "D": moved(b, FOURFOLD)}
    )


def test_operators_are_found_by_id(deposited):
    """Virus entries list the operators P and X0 before operator 1 (2MS2)."""
    operators = {"X0": THREEFOLD, "P": THREEFOLD, "1": IDENTITY, "2": FOURFOLD}
    model = parse("1ubq", [(1, "(1-2)", "A")], operators)
    a = deposited["A"]
    assert_chains(model, {"A": a, "B": moved(a, FOURFOLD)})


def test_every_row_of_the_assembly_is_used(deposited):
    """Each row applies its operators to its own chains; other assemblies are left out."""
    rows = [(1, "1", "A,B"), (1, "2", "A"), (1, "3", "B"), (2, "3", "A")]
    model = parse("1ubq", rows, {1: IDENTITY, 2: FOURFOLD, 3: THREEFOLD})
    a, b = deposited["A"], deposited["B"]
    assert_chains(
        model, {"A": a, "B": b, "C": moved(a, FOURFOLD), "D": moved(b, THREEFOLD)}
    )


def test_products_of_operators(deposited):
    """In (1,2)(3), operator 3 is applied first (1M4X)."""
    operators = {1: IDENTITY, 2: FOURFOLD, 3: THREEFOLD}
    model = parse("1ubq", [(1, "(1,2)(3)", "A")], operators)
    a = deposited["A"]
    assert_chains(model, {"A": moved(a, THREEFOLD), "B": moved(a, FOURFOLD, THREEFOLD)})


def test_deposited_position_outside_the_assembly(deposited):
    model = parse("1ubq", [(1, "2,3", "A")], {2: FOURFOLD, 3: THREEFOLD})
    a = deposited["A"]
    assert_chains(model, {"A": moved(a, FOURFOLD), "B": moved(a, THREEFOLD)})


def test_deposited_position_keeps_its_chain_id(deposited):
    model = parse("1ubq", [(1, "2,1", "A")], {1: IDENTITY, 2: FOURFOLD})
    a = deposited["A"]
    assert_chains(model, {"A": a, "B": moved(a, FOURFOLD)})


@pytest.mark.parametrize("pdb_id", ["2igd", "1ejg"])
def test_alternate_locations_move_with_their_copy(pdb_id):
    """2IGD has alternate atoms, 1EJG alternate residues as well."""
    model = parse(pdb_id, [(1, "1,2", "A")], {1: IDENTITY, 2: FOURFOLD})
    original, copy = model
    before = get_coords(original, include_alt=True)
    assert len(before) > len(get_coords(original))
    np.testing.assert_allclose(
        get_coords(copy, include_alt=True), moved(before, FOURFOLD), atol=2e-3
    )


def test_all_chains_without_the_assembly(deposited):
    """``use_bio_assembly=False`` keeps every chain of the file at its position."""
    rows = [(1, "2", "A"), (1, "1", "A")]  # no assembly has the water
    operators = {1: IDENTITY, 2: FOURFOLD}
    assert_chains(parse("1ubq", rows, operators, use_bio_assembly=False), deposited)


def test_unknown_operator_raises():
    with pytest.raises(ValueError, match="Operation id 7 not found"):
        parse("1ubq", [(1, "1,7", "A")], {1: IDENTITY})


@pytest.mark.parametrize(
    "expression, expected",
    [
        (1, [("1",)]),
        ("P", [("P",)]),
        ("1,3", [("1",), ("3",)]),
        ("(1-3,X0)", [("1",), ("2",), ("3",), ("X0",)]),
        ("(1,2)(5-6)", [("1", "5"), ("1", "6"), ("2", "5"), ("2", "6")]),
    ],
)
def test_expand_oper_expression(expression, expected):
    from crimm.IO.MMCIFParser import expand_oper_expression

    assert expand_oper_expression(expression) == expected


@pytest.mark.parametrize("expression", ["", "(1", "1)(2", "(1)2"])
def test_unreadable_oper_expression_raises(expression):
    from crimm.IO.MMCIFParser import expand_oper_expression

    with pytest.raises(ValueError, match="Cannot read"):
        expand_oper_expression(expression)


def _disulfides(model):
    return sorted(
        (a.parent.parent.id, a.parent.id[1], b.parent.parent.id, b.parent.id[1])
        for a, b in model.connect_atoms["disulf"]
    )


def test_each_assembly_copy_gets_its_own_disulfides():
    """#256: the copy of 1CRN chain A had none of its Cys3-40, 4-32, 16-26 pairs."""
    model = parse("1crn", [(1, "(1,2)", "A")], {1: IDENTITY, 2: FOURFOLD})
    pairs = [(3, 40), (4, 32), (16, 26)]
    assert _disulfides(model) == sorted(
        [("A", i, "A", j) for i, j in pairs] + [("B", i, "B", j) for i, j in pairs]
    )
    for a, b in model.connect_atoms["disulf"]:
        assert a.parent.parent is b.parent.parent
        assert a - b == pytest.approx(2.03, abs=0.1)


def test_copy_without_identity_keeps_its_disulfides():
    """The only copy is moved: the records follow it, under the deposited id."""
    model = parse("1crn", [(1, "2", "A")], {2: FOURFOLD})
    assert [chain.id for chain in model] == ["A"]
    assert len(model.connect_atoms["disulf"]) == 3
    for a, b in model.connect_atoms["disulf"]:
        assert a - b == pytest.approx(2.03, abs=0.1)


def _metal_links(model):
    return sorted(
        (a.parent.parent.id, b.parent.parent.id)
        for a, b in model.connect_atoms["metalc"]
    )


def test_links_between_chains_moved_by_equal_transforms_are_kept():
    """From the Macroscope review of #262: 3PTB's protein (A) and calcium (B) are
    placed by two operators that are the same transform; their metal links stay."""
    model = parse("3ptb", [(1, "2", "A"), (1, "3", "B")], {2: FOURFOLD, 3: FOURFOLD})
    links = _metal_links(model)
    assert links and set(links) == {("A", "B")}
    for a, b in model.connect_atoms["metalc"]:
        assert a - b < 3.0


def test_each_model_gets_links_to_its_own_copies():
    """From the Macroscope review of #262: model 2 of this 3PTB has only the
    protein, so its copy of A is named B, while B is the calcium in model 1."""
    lines = (DATA_DIR / "3ptb.cif").read_text().splitlines(keepends=True)
    atoms = [i for i, line in enumerate(lines) if line.startswith(("ATOM", "HETATM"))]
    model_2 = [
        line.rstrip()[:-1] + "2 \n"
        for line in lines[atoms[0] : atoms[-1] + 1]
        if line.split()[6] == "A"
    ]
    text = "".join(lines[: atoms[-1] + 1] + model_2 + lines[atoms[-1] + 1 :])
    models = parse(
        "3ptb",
        [(1, "1,2", "A,B,C,D")],
        {1: IDENTITY, 2: FOURFOLD},
        text=text,
        first_model_only=False,
        all_models=True,
    )
    assert len(models) == 2
    for model in models:
        for kind, pairs in model.connect_atoms.items():
            for a, b in pairs:
                assert a.get_parent().get_parent().get_parent() is model
                assert a - b < 3.0, kind
    assert len(models[0].connect_atoms["disulf"]) == 12
    assert len(models[1].connect_atoms["disulf"]) == 12


def test_assembly_copies_have_their_own_disulfides():
    """#256, from the strict xfail of #259: each copy's pairs are its own atoms."""
    model = parse("1crn", [(1, "(1,2)", "A")], {1: IDENTITY, 2: FOURFOLD})
    expected = {
        frozenset((id(chain[i]["SG"]), id(chain[j]["SG"])))
        for chain in model
        for i, j in [(3, 40), (4, 32), (16, 26)]
    }
    pairs = model.connect_atoms["disulf"]
    assert {frozenset(map(id, pair)) for pair in pairs} == expected
    assert len(pairs) == len(expected)


def test_two_operators_with_one_transform_make_one_copy():
    """From the Macroscope review of #262: operators 2 and 3 are the same
    transform; a second copy stacked on the first took its place in the chain
    map, and the first copy lost its disulfides."""
    model = parse(
        "1crn", [(1, "(1,2,3)", "A")], {1: IDENTITY, 2: FOURFOLD, 3: FOURFOLD}
    )
    assert [chain.id for chain in model] == ["A", "B"]
    assert len(model.connect_atoms["disulf"]) == 6
    for a, b in model.connect_atoms["disulf"]:
        assert a.parent.parent is b.parent.parent


def test_a_slightly_different_transform_is_another_copy():
    """From the Macroscope review of #262: a 0.0004 rad rotation is not identity."""
    angle = 0.0004
    tiny = (
        np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        ),
        np.zeros(3),
    )
    model = parse("1crn", [(1, "(1,2)", "A")], {1: IDENTITY, 2: tiny})
    assert [chain.id for chain in model] == ["A", "B"]
