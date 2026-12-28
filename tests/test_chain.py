"""Chain behaviour: copies and residue lookup."""

import io

from conftest import DATA_DIR, parse_structure

from crimm.IO import MMCIFParser
from crimm.StructEntities.Residue import Residue


def test_residue_lookup_is_not_shared_with_a_copy():
    """#213: Chain.copy() shared het_resseq_lookup with the original."""
    chain = parse_structure("1crn").models[0]["A"]
    before = chain[40]
    copied = chain.copy()
    copied.add(Residue((" ", 41, "A"), "GLY", " "))
    assert chain[40] is before
    assert chain.het_resseq_lookup == {}
    assert copied[41].id == (" ", 41, "A")


def test_copy_has_its_own_sequence_records():
    chain = parse_structure("1crn").models[0]["A"]
    copied = chain.copy()
    copied.reported_res.append((47, "GLY"))
    copied.reported_missing_res.append((47, "GLY"))
    assert len(chain.reported_res) == 46
    assert chain.reported_missing_res == []


def test_insertion_code_in_one_chain_of_an_entity():
    """#213: chains of an entity are copies of one template; an insertion code
    in chain B of 1BNA must not redirect the lookup of that number in chain A."""
    lines = (DATA_DIR / "1bna.cif").read_text().splitlines(keepends=True)
    changed = []
    for line in lines:
        fields = line.split()
        if line.startswith("ATOM") and fields[6] == "B" and fields[8] == "3":
            fields[9] = "A"  # pdbx_PDB_ins_code
            line = " ".join(fields) + " \n"
        changed.append(line)
    assert changed != lines
    model = (
        MMCIFParser(QUIET=True, use_bio_assembly=False, include_solvent=False)
        .get_structure(io.StringIO("".join(changed)))
        .models[0]
    )
    assert model["B"][3].id == (" ", 3, "A")
    assert model["A"][3] is model["A"].child_dict[(" ", 3, " ")]
