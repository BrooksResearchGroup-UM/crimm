# Compatibility before switching readers

[Phase 0](https://github.com/BrooksResearchGroup-UM/crimm/issues/249) protects the crimm call sites used by tests and tutorials, not every implementation detail of Biopython. The [core tracker](https://github.com/Truman-Xu/crimm-core/issues/1) spans later phases; passing these checks does not authorize a backend change.

## What callers can rely on

`tests/data/legacy_api.json` records import paths (`module:attribute`), positional order, keyword names and defaults from crimm `12af75b`. `tests/test_compatibility.py` resolves each path, excluding annotations from the comparison. Review signature changes against callers before updating this file. Do not regenerate it to silence a regression. This inventory covers the structural workflow, not the optional engine APIs or every inherited entity method.

| Callers | Result and ownership | Failure or boundary |
| --- | --- | --- |
| `tutorials/1.StructureBasics.ipynb`, `2.FetchStructures.ipynb`: `fetch_rcsb` | Default `Model`; `organize=True` gives `OrganizedModel` for the first model; `first_model_only=False` gives `Structure`. | Missing local entry raises `ValueError`, not a network retry. |
| `MMCIFParser.get_structure`, `PDBParser.get_structure` | Return a `Structure` even for one model. The mmCIF defaults select the first model and biological assembly, include solvent and exclude hydrogens. | Keep stream support. A deposited structure is not an assembly or a selected conformer. |
| Entity access and `get_coords` | Writes through a retained `Atom.coord` must be visible from its model. Parent and child lookups return the same objects. A legacy atom must not mutate its core source. | `get_coords` rejects unsupported objects with `TypeError`; do not assume a stacked coordinate array writes back. |
| `resolve_altlocs` | Mutates the hierarchy, returns counts keyed by `residues`, `atoms`, `fallback`. The default is first, not highest occupancy. | An invalid strategy raises `ValueError` before changing the chain. |
| `tutorials/4.Topology.ipynb`: `TopologyGenerator.generate`, `generate_model`, `fix_chain` | `generate` attaches and returns `ChainTopology`; `generate_model` attaches topology to the organized model. `fix_chain` edits the chain and returns a dictionary of built atoms. | Resolve disorder before typing. The compatibility test checks object ownership, not the scientific validity of a patch. |
| `tutorials/5.LoopBuilding.ipynb`: `ChainLoopBuilder` | Works on a copy by default; `inplace=True` opts into editing the supplied chain. | Sequence evidence is distinct from observed coordinates. |
| `Solvator.solvate` | Returns a list of water chains attached to the same model, not a replacement model. | The contract does not specify random water positions. Periodic clearance and charge accounting need separate checks. |
| `get_pdb_str`, `get_psf_str`, `get_crd_str`, `read_psf` | Writers return text; `read_psf` returns `PSFData`. | Keep the existing format and golden-file tests. PSF/CRD must agree on atom order and reject missing segment IDs. |

## Reproduce the paired checks

The `compatibility` job in `.github/workflows/ci.yml` records the crimm event SHA and pins the full crimm-core commit. In a separate environment on a supported Python version, install `.[test]`, `gemmi>=0.7` and the core revision specified by `CORE_SHA` there. Run:

```sh
python -m pytest -p no:cacheprovider -q -rxs tests/test_compatibility.py tests/core_contracts.py tests/test_optional_imports.py
```

`core_contracts.py` is an explicit target so a missing dependency fails the paired job without changing ordinary test collection. The regular matrix keeps testing without core. The optional-import tests block core in a new interpreter even when installed.

## Independent evidence and discrepancies

- Gemmi reads the deposited 1CRN coordinate columns directly. The disulfide endpoints come from the deposited records. The quarter-turn assembly and the model with one atom removed are **synthetic edits** of this fixture. Expected coordinates come from the specified transform and row deletion, not either parser.
- The [prototype bridge](https://github.com/BrooksResearchGroup-UM/crimm/issues/250) exposes read-only coordinates. The strict expected failure covers only read-only storage. Remove the marker when the compatibility bridge returns writable, independent coordinates.
- The [legacy assembly parser](https://github.com/BrooksResearchGroup-UM/crimm/issues/256) omits the copied chain’s disulfide records. The paired core check requires both copies. Do not copy the omission into the new reader.
- 1EJG has alternative residue names at positions 22 and 25. Compare raw alternatives first, then compare resolved atom identities and coordinates with hydrogens retained and `first` selected explicitly on both sides. Agreement after selection does **not** demonstrate that the prototype can materialize unresolved disorder. A reverse bridge and raw disorder round trip are Phase 1 work.
