# crimm cleanup and overhaul roadmap

Written 2026-10-06 against commit `fbb165d`; updated 2026-10-12 (every item carries its issue number `#N`; the issues hold the status and the discussion). Background is in [NOTES.md](NOTES.md); the
standards the work should meet are in [BEST_PRACTICES.md](BEST_PRACTICES.md).

## Ground rules

- **Order matters.** Tests and CI come first (Phase 0), because nothing after that can be
  proven safe without them. Bugs next, then TODOs, then refactor, then restructure. Not every
  TODO has to be resolved before Phases 3 and 4: some are refactoring work, and a TODO's phase
  is decided when its resolution starts (owner, 2026-10-28).
- **Public API may change, with deprecation.** Old import paths and names keep working and
  emit `DeprecationWarning` for at least one release before removal.
- **Solvation was Stan's area.** Items touching `Solvator.py`, `CrystalSDF.py` or the PCA
  orientation methods are marked (Stan). Since 2026-11-21 they are reviewed like any other
  code change (CONTRIBUTING, "Review and merge"), and since 2026-11-25 the project
  maintains them.
- **One concern per pull request.** A bug fix does not ride along with a rename.

Sizes are rough: S is under a day, M is a few days, L is a week or more.

## Index of issues

Milestones 1 to 7 on GitHub are Phases 0 to 6; milestone 8 is Phase 1b. The issues hold status and discussion; this file
holds the order and the reasoning. List what is open with `gh issue list --milestone "<name>"`.
Issue #105 does not exist.

| Where | Issues |
| --- | --- |
| Phase 0: Safety net | #39 golden files, #40 ruff, #41 CI, #42 benchmarks, #107 CHARMM and pyCHARMM (closed 2026-10-28), #109 to #111 ruff follow-ups (ignored rules, repo-wide format, pre-commit). #40 to #42 closed when PR #108 merged (2026-10-26); #111 and the format half of #110 merged with PR #117 (2026-10-30); #109 and #110 closed by PR #126 (2026-11-02). **Phase 0 done 2026-11-02, milestone closed.** |
| Phase 1: Bugs | #43, #44 (Stan), #45 to #49 (found by tests), #50 to #56, #57 (closed by PR #108, 2026-10-26), #59 (hotfix, needed by a downstream project), #58 (optional imports, 1.5), #112 (disulfide dihedrals, found by the pyCHARMM tests), #120 (PSF term order, found by the golden-file tests), #124 (blank segment IDs in a CRD written before the PSF). **Phase 1 done 2026-12-28 (last: #46, #50, #112, #124), milestone closed.** |
| Phase 1b: Bugs found along the way | #60 to #65, #129, #161 to #165, #167, #178, #195, #197, #200, #201, #208, #213 to #216, #223 to #225, in the order of 1.6 (approved 2026-12-28) |
| Phase 2: TODOs | #66 to #70 (#60 to #65 moved to Phase 1b; planned here; each one's phase is decided when it starts), #87 (topology TODOs 16 to 21, resolved in Phase 4) |
| Features, no milestone | #71 to #76 (TODOs 22 to 27) |
| Phase 3: Refactor | #77 to #85, #127 (wider ruff rule set, moved from #110) |
| Phase 4: Restructure | #86 to #95 |
| Phase 5: Release | #96 to #100, #106 (toppar licence), #119 (release checklist for the test layers CI cannot run) |
| Phase 6: Minimizer utility (own release) | #113 to #115 |
| Phase 7: Planned features and robustness | Design note, no issues or milestone yet: 7.1 system object with a readiness check |
| crimm-ml track, no milestone | #101 to #104 |

## Phase 0: Safety net

**Done 2026-11-02** (milestone closed). Nothing here changes behaviour.

| Item | Done when | Size |
| --- | --- | --- |
| **Done 2026-10-06.** Offline pytest suite with small fixture structures checked into `tests/data/` (1UBQ, 1CRN, 2IGD, 3PTB, 1BNA) | `pytest` passes with no network; covers parsing, organizing, topology generation, PSF/CRD round trip, solvation. Result: 133 passed, 13 expected failures, each pinning a bug listed in Phase 1 | L |
| **Done 2026-10-06.** Markers for `network`, `pycharmm`, `cgenff`, `slow` | Default `pytest` run skips them; each can be selected with `-m`. `pycharmm` tests exist since 2026-10-14 (`tests/test_pycharmm.py`) | S |
| **Done 2026-10-07.** Agent and contributor files: `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, issue forms, PR template, `CODEOWNERS`, `environment-dev.yml` | A fresh agent session finds the handoff; contributors can set up an environment from one file | S |
| **Issues created 2026-10-08 (#39 to #107), milestones set up.** This ROADMAP indexes the issues since 2026-10-12. TODO comments carry `TODO(#N)` since 2026-10-14 (`b2cb021`); `xfail` reasons start with `#N:` since 2026-10-16 (`f0a3220`) | Every item below has an issue (done); every `xfail` and TODO names its issue number | M |
| #39 **Done 2026-10-30, PR #122; CRD files corrected by PR #123 (#124).** Golden-file tests for PSF and CRD output | A refactor that changes one byte of output fails a test | M |
| #40 **Done 2026-10-12 (lint only).** `ruff` configured in `pyproject.toml`; current findings fixed or explicitly ignored | `ruff check crimm tests` is clean. Ignored rules are listed with reasons in `pyproject.toml`. Stan's three files were linted and formatted on 2026-10-14 with his agreement (`2b019d3`, `85640ad`, both in `.git-blame-ignore-revs`). Follow-ups: #109 ignored rules, #110 repo-wide `ruff format` and wider rules, #111 `pre-commit` | S |
| #41 **Done 2026-10-12 in `.github/workflows/ci.yml`; merged with PR #108 2026-10-26.** CI workflow: lint and tests on Python 3.9 to 3.13, on both NumPy 1.x and 2.x | Required check (`all-green`) on pull requests to `master`. `all-green` is required on `master` (set by the owner, 2026-10-12). 2026-10-14: the NumPy 1 cell on Python 3.12 had been running NumPy 2, fixed in `6a00566`. Open: core-install import guard (#58, step 7). Lesson: [lessons/ci-basics.md](lessons/ci-basics.md) | M |
| #42 **Done 2026-10-12.** Move `tests/benchmark_pipeline.py` to `benchmarks/` | `tests/` holds only pytest tests | S |
| #109 to #111 **Done 2026-11-02 (#111: PR #117, 2026-10-30).** Ruff follow-ups: `ruff format` over the package with a CI check (#110, PR #117), pre-commit hooks (#111), and `B007`, `E741`, `UP031` fixed (#109, PR #126). Moved to Phase 3: `B028` to #77, `UP006`/`UP035` to #83, widening the rule set to #127 | `ruff check` and `ruff format --check` clean in CI; the rules still ignored each name their issue | M |
| #107 **Done 2026-10-14.** CHARMM and pyCHARMM in the developer environment: build the CHARMM library locally with pyCHARMM support and make it usable from `crimm-dev` (steps in `NOTES.md`, "Building CHARMM for the `pycharmm` tests") | `import pycharmm` works in `crimm-dev`, and the steps are written down | L |
| #107 **Done 2026-10-14 (`tests/test_pycharmm.py`).** `pycharmm` tests: load the PSF/CRD that crimm writes into pyCHARMM, and check energies and counts against CHARMM's own reading. Depends on the row above | `pytest -m pycharmm` passes on a machine with a CHARMM build and is skipped elsewhere: 8 passed, 2 xfailed (#112) with the build; 10 skipped without `CHARMM_LIB_DIR`. #107 closed 2026-10-28; running them before a release moved to #119 | M |

### CHARMM and pyCHARMM

CHARMM is licensed software. Its source and binaries are not available to developers who do not
hold a licence (owner, 2026-10-08), so:

- The default test run and CI never need it. Anything that does is marked `pycharmm` and
  skipped by default.
- CI cannot run `pycharmm` tests. They are run by a maintainer who has a CHARMM build, before
  a release and after any change to `crimm/Adaptors/pyCHARMMAdaptors.py`.
- Nothing of CHARMM (source, binaries, libraries, output that embeds them) goes into the
  repository, an issue or a pull request.
- Contributors without a licence can still work on everything else; say in the pull request
  when a change could affect the pyCHARMM path.

Decided and done 2026-10-14 (owner): CHARMM `master`, built as a minimal CPU library from a
separate worktree of the owner's checkout; pyCHARMM installed into `crimm-dev`, which finds
the library through `CHARMM_LIB_DIR`. Steps: `NOTES.md`, "Building CHARMM for the `pycharmm`
tests". The `pycharmm` tests exist (`tests/test_pycharmm.py`, 2026-10-14). How a maintainer runs them before a release:
#119 (Phase 5). The cluster's shared builds were not tried.

## Phase 1: Bugs

Found while exploring the code. The first two are confirmed by running the code; the rest
are from reading it and from `pyflakes`.

### 1.1 Solvation can mirror the structure (Stan) — highest priority (#43)

**Fixed: merged 2026-12-03 (PR #168), with the release note as a `changelog.d/` fragment.**

`CoordManipulator.orient_coords_octa` (`crimm/Modeller/CoordManipulator.py`) rotates with the
raw PCA axes from `np.linalg.svd` and never checks the determinant. When the determinant is
-1 the "rotation" is a reflection, so every chiral centre is inverted and L-amino acids
become D. `orient_coords_ortho` and `orient_coords_hexa` have the check; `octa` does not.

This is the **default path**: `Solvator.solvate()` defaults to `box_type='cube'` and
`orient_coords=True`, and cube, octa and rhdo boxes all select the `octa` orientation.

Evidence: on 100 random synthetic coordinate sets, `orient_coords_octa` flipped handedness
in 51; `ortho`, `hexa` and the original `orient_coords` flipped none. It is also confirmed end
to end: `Solvator(model).solvate()` with default arguments on 1UBQ returns the mirror image,
with every residue's N, C, CB arrangement around CA inverted
(`tests/test_solvator.py::test_solvation_preserves_chirality`).

- Fix: add the determinant check (flip one axis when `det < 0`).
- Test: signed volume of a chiral centre is unchanged by every orientation method.
- Follow-up: say in the release notes that structures solvated with cube, octa or rhdo
  boxes by affected versions may be mirror images, and how to check.
- Size: S for the fix, plus the release note.

### 1.2 PCA orientation stores a transform that does not match what it applied (Stan) (#44)

**Fixed: merged 2026-12-03 (PR #169), including `apply_to_parent`.**

The three PCA methods compute `new = centered @ rotation` (row-vector convention) and store
the translation in row 3 of `op_mat`. `apply_coords` and `apply_entity` read `op_mat` as a
column-vector matrix. Calling `apply_coords` on the original coordinates after any PCA
orientation gave a different result from what was applied, in 100 of 100 trials. The
`apply_to_parent` argument is accepted and ignored by all three.

- Fix: one helper builds the 4x4 matrix in one convention; all orientation methods use it.
  This also removes about 100 lines of triplicated code.
- Test: `apply_coords(original)` equals the stored coordinates for every method.
- Size: S.

### 1.3 Bugs found by the new test suite

Each has a test marked `xfail(strict=True)`, so the suite fails as soon as the bug is fixed
and the marker is not removed.

| Where | Problem | Test | Size |
| --- | --- | --- | --- |
| #45 `IO/PSFWriter.py`, DNA | **Fixed: merged 2026-12-03 (PR #170; also #133).** For 1BNA the PSF had 394 atoms per strand where the model has 383 (one atom duplicated in 11 of 12 residues), and the PSF total charge was +9 where the model's is -24. Cause: `ResiduePatcher` gave DEOX's `ATOM P`, listed before any `GROUP`, a group of its own while P stayed in its RESI group; patch atoms outside a `GROUP` now keep their group, as in CHARMM. | `test_psf_crd.py::test_dna_psf_atom_count_matches_model`, `::test_dna_psf_charge_matches_model` | M |
| #46 `IO/PSFWriter.py` and `IO/CRDWriter.py` | **Fixed (#46).** A ligand without topology (no CGenFF) was left out of the PSF but written to the CRD (3PTB: 3416 against 3425 atoms). Both writers now refuse a chain without topology; `drop_untyped_chains=True` leaves it out of both. | `test_psf_crd.py::test_psf_and_crd_agree_when_untyped_chains_are_dropped` | S |
| #48 **Fixed: merged 2026-12-03 (PR #172).** `PolymerChain.seq` | Returned `X` for every DNA residue; `can_seq` was correct. Biopython pads nucleic keys (`"DA "`); crimm now strips them. | `test_parsing.py::test_dna_present_sequence_matches_canonical` | S |
| #112 `TopologyGenerator`, disulfides | **Fixed (#112).** Each disulfide cysteine got `N-CA-CB-SG` and `C-CA-CB-SG` twice and lacked `HB1/HB2-CB-SG-SG'`. The disulfide topology now adds the dihedrals CHARMM's DISU patch autogenerates; 1CRN matches CHARMM in every energy term, and its golden PSF is added. | `test_topology.py::test_disulfide_dihedrals_match_the_disu_patch` | S |
| #120 **Fixed: merged 2026-12-03 (PR #177).** `IO/PSFWriter.py`, `TopologyGenerator` | Angles and dihedrals change order and direction from run to run, because they are collected in sets and `DisorderedAtom` hashes by address. The terms are the same, so CHARMM sees the same system. | `test_golden.py::test_psf_term_order_is_reproducible` | S |
| #49 **Fixed: merged 2026-12-03 (PR #173).** `IO/PDBString.get_pdb_str` | With default options, 4-character `TIP3` residue names shifted the chain column and crimm's own `PDBParser` could not read the output. Now written in columns 18-21 (CHARMM/VMD style) and read back in full by `PDBParser`. | `test_pdb_io.py::test_round_trip_after_topology_default_options` | S |

### 1.4 Other bugs

| Where | Problem | Fix | Size |
| --- | --- | --- | --- |
| #50 `Modeller/LoopBuilder.py` (`ArcLoopBuilder`) | **Fixed (#50): finished as the last-resort loop builder.** It raised `NameError` (undefined `topo`) whenever it ran, and `build` ignored its own results. Now `build_arc_loops(chain)` bridges every internal gap with a circular arc of backbone atoms that avoids the protein; loops longer than 8 residues warn. | `tests/test_arc_loop_builder.py` | M |
| #51 `Modeller/CoordManipulator.py:128` (`box_dim`) | `self.coords.ptp(0)`; `ndarray.ptp` was removed in NumPy 2. | `np.ptp(self.coords, axis=0)`. **Done: merged 2026-12-03 (PR #158).** | S |
| #52 `CoordManipulator.load_entity` | Builds the full N by N distance matrix to find the farthest pair. Memory is quadratic: about 20 GB at 50,000 atoms. Runs even when a PCA method is used and the result is never needed. | Farthest pair over convex-hull vertices (`scipy.spatial.ConvexHull`), computed lazily. **Done: merged 2026-12-03 (PR #174).** | S |
| #53 `StructEntities/TopoElements.py` (`Dihedral.angle`) | Returns `0.000` for any dihedral. | Implement (this is also TODO 5 below). **Done: merged 2026-12-03 (PR #175), with `Improper.angle`, which had the same stub.** | S |
| #54 `CoordManipulator`, `Solvator`, `OrganizedModel`, `Atom` | `assert` used for runtime validation; stripped under `python -O`. | Raise real exceptions. **Done: merged 2026-12-03 (PR #176).** | S |
| #55 Version strings | `pyproject.toml` 2026.2, `docs/conf.py` 2026.1a, tag 2026.2.1, no `crimm.__version__`. | Single source (see Phase 4); in the meantime align them. **Done: merged 2026-12-03 (PR #159): aligned at 2026.2.1, `crimm.__version__` added; single sourcing stays in Phase 4.** | S |
| #56 `crimm/Data/residues.xml` | Tracked, not packaged, not referenced. | Delete, or package and use it. **Done: deleted, merged 2026-12-03 (PR #160).** | S |
| #57 `pyflakes` findings | Unused imports and variables in `Solvator.py`, `StructureUtils.py`, `PropKaAdaptors.py`, `RDKitConverter.py`, `charmm_struct_prep.py`. | Remove. **Done: 2026-10-12, and in `Solvator.py` 2026-10-14 (`2b019d3`, Stan agreed). PR #108 closes it.** The unused variables left in `LoopBuilder.py` belong to #50. | S |
| #124 `IO/CRDWriter.py`, `IO/CRDParser.py` | **Fixed (#124).** A CRD written before a PSF had blank segment IDs, because `PSFWriter` assigned them to the model in place, and `CRDParser` split lines on whitespace. Segids now come from topology generation only; both writers raise on a blank one, and `CRDParser` reads fixed columns. | `test_psf_crd.py::test_crd_parser_reads_blank_segids` | S |
| #59 `Adaptors/RDKitConverter.py` (`RDKitHetConverter`, `heterogen_to_rdkit`) | Raises `TypeError` for a plain `Residue`, and `heterogen_to_rdkit` reads `pdbx_description`, which a residue read from a CRD file lacks. **Done 2026-10-30, PR #121**; a downstream project needs it (see the handoff). Issue #59. | Add a test with a plain `Residue` read from a CRD file; review the removed `TypeError`; then merge. | S |

### 1.6 Bugs found along the way: Phase 1b (order approved 2026-12-28)

Found while fixing Phase 1, by the PDB survey of 2026-12-24 and since. Fixed already: #133, #153,
#166, #182, #183, #189, #190, #192, #199, #210, #212. Milestone "Phase 1b: Bugs found along the way". The open ones, in the order the owner approved:
silent wrong output first, then the widest crashes (survey counts over 198,800 entries), then
dependency chains, then narrow cases. Independent tracks can run side by side: parser (1 to 4,
8, 10), topology (5 to 7, 9), nucleic acids (11, 12).

| Order | Issue | Why at this place | Size |
| --- | --- | --- | --- |
| 1 | #213 copied chains share `het_resseq_lookup` | Returns the wrong residue without an error; 215 entries fail | S |
| 2 | #224 `author_chain_id` of every chain is the entity's last | Silent; 99 of 200 entries; `reported_missing_res` too | S |
| 3 | #223 links to a symmetry copy bonded inside the model | Silent S-S bonds of 40 Å (or 0 Å) reach the PSF | S |
| 4 | #178 `PDBParser` drops HETATM residues and waters of a polymer's chain | Silently loses ligands and waters from most PDB files | S-M |
| 5 | #214 a failed ACE chain corrupts `TopologyGenerator` | One entry breaks every later structure in a batch | S-M |
| 6 | #208 disulfide on a terminal-patched cysteine | Widest crash: 5,703 entries. DISU applied per residue (part of #87) | M |
| 7 | #162 `load_psf_crd` drops disulfide bonds | Same DISU code as #208 | S |
| 8 | #215 modified and unmodified residue at one position | 124 entries; parser altloc matching | M |
| 9 | #216 twelve bundled RTF files unloadable, with #61, #62, #60 | Unlocks modified residues; `cgenff.rtf` is needed by #161 | M |
| 10 | #225 links to branched glycans dropped | N-glycosylation lost | M |
| 11 | #63 and #165 DNA/RNA typing | DNA chains fail in 19% of entries, RNA in 36%; needed by 12 | S |
| 12 | #164 3PO3, #163 nucleotide charge groups, #161 DNA reload | Follow 11 (and 9 for #161) | S, S, M |
| 13 | #195, then #200 and #201: PDB input without SEQRES | Design decided 2026-12-07; changes behaviour | M-L |
| 14 | #65 atom serials above 99,999 | Solvated systems; before a release | S-M |
| 15 | #64, #167, #197, #129 | Narrow cases; #197 needs a decision, #129 deferred by the owner | S each |

### 1.5 Make rdkit and nglview optional at import time (#58)

`import crimm` imports rdkit and nglview unconditionally, although rdkit is only an extra.
A core `pip install crimm` therefore cannot import the package without them, and nglview
plus ipywidgets are forced on headless installs. The full analysis is in `import-fix.md` at
the repo root (verified against `fbb165d`); the work order is repeated here so the roadmap
stands on its own.

1. `crimm/Modeller/TopoLoader.py`: remove the top-level
   `from crimm.Adaptors.RDKitConverter import ...` and import inside
   `CGENFFTopologyLoader.__init__` and `CGENFFTopologyLoader.generate`, the only users.
2. `crimm/Adaptors/__init__.py`: lazy re-export of `RDKitHetConverter` through a module
   `__getattr__` (PEP 562).
3. `crimm/Superimpose/ChainSuperimposer.py`: import `show_nglview_multiple` inside `show()`.
4. `crimm/Visualization/__init__.py`: lazy re-exports through `__getattr__`, **and** local
   imports inside `show`, `show_multiple`, `get_viewer` and `show_residue`. Both are needed:
   a module `__getattr__` is not consulted for names used inside the module's own functions.
5. `crimm/Visualization/NGLVisualization.py`: move `from rdkit import Chem` into
   `get_structure_string`.
6. `pyproject.toml`: move `nglview` and `ipywidgets` out of core into a new `viz` extra, add
   `py3Dmol` there (it is imported but declared nowhere), and spell the new names out in
   `all`. This changes what `pip install crimm` provides, so bump the version and tell
   notebook users in the README to install `crimm[viz]`.
7. CI: a core-install job that runs `import crimm` and asserts that none of `rdkit`,
   `nglview`, `ipywidgets`, `py3Dmol` are in `sys.modules`.

Done when:

- with only core dependencies, `python -c "import crimm"` succeeds and neither rdkit nor
  nglview is in `sys.modules`;
- `crimm.Visualization.show(entity)` without nglview still raises the existing
  `ImportError` that names nglview;
- `from crimm.Adaptors import RDKitHetConverter` and
  `from crimm.Visualization import show_nglview` still work under `[all]`;
- the tutorials run unchanged under `[all]`;
- the built wheel's core `Requires-Dist` no longer lists nglview or ipywidgets;
- **`import-fix.md` is deleted** as the last commit of this work, once the checks above pass.

Size: M.

## Phase 2: TODO comments

There are 27 TODO comments in `crimm/` (26 on master, plus one in `Solvator.py` on the owner's
branch `feat/coordmanipulator-find-max-dim`). Each gets one outcome: **fix** in this phase, or **issue** (remove the
comment and open a GitHub issue, because it is a feature or a design question). Every TODO in
the code carries its issue number (done 2026-10-14, `b2cb021`).

Not all of them have to be resolved before Phases 3 and 4 (owner, 2026-10-28). Some are
refactoring work themselves (for example #68 nested loops, #69 moving the disordered reset,
#77 logging). The grouping below is a starting point, not a commitment: when work on a TODO
starts, decide whether it belongs here or in a later phase, and move its issue to that
milestone.

### Correctness: fix

| # | Location | TODO | Action |
| --- | --- | --- | --- |
| 1 (#60) | `IO/RTFParser.py:362` | `quad_parser` is not correct for IMPR | Give IMPR its own parser; test against `prot.rtf` impropers. |
| 2 (#61) | `IO/RTFParser.py:160` | `DELETE` parser handles only atom type | Parse all `DELETE` forms used in the bundled toppar (ATOM, BOND, ANGL, DIHE, IMPR, IC). |
| 3 (#62) | `IO/RTFParser.py:265` | Keywords DIHE, ANGLE and PATCH are not handled | Parse them, or raise on encountering them instead of skipping silently. |
| 4 (#63) | `Utils/StructureUtils.py:211` | DNA and RNA are not distinguished; everything is RNA | Decide from residue names (DA/DC/DG/DT against A/C/G/U) with an O2' check as fallback. |
| 5 (#53) | `StructEntities/TopoElements.py:190` | Dihedral angle calculation not implemented | Implement; same as bug 1.4. **Done: 2026-11-25.** |
| 6 (#64) | `StructEntities/TopoDefinitions.py:30` | Element guessed from the first letter of the atom name | Look the element up from the atom type's MASS entry in the RTF; fall back to the name only with a warning. |
| 7 (#65) | `Modeller/Solvator.py:170` | Atom serial numbers above 99,999 (Stan) | PDB output: hybrid-36 or wrap with a warning. CRD/PSF: confirm the extended format is used. Add a large-system test. |

### Cleanup: fix

| # | Location | TODO | Action |
| --- | --- | --- | --- |
| 8 (#66) | `Modeller/Solvator.py:22` | Gather constants in `Data/constants.py` (Stan) | Move physical constants; keep box-specific ones beside the solvator. |
| 9 (#67) | `Modeller/Solvator.py:1174` | Move ion-chain charge into the `Utils` charge function (Stan) | Fold `_get_ion_chain_charge` into `StructureUtils.get_charges`. |
| 10 (#68) | `IO/MMCIFParser.py:443` | Refactor nested loops | Extract per-chain and per-residue helpers; golden-file tests guard it. |
| 11 (#69) | `StructEntities/Chain.py:128` | Move disordered-reset to the structure builder | Move; keep a thin method on the chain. |
| 12 (#77) | `Modeller/TopoLoader.py:947` | Use logging for the skipped BLNK entry | Done as part of the logging work in Phase 3; remove the comment then. |
| 13 (#60) | `IO/RTFParser.py:91` | Tidy `quad_parser` loop | One-line comprehension; delete the commented-out line. |

### Documentation: fix

| # | Location | TODO | Action |
| --- | --- | --- | --- |
| 14 (#70) | `Modeller/TopoLoader.py:1585` | Add examples to the `coerce_resname` docstring | Add a doctest-style example. |
| 15 (#70) | `Superimpose/ChainSuperimposer.py:9` | Refactor and add docstring examples | Examples now; the refactor is covered by issue 23. |

### Topology design: issue, resolved in Phase 4

These five are one piece of work: patches and topology elements should come from the RTF
definitions instead of hand-written special cases.

| # | Location | TODO |
| --- | --- | --- |
| 16 (#87) | `Modeller/TopoLoader.py:559` | Full DISU patching from the patch definition |
| 17 (#87) | `Modeller/TopoLoader.py:740` | Read CMAP from the RTF |
| 18 (#87) | `Modeller/TopoLoader.py:1139` | Parse parameters from the CGenFF toppar block |
| 19 (#87) | `Modeller/TopoLoader.py:1211` | Build ligand topology elements from the RTF |
| 20 (#87) | `Modeller/TopoLoader.py:2456` | Rewrite `ResiduePatcher` and the topology definitions around `Topology` |
| 21 (#87) | `StructEntities/TopoDefinitions.py:348` | Add a type to identify heterogens |

### Features: issue

| # | Location | TODO |
| --- | --- | --- |
| 22 (#71) | `IO/PDBString.py:251` | CONECT records |
| 23 (#72) | `Superimpose/ChainSuperimposer.py:206` | `on_atoms` option for loop-edge superposition |
| 24 (#73) | `IO/CRDParser.py:110` | CRD header parser |
| 25 (#74) | `Visualization/NGLVisualization.py:105` | `add_representation` for a list of entities |
| 26 (#75) | `Visualization/NGLVisualization.py:204` | Colour specific residues in a cartoon |
| 27 (#76) | `StructEntities/Chain.py:192` | Het-flag check for chromophore residues in fluorescent proteins |

## Phase 3: Refactor

Internals only. Public names and behaviour stay the same; the golden-file tests prove it.

| Item | Detail | Size |
| --- | --- | --- |
| #77 Logging | `logging.getLogger(__name__)` per module replaces about 60 `print` calls. One documented way to set verbosity replaces the `QUIET` keyword arguments (kept as deprecated aliases).  Includes ruff `B028` (139 `warnings.warn` calls without `stacklevel`), moved from #109. | M |
| #78 Exceptions | A small hierarchy rooted at `CrimmError` (topology, parsing, fetch, solvation). | S |
| #79 HTTP | One helper for RCSB and AlphaFold requests with a sensible timeout (30 s, not 500), retries with backoff, and proxy handling. Replaces 10 call sites. | S |
| #80 Duplication | Orientation methods (done in 1.2); the title and timestamp block repeated in `CRDWriter.py` and `PSFWriter.py`; ion name tables repeated inside `Solvator.py`. | M |
| #81 Resources | `importlib.resources` to locate toppar files and `water_coords.npy`. | S |
| #82 Global state | `LOADED_TOPOLOGY_TYPES` and the visualization backend become explicit objects or context managers. | M |
| #83 Types and docstrings | Type hints on public functions; NumPy-style docstrings throughout; fix wrong annotations (for example `_find_transformation_operators -> None` returns a matrix).  Includes ruff `UP006` and `UP035` (116 findings), moved from #109. | L |
| #84 Dead code | Commented-out `StructEntities/__init__.py`, unused attributes such as `_convex_hull`, leftover commented lines. | S |
| #85 Reproducibility (Stan) | Monte Carlo ion placement takes a `seed` or `Generator`. | S |
| #127 Ruff rule set | Widen `select` in `[tool.ruff.lint]`: `E501` (142), `SIM` (about 35), then try `NPY`, `PIE`, `RET`. One commit per rule; behaviour-neutral ones go in `.git-blame-ignore-revs`. Moved from #110. | M |

## Phase 4: Restructure

Breaking changes, each with a compatibility shim.

| Item | Detail | Size |
| --- | --- | --- |
| #86 Split `TopoLoader.py` | Its 11 classes move into a `topology` subpackage: topology containers, `ParameterLoader`, residue topology sets, CGenFF loading, `TopologyGenerator`, `ResiduePatcher`. `crimm.Modeller.TopoLoader` keeps re-exporting them. | L |
| #87 Topology from definitions | TODOs 16 to 21: patches, CMAP and ligand topology derived from RTF data. | L |
| #88 Split `Solvator.py` (Stan) | Crystal types and geometry, water-box construction, ion calculation and placement as separate modules; `Solvator` stays the entry point. | M |
| #89 Public API | `__all__` in every package, lazy top-level imports, `crimm.__version__` from package metadata, entity classes exported from `crimm.StructEntities`. | M |
| #90 Module names | snake_case module and package names; the CamelCase paths re-export with `DeprecationWarning`. Do this last and in one release, since it touches every import. | L |
| #91 Extras | `viz`, `cheminformatics`, `protonation`, `openmm`, `dev`, `docs`, `all`; `ml` is added by the crimm-ml track below and stays out of `all`. | S |
| #92 Orphans **Done 2026-11-23:** `Data/probes` moved to crimm-dock (PR #143); `cuda_info.py` removed, no downstream user (#134). | Decide the future of `Utils/cuda_info.py` (445 lines, exported at top level, unused inside crimm) and `Data/probes` (994 lines). Both look left over from the removed docking module; they may belong in a separate package. | S |
| #93 Docs build | Remove `docs/_build` from git; build and deploy in CI from `master`; retire the `docs` branch. Replace the placeholder `index.rst`. | M |
| #94 Notebooks | Strip outputs on commit (`nbstripout`) and render them in the docs build instead; run them in CI. | M |
| #95 Repository hygiene | Delete merged remote branches; remove the duplicate `main` branch. | S |

## Phase 5: Release

| Item | Size |
| --- | --- |
| #96 `CHANGELOG.md` covering everything above, with a migration section for renamed imports and the `viz` extra. The file exists since PR #108 (2026-10-16) with an `Unreleased` section; each pull request with a user-visible change adds its entry, and this item completes it for the release | S |
| #97 Deprecation schedule stating the release in which each shim is removed | S |
| #98 Publish to PyPI from CI on a tag, using trusted publishing | S |
| #99 Update the `Development Status` classifier | S |
| #100 conda-forge feedstock | M |
| #119 Release checklist: run the offline suite and the layers CI cannot run (`pycharmm` on a licensed CHARMM build, `cgenff`, `network`) and record the results in the release pull request. Moved from #107 | S |
| #106 Document licence and provenance of the bundled CHARMM toppar files | S |

## Phase 6: Minimizer utility (own release)

Planned 2026-10-14 by the owner. A simple energy minimizer that uses the CHARMM force-field
parameters crimm already assigns, written with numpy and scipy only. It is an easily
accessible utility for cleaning up a structure (built loops, added hydrogens, small clashes),
not a high-performance engine: no PME, implicit solvent or periodic boundary. For production
work users go to CHARMM, pyCHARMM or OpenMM.

**Release.** Phase 6 gets a release of its own. It does not change the plan or timing of the
Phase 5 release: Phase 5 does not wait for it, and it is not bundled into Phase 5's release.

**Starting point.** The owner's local branch `minimizer` (`2477c3b`, 2026-05-14) has a prototype,
`crimm/Potentials.py`, with every CHARMM term and an `EnergyMinimizer` on
`scipy.optimize.minimize`. Its gradients are finite differences (`jac='3-point'`), about 6N
energy evaluations per step. The branch also implements `Dihedral.angle`, which is the fix for
#53 and lands separately.

**Depends on** #53 (dihedral angles) and #112 (disulfide dihedrals), so that the topology it
minimizes is right. The pyCHARMM tests (#107) are the reference for every energy term.

| Item | Done when | Size |
| --- | --- | --- |
| #113 Energy terms: port `Potentials.py` onto current `master` | Every term agrees with CHARMM to 1e-3 kcal/mol on 1UBQ and 2IGD (`pycharmm` test), with offline tests against saved reference values | M |
| #114 Analytic gradients for every term | Gradient check against central finite differences passes per term; 1UBQ minimizes in reasonable time | M |
| #115 User-facing API, docs, and its own release | `minimize(entity, ...)` with restraints and staged minimization; tutorial notebook; CHANGELOG entry; release cut separately from Phase 5 | M |

## Phase 7: Planned features and robustness

Opened 2026-11-02 by the owner. A design note for improvements that problems in the earlier
phases point to. It comes after Phase 6 and does not block any earlier phase. An entry here is
an idea, not a plan: it becomes an issue, with acceptance criteria and a size, once its design
is settled. Add to it as problems surface, and link the issue that showed the problem.

### 7.1 A simulation system object, with a readiness check

**Idea (owner, 2026-11-02; not fully developed, more notes to come).** An object that holds
the structures together with the system information a simulation needs, and knows about the
system as completely as possible. File writers (PSF, CRD, PDB) and adaptors (pyCHARMM,
OpenMM, ...) take their information from this object instead of each reading a model on its
own, which makes handing a system over safer.

**First feature: a system readiness check.** Run on the system object before it is passed to
another program or written out as a structure file, so that an incomplete or inconsistent
system is reported before it leaves crimm, not discovered by the program that reads it.

Problems already found that such a check or object would have caught or prevented `[inferred]`:

- #124 (fixed): a CRD written before a PSF had blank segment IDs, because segment IDs were assigned as a
  side effect of writing the PSF.
- #46 (fixed): a ligand without topology was written to the CRD but left out of the PSF.
- #47 and G5 in the handoff: atoms without a `topo_definition`, after which a chain's
  `total_charge` is `None` instead of an error.

What the system contains, what the check covers and how it reports are open.

## Parallel track: crimm-ml integration (RFdiffusion loop building)

RFdiffusion loop building is being split into its own distribution, `crimm-ml`
(github.com/Truman-Xu/crimm-ml, import `crimm_ml`), which depends on crimm and runs the
model on ONNX Runtime without PyTorch. `crimm-ml` takes PDB lines and a contig string and
returns coordinates; it knows nothing about crimm chains. The chain-facing glue (choosing
gaps, writing the contig, rebuilding full residues from the result) belongs in crimm, next
to the topology code it uses, so it can change with it.

This is not part of the cleanup phases and does not block them. It starts **after "1.5 Make rdkit and nglview
optional at import time" has landed**: `crimm[ml]` is pointless while `import crimm` still needs rdkit and nglview.

| Item | Done when | Size |
| --- | --- | --- |
| #101 New `crimm/Modeller/RFLoopBuilder.py`, a placeholder lifted from the RFdiffusion fork's `Tests.ipynb` (cell 7 and the gap loop in cells 9 to 13): `build_residues(chain, built_res_coords)` (real residue names from `chain.missing_res`, `ResidueTopologySet('protein')`, `TopologyGenerator.apply_topo_def_on_residue`, `ResidueFixer.build_missing_atoms`), `insert_built_residues(chain, residues, inplace=False)`, and `fill_gaps(chain, model, gaps=None, build_terminals=False, T=50, num_designs=1, seed=None, progress=None)`. `crimm_ml` is imported only inside functions. Mark it a placeholder in the docstring: this is the surface expected to change. The owner intends the RFdiffusion model to become part of `LoopBuilder` (2026-10-08), so settle the module layout before starting (issue #101). | Filling every internal gap of 5IEV chain A matches the notebook: real residue names, complete side chains, a continuous chain. `import crimm` does not import `crimm_ml`. | M |
| #102 `ml = ["crimm-ml>=0.1"]` in `[project.optional-dependencies]`, kept **out of** `all`: crimm-ml depends on crimm, so `all` would pull in a package that depends back on crimm. | `pip install crimm[ml]` resolves in a clean venv from TestPyPI. | S |
| #103 `ml` pytest marker (skipped by default, like `network`) for the `fill_gaps` test, which needs the 275 MB model; the model path comes from `CRIMM_ML_TEST_MODEL`. | Default `pytest` stays offline and fast; `pytest -m ml` runs it. | S |
| #104 Document that crimm-ml needs Python 3.10 or newer (its oldest usable onnxruntime, 1.18, has no 3.9 wheel past 1.19), so `crimm[ml]` does not resolve on 3.9 even though crimm itself supports it. | README install section says so. | S |

Once this lands, crimm-ml removes its deprecated copies of the old glue (`crimm_ml.crimm_utils`,
`crimm_ml.minimal_pipeline_loop_builder`) in its next release.

## Suggested first three pull requests

1. Chirality fix and transform-matrix fix in `CoordManipulator` (1.1, 1.2), with tests.
   Small, and the most serious correctness problem.
2. Rest of Phase 0: golden-file tests, ruff, CI workflow. The pytest suite, fixtures and
   markers are in (commit `d10c62d`).
3. Optional imports (1.5), ending with the deletion of `import-fix.md`.
