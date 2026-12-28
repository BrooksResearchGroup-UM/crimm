# Test fixture structures

mmCIF files downloaded unmodified from `https://files.rcsb.org/download/<ID>.cif` on
2026-10-06. They are small on purpose so the default test run stays offline and fast.

| File | Entry | Why it is here |
| --- | --- | --- |
| `1ubq.cif` | Ubiquitin, 76 residues, 58 waters | Plain single-chain protein; the default fixture |
| `1crn.cif` | Crambin, 46 residues | Three disulfide bonds, no solvent |
| `2igd.cif` | Protein G domain, 61 residues, 106 waters | Alternate locations (37 disordered atoms) |
| `3ptb.cif` | Trypsin with benzamidine, 223 residues | Ligand (BEN), ion (CA), six disulfides |
| `1bna.cif` | B-DNA dodecamer, two strands | Nucleic acid |
| `1wct.cif` | Conotoxin omegaC-TxIX, 13 residues, downloaded 2026-12-28 | A branched entity (NGA and GAL on Thr10) and modified residues; used by `tests/test_known_bugs.py` only, not in `EXPECTED` |
| `1ejg.cif`, `1ejg.pdb` | Crambin at 0.54 Å, downloaded 2026-12-07 | Sequence heterogeneity: Pro22/Ser22 (shared blank-altloc N) and Leu25/Ile25; used by `tests/test_heterogeneity.py` only, not in `EXPECTED` |

To add a fixture, keep it under about 250 KB, add a row here, and add its expected values
to `EXPECTED` in `tests/conftest.py`.

## `golden/`

Reference PSF and CRD output for `tests/test_golden.py`, not input data. Written by
`pytest tests/test_golden.py --update-golden`, without the title lines. Do not edit by hand.
