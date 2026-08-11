# Data

## Files

| Path | Format | Role |
| --- | --- | --- |
| `structures/wt.pdb` | PDB | WT MD input |
| `structures/t658r.pdb` | PDB | T658R MD input |
| `trajectories/*_dry.pdb` | PDB | Trajectory topology |
| `trajectories/*.dcd` | DCD | Analysis trajectories |
| `alphamissense/itga3_variants.tsv` | TSV | AlphaMissense values |
| `foldx/*.pdb` | PDB | FoldX inputs |
| `foldx/reference/*.fxout` | text | FoldX reference outputs |
| `DATA_INVENTORY.json` | JSON | File roles and hashes |
| `CHECKSUMS.sha256` | text | File integrity |

Angles are in degrees. Distances are in Å. Time is in ns. Contact occupancy is a fraction. Covariance overlap is unitless.

## Structures and sequences

`wt.pdb` and `t658r.pdb` contain only coordinate, connectivity, termination, and end records.
Chain A follows [UniProt P26006](https://www.uniprot.org/uniprotkb/P26006/entry).
Chain B follows [UniProt P05556](https://www.uniprot.org/uniprotkb/P05556/entry).
Residue 658 is THR in WT and ARG in T658R. Six Ca ions and one Mg ion are present in each input.

The starting models used AlphaFold 3 and Foldify. The Foldify publication DOI
is recorded in `zenodo-data.json`.

## Limits

- The data archive contains dry trajectories, not the full solvated raw outputs due to large filesize.
- FoldX software is licensed and is not included.
- AlphaMissense is computational evidence, not a clinical interpretation.
- Patient sequencing data are not included.

The exact deposited arrays and JSON summaries remain the comparison target.

## Licences

Code is MIT licensed. Data and documentation are CC BY 4.0. External databases,
AlphaMissense, UniProt, FoldX, and the manuscript retain their source terms.
