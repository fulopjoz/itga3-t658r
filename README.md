# itga3-t658r

Analysis code and data workflow for ITGA3 Thr658Arg structural analysis.

## Install

Python 3.11 or newer is required. With `uv`:

```bash
uv sync --group dev --all-extras
```

If `uv` is not installed, use a regular virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[analysis,structure,test]'
```

After activation, use `itga3 ...` and `pytest` in place of `uv run itga3 ...`
and `uv run pytest` below.

## Run

The data record is configured in `configs/data_record.json`. Fetch the archive:

```bash
uv run itga3 fetch-data --destination data
uv run itga3 check --data data
uv run itga3 run --data data --output output
```

The fetch command verifies Zenodo's file checksum and extracts the data archive.

The run command analyzes the deposited dry trajectories, writes a results table,
and redraws the analysis figures. It does not run the long MD jobs.

Check the arrays and summaries explicitly after the run:

```bash
uv run itga3 compare-md --reference reference/md --observed output/md
```

The command writes five MD analyses to `output/md/`, five trajectory-derived
figures to `output/figures/` (`fig3_genu.png`, `fig4_rmsd.png`, `fig5_rmsf.png`,
`fig8_mechanism.png`, and `figS1_convergence.png`), and `output/results.tsv`.

To also generate Figures 0, 1, 2, and 6, install PyMOL, RDKit, XeLaTeX, and
`pdftoppm`, then run:

```bash
make figures-full PYTHON=/path/to/python PYMOL=/path/to/pymol
```

This runs the included TikZ, PyMOL, RDKit, and assembly scripts and adds
`fig0_workflow`, `fig1_system_cv`, `fig2_variantmap`, and `fig6_putty` to
`output/figures/`. These tools are separate from the Python analysis environment.

The analysis runs on a Linux server with Python and `uv`. PBS is optional. Use a
CPU allocation on a cluster rather than the login node for the full run.

Run the tests with:

```bash
uv run pytest
```

## Data

The data archive contains the two coordinate-only MD inputs, dry trajectories,
AlphaMissense values, FoldX inputs and reference outputs, a data inventory, and
SHA-256 checksums.

The structures are `data/structures/wt.pdb` and `data/structures/t658r.pdb`.
Chain A follows [UniProt P26006](https://www.uniprot.org/uniprotkb/P26006/entry)
and chain B follows
[UniProt P05556](https://www.uniprot.org/uniprotkb/P05556/entry). The mutant
differs from wild type at residue 658. The starting models used AlphaFold 3 and
Foldify. The Foldify publication is identified by
[doi:10.1021/acs.jcim.6c01154](https://doi.org/10.1021/acs.jcim.6c01154).

## Molecular dynamics

The repository contains the production inputs used to generate the deposited
trajectories. Create the OpenMM environment with:

```bash
conda env create -f environment-md.yml
conda activate itga3-t658r-md
make production-md
```

This runs the six WT and eight T658R replicas defined in
`configs/md/apo-wt.yml` and `configs/md/apo-t658r.yml`. It requires a CUDA
GPU and an HPC allocation. The production protocol is 100 ns per replica. The
reported analysis uses the first 50 ns of each deposited trajectory.

Rerunning production MD is not required to reproduce the reported values. The
deposited dry trajectories are the inputs for `uv run itga3 run`.

## External software

FoldX 5.1 is required for new FoldX calculations and is not distributed.
AlphaMissense values used in the analysis are included in the data archive.

## Data and code availability

The analysis code, figure-generation scripts, molecular-dynamics input
structures, analysis-ready trajectories, summary statistics, and FoldX and
AlphaMissense inputs and outputs are available from the
[GitHub repository](https://github.com/fulopjoz/itga3-t658r) and the associated
Zenodo records. The deposited trajectories are solvent-stripped coordinate
files from explicit-solvent simulations, provided to reduce archive size while
retaining the coordinates required to reproduce the reported analyses. Raw
patient sequencing data are not included.

Data: [10.5281/zenodo.21835748](https://zenodo.org/records/21835748)

Code: [10.5281/zenodo.21836715](https://zenodo.org/records/21836715)

The data record contains the structures, dry trajectories, AlphaMissense
values, FoldX files, inventories, and checksums.

## Citation and licence

Cite the associated study and the Zenodo records. `CITATION.cff` identifies the
repository authors for GitHub citation metadata.
Code is MIT licensed. Data are CC BY 4.0.
