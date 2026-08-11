# Run

## Analysis

Create the analysis environment and install the package:

```bash
uv sync --group dev --all-extras
```

After the Zenodo data record has been published, update
`configs/data_record.json` with its record ID and fetch the archive:

```bash
uv run itga3 fetch-data --destination data
```

The command verifies Zenodo's advertised checksum and extracts the archive.
Manual extraction is equivalent:

```bash
mkdir -p data
unzip itga3-t658r-data.zip -d data
```

Run the checks and workflow:

```bash
uv run itga3 check --data data
uv run make verify-data verify-structures DATA_DIR=data
uv run itga3 run --data data --output output
```

The workflow uses three WT and eight T658R replicas. Each analysis window is
50 ns, with frames saved every 0.5 ns. It writes arrays, JSON summaries, PNG
figures, and `output/results.tsv`.

`reference/md/` contains the expected arrays and summaries. The workflow compares
new values with those files. Numeric arrays and JSON values are the portable check.
Figure bytes can differ between Matplotlib and FreeType builds.

## MD

Create the OpenMM environment:

```bash
conda env create -f environment-md.yml
conda activate itga3-t658r-md
make production-md
```

This runs the production configurations in `configs/md/apo-wt.yml` and
`configs/md/apo-t658r.yml`. The workflow uses OpenMM 8.4, AMBER ff14SB, TIP3P
water, Li-Merz 2013 ion parameters, 0.15 M ionic strength, 310 K, 1 bar, PME,
and a 3 fs production step. Stage `build_system` removes input hydrogens,
restores same-chain Cys-Cys disulfides from SG distances up to 2.35 Å, and
rebuilds hydrogens.

The production protocol runs 100 ns per replica. The deposited trajectories and
the reported figures use the first 50 ns. Production reruns require a CUDA GPU
and are not needed for the analysis-only reproduction.

## FoldX

FoldX 5.1 is required and is not distributed:

```bash
make foldx-monomer FOLDX_BIN=/path/to/foldx
make foldx-dimer FOLDX_BIN=/path/to/foldx
```
