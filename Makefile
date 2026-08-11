PYTHON ?= python
SOURCE_ROOT ?= data-source
DATA_DIR ?= data
OUTPUT_DIR ?= output
ANALYSIS_DIR ?= $(OUTPUT_DIR)/md
FIGURE_DIR ?= $(OUTPUT_DIR)/figures
FOLDX_BIN ?=
AM_TABLE ?= $(DATA_DIR)/alphamissense/itga3_variants.tsv
PYMOL ?= pymol

export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))

.PHONY: setup check fetch-data inventory-data stage-data verify-data verify-structures \
	analysis compare-md figures alphamissense-fetch foldx-monomer foldx-dimer \
	figures-full results run production-md test lint verify clean

setup:
	$(PYTHON) -m pip install -e '.[analysis,structure,test]'

check:
	$(PYTHON) -m itga3 check --data "$(DATA_DIR)"

fetch-data:
	$(PYTHON) -m itga3 fetch-data --destination "$(DATA_DIR)"

inventory-data:
	$(PYTHON) -m itga3 inventory-data --source-root "$(SOURCE_ROOT)"

stage-data:
	$(PYTHON) -m itga3 stage-data --source-root "$(SOURCE_ROOT)" --destination "$(DATA_DIR)"

verify-data:
	$(PYTHON) -m itga3 verify-manifest \
		--manifest "$(DATA_DIR)/CHECKSUMS.sha256" --root "$(DATA_DIR)"

verify-structures:
	$(PYTHON) -m itga3 verify-structures \
		--wt-pdb "$(DATA_DIR)/structures/wt.pdb" \
		--t658r-pdb "$(DATA_DIR)/structures/t658r.pdb"

analysis:
	mkdir -p "$(ANALYSIS_DIR)"
	ITGA3_DRY="$(abspath $(DATA_DIR))/trajectories" ITGA3_OUT="$(abspath $(ANALYSIS_DIR))" \
		$(PYTHON) -m itga3.analysis.angle
	ITGA3_DRY="$(abspath $(DATA_DIR))/trajectories" ITGA3_OUT="$(abspath $(ANALYSIS_DIR))" \
		$(PYTHON) -m itga3.analysis.rmsd
	ITGA3_DRY="$(abspath $(DATA_DIR))/trajectories" ITGA3_OUT="$(abspath $(ANALYSIS_DIR))" \
		ITGA3_BFACTOR_PDB=1 $(PYTHON) -m itga3.analysis.rmsf
	ITGA3_DRY="$(abspath $(DATA_DIR))/trajectories" ITGA3_OUT="$(abspath $(ANALYSIS_DIR))" \
		$(PYTHON) -m itga3.analysis.contacts
	ITGA3_DRY="$(abspath $(DATA_DIR))/trajectories" ITGA3_OUT="$(abspath $(ANALYSIS_DIR))" \
		OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
		$(PYTHON) -m itga3.analysis.convergence
	$(MAKE) compare-md

compare-md:
	$(PYTHON) -m itga3 compare-md \
		--reference reference/md --observed "$(ANALYSIS_DIR)"

figures:
	mkdir -p "$(FIGURE_DIR)"
	ITGA3_DATA="$(abspath $(ANALYSIS_DIR))" ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" \
		$(PYTHON) -m itga3.figures.genu
	ITGA3_DATA="$(abspath $(ANALYSIS_DIR))" ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" \
		$(PYTHON) -m itga3.figures.rmsd
	ITGA3_DATA="$(abspath $(ANALYSIS_DIR))" ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" \
		$(PYTHON) -m itga3.figures.rmsf
	ITGA3_DATA="$(abspath $(ANALYSIS_DIR))" ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" \
		$(PYTHON) -m itga3.figures.mechanism
	ITGA3_DATA="$(abspath $(ANALYSIS_DIR))" ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" \
		$(PYTHON) -m itga3.figures.convergence

figures-full:
	@command -v xelatex >/dev/null || (echo "figures-full needs xelatex" >&2; exit 2)
	@command -v pdftoppm >/dev/null || (echo "figures-full needs pdftoppm" >&2; exit 2)
	@command -v "$(PYMOL)" >/dev/null || (echo "figures-full needs PyMOL" >&2; exit 2)
	@$(PYTHON) -c "import rdkit" 2>/dev/null || (echo "figures-full needs RDKit in PYTHON" >&2; exit 2)
	$(MAKE) figures
	mkdir -p "$(OUTPUT_DIR)/pymol-panels"
	ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" $(PYTHON) -m itga3.figures.workflow
	$(PYMOL) -cq src/itga3/figures/pymol/fig1_system_cv.pml
	ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" $(PYTHON) -m itga3.figures.assemble_system
	$(PYMOL) -cq src/itga3/figures/pymol/fig2_variantmap.pml
	ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" $(PYTHON) -m itga3.figures.rdkit_inset
	ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" $(PYTHON) -m itga3.figures.assemble_variant
	$(PYMOL) -cq src/itga3/figures/pymol/fig6_putty.pml
	ITGA3_FIGDIR="$(abspath $(FIGURE_DIR))" $(PYTHON) -m itga3.figures.assemble_structure

alphamissense-fetch:
	$(PYTHON) -m itga3 alphamissense \
		--output "$(OUTPUT_DIR)/alphamissense/itga3_variants.tsv" --variant T658R

foldx-monomer:
	test -n "$(FOLDX_BIN)" || (echo "Set FOLDX_BIN to your licensed FoldX executable" >&2; exit 2)
	$(PYTHON) -m itga3 foldx --binary "$(FOLDX_BIN)" \
		--input-pdb "$(DATA_DIR)/foldx/ITGA3_AF_P26006.pdb" \
		--output "$(OUTPUT_DIR)/foldx/monomer"

foldx-dimer:
	test -n "$(FOLDX_BIN)" || (echo "Set FOLDX_BIN to your licensed FoldX executable" >&2; exit 2)
	$(PYTHON) -m itga3 foldx --binary "$(FOLDX_BIN)" \
		--input-pdb "$(DATA_DIR)/foldx/dimer_wt.pdb" \
		--output "$(OUTPUT_DIR)/foldx/dimer"

results:
	$(PYTHON) -m itga3 results --md "$(ANALYSIS_DIR)" \
		--alphamissense "$(AM_TABLE)" \
		--foldx-monomer "$(DATA_DIR)/foldx/reference/Average_ITGA3_AF_P26006_Repair.fxout" \
		--foldx-dimer "$(DATA_DIR)/foldx/reference/Average_dimer_wt_Repair.fxout" \
		--output "$(OUTPUT_DIR)/results.tsv"

run:
	$(PYTHON) -m itga3 run --data "$(DATA_DIR)" --output "$(OUTPUT_DIR)"

production-md:
	$(PYTHON) -m itga3 md --config configs/md/apo-wt.yml --stages 0,2-6
	$(PYTHON) -m itga3 md --config configs/md/apo-t658r.yml --stages 0,2-6

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m compileall -q src tests
	! rg '/home/[^/]+/' src configs

verify: test lint

clean:
	rm -rf output
