# Environments

Software environments used across HOCA stages (complete package versions in [`hoca_analysis_package_versions.tsv`](hoca_analysis_package_versions.tsv) and per-notebook mapping in [`notebook_environments.tsv`](notebook_environments.tsv)):

| Stage / analysis | Environment specification |
| --- | --- |
| General notebook execution (Python 3.11) | `environment_python_minimal.yml`, `requirements_rendering.txt`, `fibroblast_programmes.txt` |
| Atlas & lineage scVI / scArches annotation (`00_annotation`, `01_atlas/14`) | `environment_scarches.yml` |
| Integration benchmark & main scRNA (`01_atlas`, `03_spatial`) | `environment_scib_benchmark.yml`, `pip_freeze_scib_benchmark.txt`, `ccc_env.yml` |
| Disease remodelling & R differential models (`04_disease`, `05_drug_targets`) | `environment_macrophage_expression.yml` + R (`limma`, `edgeR`, `miloR`, `SingleCellExperiment`, `BiocParallel`, `data.table`, `ggplot2`, `dplyr`) |
| Genetic associations (`06_genetics`: scDRS, gsMAP, RCTD) | `environment_requirements_figure5_scdrs_gsmap.txt` (Python 3.8.20), `environment_requirements_figure5_gsmap.txt` (Python 3.11.15), `environment_figure5_RCTD.txt` (R 4.5.0 / `spacexr`), `environment_gene_prioritisation.yml` |
| ORACLE / scGPT & CellTypist (`07_oracle`) | `environment.scgpt.yml`, `environment.celltypist_gpu.yml` |

## Notebook kernel setup

```bash
conda env create -f environments/environment_python_minimal.yml
conda activate hoca-analysis
python -m ipykernel install --user --name hoca-analysis --display-name "HOCA analysis"
```

Set `HOCA_REPO`, `HOCA_DATA` and `HOCA_OUTPUT` before running Jupyter. Use separate Python environments for scDRS (`Python 3.8.20`) and gsMAP (`Python 3.11.15`, matching CUDA build for PyTorch). Figure exports require Arial fonts (installed system-wide or provided via `HOCA_FONT_DIR`) together with `Pillow`, `fonttools`, `PyMuPDF` and `pypdf`.
