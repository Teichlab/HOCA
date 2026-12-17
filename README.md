# HOCA

Preprocessing scripts, end-to-end lineage annotation workflows and analysis notebooks for the Human Oral and Craniofacial Atlas (HOCA).

[Notebook index](NOTEBOOK_INDEX.md) · [Figure index](metadata/figure_index.tsv) · [Preprocessing](scripts/preprocessing/README.md) · [Environments](environments/README.md) · [ORACLE](https://github.com/Teichlab/ORACLE)

## Repository structure

| Directory | Contents |
| --- | --- |
| [`notebooks/00_annotation/`](notebooks/00_annotation/) | Atlas and lineage scVI integration and recursive annotation (25 notebooks) |
| [`notebooks/01_atlas/`](notebooks/01_atlas/) | Atlas overview, metadata, integration benchmark, markers and tissue distribution (27 notebooks) |
| [`notebooks/02_gene_programmes/`](notebooks/02_gene_programmes/) | Epithelial and fibroblast cNMF programmes and hormone receptors (4 notebooks) |
| [`notebooks/03_spatial/`](notebooks/03_spatial/) | Spatial mapping, depth profiles and gingival cell–cell communication (9 notebooks) |
| [`notebooks/04_disease/`](notebooks/04_disease/) | Disease composition and expression modelling (13 notebooks) |
| [`notebooks/05_drug_targets/`](notebooks/05_drug_targets/) | Drug-target RNA profiles and mechanism coverage (4 notebooks) |
| [`notebooks/06_genetics/`](notebooks/06_genetics/) | scDRS, gsMAP and candidate gene prioritisation (7 notebooks) |
| [`notebooks/07_oracle/`](notebooks/07_oracle/) | ORACLE training, validation and query applications (11 notebooks) |
| [`scripts/`](scripts/) | Preprocessing (`scripts/preprocessing/`) and supporting Python/R analysis utilities |
| [`resources/`](resources/) | Palettes, marker panels and bundled analysis tables |
| [`metadata/`](metadata/) | Notebook/figure indices and input manifests |
| [`environments/`](environments/README.md) | Conda, pip and R environment specifications |

## Data availability

Processed H5AD objects (healthy reference, 674,235 cells, e.g. `atlas/HOCA_Healthy.h5ad`; joint healthy and disease atlas, 2,235,254 cells, e.g. `atlas/HOCA_Joint.h5ad`; and all 11 healthy and 11 joint lineage H5AD files) should be placed under `HOCA_DATA` following [`metadata/input_layout.tsv`](metadata/input_layout.tsv) (see the manuscript Data Availability statement for dataset access). The standalone ORACLE package and pretrained scGPT model bundle are available at [Teichlab/ORACLE](https://github.com/Teichlab/ORACLE). Spatial transcriptomics datasets are subject to data-access restrictions and are detailed in the manuscript Data Availability statement.

## Workflow

1. **Environment setup**: install the matching environment from [`environments/`](environments/README.md) and Arial fonts, then set `HOCA_REPO` (repository root), `HOCA_DATA` (downloaded H5AD and analysis inputs; see [`metadata/input_layout.tsv`](metadata/input_layout.tsv)) and `HOCA_OUTPUT` (writable output directory).
2. **Preprocessing**: raw-read alignment (`STARsolo`), ambient-RNA removal (`CellBender`) and sample-level QC (`scAutoQC`) scripts are in [`scripts/preprocessing/`](scripts/preprocessing/).
3. **Integration and lineage annotation**: run [`notebooks/00_annotation/`](notebooks/00_annotation/) for healthy and joint atlas integration, scArches mapping and per-lineage recursive Leiden annotation.
4. **Downstream analyses and figures**: run [`notebooks/01_atlas/`](notebooks/01_atlas/) through [`notebooks/07_oracle/`](notebooks/07_oracle/) from the first cell (see [NOTEBOOK_INDEX.md](NOTEBOOK_INDEX.md) and [`metadata/figure_index.tsv`](metadata/figure_index.tsv) for figure-to-notebook mapping).
