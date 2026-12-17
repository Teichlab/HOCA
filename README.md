# HOCA

Preprocessing scripts, lineage annotation workflows and analysis notebooks for the Human Oral and Craniofacial Atlas (HOCA).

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
| [`scripts/`](scripts/) | Sequencing preprocessing (`scripts/preprocessing/`) and supporting Python/R utilities |
| [`resources/`](resources/) | Palettes, marker panels and analysis reference tables |
| [`metadata/`](metadata/) | Figure-to-notebook mapping ([`metadata/figure_index.tsv`](metadata/figure_index.tsv)), notebook catalogue ([`metadata/notebook_catalogue.tsv`](metadata/notebook_catalogue.tsv)) and input layout ([`metadata/input_layout.tsv`](metadata/input_layout.tsv)) |
| [`environments/`](environments/README.md) | Conda, pip and R environment specifications |

## Data availability

Processed H5AD datasets for the healthy reference, the joint healthy and disease atlas and the 11 lineage compartments are organized under `HOCA_DATA`; dataset access and spatial transcriptomics availability are detailed in the manuscript Data Availability statement. The standalone ORACLE package and pretrained model weights are available at [Teichlab/ORACLE](https://github.com/Teichlab/ORACLE).

## Workflow

1. **Environment setup**: create the software environment from [`environments/`](environments/README.md) with Arial fonts installed, and set `HOCA_REPO` (repository root), `HOCA_DATA` (input data directory) and `HOCA_OUTPUT` (output directory).
2. **Preprocessing**: alignment (`STARsolo`), ambient-RNA removal (`CellBender`) and per-sample quality control (`scAutoQC`) scripts are in [`scripts/preprocessing/`](scripts/preprocessing/).
3. **Integration and lineage annotation**: [`notebooks/00_annotation/`](notebooks/00_annotation/) runs healthy and joint scVI integration, scArches projection and per-lineage recursive Leiden annotation.
4. **Downstream analyses**: [`notebooks/01_atlas/`](notebooks/01_atlas/)–[`notebooks/07_oracle/`](notebooks/07_oracle/) run the downstream analyses and generate the manuscript figures (see [`metadata/figure_index.tsv`](metadata/figure_index.tsv) and [`NOTEBOOK_INDEX.md`](NOTEBOOK_INDEX.md)).
