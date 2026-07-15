# HOCA — Human Oral and Craniofacial Atlas of Health and Disease · analysis code

Analysis code for the manuscript **"The Human Oral and Craniofacial Atlas of Health
and Disease" (HOCA)** — from raw and public data through atlas construction and
annotation to the analyses behind the main and Extended Data figures.

HOCA integrates quality-controlled single-cell RNA-seq profiles from healthy oral and
craniofacial tissues and multiple oral disease conditions, and provides an annotated
healthy reference of oral and craniofacial cell types and states. Most of the study
re-analyses existing public and controlled-access data — the 49 constituent datasets
are listed, with accessions where available, in `metadata/datasets_provenance.tsv`
(Supplementary Table 1).

ORACLE (Oral Reference Atlas for Cell Learning and Embedding), the reference-mapping
tool that transfers HOCA identities to new datasets, adapts the scGPT foundation model
and has its own repository: https://github.com/Teichlab/ORACLE.
The `src/pipeline/05_oracle/` scripts import it as `oracle`; obtain that package from its
repository (https://github.com/Teichlab/ORACLE) to run them. Trained weights remain in the
ORACLE release rather than this repository.
Code in this repository was organised and tidied with the help of Claude Code (Anthropic).

## Finding the code for a figure

Most panel scripts are named after their panel (`fig3a_…`, `ed6b_…`), and one script may
render several (`fig5cdefghijk_…`). A figure's `compute/` holds the analyses that only that
figure uses; anything more than one figure depends on lives under [`src/pipeline/`](src/pipeline).

## Layout

- [`src/pipeline/`](src/pipeline) — atlas construction, from raw data to the annotated atlas ([see below](#atlas-build--srcpipeline))
- [`src/`](src) — one folder per main figure ([`figure1_atlas_overview`](src/figure1_atlas_overview) … [`figure6_oracle`](src/figure6_oracle)), plus [`extended_data/`](src/extended_data) (ed1…ed11)
- [`src/_shared/`](src/_shared) — plotting and config helpers imported by more than one figure
- [`metadata/`](metadata) — dataset provenance and supplementary tables
- [`resources/`](resources) — small static gene lists read at run time (see [Resources](#resources))
- [`environments/`](environments) — conda / pip specs and the full software version table

### Atlas build — `src/pipeline/`

| Stage | What it does |
|---|---|
| [`00_preprocessing`](src/pipeline/00_preprocessing) | STARsolo alignment → CellBender ambient-RNA removal → scAutoQC (`sctk`), which scores doublets with Scrublet and applies cell- and cluster-wise QC thresholds |
| [`01_integration`](src/pipeline/01_integration) | raw merge, sample-metadata harmonisation across the 49 datasets, healthy/disease split, per-lineage split, scVI integration of the healthy reference |
| [`02_annotation`](src/pipeline/02_annotation) | `healthy/` — per-lineage annotation of the healthy reference; `joint/` — per-lineage annotation of the joint healthy + disease atlas. Residual doublets and low-quality clusters are identified here and labelled `LowQ`, then dropped. |
| [`03_disease_projection`](src/pipeline/03_disease_projection) | scArches query-mapping of disease cells onto the healthy reference (scvi-tools) |
| [`04_gwas`](src/pipeline/04_gwas) | MAGMA → gene sets → scDRS (single-cell risk scoring) across the oral traits, and gsMAP (spatial genetic mapping) for the DFSS trait on the salivary gland sections; combined in its `06_gwas_integration` step |
| [`05_oracle`](src/pipeline/05_oracle) | ORACLE training (continued pretraining and supervised heads on scGPT) and embedding benchmarks |
| [`06_spatial`](src/pipeline/06_spatial) | Visium HD: Cellpose nuclei → bin2cell → TACCO cell-type transfer → basement-membrane-centred coordinates → COMMOT ligand–receptor. Feeds Fig. 2, Fig. 3, Fig. 4 and ED Fig. 5 |

### Figures

| Folder | Figure | What it shows |
|---|---|---|
| [`figure1_atlas_overview`](src/figure1_atlas_overview) | Fig 1 | atlas composition across the anatomical ontology |
| [`figure2_healthy_reference`](src/figure2_healthy_reference) | Fig 2 | healthy reference; Merkel cNMF programme; Visium HD |
| [`figure3_fibroblast_spatial`](src/figure3_fibroblast_spatial) | Fig 3 | TNFRSF11B+ fibroblast / WNT niche; Visium HD (bin2cell / TACCO / COMMOT) |
| [`figure4_disease_remodelling`](src/figure4_disease_remodelling) | Fig 4 | disease projection, perivascular remodelling, Drug2Cell |
| [`figure5_gwas`](src/figure5_gwas) | Fig 5 | GWAS integration → salivary ductal antimicrobial programme |
| [`figure6_oracle`](src/figure6_oracle) | Fig 6 | ORACLE query mapping on peri-implantitis |
| [`extended_data/`](src/extended_data) (ed1…ed11) | ED Fig 1–11 | ontology, benchmarking, lineage UMAPs and supporting analyses |

### Resources

[`resources/`](resources) holds two small gene lists read at run time (located via `HOCA_PKG`)
during healthy and disease scVI integration:

- `regev_lab_cell_cycle_genes.txt` — Regev-lab S and G2/M cell-cycle genes, used for cell-cycle scoring.
- `KEGG_RIBOSOME.txt` — KEGG ribosomal-gene list, used to flag ribosomal genes.

## Running the code

Large AnnData objects, trained models and raw sequencing data are not in this
repository; the published datasets are referenced by accession (below). The scripts read
and write their intermediates under `HOCA_DATA`, and each stage assumes the objects the
earlier stages leave there, so they are meant to be read and run stage by stage rather
than as a single turnkey pipeline.

Scripts resolve data locations from environment variables:

| Variable | Default | Contents |
|---|---|---|
| `HOCA_DATA` | `data` | processed AnnData objects, models and analysis outputs |
| `HOCA_PKG` | `.` | this repository (used to locate `resources/`) |
| `HOCA_SOURCE` | `data/source_datasets` | per-study source AnnData as downloaded from the accessions |

```bash
export HOCA_DATA=/path/to/hoca_data
export HOCA_PKG=/path/to/this/repo
export HOCA_SOURCE=/path/to/source_datasets
```

## Data availability

- 49 constituent datasets (public and controlled-access), referenced by accession
  where available: `metadata/datasets_provenance.tsv` (accession type in its
  `accession_type` column).
- New peri-implantitis scRNA-seq: GSA-Human HRA006034.
- HOCA processed atlas: CELLxGENE Discover —
  https://cellxgene.cziscience.com/e/6ff258db-5c87-4d41-a043-b5b81f55e819.cxg/

## Software

| Step | Key tools |
|---|---|
| Preprocessing | STARsolo (STAR 2.7.10a), CellBender 0.3.2, scAutoQC (sctk 0.2.4), Scrublet 0.2.3 |
| Integration & annotation | scvi-tools 1.4.2 (scVI/scANVI, scArches query-mapping), Scanpy 1.11.5, anndata 0.12.14, CellTypist 1.7.1, cNMF 1.7.1 |
| Benchmarking | scib-metrics, Harmony, Scanorama, BBKNN, LIGER, SCALEX, Seurat |
| Spatial | bin2cell, Cellpose, TACCO, COMMOT |
| Disease & genetics | miloR, limma/edgeR, Drug2Cell, MAGMA, scDRS, gsMAP |
| Reference mapping | ORACLE (adapts scGPT 0.2.4) |

Exact versions and environment specs: [`environments/`](environments).

## Licence

Released under the Apache-2.0 licence (`LICENSE`), matching
github.com/Teichlab/ORACLE.
