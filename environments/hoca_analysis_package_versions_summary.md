# HOCA software versions

Several packages were used in more than one environment. Where the version differs
between environments, the version matching the analysis is given.

| Tool / package | Version | Used for |
|---|---:|---|
| STAR (STARsolo) | 2.7.10a | alignment, cell-barcode + UMI calling, gene quantification |
| CellBender | 0.3.2 | ambient-RNA removal (`remove-background`) |
| sctk (scAutoQC) | 0.2.4 | automated per-cell QC |
| Scrublet | 0.2.3 | doublet detection |
| Scanpy | 1.11.5 | main single-cell analysis and plotting |
| Scanpy | 1.9.3 | scDRS scoring environment |
| anndata | 0.12.14 | main single-cell analysis |
| anndata | 0.8.0 | scDRS scoring environment |
| anndata | 0.11.4 | scGPT / ORACLE environment |
| scvi-tools | 1.4.2 | scVI / scANVI integration; scArches query-mapping |
| scvi-tools | 0.20.3 | dependency of the scGPT / ORACLE environment |
| scib-metrics | 0.5.9 | integration benchmarking |
| harmonypy | 2.0.0 | integration benchmarking (Harmony) |
| BBKNN | 1.6.0 | integration benchmarking |
| Scanorama | 1.7.4 | integration benchmarking |
| rliger | 2.2.1 | integration benchmarking (LIGER) |
| SCALEX | 1.0.4 | integration benchmarking |
| Seurat | 5.5.0 | R-based integration comparison and cross-species analysis |
| SeuratObject | 5.4.0 | R-based Seurat workflows |
| CellTypist | 1.7.1 | cell-type label transfer |
| cNMF | 1.7.1 | gene-expression programme discovery |
| Cellpose | 3.1.1.3 | nuclei segmentation for Visium HD (bin2cell) |
| bin2cell | 0.3.4 | Visium HD bin-to-cell reconstruction |
| TACCO | 0.5.0 | spatial cell-type transfer |
| COMMOT | 0.0.3 | spatial cell-cell communication |
| miloR | 2.6.0 | differential abundance testing |
| limma | 3.66.0 | differential expression (Bioconductor) |
| Drug2Cell | 0.1.2 | drug-target enrichment across cell states |
| MAGMA | 1.10 | GWAS gene-level association |
| scDRS | 1.0.2 | GWAS disease-relevance scoring of single cells |
| gsMAP | 1.73.7 | spatially resolved genetic mapping |
| scGPT | 0.2.4 | base model that ORACLE is adapted from |

## Notes

- scArches query-mapping is used through its scvi-tools implementation
  (`scvi.model.SCVI.prepare_query_anndata` and `scvi.model.SCVI.load_query_data`),
  so the relevant version is scvi-tools 1.4.2. See
  `src/pipeline/03_disease_projection/run_disease_to_reference_projection.py`.
- Scanpy and anndata differ between the main environment (Scanpy 1.11.5 / anndata 0.12.14)
  and the scDRS environment (Scanpy 1.9.3 / anndata 0.8.0).

Environment specs are in this directory; the same table is available as
`hoca_analysis_package_versions.tsv`.
