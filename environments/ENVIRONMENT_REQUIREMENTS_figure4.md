# Environment requirements

These scripts were run in a scientific Python/R environment on a compute cluster.
To reproduce the figures, use an equivalent environment, or install the following
core packages.

## Python

- Python 3.10 or newer
- numpy
- pandas
- scipy
- matplotlib
- seaborn
- anndata
- h5py
- scanpy, for scripts that read or manipulate full h5ad objects
- networkx, for the OSF nintedanib network plot
- adjustText, for some UMAP and label-layout scripts
- pillow

## R

- R 4.x
- limma
- edgeR
- ggplot2
- dplyr
- readr
- tidyr
- tibble

## Notes

The scripts read and write their intermediates under `HOCA_DATA`; the large h5ad
objects, trained models and raw data are not bundled here (see the top-level
`README.md` for the data layout and accessions).
