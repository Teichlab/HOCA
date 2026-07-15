HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")

suppressPackageStartupMessages({
  library(Matrix)
  library(Seurat)
})

set.seed(20260521)

bench_dir <- file.path(HOCA_DATA, "scGPT/reports/pi_embedding_method_benchmark")
input_dir <- file.path(bench_dir, "seurat_input")
out_dir <- file.path(bench_dir, "embeddings")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

counts <- readMM(file.path(input_dir, "counts_hvg3000_genes_by_cells.mtx"))
genes <- read.delim(file.path(input_dir, "genes.tsv"), stringsAsFactors = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), stringsAsFactors = FALSE)
meta <- read.csv(file.path(input_dir, "metadata.csv"), stringsAsFactors = FALSE, check.names = FALSE)

gene_names <- make.unique(as.character(genes$gene))
cell_names <- as.character(cells$obs_name)
rownames(counts) <- gene_names
colnames(counts) <- cell_names
rownames(meta) <- as.character(meta$obs_name)
meta <- meta[cell_names, , drop = FALSE]

obj <- CreateSeuratObject(counts = counts, meta.data = meta, project = "PI")
objs <- SplitObject(obj, split.by = "sample_id")
rm(obj, counts)
gc()

objs <- lapply(objs, function(x) {
  x <- NormalizeData(x, normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
  x <- FindVariableFeatures(x, selection.method = "vst", nfeatures = min(3000, nrow(x)), verbose = FALSE)
  x
})

features <- SelectIntegrationFeatures(object.list = objs, nfeatures = min(3000, length(gene_names)))
objs <- lapply(objs, function(x) {
  x <- ScaleData(x, features = features, verbose = FALSE)
  x <- RunPCA(x, features = features, npcs = 50, verbose = FALSE)
  x
})

anchors <- FindIntegrationAnchors(
  object.list = objs,
  anchor.features = features,
  reduction = "rpca",
  dims = 1:50,
  verbose = TRUE
)
integrated <- IntegrateData(anchorset = anchors, dims = 1:50, verbose = TRUE)
DefaultAssay(integrated) <- "integrated"
integrated <- ScaleData(integrated, verbose = FALSE)
integrated <- RunPCA(integrated, npcs = 50, verbose = FALSE)

emb <- Embeddings(integrated, reduction = "pca")
emb <- emb[cell_names, seq_len(min(50, ncol(emb))), drop = FALSE]
write.table(
  data.frame(obs_name = rownames(emb), emb, check.names = FALSE),
  file = file.path(out_dir, "Seurat_RPCA_embedding.tsv"),
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)
saveRDS(
  list(features = features, dims = 1:50, n_cells = length(cell_names), n_genes = length(gene_names)),
  file = file.path(out_dir, "Seurat_RPCA_metadata.rds")
)
cat(file.path(out_dir, "Seurat_RPCA_embedding.tsv"), "\n")
