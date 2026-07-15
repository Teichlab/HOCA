#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
  library(rhdf5)
})

root <- file.path(HOCA_DATA, "Disease_abundance_analysis/Fig2_style_multidisease_overview")
out_root <- file.path(HOCA_DATA, "disease_abundance")
res <- file.path(root, "results")
out_res <- file.path(out_root, "results")

meta_file <- file.path(res, "HOCA_Fig2A_pseudobulk_metadata_level3.tsv")
counts_h5 <- file.path(res, "HOCA_Fig2A_pseudobulk_counts_level3.h5")
gene_file <- file.path(res, "HOCA_Fig2A_genes_level3.txt")
sample_map_file <- file.path(res, "HOCA_Fig2A_merged_DEG_sample_map.tsv")
design_file <- file.path(res, "HOCA_Fig2A_merged_DEG_contrast_design.tsv")

out_file <- file.path(out_res, "CD8T_selected_mechanistic_genes_limma_all_contrasts.tsv")

selected_genes <- c(
  "GZMB", "PRF1", "GNLY", "IFNG", "NKG7", "CTSW",
  "OASL", "OAS1", "MX1", "STAT1", "IRF7", "ISG15", "IFIT1", "IFIT3",
  "ENTPD1", "HAVCR2", "PDCD1", "LAG3", "TIGIT", "TOX", "CTLA4",
  "CD69", "ZNF683", "ITGAE", "CXCR6", "ITGA1", "CD101", "CRTAM",
  "CCR7", "CXCR3", "CCR5", "CXCR4", "CXCR5", "CCR6",
  "MKI67", "TOP2A", "PCLAF", "RRM2", "TYMS", "DHFR",
  "SELL", "TCF7", "IL7R", "LEF1", "BACH2", "KLF2", "FOXO1",
  "CD3D", "CD3G", "CD247", "LCK", "LAT", "THEMIS", "CD28", "ICOS", "CD226", "TNFRSF9", "PPP3CA"
)

min_cells_per_sample_celltype <- 20
min_samples_per_group <- 2
strict_sample_n <- 3

meta <- read.delim(meta_file, stringsAsFactors = FALSE, check.names = FALSE)
sample_map <- read.delim(sample_map_file, stringsAsFactors = FALSE, check.names = FALSE)
design_df <- read.delim(design_file, stringsAsFactors = FALSE, check.names = FALSE)
genes <- readLines(gene_file)

meta$sample_batch <- as.character(meta$sample_batch)
meta$celltype_level3 <- as.character(meta$celltype_level3)
meta$dataset_name <- as.character(meta$dataset_name)
meta$group_id <- as.integer(meta$group_id)

choose_design <- function(samples) {
  samples$condition <- factor(samples$condition, levels = c("Healthy", "Disease"))
  list(
    design = model.matrix(~ condition, data = samples),
    coef = "conditionDisease",
    model_type = "limma_voom_tissue_matched_unadjusted"
  )
}

message("Loading pseudobulk count matrix into memory...")
all_counts <- h5read(counts_h5, "counts")
if (is.vector(all_counts)) all_counts <- matrix(all_counts, nrow = length(genes))

rows <- list()
ct <- "CD8 T"

for (ci in seq_len(nrow(design_df))) {
  c <- design_df[ci, , drop = FALSE]
  include <- as.character(c$include_analysis[1])
  if (!(include %in% c("True", "true", "TRUE", "1")) && !isTRUE(c$include_analysis[1])) next
  contrast <- as.character(c$contrast_disease_label[1])
  display <- as.character(c$display_label[1])
  panel <- as.character(c$panel[1])
  ref <- as.character(c$matched_ref_group[1])

  disease_samples <- unique(as.character(sample_map$sample_batch[
    sample_map$analysis_group_type == "Disease" & sample_map$analysis_label == contrast
  ]))
  healthy_samples <- unique(as.character(sample_map$sample_batch[
    sample_map$analysis_group_type == "Healthy" & sample_map$analysis_label == ref
  ]))
  disease_samples <- disease_samples[disease_samples %in% meta$sample_batch]
  healthy_samples <- healthy_samples[healthy_samples %in% meta$sample_batch]

  d_idx <- which(meta$sample_batch %in% disease_samples &
                   meta$celltype_level3 == ct &
                   meta$n_cells >= min_cells_per_sample_celltype)
  h_idx <- which(meta$sample_batch %in% healthy_samples &
                   meta$celltype_level3 == ct &
                   meta$n_cells >= min_cells_per_sample_celltype)
  n_d <- length(d_idx)
  n_h <- length(h_idx)

  base <- data.frame(
    contrast_disease_label = contrast,
    display_label = display,
    panel = panel,
    matched_ref_group = ref,
    celltype = ct,
    n_disease_pseudobulk = n_d,
    n_healthy_pseudobulk = n_h,
    n_disease_cells_in_test = if (n_d > 0) sum(meta$n_cells[d_idx]) else 0,
    n_healthy_cells_in_test = if (n_h > 0) sum(meta$n_cells[h_idx]) else 0,
    deg_sample_tier = if (n_d < strict_sample_n || n_h < strict_sample_n) "exploratory_n_lt3" else "main_n_ge3",
    model_type = "not_tested",
    status = "not_tested",
    stringsAsFactors = FALSE
  )

  if (n_d < min_samples_per_group || n_h < min_samples_per_group) {
    for (g in selected_genes) {
      rows[[length(rows) + 1]] <- cbind(base, gene = g, logFC = NA_real_, AveExpr = NA_real_, t = NA_real_, P.Value = NA_real_, FDR = NA_real_, B = NA_real_, gene_status = "not_tested_insufficient_pseudobulk")
    }
    next
  }

  row_ids <- c(d_idx, h_idx)
  h5_rows <- meta$group_id[row_ids] + 1L
  mat <- all_counts[, h5_rows, drop = FALSE]
  counts <- round(mat)
  colnames(counts) <- meta$sample_batch[row_ids]
  rownames(counts) <- genes
  samples <- data.frame(
    sample_batch = meta$sample_batch[row_ids],
    condition = c(rep("Disease", n_d), rep("Healthy", n_h)),
    dataset_name = meta$dataset_name[row_ids],
    stringsAsFactors = FALSE
  )

  keep_library <- colSums(counts) > 0
  counts <- counts[, keep_library, drop = FALSE]
  samples <- samples[keep_library, , drop = FALSE]
  if (length(unique(samples$condition)) < 2 ||
      sum(samples$condition == "Disease") < min_samples_per_group ||
      sum(samples$condition == "Healthy") < min_samples_per_group) {
    for (g in selected_genes) {
      rows[[length(rows) + 1]] <- cbind(base, gene = g, logFC = NA_real_, AveExpr = NA_real_, t = NA_real_, P.Value = NA_real_, FDR = NA_real_, B = NA_real_, gene_status = "not_tested_zero_library")
    }
    next
  }

  design_info <- choose_design(samples)
  design_mat <- design_info$design
  coef_name <- design_info$coef
  model_type <- design_info$model_type
  y <- DGEList(counts = counts, samples = samples)
  keep_gene <- filterByExpr(y, design = design_mat)
  if (sum(keep_gene) < 10) {
    base$model_type <- model_type
    for (g in selected_genes) {
      rows[[length(rows) + 1]] <- cbind(base, gene = g, logFC = NA_real_, AveExpr = NA_real_, t = NA_real_, P.Value = NA_real_, FDR = NA_real_, B = NA_real_, gene_status = "not_tested_no_expressed_genes")
    }
    next
  }
  y <- y[keep_gene, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y)

  fit_ok <- TRUE
  err_msg <- NA_character_
  tt <- NULL
  tryCatch({
    v <- voom(y, design_mat, plot = FALSE)
    fit <- lmFit(v, design_mat)
    fit <- eBayes(fit, robust = TRUE)
    tt <- topTable(fit, coef = coef_name, number = Inf, sort.by = "none")
  }, error = function(e) {
    fit_ok <<- FALSE
    err_msg <<- conditionMessage(e)
  })

  if (!fit_ok || is.null(tt)) {
    base$model_type <- model_type
    for (g in selected_genes) {
      rows[[length(rows) + 1]] <- cbind(base, gene = g, logFC = NA_real_, AveExpr = NA_real_, t = NA_real_, P.Value = NA_real_, FDR = NA_real_, B = NA_real_, gene_status = paste0("model_error:", err_msg))
    }
    next
  }

  tt$gene <- rownames(tt)
  tt <- tt[, c("gene", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val", "B")]
  colnames(tt)[colnames(tt) == "adj.P.Val"] <- "FDR"
  base$model_type <- model_type
  base$status <- "tested"

  for (g in selected_genes) {
    if (g %in% tt$gene) {
      hit <- tt[tt$gene == g, , drop = FALSE][1, ]
      rows[[length(rows) + 1]] <- cbind(
        base,
        gene = g,
        logFC = hit$logFC,
        AveExpr = hit$AveExpr,
        t = hit$t,
        P.Value = hit$P.Value,
        FDR = hit$FDR,
        B = hit$B,
        gene_status = "tested"
      )
    } else {
      rows[[length(rows) + 1]] <- cbind(
        base,
        gene = g,
        logFC = NA_real_,
        AveExpr = NA_real_,
        t = NA_real_,
        P.Value = NA_real_,
        FDR = NA_real_,
        B = NA_real_,
        gene_status = "not_expressed_or_filtered"
      )
    }
  }
}

out <- do.call(rbind, rows)
write.table(out, out_file, sep = "\t", quote = FALSE, row.names = FALSE)
message("Wrote: ", out_file)
