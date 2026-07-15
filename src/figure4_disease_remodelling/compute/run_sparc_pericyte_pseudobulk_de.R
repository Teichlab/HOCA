#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(data.table)
  library(edgeR)
  library(limma)
  library(ggplot2)
  library(scales)
  library(grid)
})

base_dir <- file.path(HOCA_DATA, "disease_abundance")
sparc_dir <- base_dir
res_dir <- file.path(sparc_dir, "results")
fig_dir <- file.path(sparc_dir, "figures")
dir.create(res_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

count_file <- file.path(res_dir, "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.counts.tsv.gz")
meta_file <- file.path(res_dir, "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.metadata.tsv")
sparc_effect_file <- file.path(res_dir, "SPARC_pericyte_all_disease_tissue_matched_abundance_effects.tsv")

min_replicates_disease <- 2L
min_replicates_normal <- 3L
min_cells_disease <- 50L
min_cells_control <- 50L
mean_cpm_threshold <- 0.05
trend_logfc <- 0.10
trend_p <- 0.05
strong_logfc <- 0.25
strong_fdr <- 0.10
strict_fdr <- 0.05
top_n_total <- 26L
top_n_per_direction <- 16L

disease_display_dt <- fread(sparc_effect_file)
disease_short <- setNames(disease_display_dt$display_label, disease_display_dt$contrast_disease_label)
short_disease <- function(x) {
  x <- as.character(x)
  out <- unname(disease_short[x])
  out[is.na(out)] <- x[is.na(out)]
  out
}

tab20_like <- c(
  "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2",
  "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC", "#86BCB6",
  "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
  "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
  "#A0CBE8", "#FFBE7D", "#8CD17D", "#F1CE63", "#D37295"
)
disease_levels_all <- unique(disease_display_dt$display_label)
disease_pal <- setNames(rep(tab20_like, length.out = length(disease_levels_all)), disease_levels_all)

curated_genes <- rbindlist(list(
  data.table(
    gene = c("SPARC", "SERPINF1", "COL18A1", "COL4A2", "DCN", "STAT1", "SERPINE1", "APOE", "ANGPT2"),
    category = "negative vascular regulation"
  ),
  data.table(
    gene = c("COL4A1", "NID1", "NID2", "LAMC1", "PXDN", "LOXL2", "BMP1", "COL1A1", "COL1A2", "COL3A1", "LUM", "POSTN"),
    category = "basement membrane / ECM remodeling"
  ),
  data.table(
    gene = c("ECM1", "TNFAIP3", "MYDGF", "GRN", "ETS1", "CALR", "FSTL1", "CDH13", "TNC", "THY1", "MCAM", "PDGFRB", "RGS5"),
    category = "vascular remodeling / pericyte identity"
  )
), use.names = TRUE)
curated_genes <- unique(curated_genes, by = "gene")
curated_genes[, curated_rank := seq_len(.N)]
force_genes <- c("SPARC", "SERPINF1", "COL18A1", "COL4A2", "DCN", "STAT1", "SERPINE1", "APOE", "ANGPT2")


clean_factor <- function(x) {
  x <- as.character(x)
  x[is.na(x) | x == "" | x == "None" | x == "nan"] <- "unknown"
  factor(x)
}

make_formula_info <- function(meta) {
  meta <- copy(meta)
  meta[, disease_status := factor(ifelse(analysis_group_type_custom == "Disease", "Disease", "Normal"), levels = c("Normal", "Disease"))]
  meta[, sex_model := clean_factor(sample_sex)]
  meta[, tissue_model := clean_factor(tissue)]
  meta[, dataset_model := clean_factor(dataset_name)]
  meta[, platform_model := clean_factor(sequencing_platform)]
  rownames(meta) <- meta$pseudobulk_id

  covars <- character(0)
  for (cv in c("sex_model", "tissue_model", "platform_model", "dataset_model")) {
    if (nlevels(droplevels(meta[[cv]])) < 2) next
    if (nlevels(droplevels(meta[[cv]])) > max(2, floor((nrow(meta) - 5) / 2))) next
    trial <- c(covars, cv)
    form <- as.formula(paste("~ disease_status", paste(trial, collapse = " + "), sep = ifelse(length(trial) > 0, " + ", "")))
    mm <- tryCatch(model.matrix(form, data = meta), error = function(e) NULL)
    if (is.null(mm)) next
    if (!"disease_statusDisease" %in% colnames(mm)) next
    if (qr(mm)$rank == ncol(mm) && (nrow(mm) - qr(mm)$rank) >= 3) {
      covars <- trial
      meta[[cv]] <- droplevels(meta[[cv]])
    }
  }
  form <- as.formula(paste("~ disease_status", paste(covars, collapse = " + "), sep = ifelse(length(covars) > 0, " + ", "")))
  list(meta = meta, formula = form, covariates = covars)
}

qc_row <- function(contrast_name, ref_group, disease_meta, normal_meta, status, n_tested = 0L, n_up = 0L, n_down = 0L, covars = "", formula = "") {
  data.table(
    contrast_disease_label = contrast_name,
    disease_short = short_disease(contrast_name),
    matched_ref_group = ref_group,
    n_replicates_disease = uniqueN(disease_meta$replicate_id),
    n_replicates_normal = uniqueN(normal_meta$replicate_id),
    n_cells_disease = sum(disease_meta$n_cells),
    n_cells_normal = sum(normal_meta$n_cells),
    disease_tissues = paste(sort(unique(disease_meta$tissue)), collapse = ";"),
    normal_tissues = paste(sort(unique(normal_meta$tissue)), collapse = ";"),
    status = status,
    n_tested_genes = n_tested,
    n_up_trending = n_up,
    n_down_trending = n_down,
    n_trending = n_up + n_down,
    design_covariates = covars,
    formula = formula
  )
}

run_contrast <- function(counts, meta, contrast_name) {
  disease_meta <- meta[analysis_group_type_custom == "Disease" & analysis_label_custom == contrast_name]
  if (nrow(disease_meta) == 0) {
    return(list(de = NULL, qc = qc_row(contrast_name, NA_character_, disease_meta, meta[0], "skipped_no_disease_pseudobulk")))
  }
  ref_group <- unique(disease_meta$analysis_ref_group_custom)
  ref_group <- ref_group[!is.na(ref_group) & nzchar(ref_group)][1]
  normal_label <- ref_group
  normal_meta <- meta[analysis_group_type_custom == "Healthy" & analysis_label_custom == normal_label & analysis_ref_group_custom == ref_group]
  if (
    uniqueN(disease_meta$replicate_id) < min_replicates_disease ||
    uniqueN(normal_meta$replicate_id) < min_replicates_normal ||
    sum(disease_meta$n_cells) < min_cells_disease ||
    sum(normal_meta$n_cells) < min_cells_control
  ) {
    return(list(de = NULL, qc = qc_row(contrast_name, ref_group, disease_meta, normal_meta, "skipped_low_replicates_or_cells")))
  }
  sub_meta <- rbindlist(list(disease_meta, normal_meta), fill = TRUE)
  sub_counts <- counts[, sub_meta$pseudobulk_id, drop = FALSE]
  finfo <- make_formula_info(sub_meta)
  sub_meta <- finfo$meta
  sub_counts <- sub_counts[, sub_meta$pseudobulk_id, drop = FALSE]
  form <- finfo$formula
  design <- model.matrix(form, data = sub_meta)
  y <- DGEList(sub_counts)
  y <- calcNormFactors(y)
  keep <- filterByExpr(y, design = design) & rowMeans(cpm(y, log = FALSE)) > mean_cpm_threshold
  if (sum(keep) < 100) {
    return(list(de = NULL, qc = qc_row(contrast_name, ref_group, disease_meta, normal_meta, "skipped_too_few_expressed_genes", n_tested = sum(keep), covars = paste(finfo$covariates, collapse = "+"), formula = deparse(form))))
  }
  y <- y[keep, , keep.lib.sizes = FALSE]
  v <- voom(y, design, plot = FALSE)
  fit <- lmFit(v, design)
  fit <- eBayes(fit)
  if (!"disease_statusDisease" %in% colnames(fit$coefficients)) {
    return(list(de = NULL, qc = qc_row(contrast_name, ref_group, disease_meta, normal_meta, "skipped_missing_disease_coef", n_tested = sum(keep), covars = paste(finfo$covariates, collapse = "+"), formula = deparse(form))))
  }
  tab <- as.data.table(topTable(fit, coef = "disease_statusDisease", number = Inf, sort.by = "none"), keep.rownames = "gene")
  setnames(tab, "adj.P.Val", "FDR")
  tab[, mean_expression := rowMeans(cpm(y, log = FALSE))]
  tab[, `:=`(
    contrast_disease_label = contrast_name,
    disease_short = short_disease(contrast_name),
    matched_ref_group = ref_group,
    n_replicates_disease = uniqueN(disease_meta$replicate_id),
    n_replicates_normal = uniqueN(normal_meta$replicate_id),
    n_cells_disease = sum(disease_meta$n_cells),
    n_cells_normal = sum(normal_meta$n_cells),
    design_covariates = paste(finfo$covariates, collapse = "+"),
    formula = deparse(form),
    test = "edgeR_limma_voom_eBayes_SPARC_state_vs_matched_healthy_Pericyte_parent"
  )]
  setcolorder(tab, c("contrast_disease_label", "disease_short", "matched_ref_group", "gene", "logFC", "AveExpr", "t", "P.Value", "FDR", "B", "mean_expression", "n_replicates_disease", "n_replicates_normal", "n_cells_disease", "n_cells_normal", "design_covariates", "formula", "test"))
  qc <- qc_row(
    contrast_name, ref_group, disease_meta, normal_meta, "tested",
    n_tested = nrow(tab),
    n_up = sum(tab$logFC > trend_logfc & tab$P.Value < trend_p),
    n_down = sum(tab$logFC < -trend_logfc & tab$P.Value < trend_p),
    covars = paste(finfo$covariates, collapse = "+"),
    formula = deparse(form)
  )
  list(de = tab, qc = qc)
}

score_genes <- function(de) {
  x <- merge(copy(de), curated_genes, by = "gene", all.x = FALSE)
  x[, `:=`(
    trend_up = logFC > trend_logfc & P.Value < trend_p,
    trend_down = logFC < -trend_logfc & P.Value < trend_p,
    sign_up = logFC > 0.02,
    sign_down = logFC < -0.02
  )]
  metrics <- x[, .(
    n_diseases = uniqueN(contrast_disease_label),
    n_tested = .N,
    median_logFC = median(logFC, na.rm = TRUE),
    mean_logFC = mean(logFC, na.rm = TRUE),
    q25_logFC = quantile(logFC, 0.25, na.rm = TRUE),
    q75_logFC = quantile(logFC, 0.75, na.rm = TRUE),
    max_abs_logFC = max(abs(logFC), na.rm = TRUE),
    n_positive = sum(sign_up, na.rm = TRUE),
    n_negative = sum(sign_down, na.rm = TRUE),
    n_up_trend = sum(trend_up, na.rm = TRUE),
    n_down_trend = sum(trend_down, na.rm = TRUE),
    min_p = min(P.Value, na.rm = TRUE),
    min_fdr = min(FDR, na.rm = TRUE),
    mean_expression = mean(mean_expression, na.rm = TRUE),
    category = category[1],
    curated_rank = curated_rank[1]
  ), by = gene]
  metrics[, `:=`(
    source = fifelse(gene %in% force_genes, "negative_vascular_anchor", "curated_functional"),
    dominant_direction = fifelse(n_up_trend >= n_down_trend, "up", "down"),
    same_trend_n = pmax(n_up_trend, n_down_trend),
    opposite_trend_n = pmin(n_up_trend, n_down_trend),
    same_sign_fraction = pmax(n_positive, n_negative) / pmax(n_tested, 1),
    abs_median_logFC = abs(median_logFC)
  )]
  metrics[, significant := same_trend_n >= 1]
  metrics
}

select_genes <- function(metrics) {
  sel <- metrics[significant == TRUE]
  sel[, source_rank := fifelse(source == "negative_vascular_anchor", 1L, 2L)]
  up <- sel[dominant_direction == "up"][order(source_rank, curated_rank, -abs_median_logFC)][seq_len(min(.N, top_n_per_direction))]
  down <- sel[dominant_direction == "down"][order(source_rank, curated_rank, -abs_median_logFC)][seq_len(min(.N, top_n_per_direction))]
  out <- rbindlist(list(up, down), fill = TRUE)
  out <- out[order(source_rank, dominant_direction, curated_rank, -abs_median_logFC)]
  out <- out[seq_len(min(.N, top_n_total))]
  out[, gene_order := seq_len(.N)]
  out
}

read_abundance_order <- function(tested_contrasts) {
  eff <- fread(sparc_effect_file)
  eff <- eff[contrast_disease_label %in% tested_contrasts]
  eff[, disease_short := short_disease(contrast_disease_label)]
  eff[order(-delta_pp), disease_short]
}

plot_bar_dot <- function(de, selected) {
  dt <- de[gene %in% selected$gene]
  dt <- merge(
    dt,
    selected[, .(gene, dominant_direction, median_logFC, q25_logFC, q75_logFC, source, category, gene_order)],
    by = "gene"
  )
  dt[, sig_class := fifelse(FDR < strict_fdr, "FDR < 0.05", fifelse(P.Value < trend_p, "P < 0.05", "ns"))]
  selected[, direction_facet := factor(dominant_direction, levels = c("up", "down"), labels = c("Up", "Down"))]
  selected[, gene_display_key := paste(dominant_direction, gene, sep = "___")]
  # Keep Up/Down sections compact and avoid empty sections.
  selected <- selected[order(factor(dominant_direction, levels = c("up", "down")), curated_rank, -abs_median_logFC)]
  selected[, gene_display := factor(gene_display_key, levels = rev(gene_display_key))]
  dt <- merge(dt, selected[, .(gene, gene_display, direction_facet)], by = "gene")

  disease_levels <- read_abundance_order(unique(dt$contrast_disease_label))
  disease_levels <- unique(c(disease_levels, setdiff(unique(dt$disease_short), disease_levels)))
  dt[, disease_short := factor(disease_short, levels = disease_levels)]

  seg <- unique(dt[, .(gene, gene_display, direction_facet, dominant_direction, median_logFC, q25_logFC, q75_logFC, source)])
  bg <- unique(seg[source %in% c("negative_vascular_anchor", "curated_functional"), .(gene_display, direction_facet, source)])
  x_rng <- range(c(dt$logFC, seg$median_logFC, seg$q25_logFC, seg$q75_logFC), finite = TRUE)
  x_span <- diff(x_rng)
  if (!is.finite(x_span) || x_span <= 0) x_span <- 1
  x_limits <- x_rng + c(-0.08, 0.08) * x_span
  bg[, `:=`(x_mid = mean(x_limits), x_width = diff(x_limits))]

  p <- ggplot(dt, aes(x = logFC, y = gene_display)) +
    geom_tile(
      data = bg[source == "negative_vascular_anchor"],
      aes(x = x_mid, y = gene_display, width = x_width, height = 0.92),
      inherit.aes = FALSE,
      fill = alpha("#B13F3F", 0.09),
      color = NA
    ) +
    geom_tile(
      data = bg[source == "curated_functional"],
      aes(x = x_mid, y = gene_display, width = x_width, height = 0.92),
      inherit.aes = FALSE,
      fill = alpha("#C49A00", 0.055),
      color = NA
    ) +
    geom_vline(xintercept = 0, color = "#777777", linewidth = 0.30) +
    geom_segment(
      data = seg,
      aes(x = 0, xend = median_logFC, y = gene_display, yend = gene_display),
      inherit.aes = FALSE,
      color = "#555555",
      linewidth = 1.18,
      alpha = 0.60
    ) +
    geom_segment(
      data = seg,
      aes(x = q25_logFC, xend = q75_logFC, y = gene_display, yend = gene_display),
      inherit.aes = FALSE,
      color = "black",
      linewidth = 0.45,
      alpha = 0.80
    ) +
    geom_point(aes(fill = disease_short, color = sig_class, size = sig_class), shape = 21, stroke = 0.50, alpha = 0.94) +
    scale_fill_manual(values = disease_pal[disease_levels], name = "Disease", drop = FALSE) +
    scale_color_manual(values = c("FDR < 0.05" = "black", "P < 0.05" = "#666666", "ns" = "#D0D0D0"), name = "Significance") +
    scale_size_manual(values = c("FDR < 0.05" = 2.55, "P < 0.05" = 2.15, "ns" = 1.62), name = "Significance") +
    scale_y_discrete(labels = function(x) sub("^.*___", "", x), drop = TRUE) +
    facet_grid(direction_facet ~ ., scales = "free_y", space = "free_y", switch = "y") +
    coord_cartesian(xlim = x_limits, clip = "off") +
    theme_classic(base_size = 8.5) +
    labs(
      title = "SPARC+ pericyte: disease-associated response genes",
      subtitle = "Disease SPARC+ pericytes vs matched healthy Pericyte parent",
      x = "log2FC disease SPARC+ pericyte vs matched healthy Pericyte",
      y = NULL
    ) +
    theme(
      plot.title = element_text(face = "bold", size = 10.8, color = "#B13F3F"),
      plot.subtitle = element_text(size = 7.4),
      strip.background = element_blank(),
      strip.placement = "outside",
      strip.text.y.left = element_text(angle = 0, size = 7.6, face = "bold"),
      panel.spacing.y = unit(0.06, "lines"),
      axis.text.y = element_text(size = 7.5),
      axis.text.x = element_text(size = 7.4),
      axis.title.x = element_text(size = 8.4),
      legend.position = "right",
      legend.text = element_text(size = 7.0),
      legend.title = element_text(size = 7.5),
      legend.key.height = unit(0.28, "cm"),
      legend.key.width = unit(0.28, "cm"),
      plot.margin = margin(5, 5, 5, 5)
    )

  h <- max(4.6, 0.22 * nrow(selected) + 1.65)
  out_prefix <- "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_consistent_DEG_bar_dot"
  ggsave(file.path(fig_dir, paste0(out_prefix, ".pdf")), p, width = 7.8, height = h, useDingbats = FALSE)
  ggsave(file.path(fig_dir, paste0(out_prefix, ".png")), p, width = 7.8, height = h, dpi = 360)

  p_pub <- p +
    labs(
      title = "SPARC+ pericyte response genes",
      subtitle = "vs matched healthy Pericyte parent"
    ) +
    theme(
      plot.title = element_text(face = "bold", size = 9.5, color = "#B13F3F"),
      plot.subtitle = element_text(size = 6.7),
      axis.text.y = element_text(size = 6.9),
      legend.text = element_text(size = 6.3),
      legend.title = element_text(size = 6.7),
      legend.key.height = unit(0.22, "cm")
    )
  ggsave(file.path(fig_dir, paste0(out_prefix, "_compact.pdf")), p_pub, width = 6.0, height = max(4.4, min(7.4, h)), useDingbats = FALSE)
  ggsave(file.path(fig_dir, paste0(out_prefix, "_compact.png")), p_pub, width = 6.0, height = max(4.4, min(7.4, h)), dpi = 360)
}

main <- function() {
  counts_dt <- fread(cmd = paste("gzip -dc", shQuote(count_file)))
  genes <- counts_dt[[1]]
  counts <- as.matrix(counts_dt[, -1, with = FALSE])
  storage.mode(counts) <- "numeric"
  rownames(counts) <- genes
  meta <- fread(meta_file)
  meta <- meta[match(colnames(counts), pseudobulk_id)]
  if (!all(meta$pseudobulk_id == colnames(counts))) stop("Counts/metadata mismatch")

  contrasts <- sort(unique(meta[analysis_group_type_custom == "Disease", analysis_label_custom]))
  results <- lapply(contrasts, function(ct) run_contrast(counts, meta, ct))
  de <- rbindlist(lapply(results, `[[`, "de"), fill = TRUE)
  qc <- rbindlist(lapply(results, `[[`, "qc"), fill = TRUE)
  fwrite(qc, file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_DE_qc.tsv"), sep = "\t")
  if (nrow(de) == 0) stop("No contrasts passed DE filters")
  fwrite(de, file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_DE_results.tsv"), sep = "\t")

  metrics <- score_genes(de)
  selected <- select_genes(metrics)
  fwrite(metrics, file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_consistent_gene_metrics.tsv"), sep = "\t")
  fwrite(selected, file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_selected_consistent_genes.tsv"), sep = "\t")
  fwrite(de[gene %in% selected$gene], file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_bar_dot_plot_data.tsv"), sep = "\t")
  plot_bar_dot(de, selected)

  writeLines(c(
    "# SPARC+ Pericyte Consistent DEG Bar-Dot Panel",
    "",
    "Comparison: disease SPARC+ pericyte pseudobulk vs matched healthy pericyte pseudobulk.",
    "",
    "DE engine: edgeR normalization + limma-voom + empirical Bayes.",
    paste0("Trend rule: |logFC| > ", trend_logfc, " and nominal P < ", trend_p, "."),
    paste0("Strong rule: |logFC| > ", strong_logfc, " and FDR < ", strong_fdr, "."),
    "Gene display shows the curated vascular/ECM gene panel that is significant in the disease contrasts, negative vascular regulation anchors first.",
    "",
    "## DE QC",
    capture.output(print(qc)),
    "",
    "## Selected Genes",
    capture.output(print(selected[, .(gene, dominant_direction, source, median_logFC, same_trend_n, opposite_trend_n, same_sign_fraction, min_p, min_fdr, category)]))
  ), file.path(sparc_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_consistent_DEG_summary.md"))

  message("Wrote SPARC+ pericyte consistent DEG bar-dot panel to ", fig_dir)
}

main()
