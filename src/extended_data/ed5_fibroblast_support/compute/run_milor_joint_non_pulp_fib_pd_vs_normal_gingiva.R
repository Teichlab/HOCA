#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(miloR)
  library(SingleCellExperiment)
  library(S4Vectors)
  library(Matrix)
  library(data.table)
  library(ggplot2)
  library(dplyr)
  library(scales)
  library(BiocParallel)
})

set.seed(20260525)

DEFAULT_BASE_DIR <- file.path(HOCA_DATA, "fibroblast_analysis/Figure3_fibroblast_panels/MiloR_joint_non_pulp_fib_PD_vs_Normal_gingiva")
BASE_DIR <- Sys.getenv("MILOR_BASE_DIR", unset = DEFAULT_BASE_DIR)
INPUT_BASE_DIR <- Sys.getenv("MILOR_INPUT_BASE_DIR", unset = BASE_DIR)
INPUT_DIR <- file.path(INPUT_BASE_DIR, "inputs")
TABLE_DIR <- file.path(BASE_DIR, "tables")
FIG_DIR <- file.path(BASE_DIR, "figures")
LOG_DIR <- file.path(BASE_DIR, "logs")
dir.create(TABLE_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(LOG_DIR, recursive = TRUE, showWarnings = FALSE)

K <- 30
DIMS_USE <- 30
PROP <- as.numeric(Sys.getenv("MILOR_PROP", unset = "0.10"))
FDR_CUTOFF <- 0.10

message("Reading MiloR input tables...")
meta <- fread(file.path(INPUT_DIR, "milor_cells_metadata.csv"), data.table = FALSE)
sample_meta <- fread(file.path(INPUT_DIR, "milor_sample_metadata.csv"), data.table = FALSE)
scvi <- fread(file.path(INPUT_DIR, "X_scVI.csv.gz"), data.table = FALSE)
umap <- fread(file.path(INPUT_DIR, "X_umap.csv.gz"), data.table = FALSE)

stopifnot(identical(meta$cell_id, scvi$cell_id))
stopifnot(identical(meta$cell_id, umap$cell_id))

cell_id <- meta$cell_id
scvi_mat <- as.matrix(scvi[, setdiff(colnames(scvi), "cell_id"), drop = FALSE])
umap_mat <- as.matrix(umap[, c("UMAP1", "UMAP2"), drop = FALSE])
rownames(scvi_mat) <- cell_id
rownames(umap_mat) <- cell_id

d_use <- min(DIMS_USE, ncol(scvi_mat))
message("Cells: ", nrow(meta))
message("Samples: ", length(unique(meta$sample_id_raw)))
message("Using X_scVI dimensions: ", d_use)
message("Conditions:")
print(table(meta$condition, meta$sample_id_raw) > 0)
print(table(sample_meta$condition))

meta$condition <- factor(meta$condition, levels = c("Normal", "Periodontitis"))
sample_meta$condition <- factor(sample_meta$condition, levels = c("Normal", "Periodontitis"))
meta$fib_state <- factor(meta$fib_state)

dummy_counts <- Matrix(1, nrow = 1, ncol = nrow(meta), sparse = TRUE)
rownames(dummy_counts) <- "dummy_feature"
colnames(dummy_counts) <- cell_id

sce <- SingleCellExperiment(
  assays = list(counts = dummy_counts, logcounts = dummy_counts),
  colData = DataFrame(meta, row.names = cell_id)
)
reducedDim(sce, "X_scVI") <- scvi_mat
reducedDim(sce, "UMAP") <- umap_mat

message("Constructing Milo object...")
milo <- Milo(sce)
milo <- buildGraph(
  milo,
  k = K,
  d = d_use,
  reduced.dim = "X_scVI",
  BPPARAM = SerialParam()
)
milo <- makeNhoods(
  milo,
  prop = PROP,
  k = K,
  d = d_use,
  refined = TRUE,
  reduced_dims = "X_scVI"
)
message("Number of neighborhoods: ", ncol(nhoods(milo)))

milo <- countCells(
  milo,
  samples = "sample_id_raw",
  meta.data = as.data.frame(colData(milo))
)

design_df <- sample_meta[match(colnames(nhoodCounts(milo)), sample_meta$sample_id_raw), , drop = FALSE]
if (any(is.na(design_df$sample_id_raw))) {
  stop("Sample metadata does not cover all nhoodCounts columns.")
}
rownames(design_df) <- design_df$sample_id_raw
design_df$condition <- factor(design_df$condition, levels = c("Normal", "Periodontitis"))
write.csv(design_df, file.path(TABLE_DIR, "milor_design_sample_metadata.csv"), row.names = FALSE)

message("Calculating neighborhood distances...")
milo <- calcNhoodDistance(milo, d = d_use, reduced.dim = "X_scVI")

message("Testing DA neighborhoods: Periodontitis vs Normal...")
da_res <- testNhoods(
  milo,
  design = ~ condition,
  design.df = design_df,
  model.contrasts = "conditionPeriodontitis",
  fdr.weighting = "graph-overlap",
  robust = TRUE,
  reduced.dim = "X_scVI",
  BPPARAM = SerialParam()
)

nh <- nhoods(milo)
if (nrow(nh) == ncol(milo)) {
  cell_by_nh <- nh
} else if (ncol(nh) == ncol(milo)) {
  cell_by_nh <- t(nh)
} else {
  stop("Could not infer nhood matrix orientation.")
}
cell_meta <- as.data.frame(colData(milo))
cell_meta$cell_id <- rownames(cell_meta)
cell_meta <- cell_meta[match(rownames(cell_by_nh), cell_meta$cell_id), , drop = FALSE]
umap_rd <- reducedDim(milo, "UMAP")
umap_rd <- umap_rd[match(rownames(cell_by_nh), rownames(umap_rd)), , drop = FALSE]

nhood_ids <- seq_len(ncol(cell_by_nh))
nh_annot <- lapply(nhood_ids, function(i) {
  idx <- which(cell_by_nh[, i] > 0)
  states <- as.character(cell_meta$fib_state[idx])
  tab <- sort(table(states), decreasing = TRUE)
  cond_tab <- table(as.character(cell_meta$condition[idx]))
  n_normal <- if ("Normal" %in% names(cond_tab)) as.integer(cond_tab[["Normal"]]) else 0L
  n_pd <- if ("Periodontitis" %in% names(cond_tab)) as.integer(cond_tab[["Periodontitis"]]) else 0L
  data.frame(
    Nhood = i,
    n_cells_nhood = length(idx),
    dominant_fib_state = names(tab)[1],
    dominant_fib_state_fraction = as.numeric(tab[1]) / length(idx),
    n_Normal_cells_in_nhood = n_normal,
    n_Periodontitis_cells_in_nhood = n_pd,
    UMAP1 = mean(umap_rd[idx, 1]),
    UMAP2 = mean(umap_rd[idx, 2])
  )
}) |> bind_rows()

ncounts <- as.matrix(nhoodCounts(milo))
normal_samples <- design_df$sample_id_raw[design_df$condition == "Normal"]
pd_samples <- design_df$sample_id_raw[design_df$condition == "Periodontitis"]
nh_annot$mean_count_Normal_samples <- rowMeans(ncounts[, normal_samples, drop = FALSE])
nh_annot$mean_count_Periodontitis_samples <- rowMeans(ncounts[, pd_samples, drop = FALSE])

if (!"Nhood" %in% colnames(da_res)) {
  da_res$Nhood <- seq_len(nrow(da_res))
}
da_res <- da_res |> left_join(nh_annot, by = "Nhood")
da_res$DA_direction <- "not_significant"
da_res$DA_direction[da_res$SpatialFDR <= FDR_CUTOFF & da_res$logFC > 0] <- "Periodontitis_enriched"
da_res$DA_direction[da_res$SpatialFDR <= FDR_CUTOFF & da_res$logFC < 0] <- "Normal_enriched"
da_res <- da_res |> arrange(SpatialFDR, desc(abs(logFC)))

write.csv(da_res, file.path(TABLE_DIR, "milor_DA_neighborhoods_PD_vs_Normal_all.csv"), row.names = FALSE)
write.csv(
  da_res |> filter(SpatialFDR <= FDR_CUTOFF),
  file.path(TABLE_DIR, sprintf("milor_DA_neighborhoods_PD_vs_Normal_FDR%03d.csv", as.integer(FDR_CUTOFF * 100))),
  row.names = FALSE
)

summary_state <- da_res |>
  group_by(dominant_fib_state, DA_direction) |>
  summarise(n_neighborhoods = n(), median_logFC = median(logFC, na.rm = TRUE), .groups = "drop") |>
  arrange(dominant_fib_state, DA_direction)
write.csv(summary_state, file.path(TABLE_DIR, "milor_DA_direction_by_dominant_fib_state.csv"), row.names = FALSE)

state_logfc <- da_res |>
  group_by(dominant_fib_state) |>
  summarise(
    n_neighborhoods = n(),
    n_sig_FDR10 = sum(SpatialFDR <= FDR_CUTOFF, na.rm = TRUE),
    median_logFC = median(logFC, na.rm = TRUE),
    mean_logFC = mean(logFC, na.rm = TRUE),
    min_SpatialFDR = min(SpatialFDR, na.rm = TRUE),
    .groups = "drop"
  ) |>
  arrange(desc(abs(median_logFC)))
write.csv(state_logfc, file.path(TABLE_DIR, "milor_DA_state_level_summary.csv"), row.names = FALSE)

saveRDS(milo, file.path(BASE_DIR, "milor_object.rds"))
saveRDS(da_res, file.path(BASE_DIR, "milor_DA_results.rds"))

message("Significant neighborhoods at SpatialFDR <= ", FDR_CUTOFF, ":")
print(table(da_res$DA_direction))
message("Top DA neighborhoods:")
print(head(da_res[, c("Nhood", "logFC", "SpatialFDR", "dominant_fib_state", "dominant_fib_state_fraction", "DA_direction")], 20))

state_palette <- c(
  "Universal fib" = "#8EA4B6",
  "Peri-epithelial fib" = "#4AAE79",
  "Perivascular fib" = "#9E7BB5",
  "Stress-responsive fib" = "#E39C37",
  "Inflammatory fib" = "#C43C39",
  "CXCL6+ fib" = "#B56C5E",
  "PRSS35+ fib" = "#4EA7B7",
  "WNT16+ fib" = "#8F2D2E",
  "TNFRSF11B+ fib" = "#7B4EA3",
  "ASIP+ fib" = "#D49A2A",
  "CCL21+ FRC-like fib" = "#2F8F83",
  "Perineural fib" = "#8A9466",
  "Antigen-presenting fib" = "#4F6FAE",
  "CTHRC1+ myofib" = "#7A4A2E"
)

cell_plot_df <- cell_meta |>
  mutate(UMAP1 = umap_rd[, 1], UMAP2 = umap_rd[, 2])
set.seed(20260525)
cell_plot_bg <- cell_plot_df

logfc_limit <- as.numeric(quantile(abs(da_res$logFC), probs = 0.98, na.rm = TRUE))

p1 <- ggplot() +
  geom_point(
    data = cell_plot_bg,
    aes(UMAP1, UMAP2),
    color = "grey86",
    size = 0.14,
    alpha = 0.34
  ) +
  geom_point(
    data = da_res |> filter(SpatialFDR > FDR_CUTOFF),
    aes(UMAP1, UMAP2, color = logFC, size = pmax(-log10(SpatialFDR), 0)),
    alpha = 0.72,
    stroke = 0
  ) +
  geom_point(
    data = da_res |> filter(SpatialFDR <= FDR_CUTOFF),
    aes(UMAP1, UMAP2, color = logFC, size = pmax(-log10(SpatialFDR), 0)),
    alpha = 0.95,
    stroke = 0
  ) +
  scale_color_gradient2(
    low = "#08306B",
    mid = "white",
    high = "#9E1B22",
    midpoint = 0,
    limits = c(-logfc_limit, logfc_limit),
    oob = scales::squish,
    name = "logFC\nPD vs Normal"
  ) +
  scale_size_continuous(range = c(0.35, 1.45), name = "-log10(FDR)") +
  coord_equal() +
  theme_classic(base_size = 10) +
  theme(
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    axis.text = element_blank(),
    axis.title = element_blank(),
    legend.key.height = unit(0.35, "cm"),
    legend.key.width = unit(0.45, "cm")
  ) +
  ggtitle("MiloR DA neighborhoods: Periodontitis vs Normal gingiva")
ggsave(file.path(FIG_DIR, "milor_DA_neighborhoods_UMAP_PD_vs_Normal.pdf"), p1, width = 6.3, height = 5.5, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_DA_neighborhoods_UMAP_PD_vs_Normal.png"), p1, width = 6.3, height = 5.5, dpi = 500, bg = "transparent")

p2 <- da_res |>
  count(dominant_fib_state, DA_direction) |>
  mutate(DA_direction = factor(DA_direction, levels = c("Normal_enriched", "not_significant", "Periodontitis_enriched"))) |>
  ggplot(aes(x = reorder(dominant_fib_state, n), y = n, fill = DA_direction)) +
  geom_col(color = "grey25", linewidth = 0.25) +
  coord_flip() +
  scale_fill_manual(
    values = c("Normal_enriched" = "#2C7BB6", "not_significant" = "grey82", "Periodontitis_enriched" = "#C43C39"),
    name = "DA direction"
  ) +
  theme_classic(base_size = 10) +
  labs(x = NULL, y = "Number of Milo neighborhoods")
ggsave(file.path(FIG_DIR, "milor_DA_direction_by_fib_state_barplot.pdf"), p2, width = 5.8, height = 4.8, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_DA_direction_by_fib_state_barplot.png"), p2, width = 5.8, height = 4.8, dpi = 500, bg = "transparent")

state_order <- c(
  "TNFRSF11B+ fib",
  "ASIP+ fib",
  "Antigen-presenting fib",
  "WNT16+ fib",
  "Inflammatory fib",
  "PRSS35+ fib",
  "CXCL6+ fib",
  "CCL21+ FRC-like fib",
  "Stress-responsive fib",
  "Peri-epithelial fib",
  "Perineural fib",
  "Universal fib",
  "Perivascular fib",
  "CTHRC1+ myofib"
)
present_order <- state_order[state_order %in% unique(da_res$dominant_fib_state)]
extra_order <- setdiff(unique(da_res$dominant_fib_state), present_order)
plot_order <- c(present_order, extra_order)

p3 <- da_res |>
  mutate(
    dominant_fib_state = factor(dominant_fib_state, levels = rev(plot_order)),
    is_significant = SpatialFDR <= FDR_CUTOFF
  ) |>
  ggplot(aes(x = dominant_fib_state, y = logFC, color = dominant_fib_state)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.3, color = "grey45") +
  geom_boxplot(
    aes(fill = dominant_fib_state),
    outlier.shape = NA,
    width = 0.32,
    linewidth = 0.34,
    alpha = 0.24,
    color = "grey28"
  ) +
  geom_jitter(aes(alpha = is_significant), width = 0.075, size = 0.38, shape = 16, stroke = 0) +
  scale_fill_manual(values = state_palette, guide = "none") +
  scale_color_manual(values = state_palette, guide = "none") +
  scale_alpha_manual(values = c("FALSE" = 0.28, "TRUE" = 0.82), guide = "none") +
  coord_flip() +
  theme_classic(base_size = 12) +
  theme(
    axis.text.y = element_text(size = 12, color = "black"),
    axis.text.x = element_text(size = 11, color = "black"),
    axis.title.x = element_text(size = 12, color = "black"),
    plot.background = element_rect(fill = "transparent", color = NA),
    panel.background = element_rect(fill = "transparent", color = NA)
  ) +
  labs(x = NULL, y = "Milo neighborhood logFC (Periodontitis vs Normal)")
ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_boxplot.pdf"), p3, width = 4.5, height = 9.0, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_boxplot.png"), p3, width = 4.5, height = 9.0, dpi = 500, bg = "transparent")

p4 <- sample_meta |>
  ggplot(aes(x = condition, y = n_cells, color = condition)) +
  geom_boxplot(width = 0.45, outlier.shape = NA, linewidth = 0.35) +
  geom_jitter(width = 0.08, size = 1.8, alpha = 0.9) +
  scale_color_manual(values = c("Normal" = "#4C78A8", "Periodontitis" = "#D65F4A"), guide = "none") +
  theme_classic(base_size = 10) +
  labs(x = NULL, y = "Fibroblast cells per sample")
ggsave(file.path(FIG_DIR, "milor_input_cells_per_sample_QC.pdf"), p4, width = 3.2, height = 3.6, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_input_cells_per_sample_QC.png"), p4, width = 3.2, height = 3.6, dpi = 500, bg = "transparent")

sink(file.path(LOG_DIR, "milor_run_summary.txt"))
cat("MiloR DA analysis: joint non-pulp fibroblasts, Gingival Mucosa only\n")
cat("Comparison: Periodontitis vs Normal\n")
cat("Input cells:", nrow(meta), "\n")
cat("Samples by condition:\n")
print(table(sample_meta$condition))
cat("\nParameters:\n")
cat("K =", K, "\n")
cat("DIMS_USE =", d_use, "\n")
cat("PROP =", PROP, "\n")
cat("FDR_CUTOFF =", FDR_CUTOFF, "\n")
cat("\nNeighborhoods:", nrow(da_res), "\n")
cat("DA direction counts:\n")
print(table(da_res$DA_direction))
cat("\nState-level summary:\n")
print(state_logfc)
cat("\nSession info:\n")
print(sessionInfo())
sink()

message("Done. Outputs written to: ", BASE_DIR)
