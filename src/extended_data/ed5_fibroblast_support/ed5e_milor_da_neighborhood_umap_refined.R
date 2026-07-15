#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(dplyr)
  library(ggrastr)
  library(scales)
})

DEFAULT_BASE_DIR <- file.path(HOCA_DATA, "fibroblast_analysis/Figure3_fibroblast_panels/MiloR_joint_non_pulp_fib_PD_vs_Normal_gingiva")
BASE_DIR <- Sys.getenv("MILOR_BASE_DIR", unset = DEFAULT_BASE_DIR)
INPUT_BASE_DIR <- Sys.getenv("MILOR_INPUT_BASE_DIR", unset = BASE_DIR)
INPUT_DIR <- file.path(INPUT_BASE_DIR, "inputs")
FIG_DIR <- file.path(BASE_DIR, "figures")
FDR_CUTOFF <- 0.10
LOGFC_QUANTILE <- as.numeric(Sys.getenv("MILOR_LOGFC_QUANTILE", unset = "0.98"))
if (!is.finite(LOGFC_QUANTILE) || LOGFC_QUANTILE <= 0 || LOGFC_QUANTILE > 1) {
  stop("MILOR_LOGFC_QUANTILE must be in (0, 1].")
}

meta <- fread(file.path(INPUT_DIR, "milor_cells_metadata.csv"), data.table = FALSE)
umap <- fread(file.path(INPUT_DIR, "X_umap.csv.gz"), data.table = FALSE)
da_res <- readRDS(file.path(BASE_DIR, "milor_DA_results.rds"))

stopifnot(identical(meta$cell_id, umap$cell_id))

cell_plot_bg <- meta |>
  mutate(
    UMAP1 = umap$UMAP1,
    UMAP2 = umap$UMAP2
  )

logfc_limit <- as.numeric(quantile(abs(da_res$logFC), probs = LOGFC_QUANTILE, na.rm = TRUE))
if (!is.finite(logfc_limit) || logfc_limit <= 0) {
  logfc_limit <- max(abs(da_res$logFC), na.rm = TRUE)
}

p <- ggplot() +
  geom_point_rast(
    data = cell_plot_bg,
    aes(UMAP1, UMAP2),
    color = "grey62",
    size = 0.18,
    alpha = 0.48,
    raster.dpi = 1200
  ) +
  geom_point_rast(
    data = da_res |> filter(SpatialFDR > FDR_CUTOFF),
    aes(UMAP1, UMAP2, color = logFC, size = pmax(-log10(SpatialFDR), 0)),
    alpha = 0.72,
    stroke = 0,
    raster.dpi = 1200
  ) +
  geom_point_rast(
    data = da_res |> filter(SpatialFDR <= FDR_CUTOFF),
    aes(UMAP1, UMAP2, color = logFC, size = pmax(-log10(SpatialFDR), 0)),
    alpha = 0.95,
    stroke = 0,
    raster.dpi = 1200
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
  theme_classic(base_size = 12) +
  theme(
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    axis.text = element_blank(),
    axis.title = element_blank(),
    legend.key.height = unit(0.35, "cm"),
    legend.key.width = unit(0.45, "cm"),
    legend.title = element_text(size = 12, color = "black"),
    legend.text = element_text(size = 11, color = "black"),
    legend.background = element_rect(fill = "transparent", color = NA),
    legend.box.background = element_rect(fill = "transparent", color = NA),
    legend.key = element_rect(fill = "transparent", color = NA),
    plot.background = element_rect(fill = "transparent", color = NA),
    panel.background = element_rect(fill = "transparent", color = NA),
    plot.title = element_text(size = 14, color = "black", hjust = 0)
  ) +
  ggtitle("MiloR DA neighborhoods: Periodontitis vs Normal gingiva")

ggsave(file.path(FIG_DIR, "milor_DA_neighborhoods_UMAP_PD_vs_Normal.pdf"), p, width = 6.3, height = 5.5, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_DA_neighborhoods_UMAP_PD_vs_Normal.png"), p, width = 6.3, height = 5.5, dpi = 1200, bg = "transparent")

message(
  "Replotted refined MiloR UMAP to: ", FIG_DIR,
  " with logFC color limit +/-", signif(logfc_limit, 4),
  " from quantile ", LOGFC_QUANTILE
)
