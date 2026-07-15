#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
})

DEFAULT_BASE_DIR <- file.path(HOCA_DATA, "fibroblast_analysis/Figure3_fibroblast_panels/MiloR_joint_non_pulp_fib_PD_vs_Normal_gingiva")
BASE_DIR <- Sys.getenv("MILOR_BASE_DIR", unset = DEFAULT_BASE_DIR)
FIG_DIR <- file.path(BASE_DIR, "figures")
TABLE_DIR <- file.path(BASE_DIR, "tables")
FDR_CUTOFF <- 0.10
NEAR_ZERO_LOGFC <- 0.50
LOWER_DISPLAY_Q <- 0.05
UPPER_DISPLAY_Q <- 0.95

da_res <- readRDS(file.path(BASE_DIR, "milor_DA_results.rds"))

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

darken_hex <- function(x, factor = 0.72) {
  rgb_mat <- grDevices::col2rgb(x)
  rgb_mat <- matrix(
    pmax(0, pmin(255, round(rgb_mat * factor))),
    nrow = 3,
    dimnames = dimnames(rgb_mat)
  )
  out <- grDevices::rgb(rgb_mat[1, ], rgb_mat[2, ], rgb_mat[3, ], maxColorValue = 255)
  names(out) <- names(x)
  out
}
state_outline_palette <- darken_hex(state_palette, factor = 0.66)

state_order <- da_res |>
  group_by(dominant_fib_state) |>
  summarise(
    n = n(),
    n_sig = sum(SpatialFDR <= FDR_CUTOFF, na.rm = TRUE),
    median_logFC = median(logFC, na.rm = TRUE),
    .groups = "drop"
  ) |>
  arrange(median_logFC) |>
  pull(dominant_fib_state)

plot_df <- da_res |>
  mutate(
    dominant_fib_state = factor(dominant_fib_state, levels = state_order),
    is_significant = SpatialFDR <= FDR_CUTOFF
  ) |>
  group_by(dominant_fib_state) |>
  mutate(
    display_q_low = quantile(logFC, LOWER_DISPLAY_Q, na.rm = TRUE),
    display_q_high = quantile(logFC, UPPER_DISPLAY_Q, na.rm = TRUE),
    in_display_range = logFC >= display_q_low & logFC <= display_q_high
  ) |>
  ungroup()

x_lim <- max(abs(range(plot_df$logFC[plot_df$in_display_range], na.rm = TRUE)))
x_lim <- ceiling(x_lim * 2) / 2

set.seed(20260526)
p <- ggplot(plot_df, aes(x = dominant_fib_state, y = logFC)) +
  annotate(
    "rect",
    xmin = -Inf, xmax = Inf,
    ymin = -NEAR_ZERO_LOGFC, ymax = NEAR_ZERO_LOGFC,
    fill = "grey92",
    alpha = 0.65
  ) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.35, color = "grey35") +
  geom_violin(
    aes(fill = dominant_fib_state, color = dominant_fib_state),
    scale = "width",
    trim = FALSE,
    width = 0.46,
    alpha = 0.42,
    linewidth = 0.28
  ) +
  geom_boxplot(
    aes(fill = dominant_fib_state),
    width = 0.13,
    outlier.shape = NA,
    linewidth = 0.35,
    color = "grey25",
    alpha = 0.86
  ) +
  geom_jitter(
    data = plot_df |> filter(!is_significant),
    color = "grey72",
    width = 0.10,
    size = 0.28,
    alpha = 0.30,
    shape = 16,
    stroke = 0
  ) +
  geom_jitter(
    data = plot_df |> filter(is_significant),
    aes(color = dominant_fib_state),
    width = 0.10,
    size = 0.34,
    alpha = 0.62,
    shape = 16,
    stroke = 0
  ) +
  scale_fill_manual(values = state_palette, guide = "none") +
  scale_color_manual(values = state_outline_palette, guide = "none") +
  scale_y_continuous(
    breaks = seq(-4, 4, by = 2),
    expand = expansion(mult = c(0.04, 0.04))
  ) +
  coord_flip(ylim = c(-x_lim, x_lim), clip = "on") +
  labs(x = NULL, y = "logFC (PD vs Normal)") +
  theme_classic(base_size = 13.5) +
  theme(
    axis.text.y = element_text(size = 13.5, color = "black"),
    axis.text.x = element_text(size = 12.5, color = "black"),
    axis.title.x = element_text(size = 13.5, color = "black", margin = margin(t = 5)),
    axis.line = element_line(linewidth = 0.32, color = "black"),
    axis.ticks = element_line(linewidth = 0.28, color = "black"),
    panel.grid.major.y = element_line(color = "grey93", linewidth = 0.35),
    panel.grid.major.x = element_blank(),
    plot.background = element_rect(fill = "transparent", color = NA),
    panel.background = element_rect(fill = "transparent", color = NA),
    plot.margin = margin(5, 15, 5, 5)
  )

ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_violin_box.pdf"), p, width = 5.8, height = 7.4, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_violin_box.png"), p, width = 5.8, height = 7.4, dpi = 500, bg = "transparent")
ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_violin_box_whiteBg.pdf"), p, width = 5.8, height = 7.4, bg = "white")
ggsave(file.path(FIG_DIR, "milor_logFC_by_dominant_fib_state_violin_box_whiteBg.png"), p, width = 5.8, height = 7.4, dpi = 500, bg = "white")

write.csv(
  data.frame(dominant_fib_state = state_order),
  file.path(TABLE_DIR, "milor_violin_box_state_order_by_median_logFC.csv"),
  row.names = FALSE
)

message("Saved MiloR violin + boxplot to: ", FIG_DIR)
