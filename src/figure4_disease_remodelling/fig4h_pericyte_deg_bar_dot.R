#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(scales)
  library(grid)
})

base_dir <- file.path(HOCA_DATA, "disease_abundance")
res_dir <- file.path(base_dir, "results")
fig_dir <- file.path(base_dir, "figures")

de_file <- file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_DE_results.tsv")
metrics_file <- file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_consistent_gene_metrics.tsv")
effect_file <- file.path(res_dir, "SPARC_pericyte_all_disease_tissue_matched_abundance_effects.tsv")

stopifnot(file.exists(de_file), file.exists(metrics_file), file.exists(effect_file))

tab20_like <- c(
  "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2",
  "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC", "#86BCB6",
  "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
  "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
  "#A0CBE8", "#FFBE7D", "#8CD17D", "#F1CE63", "#D37295"
)

effect_dt <- fread(effect_file)
disease_levels <- effect_dt[order(-delta_pp), unique(display_label)]
disease_pal <- setNames(rep(tab20_like, length.out = length(disease_levels)), disease_levels)
disease_short <- setNames(effect_dt$display_label, effect_dt$contrast_disease_label)

selected_gene_info <- data.table(
  gene = c(
    "SPARC", "SERPINE1", "COL18A1",
    "COL1A1", "COL3A1", "POSTN", "LOXL2", "PXDN", "NID2",
    "IGFBP5", "CXCL12", "TIMP3", "FGF7", "ITIH5", "PDK4"
  ),
  direction_group = c(rep("Up", 9), rep("Down", 6)),
  row_class = c(
    rep("Vascular regulation", 3),
    rep("ECM remodeling", 6),
    rep("Homeostatic/trophic loss", 6)
  ),
  function_short = c(
    "matricellular activation",
    "PAI-1 / TGF-beta axis",
    "endostatin precursor",
    "fibrillar collagen",
    "fibrillar collagen",
    "profibrotic matrix",
    "collagen cross-linking",
    "matrix cross-linking",
    "basement membrane",
    "IGF / ECM signaling",
    "perivascular chemokine",
    "MMP restraint",
    "epithelial trophic support",
    "matrix stabilization",
    "metabolic adaptation"
  )
)
selected_gene_info[, label := gene]
selected_gene_info[, direction_facet := factor(direction_group, levels = c("Up", "Down"))]

metrics <- fread(metrics_file)
selected <- merge(selected_gene_info, metrics, by = "gene", all.x = TRUE, sort = FALSE)
if (any(is.na(selected$median_logFC))) {
  stop("Selected genes missing from metrics: ", paste(selected[is.na(median_logFC), gene], collapse = ", "))
}

de <- fread(de_file)
dt <- de[gene %in% selected_gene_info$gene]
dt[, disease_label := disease_short[contrast_disease_label]]
dt[is.na(disease_label), disease_label := contrast_disease_label]
dt[, disease_label := factor(disease_label, levels = unique(c(disease_levels, setdiff(unique(disease_label), disease_levels))))]

dt <- merge(
  dt,
  selected[, .(
    gene, label, direction_facet, direction_group, row_class, function_short,
    median_logFC, q25_logFC, q75_logFC
  )],
  by = "gene",
  all.x = FALSE
)
dt[, sig_class := fifelse(FDR < 0.05, "FDR < 0.05", fifelse(P.Value < 0.05, "P < 0.05", "ns"))]

present_disease_levels <- disease_levels[disease_levels %in% as.character(unique(dt$disease_label))]
present_disease_levels <- unique(c(
  present_disease_levels,
  setdiff(as.character(unique(dt$disease_label)), present_disease_levels)
))
dt[, disease_label := factor(as.character(disease_label), levels = present_disease_levels)]

selected[, label_factor := factor(label, levels = rev(label))]
dt[, label_factor := factor(label, levels = levels(selected$label_factor))]
facet_label_dt <- selected[, .(label_factor = label_factor[ceiling(.N / 2)]), by = direction_facet]
facet_label_dt[, label := as.character(direction_facet)]
facet_label_dt[, x := fifelse(label == "Down", 5.95, -6.95)]
facet_label_dt[, hjust_value := fifelse(label == "Down", 1, 0)]

seg <- unique(dt[, .(label_factor, direction_facet, row_class, median_logFC, q25_logFC, q75_logFC)])
bg <- unique(dt[, .(label_factor, direction_facet, row_class)])
bg[, `:=`(x_mid = 0, x_width = 14.2)]

row_class_pal <- c(
  "Vascular regulation" = "#B13F3F",
  "ECM remodeling" = "#C49A00",
  "Homeostatic/trophic loss" = "#3B6EA8"
)
row_class_fill <- alpha(row_class_pal, 0.075)
row_class_legend_fill <- c(
  "Vascular regulation" = "#F3E3E3",
  "ECM remodeling" = "#F5EED7",
  "Homeostatic/trophic loss" = "#E5EEF7"
)
row_class_legend_edge <- c(
  "Vascular regulation" = "#D8A7A7",
  "ECM remodeling" = "#D9C675",
  "Homeostatic/trophic loss" = "#AFC8E3"
)
row_class_legend_labels <- c(
  "Vascular regulation" = "Vascular reg.",
  "ECM remodeling" = "ECM remodel.",
  "Homeostatic/trophic loss" = "Homeostatic loss"
)

legend_dummy <- data.table(
  x = 100,
  label_factor = selected$label_factor[1],
  row_class = factor(names(row_class_pal), levels = names(row_class_pal)),
  direction_facet = factor("Up", levels = c("Up", "Down"))
)

p <- ggplot(dt, aes(x = logFC, y = label_factor)) +
  geom_tile(
    data = bg,
    aes(x = x_mid, y = label_factor, width = x_width, height = 0.92),
    inherit.aes = FALSE,
    fill = row_class_fill[bg$row_class],
    color = NA
  ) +
  geom_vline(xintercept = 0, color = "#6A6A6A", linewidth = 0.42) +
  geom_text(
    data = facet_label_dt,
    aes(x = x, y = label_factor, label = label),
    inherit.aes = FALSE,
    hjust = facet_label_dt$hjust_value,
    vjust = 0.5,
    size = 3.7,
    fontface = "bold",
    color = "#333333"
  ) +
  geom_segment(
    data = seg,
    aes(x = 0, xend = median_logFC, y = label_factor, yend = label_factor),
    inherit.aes = FALSE,
    color = "#4C4C4C",
    linewidth = 1.28,
    alpha = 0.68
  ) +
  geom_segment(
    data = seg,
    aes(x = q25_logFC, xend = q75_logFC, y = label_factor, yend = label_factor),
    inherit.aes = FALSE,
    color = "#171717",
    linewidth = 0.50,
    alpha = 0.86
  ) +
  geom_point(
    aes(fill = disease_label, color = sig_class, size = sig_class),
    shape = 21,
    stroke = 0.62,
    alpha = 0.96
  ) +
  geom_point(
    data = legend_dummy,
    aes(x = x, y = label_factor, shape = row_class),
    inherit.aes = FALSE,
    alpha = 0
  ) +
  scale_fill_manual(values = disease_pal[present_disease_levels], name = "Disease", drop = TRUE) +
  scale_color_manual(
    values = c("FDR < 0.05" = "black", "P < 0.05" = "#5C5C5C", "ns" = "#D0D0D0"),
    name = "Significance",
    breaks = c("FDR < 0.05", "P < 0.05", "ns")
  ) +
  scale_size_manual(
    values = c("FDR < 0.05" = 3.0, "P < 0.05" = 2.48, "ns" = 1.82),
    name = "Significance",
    breaks = c("FDR < 0.05", "P < 0.05", "ns")
  ) +
  scale_shape_manual(
    values = c("Vascular regulation" = 22, "ECM remodeling" = 22, "Homeostatic/trophic loss" = 22),
    name = "Row background",
    labels = row_class_legend_labels
  ) +
  facet_grid(direction_facet ~ ., scales = "free_y", space = "free_y") +
  coord_cartesian(xlim = c(-7.15, 7.25), clip = "off") +
  labs(
    x = "log2FC",
    y = NULL
  ) +
  guides(
    color = guide_legend(order = 1, override.aes = list(fill = "white", size = 3.0)),
    size = "none",
    shape = guide_legend(
      order = 2,
      override.aes = list(
        fill = unname(row_class_legend_fill[names(row_class_pal)]),
        color = unname(row_class_legend_edge[names(row_class_pal)]),
        alpha = 1,
        size = 5.2
      )
    ),
    fill = guide_legend(order = 3, override.aes = list(size = 3.0, color = "#222222"))
  ) +
  theme_classic(base_size = 11.2) +
  theme(
    strip.background = element_blank(),
    strip.text.y = element_blank(),
    panel.grid.major.y = element_line(color = "#FFFFFF", linewidth = 0.38),
    panel.spacing.y = unit(0.08, "lines"),
    axis.text.y = element_text(size = 10.0, color = "#1D1D1D"),
    axis.text.x = element_text(size = 10.0, color = "#1D1D1D"),
    axis.title.x = element_text(size = 10.4, margin = margin(t = 4), color = "#1D1D1D"),
    axis.line = element_line(color = "#555555", linewidth = 0.42),
    axis.ticks = element_line(color = "#555555", linewidth = 0.35),
    legend.position = "right",
    legend.box = "vertical",
    legend.spacing.y = unit(0.035, "cm"),
    legend.margin = margin(0, 0, 0, 0),
    legend.text = element_text(size = 11.1, color = "#111111"),
    legend.title = element_text(size = 11.8, face = "bold", color = "#111111"),
    legend.key.height = unit(0.32, "cm"),
    legend.key.width = unit(0.36, "cm"),
    plot.margin = margin(4, 5, 4, 5)
  )

out_mech <- "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_consistent_DEG_bar_dot_mechanisticSelected"

ggsave(file.path(fig_dir, paste0(out_mech, ".pdf")), p, width = 5.23, height = 5.85, useDingbats = FALSE, bg = "transparent")
ggsave(file.path(fig_dir, paste0(out_mech, ".png")), p, width = 5.23, height = 5.85, dpi = 430, bg = "transparent")

fwrite(
  selected[, .(
    gene, direction_group, row_class, function_short,
    median_logFC, q25_logFC, q75_logFC, same_trend_n, opposite_trend_n,
    same_sign_fraction, min_p, min_fdr
  )],
  file.path(res_dir, "SPARC_pericyte_vs_matched_healthy_Pericyte_parent_mechanisticSelected_gene_functions.tsv"),
  sep = "\t"
)


message("Wrote mechanistic SPARC+ pericyte DEG panel to ", fig_dir)
