#!/usr/bin/env Rscript
# ED Fig. 9d: disease-level ChEMBL drug-axis targetability with curated reported evidence.
#
# Each disease x drug-axis cell shows the relative targetability (z-scored log flow value) as
# the dot fill and size, with concentric markers for whether concrete drugs on that axis have
# reported or clinically prioritized evidence in that disease. The reported / prioritized flags
# are read from a curated evidence table (disease_drug_axis_evidence_curation.tsv): candidate
# drug-disease-axis pairs were screened against the published literature and clinical-trial
# records and judged for overall scientific significance, and the resulting per-drug evidence
# flags are supplied as an input table.
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(stringr)
  library(ggplot2)
  library(ragg)
  library(grid)
})

evid_dir <- file.path(HOCA_DATA, "disease_abundance/drug2cell/disease_drug_axis_evidence")

source_table <- file.path(evid_dir, "disease_drug_axis_concentric_evidence_table.tsv")
axis_legend_table <- file.path(evid_dir, "drug_axis_legend.tsv")
curation_table <- file.path(evid_dir, "disease_drug_axis_evidence_curation.tsv")

out_summary <- file.path(evid_dir, "disease_drug_axis_evidence_disease_axis_summary.tsv")
out_plot_source <- file.path(evid_dir, "disease_drug_axis_evidence_plot_source.tsv")
out_pdf <- file.path(evid_dir, "ed9d_disease_drug_axis_targetability_evidence.pdf")
out_png <- file.path(evid_dir, "ed9d_disease_drug_axis_targetability_evidence.png")
out_notes <- file.path(evid_dir, "ed9d_disease_drug_axis_targetability_evidence.notes.md")
out_exploratory_audit <- file.path(evid_dir, "disease_drug_axis_exploratory_recommendation_audit.tsv")

axis_order <- c(
  "JAK inhibitor",
  "EGFR blockade",
  "EGFR/ERBB axis",
  "PDGFR/KIT inhibitor",
  "VEGF/angiogenic axis",
  "FGFR axis",
  "PDGFR blockade",
  "CSF1R inhibitor",
  "SRC/ABL inhibitor",
  "AXL/FLT3 immune kinase axis",
  "uPA axis",
  "cytokine blockade",
  "IL6R blockade",
  "IL4R blockade",
  "CXCR4 antagonist",
  "anti-LAG3",
  "anti-CTLA4",
  "anti-PD-1"
)

axis_publication_labels <- c(
  "JAK inhibitor" = "JAK/TYK kinase axis",
  "EGFR blockade" = "EGFR/ERBB blockade axis",
  "PDGFR/KIT inhibitor" = "PDGFR/KIT multi-RTK axis",
  "CSF1R inhibitor" = "CSF1R/multikinase axis",
  "SRC/ABL inhibitor" = "SRC/ABL-associated kinase axis"
)

axis_plot_labels <- c(
  "JAK inhibitor" = "JAK/TYK axis",
  "EGFR blockade" = "EGFR/ERBB blockade",
  "EGFR/ERBB axis" = "EGFR/ERBB axis",
  "PDGFR/KIT inhibitor" = "PDGFR/KIT multi-RTK",
  "VEGF/angiogenic axis" = "VEGF/angiogenic",
  "PDGFR blockade" = "PDGFR blockade",
  "CSF1R inhibitor" = "CSF1R/multikinase",
  "SRC/ABL inhibitor" = "SRC/ABL kinase",
  "AXL/FLT3 immune kinase axis" = "AXL/FLT3 kinase",
  "cytokine blockade" = "cytokine blockade",
  "IL6R blockade" = "IL6R blockade",
  "IL4R blockade" = "IL4R blockade",
  "CXCR4 antagonist" = "CXCR4 antagonist"
)

disease_order_top <- c(
  "OSCC",
  "Oral leukoplakia",
  "Oral lichen planus",
  "Oral submucosal fibrosis",
  "Apical periodontitis",
  "Gingivitis",
  "Periodontitis",
  "OPSCC",
  "Caries",
  "Pulpitis",
  "ACC",
  "Chronic sialadenitis",
  "Pleomorphic adenoma",
  "Sicca syndrome",
  "Sjogren's disease",
  "Tonsillitis"
)

class_order <- c(
  "JAK-family kinase axis",
  "EGFR/ERBB axis",
  "fibrovascular/angiogenic axis",
  "immune/myeloid kinase axis",
  "protease/matrix-remodeling axis",
  "cytokine receptor/signaling blockade",
  "chemokine receptor axis",
  "immune checkpoint blockade"
)

class_colors <- c(
  "JAK-family kinase axis" = "#393B79",
  "EGFR/ERBB axis" = "#8C6D31",
  "fibrovascular/angiogenic axis" = "#637939",
  "immune/myeloid kinase axis" = "#843C39",
  "protease/matrix-remodeling axis" = "#7A5C3A",
  "cytokine receptor/signaling blockade" = "#CE6DBD",
  "chemokine receptor axis" = "#B5CF6B",
  "immune checkpoint blockade" = "#6B6ECF"
)

class_labels <- c(
  "JAK-family kinase axis" = "JAK\naxis",
  "EGFR/ERBB axis" = "EGFR/ERBB\naxis",
  "fibrovascular/angiogenic axis" = "fibrovascular\nangiogenic",
  "immune/myeloid kinase axis" = "immune/myeloid\nkinase",
  "protease/matrix-remodeling axis" = "protease\nmatrix",
  "cytokine receptor/signaling blockade" = "cytokine\nsignaling",
  "chemokine receptor axis" = "chemokine\nreceptor",
  "immune checkpoint blockade" = "checkpoint\nblockade"
)

disease_colors <- c(
  "OSCC" = "#F04C50",
  "Oral leukoplakia" = "#F2B94D",
  "Oral lichen planus" = "#6750A4",
  "Oral submucosal fibrosis" = "#A23A83",
  "Apical periodontitis" = "#66C7DD",
  "Gingivitis" = "#4DBBAE",
  "Periodontitis" = "#3CB878",
  "OPSCC" = "#A55194",
  "Caries" = "#E7BA52",
  "Pulpitis" = "#D6616B",
  "ACC" = "#8C6D31",
  "Chronic sialadenitis" = "#7F7F7F",
  "Pleomorphic adenoma" = "#9C9EDE",
  "Sicca syndrome" = "#637939",
  "Sjogren's disease" = "#8CA252",
  "Tonsillitis" = "#BD9E39"
)

bool_col <- function(x) {
  x_chr <- toupper(trimws(as.character(x)))
  x_chr %in% c("TRUE", "T", "1", "YES", "Y")
}

split_items <- function(x) {
  if (length(x) == 0 || is.na(x) || identical(x, "")) {
    return(character())
  }
  str_split(as.character(x), ";", simplify = FALSE)[[1]] |>
    str_trim() |>
    (\(v) v[nzchar(v) & tolower(v) != "nan"])()
}

join_unique <- function(x) {
  x <- x[!is.na(x) & nzchar(x)]
  if (!length(x)) {
    return("")
  }
  paste(sort(unique(x)), collapse = "; ")
}

axis_publication_label <- function(x) {
  out <- as.character(x)
  idx <- match(out, names(axis_publication_labels))
  replace <- !is.na(idx)
  out[replace] <- unname(axis_publication_labels[idx[replace]])
  out
}

axis_plot_label <- function(x) {
  out <- as.character(x)
  idx <- match(out, names(axis_plot_labels))
  replace <- !is.na(idx)
  out[replace] <- unname(axis_plot_labels[idx[replace]])
  out
}

count_drugs_in_source <- function(x) {
  vapply(x, function(v) length(unique(split_items(v))), integer(1))
}

zscore <- function(x) {
  x <- as.numeric(x)
  s <- stats::sd(x)
  if (!is.finite(s) || s == 0) {
    return(rep(0, length(x)))
  }
  (x - mean(x, na.rm = TRUE)) / s
}

area_pt2 <- function(n, max_total) {
  34 + 250 * n / max_total
}

size_mm_from_count <- function(n, max_total) {
  area <- area_pt2(n, max_total)
  2 * sqrt(area / pi) * 25.4 / 72
}

size_mm_from_area <- function(area) {
  2 * sqrt(pmax(area, 0) / pi) * 25.4 / 72
}

mat <- read_tsv(source_table, show_col_types = FALSE, progress = FALSE)
axis_meta <- read_tsv(axis_legend_table, show_col_types = FALSE, progress = FALSE)
cur <- read_tsv(curation_table, show_col_types = FALSE, progress = FALSE) |>
  mutate(
    counts_as_reported_inner_dot = bool_col(counts_as_reported_inner_dot),
    ring_any_reported_flag = bool_col(ring_any_reported_flag),
    counts_as_prioritized_outer_ring = bool_col(counts_as_prioritized_outer_ring)
  )

required_mat_cols <- c(
  "disease", "drug_axis", "drug_class", "flow_value", "total_concrete_drug_count",
  "all_concrete_drugs", "reported_concrete_drug_count", "reported_concrete_drugs"
)
missing_mat <- setdiff(required_mat_cols, names(mat))
if (length(missing_mat)) {
  stop("Missing columns in source table: ", paste(missing_mat, collapse = ", "))
}

required_cur_cols <- c(
  "disease", "drug_axis", "concrete_drug", "counts_as_reported_inner_dot",
  "ring_any_reported_flag", "counts_as_prioritized_outer_ring", "source_id_or_url",
  "evidence_type", "evidence_match_level", "evidence_direction", "curation_note"
)
missing_cur <- setdiff(required_cur_cols, names(cur))
if (length(missing_cur)) {
  stop("Missing columns in curation table: ", paste(missing_cur, collapse = ", "))
}

cur_keys <- cur |> distinct(disease, drug_axis)
missing_keys <- anti_join(cur_keys, mat |> distinct(disease, drug_axis), by = c("disease", "drug_axis"))
if (nrow(missing_keys) > 0) {
  stop("Curation table contains disease x drug_axis keys absent from source table.")
}

cur_expanded <- cur |>
  rowwise() |>
  mutate(
    concrete_drug_in_source_all = concrete_drug %in% split_items(
      mat$all_concrete_drugs[match(paste(disease, drug_axis), paste(mat$disease, mat$drug_axis))]
    ),
    concrete_drug_in_source_reported = concrete_drug %in% split_items(
      mat$reported_concrete_drugs[match(paste(disease, drug_axis), paste(mat$disease, mat$drug_axis))]
    )
  ) |>
  ungroup()

if (any(!cur_expanded$concrete_drug_in_source_all)) {
  bad <- cur_expanded |>
    filter(!concrete_drug_in_source_all) |>
    transmute(disease, drug_axis, concrete_drug)
  stop("Curation table contains concrete drugs absent from source all_concrete_drugs:\n",
       paste(capture.output(print(bad)), collapse = "\n"))
}

cur_summary <- cur_expanded |>
  group_by(disease, drug_axis) |>
  summarise(
    reported_drug_count_curated = n_distinct(concrete_drug[counts_as_reported_inner_dot]),
    reported_drugs_curated = join_unique(concrete_drug[counts_as_reported_inner_dot]),
    prioritized_drug_count_strict = n_distinct(concrete_drug[counts_as_prioritized_outer_ring]),
    prioritized_drugs_strict = join_unique(concrete_drug[counts_as_prioritized_outer_ring]),
    ring_any_reported_flag = any(ring_any_reported_flag),
    prioritized_evidence_flag_strict = any(counts_as_prioritized_outer_ring),
    evidence_sources_all_reported = join_unique(source_id_or_url[counts_as_reported_inner_dot]),
    evidence_sources_strict_prioritized = join_unique(source_id_or_url[counts_as_prioritized_outer_ring]),
    evidence_types = join_unique(evidence_type),
    evidence_match_levels = join_unique(evidence_match_level),
    evidence_directions = join_unique(evidence_direction),
    evidence_notes = paste(
      concrete_drug,
      str_replace_all(curation_note, "[\r\n\t]+", " "),
      sep = ": ",
      collapse = " | "
    ),
    evidence_notes_strict_prioritized = paste(
      concrete_drug[counts_as_prioritized_outer_ring],
      str_replace_all(curation_note[counts_as_prioritized_outer_ring], "[\r\n\t]+", " "),
      sep = ": ",
      collapse = " | "
    ),
    .groups = "drop"
  )

summary_tab <- mat |>
  transmute(
    disease,
    drug_axis,
    drug_class,
    flow_value,
    n_cell_states,
    cell_states,
    sum_positive_delta_pp,
    total_concrete_drug_count,
    all_concrete_drugs,
    reported_concrete_drug_count_existing = reported_concrete_drug_count,
    reported_concrete_drugs_existing = reported_concrete_drugs,
    reported_fraction_of_drugs_existing = reported_fraction_of_drugs,
    therapeutic_display_tier,
    therapeutic_priority_weight,
    therapeutic_display_reason
  ) |>
  left_join(cur_summary, by = c("disease", "drug_axis")) |>
  mutate(
    drug_axis_raw = drug_axis,
    drug_axis = axis_publication_label(drug_axis_raw),
    across(
      c(reported_drug_count_curated, prioritized_drug_count_strict),
      ~ if_else(is.na(.x), 0L, as.integer(.x))
    ),
    across(
      c(reported_drugs_curated, prioritized_drugs_strict, evidence_sources_all_reported,
        evidence_sources_strict_prioritized, evidence_types, evidence_match_levels,
        evidence_directions, evidence_notes, evidence_notes_strict_prioritized),
      ~ if_else(is.na(.x), "", .x)
    ),
    ring_any_reported_flag = if_else(is.na(ring_any_reported_flag), FALSE, ring_any_reported_flag),
    prioritized_evidence_flag_strict = if_else(
      is.na(prioritized_evidence_flag_strict),
      FALSE,
      prioritized_evidence_flag_strict
    ),
    reported_count_for_inner_dot = reported_drug_count_curated,
    prioritized_outer_ring = prioritized_evidence_flag_strict
  )

write_tsv(summary_tab, out_summary)

font_family <- "Arial"
targetability_palette <- c("#F7F7F2", "#FEE8C8", "#FDBB84", "#E34A33", "#7F2704")
reported_marker_color <- "#000000"
reported_marker_alpha <- 0.82
prioritized_ring_color <- "#000000"
prioritized_ring_stroke <- 0.48

color_for_z <- function(z) {
  pal <- grDevices::colorRampPalette(targetability_palette)(1001)
  z <- pmax(pmin(as.numeric(z), 2.5), -2.5)
  idx <- pmax(1, pmin(1001, round((z + 2.5) / 5 * 1000) + 1))
  pal[idx]
}

max_total <- max(summary_tab$total_concrete_drug_count, na.rm = TRUE)
reported_inner_scale <- 0.72
reported_complete_inner_scale <- 0.96
exploratory_z_threshold <- 0.5
plot_tab <- summary_tab |>
  mutate(
    axis_index = match(drug_axis_raw, axis_order),
    disease_index_top = match(disease, disease_order_top),
    y = length(disease_order_top) - disease_index_top + 1,
    targetability_z = pmax(pmin(zscore(log1p(flow_value)), 2.5), -2.5),
    targetability_color = color_for_z(targetability_z),
    outer_size_mm = size_mm_from_count(total_concrete_drug_count, max_total),
    outer_area_pt2 = area_pt2(total_concrete_drug_count, max_total),
    all_concrete_drugs_reported = reported_count_for_inner_dot > 0 &
      reported_count_for_inner_dot >= total_concrete_drug_count,
    inner_size_mm = case_when(
      all_concrete_drugs_reported ~ outer_size_mm * reported_complete_inner_scale,
      reported_count_for_inner_dot > 0 ~
      size_mm_from_area(
        outer_area_pt2 * pmin(reported_count_for_inner_dot / pmax(total_concrete_drug_count, 1), 1)
      ) * reported_inner_scale,
      TRUE ~ 0
    ),
    ring_size_mm = outer_size_mm,
    exploratory_outer_ring = reported_count_for_inner_dot == 0 &
      !prioritized_outer_ring &
      therapeutic_display_tier == "biologically_plausible" &
      targetability_z >= exploratory_z_threshold,
    recommendation_ring_type = case_when(
      prioritized_outer_ring ~ "clinical_reported_prioritized",
      exploratory_outer_ring ~ "exploratory_no_report",
      TRUE ~ "none"
    ),
    exploratory_recommendation_reason = if_else(
      exploratory_outer_ring,
      paste0(
        "No curated reported concrete-drug evidence; therapeutic_display_tier=biologically_plausible; ",
        "targetability_z=", round(targetability_z, 3),
        " >= ", exploratory_z_threshold,
        "; n_cell_states=", n_cell_states,
        "; total_concrete_drug_count=", total_concrete_drug_count,
        "."
      ),
      ""
    )
  )

if (any(is.na(plot_tab$axis_index)) || any(is.na(plot_tab$y))) {
  stop("Some disease or drug_axis values are absent from the fixed plotting order.")
}

write_tsv(plot_tab, out_plot_source)

exploratory_audit <- plot_tab |>
  transmute(
    disease,
    drug_axis,
    drug_class,
    recommendation_ring_type,
    clinical_reported_prioritized = prioritized_outer_ring,
    exploratory_no_report = exploratory_outer_ring,
    reported_count_for_inner_dot,
    prioritized_drugs_strict,
    reported_drugs_curated,
    therapeutic_display_tier,
    therapeutic_priority_weight,
    targetability_z,
    flow_value,
    n_cell_states,
    cell_states,
    total_concrete_drug_count,
    all_concrete_drugs,
    therapeutic_display_reason,
    exploratory_recommendation_reason,
    evidence_directions,
    evidence_match_levels,
    evidence_sources_strict_prioritized
  ) |>
  arrange(
    factor(recommendation_ring_type, levels = c("clinical_reported_prioritized", "exploratory_no_report", "none")),
    desc(targetability_z),
    disease,
    drug_axis
  )
write_tsv(exploratory_audit, out_exploratory_audit)

axis_meta_for_plot <- axis_meta |>
  distinct(drug_axis, drug_axis_label, drug_class) |>
  mutate(
    drug_axis_raw = drug_axis,
    drug_axis_label = axis_plot_label(drug_axis_raw)
  ) |>
  mutate(axis_index = match(drug_axis, axis_order)) |>
  filter(!is.na(axis_index)) |>
  arrange(axis_index)

class_spans <- axis_meta_for_plot |>
  mutate(drug_class = factor(drug_class, levels = class_order)) |>
  group_by(drug_class) |>
  summarise(
    xmin = min(axis_index) - 0.5,
    xmax = max(axis_index) + 0.5,
    xmid = mean(range(axis_index)),
    .groups = "drop"
  ) |>
  filter(!is.na(drug_class)) |>
  arrange(drug_class) |>
  mutate(
    fill_color = class_colors[as.character(drug_class)],
    label_color = class_colors[as.character(drug_class)],
    label = class_labels[as.character(drug_class)]
  )

axis_labels <- axis_meta_for_plot$drug_axis_label
names(axis_labels) <- axis_meta_for_plot$axis_index

x_axis_label_df <- axis_meta_for_plot |>
  mutate(
    x = axis_index,
    y = 0.18,
    label = drug_axis_label,
    label_color = class_colors[as.character(drug_class)]
  )

y_axis_label_df <- tibble(
  x = 0.36,
  y = seq_along(disease_order_top),
  label = rev(disease_order_top),
  label_color = disease_colors[rev(disease_order_top)]
)

colorbar_xmin <- length(axis_order) + 0.82
colorbar_xmax <- length(axis_order) + 1.22
colorbar_ymin <- 0.5
colorbar_ymax <- length(disease_order_top) + 0.5
colorbar_n <- 240
colorbar_df <- tibble(
  i = seq_len(colorbar_n),
  ymin = colorbar_ymin + (i - 1) / colorbar_n * (colorbar_ymax - colorbar_ymin),
  ymax = colorbar_ymin + i / colorbar_n * (colorbar_ymax - colorbar_ymin),
  value = -2.5 + (i - 0.5) / colorbar_n * 5
) |>
  mutate(fill_color = color_for_z(value))

colorbar_ticks <- tibble(value = c(-2, 0, 2)) |>
  mutate(
    y = colorbar_ymin + (value + 2.5) / 5 * (colorbar_ymax - colorbar_ymin),
    label = as.character(value)
  )

legend_title_x <- length(axis_order) + 2.35
legend_dot_x <- length(axis_order) + 2.72

legend_total <- tibble(
  x = legend_dot_x,
  y = length(disease_order_top) - c(0.8, 1.55, 2.3),
  n = c(1, 2, max_total),
  size_mm = size_mm_from_count(n, max_total),
  label = paste0(n, " drugs")
)

reported_breaks <- c(1, 2, max(summary_tab$reported_count_for_inner_dot, na.rm = TRUE))
reported_breaks <- sort(unique(reported_breaks[reported_breaks > 0]))
legend_reported <- tibble(
  x = legend_dot_x,
  y = length(disease_order_top) - 4.45 - seq_along(reported_breaks) * 0.75 + 0.75,
  n = reported_breaks,
  size_mm = size_mm_from_count(n, max_total) * reported_inner_scale,
  label = paste0(n, " reported")
)

legend_ring <- tibble(
  x = legend_dot_x,
  y = length(disease_order_top) - 8.0,
  size_mm = size_mm_from_count(2, max_total),
  label = "prioritized"
)

legend_exploratory <- tibble(
  x = legend_dot_x,
  y = length(disease_order_top) - 9.75,
  size_mm = size_mm_from_count(2, max_total),
  label = "exploratory"
)

legend_concentric <- tibble(
  x = legend_dot_x,
  y = length(disease_order_top) - 11.45,
  outer_size_mm = size_mm_from_count(2, max_total),
  inner_size_mm = size_mm_from_count(1, max_total) * reported_inner_scale,
  label = "ring + reported"
)

p <- ggplot(plot_tab, aes(x = axis_index, y = y)) +
  geom_rect(
    data = class_spans,
    aes(xmin = xmin, xmax = xmax, ymin = 0.5, ymax = length(disease_order_top) + 0.5),
    inherit.aes = FALSE,
    fill = class_spans$fill_color,
    alpha = 0.16,
    color = NA
  ) +
  geom_vline(
    data = class_spans,
    aes(xintercept = xmin),
    inherit.aes = FALSE,
    color = "#8A8A8A",
    linewidth = 0.35,
    alpha = 0.75
  ) +
  geom_vline(
    data = class_spans,
    aes(xintercept = xmax),
    inherit.aes = FALSE,
    color = "#8A8A8A",
    linewidth = 0.35,
    alpha = 0.75
  ) +
  geom_text(
    data = class_spans,
    aes(
      x = xmid,
      y = length(disease_order_top) + 0.98,
      label = label
    ),
    inherit.aes = FALSE,
    color = class_spans$label_color,
    family = font_family,
    fontface = "plain",
    size = 3.4,
    lineheight = 0.82
  ) +
  geom_point(
    aes(size = outer_size_mm, color = targetability_color),
    shape = 16,
    alpha = 0.95
  ) +
  geom_point(
    data = plot_tab |> filter(reported_count_for_inner_dot > 0),
    aes(x = axis_index, y = y, size = inner_size_mm),
    inherit.aes = FALSE,
    shape = 16,
    color = reported_marker_color,
    alpha = reported_marker_alpha
  ) +
  geom_point(
    data = plot_tab |> filter(exploratory_outer_ring),
    aes(x = axis_index, y = y, size = ring_size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = "#7A7A7A",
    stroke = 0.5,
    alpha = 0.95
  ) +
  geom_point(
    data = plot_tab |> filter(prioritized_outer_ring),
    aes(x = axis_index, y = y, size = ring_size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = prioritized_ring_color,
    stroke = prioritized_ring_stroke
  ) +
  geom_text(
    aes(label = ""),
    size = 0
  ) +
  geom_rect(
    data = colorbar_df,
    aes(
      xmin = colorbar_xmin,
      xmax = colorbar_xmax,
      ymin = ymin,
      ymax = ymax,
      fill = fill_color
    ),
    inherit.aes = FALSE,
    color = NA
  ) +
  annotate(
    "rect",
    xmin = colorbar_xmin,
    xmax = colorbar_xmax,
    ymin = colorbar_ymin,
    ymax = colorbar_ymax,
    fill = NA,
    color = "#555555",
    linewidth = 0.35
  ) +
  geom_segment(
    data = colorbar_ticks,
    aes(
      x = colorbar_xmin,
      xend = colorbar_xmax,
      y = y,
      yend = y
    ),
    inherit.aes = FALSE,
    color = "white",
    linewidth = 0.35
  ) +
  geom_text(
    data = colorbar_ticks,
    aes(x = colorbar_xmax + 0.25, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    vjust = 0.5,
    family = font_family,
    fontface = "plain",
    size = 3.15,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = colorbar_xmax + 0.72,
    y = mean(c(colorbar_ymin, colorbar_ymax)),
    label = "Relative targetability z-score",
    angle = 90,
    family = font_family,
    fontface = "plain",
    size = 3.15,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = legend_title_x,
    y = length(disease_order_top) + 0.18,
    label = "Concrete drugs",
    hjust = 0,
    family = font_family,
    fontface = "plain",
    size = 3.05,
    color = "#222222"
  ) +
  geom_point(
    data = legend_total,
    aes(x = x, y = y, size = size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = "white",
    color = "#222222",
    stroke = 0.25
  ) +
  geom_text(
    data = legend_total,
    aes(x = x + 0.42, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    family = font_family,
    size = 3.05,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = legend_title_x,
    y = length(disease_order_top) - 3.65,
    label = "Reported drugs",
    hjust = 0,
    family = font_family,
    fontface = "plain",
    size = 3.25,
    color = "#222222"
  ) +
  geom_point(
    data = legend_reported,
    aes(x = x, y = y, size = size_mm),
    inherit.aes = FALSE,
    shape = 16,
    color = reported_marker_color,
    alpha = reported_marker_alpha
  ) +
  geom_text(
    data = legend_reported,
    aes(x = x + 0.42, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    family = font_family,
    size = 3.05,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = legend_title_x,
    y = length(disease_order_top) - 7.35,
    label = "Reported prioritized",
    hjust = 0,
    family = font_family,
    fontface = "plain",
    size = 3.25,
    color = "#222222"
  ) +
  geom_point(
    data = legend_ring,
    aes(x = x, y = y, size = size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = prioritized_ring_color,
    stroke = prioritized_ring_stroke
  ) +
  geom_text(
    data = legend_ring,
    aes(x = x + 0.42, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    family = font_family,
    size = 3.05,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = legend_title_x,
    y = length(disease_order_top) - 9.1,
    label = "Exploratory no report",
    hjust = 0,
    family = font_family,
    fontface = "plain",
    size = 3.25,
    color = "#222222"
  ) +
  geom_point(
    data = legend_exploratory,
    aes(x = x, y = y, size = size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = "#7A7A7A",
    stroke = 0.5
  ) +
  geom_text(
    data = legend_exploratory,
    aes(x = x + 0.42, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    family = font_family,
    size = 3.05,
    color = "#222222"
  ) +
  annotate(
    "text",
    x = legend_title_x,
    y = length(disease_order_top) - 10.8,
    label = "Concentric example",
    hjust = 0,
    family = font_family,
    fontface = "plain",
    size = 3.05,
    color = "#222222"
  ) +
  geom_point(
    data = legend_concentric,
    aes(x = x, y = y, size = outer_size_mm),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = prioritized_ring_color,
    stroke = prioritized_ring_stroke
  ) +
  geom_point(
    data = legend_concentric,
    aes(x = x, y = y, size = inner_size_mm),
    inherit.aes = FALSE,
    shape = 16,
    color = reported_marker_color,
    alpha = reported_marker_alpha
  ) +
  geom_text(
    data = legend_concentric,
    aes(x = x + 0.42, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 0,
    family = font_family,
    size = 3.05,
    color = "#222222"
  ) +
  geom_text(
    data = y_axis_label_df,
    aes(x = x, y = y, label = label),
    inherit.aes = FALSE,
    hjust = 1,
    vjust = 0.5,
    family = font_family,
    fontface = "plain",
    size = 3.7,
    color = y_axis_label_df$label_color
  ) +
  geom_text(
    data = x_axis_label_df,
    aes(x = x, y = y, label = label),
    inherit.aes = FALSE,
    angle = 45,
    hjust = 1,
    vjust = 1,
    family = font_family,
    fontface = "plain",
    size = 3.35,
    color = x_axis_label_df$label_color
  ) +
  scale_size_identity() +
  scale_fill_identity() +
  scale_color_identity() +
  scale_x_continuous(
    breaks = seq_along(axis_order),
    labels = rep("", length(axis_order)),
    expand = expansion(mult = 0, add = 0)
  ) +
  scale_y_continuous(
    breaks = seq_along(disease_order_top),
    labels = rep("", length(disease_order_top)),
    expand = expansion(mult = 0, add = 0)
  ) +
  coord_cartesian(
    xlim = c(0.5, length(axis_order) + 0.5),
    ylim = c(0.5, length(disease_order_top) + 0.5),
    clip = "off"
  ) +
  labs(
    title = "Disease-level ChEMBL drug-axis targetability and curated reported evidence",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_family = font_family, base_size = 8.5) +
  theme(
    text = element_text(family = font_family),
    plot.title = element_text(face = "plain", size = 13, hjust = 0.5, margin = margin(b = 32)),
    axis.text.x = element_blank(),
    axis.text.y = element_blank(),
    axis.ticks = element_blank(),
    panel.grid.major = element_line(color = "grey88", linewidth = 0.35),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(fill = NA, color = "#1F1F1F", linewidth = 0.35),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "transparent", color = NA),
    legend.background = element_rect(fill = "transparent", color = NA),
    legend.box.background = element_rect(fill = "transparent", color = NA),
    legend.key = element_rect(fill = "transparent", color = NA),
    legend.position = "none",
    legend.title = element_text(face = "plain", size = 9.5, angle = 90),
    legend.text = element_text(size = 9),
    plot.margin = margin(t = 54, r = 168, b = 128, l = 148)
  )

ggsave(out_pdf, p, width = 13.2, height = 7.44, device = cairo_pdf, bg = "transparent")
ggsave(out_png, p, width = 13.2, height = 7.44, device = ragg::agg_png, dpi = 430, bg = "transparent")

notes <- c(
  "# Disease drug-axis targetability and curated reported evidence — encoding notes",
  "",
  paste0("Source disease-axis table: `", source_table, "`"),
  paste0("Curated literature evidence table: `", curation_table, "`"),
  paste0("Disease-axis summary output: `", out_summary, "`"),
  paste0("Plot source output: `", out_plot_source, "`"),
  paste0("Exploratory recommendation audit output: `", out_exploratory_audit, "`"),
  paste0("PDF output: `", out_pdf, "`"),
  paste0("PNG output: `", out_png, "`"),
  "",
  "Encoding used in this replot:",
  "",
  "- Dot fill: z-score of log1p(flow_value), clipped to [-2.5, 2.5].",
  "- Outer dot area: total concrete ChEMBL drug count via a direct-count area function.",
  "- Inner dark dot area: curated reported concrete drug count, scaled by reported/total drug fraction and reduced for readability.",
  "- External black ring: strict clinical/literature reported prioritized evidence from the literature-reviewed curation table.",
  paste0(
    "- External grey ring: exploratory no-report candidate, requiring no curated reported concrete-drug evidence, ",
    "therapeutic_display_tier == biologically_plausible, and targetability_z >= ",
    exploratory_z_threshold,
    "."
  ),
  "- Unringed dots should not be read as recommendations; they remain targetability/background signal only.",
  "",
  paste0("Total disease-axis entries: ", nrow(summary_tab)),
  paste0("Entries with curated reported drugs: ", sum(summary_tab$reported_count_for_inner_dot > 0)),
  paste0("Entries with clinical reported prioritized black rings: ", sum(plot_tab$prioritized_outer_ring)),
  paste0("Entries with exploratory no-report grey rings: ", sum(plot_tab$exploratory_outer_ring)),
  paste0("Maximum concrete drug count: ", max_total),
  paste0("Maximum curated reported drug count: ", max(summary_tab$reported_count_for_inner_dot))
)
writeLines(notes, out_notes)

message("Wrote: ", out_summary)
message("Wrote: ", out_plot_source)
message("Wrote: ", out_exploratory_audit)
message("Wrote: ", out_pdf)
message("Wrote: ", out_png)
