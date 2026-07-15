#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(ggplot2)
  library(cowplot)
  library(scales)
  library(stringr)
})

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
if (is.na(script_path)) {
  script_dir <- getwd()
} else {
  script_dir <- dirname(normalizePath(script_path))
}

default_anno <- file.path(HOCA_DATA, "HOCA/HOCA/Fig1/data_overview/metadata_completeness/sample_metadata_healthy_disease.csv")
default_colors <- file.path(HOCA_DATA, "HOCA/HOCA/Fig1/data_overview/tier3_tier5_colors.csv")
default_outdir <- script_dir

parse_args <- function(args) {
  parsed <- list(
    anno = default_anno,
    colors = default_colors,
    outdir = default_outdir,
    prefix = "Data_condition_log_all_merged_healthy_disease"
  )

  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) {
      stop("Unexpected argument: ", key)
    }
    if (i == length(args)) {
      stop("Missing value for argument: ", key)
    }
    value <- args[[i + 1]]
    name <- substring(key, 3)
    if (name == "anno") parsed$anno <- value
    else if (name == "colors") parsed$colors <- value
    else if (name == "outdir") parsed$outdir <- value
    else if (name == "prefix") parsed$prefix <- value
    else stop("Unknown argument: ", key)
    i <- i + 2
  }
  parsed
}

resolve_one_file <- function(path_pattern) {
  matches <- Sys.glob(path_pattern)
  if (length(matches) == 0) {
    stop("File not found: ", path_pattern)
  }
  matches[[1]]
}

normalise_missing <- function(x) {
  x <- str_squish(as.character(x))
  x[x %in% c("", "na", "NA", "N/A", "n/a", "--", "-")] <- NA_character_
  x
}

read_color_file <- function(path) {
  colors <- fread(path, data.table = FALSE)
  names(colors)[names(colors) %in% c("", "V1", "X")] <- "label"
  if (!all(c("label", "color", "tier") %in% names(colors))) {
    if (ncol(colors) >= 3) {
      colors <- colors[, seq_len(3)]
      names(colors) <- c("label", "color", "tier")
    } else {
      stop("Color file must contain label/color/tier columns, or equivalent first 3 columns.")
    }
  }
  colors %>%
    mutate(
      label = normalise_missing(label),
      tier = tolower(normalise_missing(tier)),
      color = normalise_missing(color)
    ) %>%
    filter(!is.na(label), !is.na(color), !is.na(tier))
}

make_color_map <- function(colors, tier_name) {
  subset <- colors %>% filter(tier == tier_name)
  setNames(subset$color, subset$label)
}

shade_color <- function(hex, amount, toward = c("white", "black")) {
  toward <- match.arg(toward)
  rgb <- grDevices::col2rgb(hex) / 255
  target <- if (toward == "white") matrix(1, nrow = 3, ncol = ncol(rgb)) else matrix(0, nrow = 3, ncol = ncol(rgb))
  out <- rgb + (target - rgb) * amount
  grDevices::rgb(out[1, ], out[2, ], out[3, ])
}

format_count_label <- function(x) {
  ifelse(
    x >= 1e6,
    paste0(round(x / 1e6, 1), "M"),
    ifelse(x >= 1e3, paste0(round(x / 1e3, 1), "K"), as.character(x))
  )
}

pt_per_mm <- 72.27 / 25.4

add_text_pt <- function(size_mm, pt_delta = 0) {
  size_mm + pt_delta / pt_per_mm
}

transparent_theme <- function(enabled = FALSE) {
  if (!enabled) {
    return(theme())
  }
  theme(
    plot.background = element_rect(fill = "transparent", color = NA),
    panel.background = element_rect(fill = "transparent", color = NA),
    legend.background = element_rect(fill = "transparent", color = NA),
    legend.box.background = element_rect(fill = "transparent", color = NA)
  )
}

is_healthy_sample <- function(df) {
  is_normal <- function(col) {
    if (!col %in% names(df)) {
      return(rep(FALSE, nrow(df)))
    }
    df[[col]] == "Normal"
  }
  normal_flag <- is_normal("Disease_level2") |
    is_normal("harmonizing_disease_name") |
    is_normal("t2_disease_status")
  if ("sampled_site_condition" %in% names(df)) {
    site_flag <- df$sampled_site_condition == "healthy"
  } else {
    site_flag <- rep(FALSE, nrow(df))
  }
  normal_flag | site_flag
}

count_distinct_by_tier <- function(anno, tier_col, id_col, label) {
  anno %>%
    filter(!is.na(.data[[tier_col]]), !is.na(.data[[id_col]])) %>%
    distinct(.data[[tier_col]], .data[[id_col]]) %>%
    count(.data[[tier_col]], name = "Number") %>%
    rename(Tier = 1) %>%
    mutate(Metric = label)
}

count_cells_by_tier <- function(anno, tier_col) {
  anno %>%
    filter(!is.na(.data[[tier_col]])) %>%
    count(.data[[tier_col]], name = "Number") %>%
    rename(Tier = 1) %>%
    mutate(Metric = "Cell Number")
}

build_summary <- function(anno, tier_col) {
  bind_rows(
    count_distinct_by_tier(anno, tier_col, "study", "Study Number"),
    count_distinct_by_tier(anno, tier_col, "donor_id", "Donor Number"),
    count_distinct_by_tier(anno, tier_col, "study_sample", "Sample Number"),
    count_cells_by_tier(anno, tier_col)
  )
}

count_id_status_by_tier <- function(sample_level, id_col, metric_name) {
  sample_level %>%
    filter(!is.na(Tier), !is.na(.data[[id_col]]), !is.na(sample_status)) %>%
    group_by(Tier, ID = .data[[id_col]]) %>%
    summarise(Status = ifelse(any(sample_status == "Disease"), "Disease", "Healthy"), .groups = "drop") %>%
    count(Tier, Status, name = "Number") %>%
    mutate(Metric = metric_name)
}

build_status_summary <- function(anno) {
  sample_level <- anno %>%
    filter(!is.na(tier_3), !is.na(study_sample), !is.na(sample_status)) %>%
    distinct(
      Tier = tier_3,
      study,
      donor_id,
      study_sample,
      sample_status
    )

  bind_rows(
    count_id_status_by_tier(sample_level, "study", "Study Number"),
    count_id_status_by_tier(sample_level, "donor_id", "Donor Number"),
    count_id_status_by_tier(sample_level, "study_sample", "Sample Number"),
    anno %>%
      filter(!is.na(tier_3), !is.na(sample_status)) %>%
      count(Tier = tier_3, Status = sample_status, name = "Number") %>%
      mutate(Metric = "Cell Number")
  )
}

stacked_status_panel <- function(
  status_df,
  metric_name,
  levels,
  color_map,
  show_y = TRUE,
  base_size = 10,
  text_delta_pt = 0,
  transparent = FALSE
) {
  base <- expand.grid(
    Tier = levels,
    Status = c("Healthy", "Disease"),
    stringsAsFactors = FALSE
  )
  metric_df <- status_df %>%
    filter(Metric == metric_name) %>%
    select(Tier, Status, Number)

  df <- base %>%
    left_join(metric_df, by = c("Tier", "Status")) %>%
    mutate(Number = ifelse(is.na(Number), 0L, Number)) %>%
    group_by(Tier) %>%
    arrange(match(Status, c("Healthy", "Disease")), .by_group = TRUE) %>%
    mutate(
      xmin = lag(cumsum(Number), default = 0),
      xmax = xmin + Number,
      y = as.numeric(factor(Tier, levels = rev(levels))),
      fill_id = paste(Tier, Status, sep = "__")
    ) %>%
    ungroup()

  df <- df %>%
    mutate(
      xmin_plot = xmin,
      xmax_plot = xmax,
      xmid_plot = (xmin_plot + xmax_plot) / 2,
      segment_width = xmax_plot - xmin_plot,
      label_color = ifelse(Status == "Healthy", "white", "black"),
      SegmentLabel = as.character(Number)
    )

  totals <- df %>%
    group_by(Tier, y) %>%
    summarise(
      Total = sum(Number),
      TotalPlot = max(xmax_plot),
      .groups = "drop"
    ) %>%
    mutate(
      LabelX = TotalPlot + max(TotalPlot, na.rm = TRUE) * 0.02,
      TotalLabel = as.character(Total)
    )

  label_threshold <- max(totals$TotalPlot, na.rm = TRUE) * 0.035
  segment_labels <- df %>%
    filter(Number > 0, segment_width >= label_threshold)

  fill_values <- unlist(lapply(levels, function(tier) {
    base_col <- color_map[[tier]]
    c(
      setNames(shade_color(base_col, 0.25, "black"), paste(tier, "Healthy", sep = "__")),
      setNames(shade_color(base_col, 0.45, "white"), paste(tier, "Disease", sep = "__"))
    )
  }))

  ggplot(df, aes(y = y)) +
    geom_rect(
      aes(xmin = xmin_plot, xmax = xmax_plot, ymin = y - 0.45, ymax = y + 0.45, fill = fill_id),
      color = NA
    ) +
    geom_text(
      data = segment_labels,
      aes(x = xmid_plot, label = SegmentLabel, color = label_color),
      size = add_text_pt(2.8, text_delta_pt),
      show.legend = FALSE
    ) +
    geom_text(
      data = totals,
      aes(x = LabelX, label = TotalLabel),
      size = add_text_pt(3, text_delta_pt),
      hjust = 0,
      color = "black"
    ) +
    scale_fill_manual(values = fill_values, drop = FALSE) +
    scale_color_identity() +
    scale_y_continuous(
      breaks = seq_along(rev(levels)),
      labels = rev(levels),
      expand = expansion(add = 0.55)
    ) +
    scale_x_continuous(breaks = pretty_breaks(), expand = expansion(mult = c(0.01, 0.18))) +
    coord_cartesian(clip = "off") +
    ggtitle(metric_name) +
    theme_bw(base_size = base_size) +
    theme(
      legend.position = "none",
      plot.title = element_text(hjust = 0.5),
      panel.grid = element_blank(),
      axis.text.y = if (show_y) element_text(color = "black") else element_blank(),
      axis.title.y = element_blank(),
      plot.margin = margin(5.5, 18, 5.5, ifelse(show_y, 24, 5.5))
    ) +
    transparent_theme(transparent) +
    xlab("Number") +
    ylab(NULL)
}

cell_percent_panel <- function(
  status_df,
  levels,
  color_map,
  show_y = FALSE,
  base_size = 10,
  text_delta_pt = 0,
  transparent = FALSE
) {
  base <- expand.grid(
    Tier = levels,
    Status = c("Healthy", "Disease"),
    stringsAsFactors = FALSE
  )
  metric_df <- status_df %>%
    filter(Metric == "Cell Number") %>%
    select(Tier, Status, Number)

  df <- base %>%
    left_join(metric_df, by = c("Tier", "Status")) %>%
    mutate(Number = ifelse(is.na(Number), 0L, Number)) %>%
    group_by(Tier) %>%
    arrange(match(Status, c("Healthy", "Disease")), .by_group = TRUE) %>%
    mutate(
      Total = sum(Number),
      Percent = ifelse(Total > 0, Number / Total, 0),
      xmin = lag(cumsum(Percent), default = 0),
      xmax = xmin + Percent,
      xmid = (xmin + xmax) / 2,
      y = as.numeric(factor(Tier, levels = rev(levels))),
      fill_id = paste(Tier, Status, sep = "__"),
      PercentLabel = paste0(round(Percent * 100, 1), "%"),
      CountLabel = format_count_label(Number),
      Label = paste0(PercentLabel, "\n", CountLabel),
      label_color = ifelse(Status == "Healthy", "white", "black")
    ) %>%
    ungroup()

  totals <- df %>%
    group_by(Tier, y) %>%
    summarise(Total = max(Total), .groups = "drop") %>%
    mutate(TotalLabel = format_count_label(Total))

  label_percent_threshold <- ifelse(text_delta_pt > 0, 0.12, 0.075)
  segment_labels <- df %>%
    filter(Number > 0, Percent >= label_percent_threshold)

  fill_values <- unlist(lapply(levels, function(tier) {
    base_col <- color_map[[tier]]
    c(
      setNames(shade_color(base_col, 0.25, "black"), paste(tier, "Healthy", sep = "__")),
      setNames(shade_color(base_col, 0.45, "white"), paste(tier, "Disease", sep = "__"))
    )
  }))

  x_limit_right <- ifelse(text_delta_pt > 0, 1.34, 1.18)

  ggplot(df, aes(y = y)) +
    geom_rect(
      aes(xmin = xmin, xmax = xmax, ymin = y - 0.45, ymax = y + 0.45, fill = fill_id),
      color = NA
    ) +
    geom_text(
      data = segment_labels,
      aes(x = xmid, label = Label, color = label_color),
      size = add_text_pt(2.45, text_delta_pt),
      lineheight = 0.9,
      show.legend = FALSE
    ) +
    geom_text(
      data = totals,
      aes(x = 1.03, y = y, label = TotalLabel),
      inherit.aes = FALSE,
      hjust = 0,
      size = add_text_pt(3, text_delta_pt),
      color = "black"
    ) +
    annotate(
      "text",
      x = Inf,
      y = Inf,
      label = "dark = Healthy; light = Disease",
      hjust = 1,
      vjust = 1.4,
      size = add_text_pt(2.8, text_delta_pt),
      color = "grey20"
    ) +
    scale_fill_manual(values = fill_values, drop = FALSE) +
    scale_color_identity() +
    scale_y_continuous(
      breaks = seq_along(rev(levels)),
      labels = rev(levels),
      expand = expansion(add = 0.55)
    ) +
    scale_x_continuous(
      breaks = seq(0, 1, by = 0.25),
      labels = percent_format(accuracy = 1),
      limits = c(0, x_limit_right),
      expand = expansion(mult = c(0, 0))
    ) +
    ggtitle("Cell Number Composition") +
    theme_bw(base_size = base_size) +
    theme(
      legend.position = "none",
      plot.title = element_text(hjust = 0.5),
      panel.grid = element_blank(),
      axis.text.y = if (show_y) element_text(color = "black") else element_blank(),
      axis.title.y = element_blank(),
      plot.margin = margin(5.5, 18, 5.5, ifelse(show_y, 24, 5.5))
    ) +
    transparent_theme(transparent) +
    xlab("Cell proportion") +
    ylab(NULL)
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
anno_file <- resolve_one_file(args$anno)
color_file <- resolve_one_file(args$colors)
dir.create(args$outdir, recursive = TRUE, showWarnings = FALSE)

message("Reading annotation: ", anno_file)
anno <- fread(anno_file, data.table = FALSE)
colors <- read_color_file(color_file)

for (col in c(
  "tier_3", "study", "donor_id", "sample_id_raw", "Disease_level1", "Disease_level2",
  "Disease_level3", "Disease_level4", "Disease_level5", "harmonizing_disease_name",
  "harmonizing_disease_level2", "t2_disease_status", "sampled_site_condition"
)) {
  if (col %in% names(anno)) {
    anno[[col]] <- normalise_missing(anno[[col]])
  }
}

required <- c("tier_3", "study", "donor_id", "sample_id_raw")
missing_required <- setdiff(required, names(anno))
if (length(missing_required) > 0) {
  stop("Missing required columns: ", paste(missing_required, collapse = ", "))
}

anno <- anno %>%
  mutate(
    study_sample = paste(study, sample_id_raw, sep = "__"),
    sample_status = ifelse(is_healthy_sample(.), "Healthy", "Disease")
  )

tier3_color_map <- make_color_map(colors, "tier3")

summary_df <- build_summary(anno, "tier_3")
status_summary_df <- build_status_summary(anno)
study_levels <- summary_df %>%
  filter(Metric == "Study Number") %>%
  arrange(desc(Number), Tier) %>%
  pull(Tier)

missing_colors <- setdiff(study_levels, names(tier3_color_map))
if (length(missing_colors) > 0) {
  fallback <- setNames(hue_pal()(length(missing_colors)), missing_colors)
  tier3_color_map <- c(tier3_color_map, fallback)
}
tier3_color_map <- tier3_color_map[study_levels]

summary_out <- file.path(args$outdir, paste0(args$prefix, "_summary.tsv"))
status_out <- file.path(args$outdir, paste0(args$prefix, "_status_summary.tsv"))
sample_out <- file.path(args$outdir, paste0(args$prefix, "_sample_status_summary.tsv"))
write.table(summary_df, summary_out, sep = "\t", quote = FALSE, row.names = FALSE)
write.table(status_summary_df, status_out, sep = "\t", quote = FALSE, row.names = FALSE)
write.table(
  status_summary_df %>% filter(Metric == "Sample Number") %>% select(Tier, Status, Number),
  sample_out,
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)

message("Building plot.")
percent_base_size <- 13
percent_text_delta_pt <- 3
p1_percent <- stacked_status_panel(
  status_summary_df, "Study Number", study_levels, tier3_color_map,
  show_y = TRUE, base_size = percent_base_size, text_delta_pt = percent_text_delta_pt, transparent = TRUE
)
p2_percent <- stacked_status_panel(
  status_summary_df, "Donor Number", study_levels, tier3_color_map,
  show_y = FALSE, base_size = percent_base_size, text_delta_pt = percent_text_delta_pt, transparent = TRUE
)
p3_percent <- stacked_status_panel(
  status_summary_df, "Sample Number", study_levels, tier3_color_map,
  show_y = FALSE, base_size = percent_base_size, text_delta_pt = percent_text_delta_pt, transparent = TRUE
)
p4_percent <- cell_percent_panel(
  status_summary_df, study_levels, tier3_color_map,
  show_y = FALSE, base_size = percent_base_size, text_delta_pt = percent_text_delta_pt, transparent = TRUE
)

combined_percent <- plot_grid(
  p1_percent, p2_percent, p3_percent, p4_percent,
  nrow = 1, rel_widths = c(2.2, 1.35, 1.5, 1.85)
) +
  transparent_theme(TRUE)

pdf_out <- file.path(args$outdir, paste0(args$prefix, ".pdf"))
png_out <- file.path(args$outdir, paste0(args$prefix, ".png"))
ggsave(pdf_out, combined_percent, height = 6, width = 15.8, bg = "transparent")
ggsave(png_out, combined_percent, height = 6, width = 15.8, dpi = 300, bg = "transparent")

message("Wrote ", pdf_out)
message("Wrote ", png_out)
message("Wrote ", summary_out)
message("Wrote ", status_out)
message("Wrote ", sample_out)
