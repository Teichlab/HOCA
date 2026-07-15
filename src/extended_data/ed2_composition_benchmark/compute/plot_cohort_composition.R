#!/usr/bin/env Rscript
HOCA_DATA <- Sys.getenv("HOCA_DATA", unset = "data")


suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(ggplot2)
  library(cowplot)
  library(scales)
  library(stringr)
  library(rcartocolor)
})

default_anno <- file.path(HOCA_DATA, "HOCA/HOCA/Fig1/data_overview/metadata_completeness/sample_metadata_healthy_disease.csv")
default_colors <- file.path(HOCA_DATA, "HOCA/HOCA/Fig1/data_overview/tier3_tier5_colors.csv")
default_outdir <- file.path(HOCA_DATA, "HOCA/HOCA/Fig1/data_overview/barplot/barplot/plot")

parse_args <- function(args) {
  parsed <- list(
    anno = default_anno,
    colors = default_colors,
    outdir = default_outdir,
    normal_only = FALSE
  )

  if (length(args) == 0) {
    return(parsed)
  }

  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) {
      stop("Unexpected argument: ", key)
    }
    name <- substring(key, 3)
    if (name %in% c("normal-only")) {
      parsed$normal_only <- TRUE
      i <- i + 1
    } else {
      if (i == length(args)) {
        stop("Missing value for argument: ", key)
      }
      value <- args[[i + 1]]
      if (name == "anno") parsed$anno <- value
      else if (name == "colors") parsed$colors <- value
      else if (name == "outdir") parsed$outdir <- value
        else stop("Unknown argument: ", key)
      i <- i + 2
    }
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

ordered_levels <- function(values, color_map) {
  present <- unique(values[!is.na(values)])
  c(intersect(names(color_map), present), setdiff(sort(present), names(color_map)))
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
  if (!tier_col %in% names(anno)) {
    stop("Missing required tier column: ", tier_col)
  }
  if (!"study_sample" %in% names(anno) && all(c("study", "sample_id_raw") %in% names(anno))) {
    anno$study_sample <- paste(anno$study, anno$sample_id_raw, sep = "_")
  }

  parts <- list()
  if ("study" %in% names(anno)) {
    parts[[length(parts) + 1]] <- count_distinct_by_tier(anno, tier_col, "study", "Study Number")
  }
  if ("donor_id" %in% names(anno)) {
    parts[[length(parts) + 1]] <- count_distinct_by_tier(anno, tier_col, "donor_id", "Donor Number")
  }
  if ("study_sample" %in% names(anno)) {
    parts[[length(parts) + 1]] <- count_distinct_by_tier(anno, tier_col, "study_sample", "Sample Number")
  } else if ("sample_id_raw" %in% names(anno)) {
    parts[[length(parts) + 1]] <- count_distinct_by_tier(anno, tier_col, "sample_id_raw", "Sample Number")
  }
  parts[[length(parts) + 1]] <- count_cells_by_tier(anno, tier_col)

  bind_rows(parts)
}

bar_panel <- function(summary_df, metric_name, levels, color_map, show_y = TRUE, log10_y = FALSE) {
  df <- summary_df %>%
    filter(Metric == metric_name) %>%
    mutate(
      Tier = factor(Tier, levels = rev(levels)),
      Value = if (log10_y) log10(Number) else Number,
      hjust = ifelse(Value == max(Value, na.rm = TRUE), 1.1, -0.1)
    )

  ggplot(df, aes(x = Tier, y = Value, fill = Tier)) +
    geom_col() +
    coord_flip() +
    geom_text(aes(label = Number, hjust = hjust), size = 3, color = "black") +
    scale_fill_manual(values = color_map, na.value = "grey80", drop = FALSE) +
    scale_y_continuous(breaks = pretty_breaks()) +
    ggtitle(ifelse(log10_y, "log10 Cell Number", metric_name)) +
    theme_bw(base_size = 10) +
    theme(
      legend.position = "none",
      plot.title = element_text(hjust = 0.5),
      panel.grid = element_blank(),
      axis.text.y = if (show_y) element_text(color = "black") else element_blank(),
      axis.title.y = element_blank()
    ) +
    xlab(NULL) +
    ylab(NULL)
}

plot_condition_summary <- function(summary_df, levels, color_map, output_prefix, outdir) {
  metric_levels <- c("Study Number", "Donor Number", "Sample Number", "Cell Number")
  metric_levels <- metric_levels[metric_levels %in% unique(summary_df$Metric)]

  panels <- lapply(seq_along(metric_levels), function(i) {
    bar_panel(
      summary_df = summary_df,
      metric_name = metric_levels[[i]],
      levels = levels,
      color_map = color_map,
      show_y = i == 1,
      log10_y = metric_levels[[i]] == "Cell Number"
    )
  })

  combined <- plot_grid(plotlist = panels, nrow = 1, rel_widths = c(1.8, rep(1.1, length(panels) - 1)))
  ggsave(file.path(outdir, paste0(output_prefix, ".pdf")), combined, height = 6, width = 12.5)
}

plot_composition_bar <- function(anno, column, output_prefix, outdir, colors = NULL) {
  if (!column %in% names(anno)) {
    message("Skipping missing composition column: ", column)
    return(invisible(NULL))
  }

  df <- anno %>%
    mutate(value = normalise_missing(.data[[column]])) %>%
    count(value, name = "count") %>%
    filter(!is.na(value)) %>%
    mutate(
      percent = count / sum(count),
      label = paste0(value, " (", round(percent * 100, 1), "%)")
    )

  if (nrow(df) == 0) {
    return(invisible(NULL))
  }

  if (is.null(colors)) {
    colors <- hue_pal()(nrow(df))
    names(colors) <- df$label
    colors[grepl("^unknown|^Unknown", names(colors))] <- "#CCCCCC"
  } else if (!is.null(names(colors))) {
    if (all(df$label %in% names(colors))) {
      label_colors <- colors[df$label]
    } else {
      label_colors <- colors[df$value]
      missing <- is.na(label_colors)
      if (any(missing)) {
        fallback <- hue_pal()(sum(missing))
        label_colors[missing] <- fallback
      }
      names(label_colors) <- df$label
    }
    colors <- label_colors
  }

  p <- ggplot(df, aes(x = 1, y = percent, fill = label)) +
    geom_col(width = 0.6) +
    coord_flip() +
    scale_fill_manual(values = colors, name = column) +
    ggtitle(column) +
    theme_void(base_size = 11) +
    theme(
      plot.title = element_text(hjust = 0.5, size = 14),
      legend.title = element_text(size = 10),
      legend.text = element_text(size = 9)
    )

  ggsave(file.path(outdir, paste0(output_prefix, ".pdf")), p, height = 3, width = 8)
}

age_group_earth_colors <- function(anno) {
  df_plot <- as.data.frame(table(normalise_missing(anno$age_group)))
  colnames(df_plot) <- c("age_group", "count")
  df_plot <- df_plot %>% filter(!is.na(age_group))
  df_plot$percent <- df_plot$count / sum(df_plot$count)
  df_plot$label <- paste0(df_plot$age_group, " (", round(df_plot$percent * 100, 1), "%)")

  my_colors <- rev(carto_pal(7, "Earth"))
  my_colors <- colorRampPalette(my_colors)(nrow(df_plot))
  names(my_colors) <- df_plot$label
  my_colors[grepl("^unknown \\(", names(my_colors), ignore.case = TRUE)] <- "#cccccc"
  my_colors
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
anno_file <- resolve_one_file(args$anno)
color_file <- resolve_one_file(args$colors)
dir.create(args$outdir, recursive = TRUE, showWarnings = FALSE)

message("Reading annotation: ", anno_file)
anno <- fread(anno_file, data.table = FALSE)
colors <- read_color_file(color_file)

for (col in c("tier_3", "tier_5", "study", "donor_id", "sample_id_raw", "Disease_level2", "age_group", "age_group_harmonized", "sex_ontology_term_id")) {
  if (col %in% names(anno)) {
    anno[[col]] <- normalise_missing(anno[[col]])
  }
}

if ("age_group_harmonized" %in% names(anno)) {
  anno$age_group <- anno$age_group_harmonized
}

if (args$normal_only) {
  if (!"Disease_level2" %in% names(anno)) {
    stop("--normal-only requested, but Disease_level2 is missing.")
  }
  anno <- anno[which(anno$Disease_level2 == "Normal"), , drop = FALSE]
}

tier3_color_map <- make_color_map(colors, "tier3")
tier5_color_map <- make_color_map(colors, "tier5")

tier3_levels <- ordered_levels(anno$tier_3, tier3_color_map)
tier5_levels <- ordered_levels(anno$tier_5, tier5_color_map)

write.table(data.frame(Tier_3 = tier3_levels, color = tier3_color_map[tier3_levels]), file.path(args$outdir, "tier3_order_colors.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(Tier_5 = tier5_levels, color = tier5_color_map[tier5_levels]), file.path(args$outdir, "tier5_order_colors.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

message("Building Tier3 summary plots.")
tier3_summary <- build_summary(anno, "tier_3")
write.table(tier3_summary, file.path(args$outdir, "data_condition_tier3_summary.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
plot_condition_summary(tier3_summary, tier3_levels, tier3_color_map, "data_condition_tier3", args$outdir)

message("Building Tier5 summary plots.")
tier5_summary <- build_summary(anno, "tier_5")
write.table(tier5_summary, file.path(args$outdir, "data_condition_tier5_summary.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
plot_condition_summary(tier5_summary, tier5_levels, tier5_color_map, "data_condition_tier5", args$outdir)

message("Building composition plots.")
donor <- anno[!is.na(anno$donor_id) & !duplicated(anno$donor_id), ]
plot_composition_bar(donor, "age_group", "composition_age_group", args$outdir, colors = age_group_earth_colors(donor))
plot_composition_bar(donor, "sex_ontology_term_id", "composition_sex_ontology_term", args$outdir, colors = c(
  "PATO:0000383" = "#EE7989",
  "PATO:0000384" = "#4682B4",
  "unknown" = "#CCCCCC"
))

message("Done. Outputs written to: ", args$outdir)
