#!/usr/bin/env Rscript
# ─────────────────────────────────────────────────────────────────────
# Multi-species/multi-drug comparison plots in ggplot2
#
# Reads tidy CSVs exported by viz/export_to_r.py from a master_log.tsv
# that contains results across multiple species and antibiotics.
#
# Usage:
#   Rscript benchmark_comparison.R \
#     --fold-csv  r_data/tidy_fold_metrics.csv \
#     --summary-csv r_data/tidy_summary_metrics.csv \
#     --out figures/
# ─────────────────────────────────────────────────────────────────────

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(wesanderson)
})

args <- commandArgs(trailingOnly = TRUE)
fold_csv    <- "r_data/tidy_fold_metrics.csv"
summary_csv <- "r_data/tidy_summary_metrics.csv"
out_dir     <- "figures"

i <- 1
while (i <= length(args)) {
  if (args[i] == "--fold-csv")         { fold_csv    <- args[i + 1]; i <- i + 2 }
  else if (args[i] == "--summary-csv") { summary_csv <- args[i + 1]; i <- i + 2 }
  else if (args[i] == "--out")         { out_dir     <- args[i + 1]; i <- i + 2 }
  else { i <- i + 1 }
}

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
fold_df    <- read.csv(fold_csv, stringsAsFactors = FALSE)
summary_df <- read.csv(summary_csv, stringsAsFactors = FALSE)

abbrev_species <- function(s) {
  parts <- strsplit(gsub("_", " ", s), " ")[[1]]
  if (length(parts) >= 2) paste0(substr(parts[1], 1, 1), ". ", paste(parts[-1], collapse = " "))
  else s
}

fold_df$species_short <- sapply(fold_df$species, abbrev_species)
summary_df$species_short <- sapply(summary_df$species, abbrev_species)

pal_models <- wes_palette("Darjeeling1", 5, type = "continuous")
pal_reps   <- wes_palette("BottleRocket2", 5, type = "continuous")

# ── 1. Species x Model grid — F1 boxplots ───────────────────────────
f1_data <- fold_df %>% filter(metric == "f1")

if (nrow(f1_data) > 0) {
  p1 <- ggplot(f1_data, aes(x = model, y = value, fill = representation)) +
    geom_boxplot(alpha = 0.8, outlier.size = 0.6,
                 position = position_dodge(0.8)) +
    facet_wrap(~species_short, scales = "free_x") +
    scale_fill_manual(values = pal_reps) +
    labs(
      title = "F1 Score by Species, Model & Representation",
      x = NULL, y = "F1 Score", fill = "Representation"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 35, hjust = 1, size = 8),
      strip.text = element_text(face = "bold", size = 10),
      legend.position = "bottom"
    )

  n_species <- length(unique(f1_data$species_short))
  ncols <- min(3, n_species)
  nrows <- ceiling(n_species / ncols)

  ggsave(file.path(out_dir, "species_f1_grid.png"), p1,
         width = 5 * ncols, height = 4.5 * nrows, dpi = 200)
  cat("  Saved", file.path(out_dir, "species_f1_grid.png"), "\n")
}

# ── 2. Grand heatmap — all species+drug x model ─────────────────────
if ("f1_mean" %in% names(summary_df)) {
  heat_data <- summary_df %>%
    mutate(combo = paste0(species_short, " — ", antibiotic))

  p2 <- ggplot(heat_data, aes(x = model, y = combo, fill = f1_mean)) +
    geom_tile(color = "white", linewidth = 0.4) +
    geom_text(aes(label = sprintf("%.2f", f1_mean)), size = 2.5) +
    scale_fill_gradientn(
      colours = wes_palette("Zissou1", 100, type = "continuous"),
      limits = c(0, 1), name = "Mean F1"
    ) +
    facet_grid(. ~ representation) +
    labs(title = "Grand Benchmark Heatmap", x = NULL, y = NULL) +
    theme_minimal(base_size = 10) +
    theme(
      axis.text.x = element_text(angle = 30, hjust = 1),
      axis.text.y = element_text(size = 8),
      strip.text = element_text(face = "bold")
    )

  n_combos <- length(unique(heat_data$combo))
  n_reps <- length(unique(heat_data$representation))
  ggsave(file.path(out_dir, "grand_heatmap.png"), p2,
         width = max(8, 3 * n_reps), height = max(5, 0.45 * n_combos),
         dpi = 200)
  cat("  Saved", file.path(out_dir, "grand_heatmap.png"), "\n")
}

# ── 3. CV strategy comparison ────────────────────────────────────────
cv_data <- fold_df %>% filter(metric == "f1")
n_cv <- length(unique(cv_data$cv_strategy))

if (n_cv >= 2) {
  p3 <- ggplot(cv_data, aes(x = species_short, y = value, fill = cv_strategy)) +
    geom_boxplot(alpha = 0.8, outlier.size = 0.6,
                 position = position_dodge(0.8)) +
    scale_fill_manual(values = wes_palette("Royal1", n_cv)) +
    labs(
      title = "Random vs Lineage-Aware CV — F1 Score",
      x = NULL, y = "F1 Score", fill = "CV Strategy"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 25, hjust = 1),
      legend.position = "bottom"
    )
  ggsave(file.path(out_dir, "cv_comparison.png"), p3,
         width = max(8, 1.5 * length(unique(cv_data$species_short))),
         height = 5, dpi = 200)
  cat("  Saved", file.path(out_dir, "cv_comparison.png"), "\n")
}

# ── 4. Representation effect — grouped bars ──────────────────────────
if ("f1_mean" %in% names(summary_df)) {
  rep_agg <- summary_df %>%
    group_by(species_short, representation) %>%
    summarise(f1 = mean(f1_mean, na.rm = TRUE), .groups = "drop")

  p4 <- ggplot(rep_agg, aes(x = species_short, y = f1, fill = representation)) +
    geom_col(position = position_dodge(0.8), width = 0.7, alpha = 0.85) +
    scale_fill_manual(values = pal_reps) +
    labs(
      title = "Representation Effect Across Species",
      x = NULL, y = "Mean F1", fill = "Representation"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 25, hjust = 1),
      legend.position = "bottom"
    )
  ggsave(file.path(out_dir, "representation_effect.png"), p4,
         width = max(8, 1.5 * length(unique(rep_agg$species_short))),
         height = 5, dpi = 200)
  cat("  Saved", file.path(out_dir, "representation_effect.png"), "\n")
}

cat("Done.\n")
