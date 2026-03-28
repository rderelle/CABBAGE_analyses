#!/usr/bin/env Rscript
# ─────────────────────────────────────────────────────────────────────
# Publication-quality benchmark figures using ggplot2
#
# Reads tidy CSVs exported by viz/export_to_r.py and produces:
#   - benchmark_boxplot.png     : per-metric box plots by model
#   - benchmark_heatmap.png     : model x drug heatmap
#   - benchmark_comparison.png  : multi-panel model vs representation
#
# Usage:
#   Rscript benchmark_plots.R \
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

# Simple arg parsing
fold_csv    <- "r_data/tidy_fold_metrics.csv"
summary_csv <- "r_data/tidy_summary_metrics.csv"
out_dir     <- "figures"

i <- 1
while (i <= length(args)) {
  if (args[i] == "--fold-csv")    { fold_csv    <- args[i + 1]; i <- i + 2 }
  else if (args[i] == "--summary-csv") { summary_csv <- args[i + 1]; i <- i + 2 }
  else if (args[i] == "--out")    { out_dir     <- args[i + 1]; i <- i + 2 }
  else { i <- i + 1 }
}

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

pal <- wes_palette("Darjeeling1", 5, type = "continuous")

# ── Load data ────────────────────────────────────────────────────────
fold_df    <- read.csv(fold_csv, stringsAsFactors = FALSE)
summary_df <- read.csv(summary_csv, stringsAsFactors = FALSE)

# ── 1. Box-plot: metric distributions by model ──────────────────────
key_metrics <- c("accuracy", "f1", "auroc", "mcc")
box_data <- fold_df %>%
  filter(metric %in% key_metrics) %>%
  mutate(metric = factor(metric, levels = key_metrics))

if (nrow(box_data) > 0) {
  p1 <- ggplot(box_data, aes(x = model, y = value, fill = model)) +
    geom_boxplot(alpha = 0.8, outlier.size = 1) +
    facet_wrap(~metric, scales = "free_y", nrow = 1) +
    scale_fill_manual(values = pal) +
    labs(
      title = "Benchmark Metrics by Model",
      x = NULL, y = "Score"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      axis.text.x = element_text(angle = 30, hjust = 1),
      legend.position = "none",
      strip.text = element_text(face = "bold")
    )
  ggsave(file.path(out_dir, "benchmark_boxplot.png"), p1,
         width = 14, height = 5, dpi = 200)
  cat("  Saved", file.path(out_dir, "benchmark_boxplot.png"), "\n")
}

# ── 2. Heatmap: model x antibiotic ──────────────────────────────────
f1_summary <- summary_df %>%
  select(species, antibiotic, model, representation, cv_strategy,
         matches("^f1_mean$"))

if ("f1_mean" %in% names(f1_summary) && nrow(f1_summary) > 0) {
  p2 <- ggplot(f1_summary, aes(x = model, y = antibiotic, fill = f1_mean)) +
    geom_tile(color = "white", linewidth = 0.5) +
    geom_text(aes(label = sprintf("%.2f", f1_mean)), size = 3) +
    scale_fill_gradientn(
      colours = wes_palette("Zissou1", 100, type = "continuous"),
      limits = c(0, 1), name = "Mean F1"
    ) +
    facet_wrap(~representation) +
    labs(title = "Mean F1 Score", x = NULL, y = NULL) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 30, hjust = 1),
      strip.text = element_text(face = "bold")
    )
  ggsave(file.path(out_dir, "benchmark_heatmap.png"), p2,
         width = max(8, 3 * length(unique(f1_summary$representation))),
         height = max(5, 0.7 * length(unique(f1_summary$antibiotic))),
         dpi = 200)
  cat("  Saved", file.path(out_dir, "benchmark_heatmap.png"), "\n")
}

# ── 3. Multi-panel comparison: representation x CV strategy ─────────
cmp_data <- fold_df %>%
  filter(metric == "f1")

if (nrow(cmp_data) > 0) {
  p3 <- ggplot(cmp_data, aes(x = model, y = value, fill = cv_strategy)) +
    geom_boxplot(alpha = 0.8, outlier.size = 0.8, position = position_dodge(0.8)) +
    facet_wrap(~representation, nrow = 1) +
    scale_fill_manual(values = wes_palette("BottleRocket2", 3)) +
    labs(
      title = "F1 Score: Model x Representation x CV Strategy",
      x = NULL, y = "F1", fill = "CV Strategy"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 30, hjust = 1),
      strip.text = element_text(face = "bold"),
      legend.position = "bottom"
    )
  ggsave(file.path(out_dir, "benchmark_comparison.png"), p3,
         width = 14, height = 6, dpi = 200)
  cat("  Saved", file.path(out_dir, "benchmark_comparison.png"), "\n")
}

cat("Done.\n")
