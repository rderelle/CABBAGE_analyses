#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# Master launcher: submits one SLURM job per config YAML in a directory.
#
# Usage:
#   bash launch_all.sh /path/to/configs/ [results_dir]
#
# The configs directory should contain one YAML per experiment, e.g.:
#   configs/
#     saureus_methicillin_snps.yaml
#     saureus_methicillin_unitigs.yaml
#     ecoli_ampicillin_snps.yaml
#     ...
#
# To generate configs programmatically, see generate_configs.py below.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

CONFIG_DIR="${1:?Usage: launch_all.sh <config_dir> [results_dir]}"
RESULTS_DIR="${2:-/projects/b35bt/public/mnsubuga/benchmark_results}"
SLURM_SCRIPT="$(cd "$(dirname "$0")" && pwd)/run_species_drug.sh"

if [ ! -d "$CONFIG_DIR" ]; then
    echo "ERROR: Config directory not found: $CONFIG_DIR"
    exit 1
fi

count=0
for cfg in "${CONFIG_DIR}"/*.yaml "${CONFIG_DIR}"/*.yml; do
    [ -f "$cfg" ] || continue

    job_name=$(basename "$cfg" .yaml)
    job_name=$(basename "$job_name" .yml)

    echo "Submitting: ${job_name} (${cfg})"
    sbatch \
        --job-name="bench_${job_name}" \
        --output="bench_${job_name}_%j.out" \
        --error="bench_${job_name}_%j.err" \
        "${SLURM_SCRIPT}" "${cfg}" "${RESULTS_DIR}"

    count=$((count + 1))
done

echo "─────────────────────────────────────────────────"
echo "Submitted ${count} benchmark jobs."
echo "Results will be in: ${RESULTS_DIR}"
