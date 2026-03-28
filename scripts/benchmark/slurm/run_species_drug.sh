#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# SLURM job template for running a single benchmark experiment.
#
# Usage:
#   sbatch run_species_drug.sh <config.yaml> [results_dir]
#
# Or set variables inline:
#   sbatch --export=CONFIG=/path/to/config.yaml run_species_drug.sh
# ─────────────────────────────────────────────────────────────────────
#SBATCH --job-name=amr_bench
#SBATCH --output=amr_bench_%j.out
#SBATCH --error=amr_bench_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=23:50:00
#SBATCH --partition=milan
#SBATCH --mem=128G

echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: $SLURM_MEM_PER_NODE MB"
echo "Start Time: $(date)"
start_time=$(date +%s)

# ── Conda setup ──────────────────────────────────────────────────────
source "${HOME}/miniconda3-x86_64/etc/profile.d/conda.sh" 2>/dev/null \
  || source "${HOME}/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "${CONDA_PREFIX}/etc/profile.d/conda.sh" 2>/dev/null

CONDA_ENV="${CONDA_ENV:-mlamr39}"
conda activate "${CONDA_ENV}"
echo "Conda env: ${CONDA_ACTIVE_ENV:-$CONDA_ENV}"

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${1:-${CONFIG:-}}"
RESULTS_DIR="${2:-${RESULTS_DIR:-/projects/b35bt/public/mnsubuga/benchmark_results}}"

if [ -z "$CONFIG" ]; then
    echo "ERROR: No config file specified."
    echo "Usage: sbatch run_species_drug.sh <config.yaml> [results_dir]"
    exit 1
fi

echo "Config: ${CONFIG}"
echo "Results: ${RESULTS_DIR}"
echo "Script dir: ${SCRIPT_DIR}"
echo "─────────────────────────────────────────────────"

# ── Run benchmark ────────────────────────────────────────────────────
python "${SCRIPT_DIR}/run_experiment.py" \
    --config "${CONFIG}" \
    --results-dir "${RESULTS_DIR}" \
    --log-level INFO

exit_code=$?

# ── Timing ───────────────────────────────────────────────────────────
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "─────────────────────────────────────────────────"
echo "End Time: $(date)"
echo "Elapsed: $((elapsed / 3600))h $(((elapsed % 3600) / 60))m $((elapsed % 60))s"
echo "Exit code: ${exit_code}"

exit ${exit_code}
