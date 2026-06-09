#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# SLURM job template for running a single benchmark experiment.
#
# Usage:
#   sbatch run_species_drug.sh <config.yaml> [results_dir] [--resume]
#
# Positional args 1 and 2 are the config and the shared results
# directory.  Any further positional args are passed through to
# run_experiment.py verbatim, so launch_all.sh can append --resume
# (or any future flag) without this template needing to know about
# them.
#
# Or set variables inline:
#   sbatch --export=CONFIG=/path/to/config.yaml run_species_drug.sh
# ─────────────────────────────────────────────────────────────────────
#SBATCH --job-name=amr_bench
#SBATCH --output=amr_bench_%j.out
#SBATCH --error=amr_bench_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --partition=genoa
#SBATCH --mem=375G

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

CONDA_ENV="${CONDA_ENV:-amr_benchmark}"
conda activate "${CONDA_ENV}"
echo "Conda env: ${CONDA_ACTIVE_ENV:-$CONDA_ENV}"

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR="/home/b35bt/mnsubuga.b35bt/scripts/CABBAGE_analyses/scripts/benchmark"
CONFIG="${1:-${CONFIG:-}}"
RESULTS_DIR="${2:-${RESULTS_DIR:-/projects/b35bt/public/mnsubuga/benchmark_results}}"
# Anything past the first two positional args is forwarded to
# run_experiment.py (e.g. --resume).  We only call `shift` when at
# least 2 positional args were provided so that a 1-arg call doesn't
# accidentally swallow the config into EXTRA_ARGS.
EXTRA_ARGS=()
if [ "$#" -ge 3 ]; then
    shift 2
    EXTRA_ARGS=("$@")
fi

if [ -z "$CONFIG" ]; then
    echo "ERROR: No config file specified."
    echo "Usage: sbatch run_species_drug.sh <config.yaml> [results_dir] [--resume]"
    exit 1
fi

echo "Config: ${CONFIG}"
echo "Results: ${RESULTS_DIR}"
echo "Script dir: ${SCRIPT_DIR}"
[ "${#EXTRA_ARGS[@]}" -gt 0 ] && echo "Extra args: ${EXTRA_ARGS[*]}"
echo "─────────────────────────────────────────────────"

# ── Run benchmark ────────────────────────────────────────────────────
python "${SCRIPT_DIR}/run_experiment.py" \
    --config "${CONFIG}" \
    --results-dir "${RESULTS_DIR}" \
    --log-level INFO \
    "${EXTRA_ARGS[@]}"

exit_code=$?

# ── Timing ───────────────────────────────────────────────────────────
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "─────────────────────────────────────────────────"
echo "End Time: $(date)"
echo "Elapsed: $((elapsed / 3600))h $(((elapsed % 3600) / 60))m $((elapsed % 60))s"
echo "Exit code: ${exit_code}"

exit ${exit_code}
