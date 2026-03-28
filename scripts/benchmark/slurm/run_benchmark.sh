#!/bin/bash
#SBATCH --job-name=amr_benchmark
#SBATCH --output=benchmark_%j.out
#SBATCH --error=benchmark_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=23:50:00
#SBATCH --partition=milan
#SBATCH --mem=64G

echo "Job ID: $SLURM_JOB_ID"
echo "Start Time: $(date)"
start_time=$(date +%s)

# ── Activate conda env with sklearn, scipy, pandas, etc. ──
source /home/b35bt/mnsubuga.b35bt/miniconda3-x86_64/etc/profile.d/conda.sh
conda activate mlamr39

# ── Paths ──
SCRIPT_DIR="/home/b35bt/mnsubuga.b35bt/scripts/CABBAGE_analyses/scripts/benchmark"
CONFIG="${1:?Usage: sbatch run_benchmark.sh <config.yaml> [results_dir]}"
RESULTS="${2:-/projects/b35bt/public/mnsubuga/benchmark_results}"

# ── Run the benchmark ──
python "$SCRIPT_DIR/run_experiment.py" \
    --config "$CONFIG" \
    --results-dir "$RESULTS"

# ── Timing ──
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "End Time: $(date)"
echo "Elapsed: $((elapsed / 3600))h $(((elapsed % 3600) / 60))m $((elapsed % 60))s"
