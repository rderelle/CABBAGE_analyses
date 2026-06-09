#!/usr/bin/env bash
# =============================================================================
# pbs_submit.sh — qsub wrapper for the snakemake cluster-generic executor
# =============================================================================
#
# Called from `profiles/pbs/config.yaml` via:
#
#   cluster-generic-submit-cmd:
#     "bash scripts/pbs_submit.sh {threads} {resources.mem_mb} {resources.runtime} {resources.cpu_type} {rule} {jobid}"
#
# (path is relative to the workflow/ directory, where snakemake is launched).
#
# Snakemake invokes the command with positional args plus the path to the
# generated job script appended at the end. We translate the resource values
# into `-l select=...:walltime=HH:MM:SS` shape that PBS understands, then call
# qsub. The job id printed to stdout is captured by snakemake.
#
# Why a wrapper? snakemake passes `runtime` in minutes (matching the SLURM
# convention), but PBS walltime is strictly `HH:MM:SS`. Templating in YAML
# can't do that arithmetic.
# -----------------------------------------------------------------------------

set -euo pipefail

if [ "$#" -lt 6 ]; then
    echo "usage: $0 <threads> <mem_mb> <runtime_min> <cpu_type> <rule> <jobid> <job_script>" >&2
    exit 2
fi

threads="$1"
mem_mb="$2"
runtime_min="$3"
cpu_type="$4"
rule="$5"
jobid="$6"
shift 6
job_script="$1"

# minutes → HH:MM:SS
hours=$(( runtime_min / 60 ))
minutes=$(( runtime_min % 60 ))
walltime=$(printf "%02d:%02d:00" "${hours}" "${minutes}")

mkdir -p logs

# Build the -l select expression. `cpu_type=` is optional (PBS will pick
# whatever node class is free if you leave it off), but it's almost always
# wanted on heterogeneous clusters.
select_expr="select=1:ncpus=${threads}:mem=${mem_mb}mb"
if [ -n "${cpu_type:-}" ]; then
    select_expr="${select_expr}:cpu_type=${cpu_type}"
fi

qsub \
    -N "${rule}.${jobid}" \
    -l "${select_expr}" \
    -l "walltime=${walltime}" \
    -j oe \
    -o "logs/${rule}.${jobid}.qsub.out" \
    -V \
    "${job_script}"
