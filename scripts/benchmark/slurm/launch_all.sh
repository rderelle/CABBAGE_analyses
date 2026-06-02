#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# Master launcher: submits one SLURM job per config YAML found under
# CONFIG_DIR (recursively).  Designed to pair with the new
# ``--layout by-species`` output of generate_configs.py:
#
#     configs/
#       Staphylococcus_aureus/
#         Staphylococcus_aureus_ciprofloxacin.yaml
#         Staphylococcus_aureus_methicillin.yaml
#       Neisseria_gonorrhoeae/
#         Neisseria_gonorrhoeae_azithromycin.yaml
#         ...
#
# Flat directories (legacy ``--layout flat``) keep working — the
# recursive glob will pick them up and the species filter is just a
# no-op when the YAMLs sit at the top level.
#
# Usage:
#     bash launch_all.sh [OPTIONS] <config_dir>
#
# Options:
#     --results-dir DIR   Shared results dir for every job
#                         (default: /projects/b35bt/public/mnsubuga/benchmark_results)
#     --species NAME      Only submit configs under <config_dir>/<NAME>/
#                         (NAME is matched against the immediate parent
#                         directory of each YAML; pass it once per
#                         species to filter to several at a time).
#     --resume            Pass --resume to run_species_drug.sh so the
#                         runner only fills in missing (rep × model ×
#                         cv) combos.  Safe with multiple parallel jobs
#                         sharing the same results-dir.
#     --dry-run           Print the sbatch lines that would be issued
#                         instead of submitting.
#     -h, --help          Show this help and exit.
#
# Notes:
#     * Multiple jobs writing into the same --results-dir is safe;
#       see logger.py — fold rows are buffered per-run and only
#       appended to master_log.tsv under fcntl.flock at the end of
#       each job.
#     * A single sbatch is issued per YAML so failures stay isolated
#       and squeue stays informative.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

DEFAULT_RESULTS_DIR="/projects/b35bt/public/mnsubuga/benchmark_results"
SLURM_SCRIPT="$(cd "$(dirname "$0")" && pwd)/run_species_drug.sh"

print_help() {
    sed -n '2,/^# ──*$/p' "$0" | sed -e 's/^# \{0,1\}//'
}

CONFIG_DIR=""
RESULTS_DIR="${DEFAULT_RESULTS_DIR}"
SPECIES_FILTERS=()
RESUME=0
DRY_RUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --results-dir)
            RESULTS_DIR="${2:?--results-dir requires a value}"
            shift 2
            ;;
        --species)
            SPECIES_FILTERS+=("${2:?--species requires a value}")
            shift 2
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "ERROR: Unknown option: $1" >&2
            echo "Run with --help for usage." >&2
            exit 2
            ;;
        *)
            if [ -z "${CONFIG_DIR}" ]; then
                CONFIG_DIR="$1"
            else
                echo "ERROR: Unexpected positional argument: $1" >&2
                exit 2
            fi
            shift
            ;;
    esac
done

if [ -z "${CONFIG_DIR}" ]; then
    echo "ERROR: No config_dir given." >&2
    print_help
    exit 2
fi
if [ ! -d "${CONFIG_DIR}" ]; then
    echo "ERROR: Config directory not found: ${CONFIG_DIR}" >&2
    exit 1
fi
if [ ! -f "${SLURM_SCRIPT}" ]; then
    echo "ERROR: SLURM template not found: ${SLURM_SCRIPT}" >&2
    exit 1
fi

# ── Build the species-filter test ─────────────────────────────────────
species_match() {
    # Returns 0 if no filter is set, or if $1 (species dir name) is in
    # SPECIES_FILTERS.
    if [ "${#SPECIES_FILTERS[@]}" -eq 0 ]; then
        return 0
    fi
    local target="$1"
    local f
    for f in "${SPECIES_FILTERS[@]}"; do
        [ "$f" = "$target" ] && return 0
    done
    return 1
}

# ── Discover YAMLs (depth ≤ 2 covers both flat and by-species) ────────
mapfile -t ALL_CFGS < <(
    find "${CONFIG_DIR}" -mindepth 1 -maxdepth 2 \
        \( -name '*.yaml' -o -name '*.yml' \) -type f \
        | sort
)

if [ "${#ALL_CFGS[@]}" -eq 0 ]; then
    echo "ERROR: No .yaml/.yml configs found under ${CONFIG_DIR}" >&2
    exit 1
fi

# ── Submit ────────────────────────────────────────────────────────────
declare -A SPECIES_COUNT=()
total=0
skipped=0

for cfg in "${ALL_CFGS[@]}"; do
    parent_dir="$(dirname "$cfg")"
    species_name="$(basename "$parent_dir")"
    # If the YAML lives directly under CONFIG_DIR (flat layout), use
    # "(flat)" as the bucket label so we still get a tidy summary.
    if [ "$parent_dir" = "${CONFIG_DIR%/}" ]; then
        species_name="(flat)"
    fi

    if ! species_match "$species_name"; then
        skipped=$((skipped + 1))
        continue
    fi

    job_base="$(basename "$cfg")"
    job_base="${job_base%.yaml}"
    job_base="${job_base%.yml}"
    job_name="bench_${job_base}"

    extra_args=()
    if [ "${RESUME}" -eq 1 ]; then
        extra_args+=("--resume")
    fi

    if [ "${DRY_RUN}" -eq 1 ]; then
        printf "DRY-RUN [%s]  %s\n" "${species_name}" "${cfg}"
        printf "         sbatch --job-name=%s --output=%s_%%j.out --error=%s_%%j.err %s %s %s%s\n" \
            "${job_name}" "${job_name}" "${job_name}" \
            "${SLURM_SCRIPT}" "${cfg}" "${RESULTS_DIR}" \
            "${extra_args[*]:+ ${extra_args[*]}}"
    else
        echo "Submitting [${species_name}] ${job_base}"
        sbatch \
            --job-name="${job_name}" \
            --output="${job_name}_%j.out" \
            --error="${job_name}_%j.err" \
            "${SLURM_SCRIPT}" "${cfg}" "${RESULTS_DIR}" \
            ${extra_args[@]+"${extra_args[@]}"}
    fi

    SPECIES_COUNT["${species_name}"]=$(( ${SPECIES_COUNT["${species_name}"]:-0} + 1 ))
    total=$((total + 1))
done

# ── Summary ───────────────────────────────────────────────────────────
echo "─────────────────────────────────────────────────"
if [ "${DRY_RUN}" -eq 1 ]; then
    echo "Dry-run: would submit ${total} jobs."
else
    echo "Submitted ${total} benchmark jobs."
fi
if [ "${skipped}" -gt 0 ]; then
    echo "  (skipped ${skipped} due to --species filter)"
fi
for sp in "${!SPECIES_COUNT[@]}"; do
    printf "  %-35s %3d configs\n" "${sp}" "${SPECIES_COUNT[$sp]}"
done | sort
echo "Results dir: ${RESULTS_DIR}"
[ "${RESUME}" -eq 1 ] && echo "Mode: --resume (only missing combos will run)"
