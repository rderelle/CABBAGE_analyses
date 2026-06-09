#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# Master PBS launcher: submits one qsub job per config YAML found under
# CONFIG_DIR (recursively).  Mirrors the SLURM launch_all.sh in
# behaviour.
#
# PBS quirks vs SLURM (you don't need to worry about these — the
# launcher handles them):
#   * qsub does NOT accept positional arguments, so all per-job state
#     (CONFIG, RESULTS_DIR, EXTRA_ARGS, SCRIPT_DIR, …) is passed via
#     `qsub -v VAR=val,…`.
#   * Resource requests use `-l select=…` and `-l walltime=…` rather
#     than --cpus-per-task / --mem / --time.
#   * Output / error filenames have no `%j` token; PBS auto-appends
#     `.o<jobid>` / `.e<jobid>` when `-o`/`-e` end in a directory
#     (we use that here).
#
# Usage:
#     bash launch_all.pbs.sh [OPTIONS] <config_dir>
#
# Options:
#     --results-dir DIR     Shared results dir for every job
#                           (default: ${HOME}/benchmark_results)
#     --species NAME        Only submit configs under <config_dir>/<NAME>/
#                           (repeat the flag to submit several species).
#     --resume              Pass --resume to run_species_drug.pbs.
#     --queue NAME          PBS queue to submit to (default: cluster default).
#     --ncpus N             ncpus= request (default: 64).
#     --mem SIZE            mem= request (default: 450gb; PBS expects
#                           values like 245gb, 384gb, 1024gb).
#     --walltime HH:MM:SS   walltime request (default: 23:50:00).
#     --select EXPR         Replace the entire `-l select=…` expression.
#                           Use this if you need GPUs, multi-chunk
#                           layouts, or vendor-specific resources.
#                           When set, --ncpus and --mem are ignored.
#     --pbs-script PATH     Override the per-job template
#                           (default: <this dir>/run_species_drug.pbs).
#     --script-dir DIR      Override the benchmark code dir on the
#                           compute node (default: parent of this
#                           launcher's dir).
#     --conda-hook PATH     conda binary used to bootstrap the env
#                           (default: ${HOME}/miniforge3/bin/conda).
#     --conda-env NAME      conda env to activate (default: amr_benchmark).
#     --log-dir DIR         Where qsub writes the job .out/.err files
#                           (default: same dir as each YAML).
#     --extra-qsub "STR"    Verbatim string appended to every qsub call
#                           (e.g. "-A myproject" for accounting).
#     --dry-run             Print the qsub lines that would be issued.
#     -h, --help            Show this help and exit.
#
# Examples:
#     # Default 64 CPU / 450 GB jobs for one species
#     bash launch_all.pbs.sh --species Neisseria_gonorrhoeae \
#          --results-dir /rds/.../benchmark_results /rds/.../configs
#
#     # Different memory per species (run launcher once per group)
#     bash launch_all.pbs.sh --species Neisseria_gonorrhoeae --mem 245gb …
#     bash launch_all.pbs.sh --species Streptococcus_pneumoniae --mem 384gb …
#     bash launch_all.pbs.sh --species Escherichia_coli --mem 1024gb \
#                            --walltime 47:50:00 …
#
#     # Resume existing results
#     bash launch_all.pbs.sh --resume --species Klebsiella_pneumoniae …
#
# Notes:
#   * Multiple jobs writing into the same --results-dir is safe; the
#     runner buffers fold rows per-run and appends to master_log.tsv
#     under fcntl.flock at the end of each job.
#   * One qsub per YAML keeps failures isolated and qstat informative.
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

LAUNCHER_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_PBS_SCRIPT="${LAUNCHER_DIR}/run_species_drug.pbs"
DEFAULT_SCRIPT_DIR="$(cd "${LAUNCHER_DIR}/.." && pwd)"
DEFAULT_RESULTS_DIR="/rds/general/project/cabbagedata/live/benchmark_results"

print_help() {
    sed -n '2,/^# ──*$/p' "$0" | sed -e 's/^# \{0,1\}//'
}

CONFIG_DIR=""
RESULTS_DIR="${DEFAULT_RESULTS_DIR}"
SPECIES_FILTERS=()
RESUME=0
DRY_RUN=0
QUEUE=""
NCPUS=64
MEM="450gb"
WALLTIME="23:50:00"
CPU_TYPE="icelake"
SELECT_EXPR=""
PBS_SCRIPT="${DEFAULT_PBS_SCRIPT}"
SCRIPT_DIR="${DEFAULT_SCRIPT_DIR}"
CONDA_HOOK="${HOME}/miniforge3/bin/conda"
CONDA_ENV="amr_benchmark"
LOG_DIR=""
EXTRA_QSUB=""

while [ $# -gt 0 ]; do
    case "$1" in
        --results-dir)   RESULTS_DIR="${2:?--results-dir requires a value}";   shift 2 ;;
        --species)       SPECIES_FILTERS+=("${2:?--species requires a value}");shift 2 ;;
        --resume)        RESUME=1;       shift ;;
        --dry-run)       DRY_RUN=1;      shift ;;
        --queue)         QUEUE="${2:?--queue requires a value}";        shift 2 ;;
        --ncpus)         NCPUS="${2:?--ncpus requires a value}";        shift 2 ;;
        --mem)           MEM="${2:?--mem requires a value}";            shift 2 ;;
        --walltime)      WALLTIME="${2:?--walltime requires a value}";  shift 2 ;;
        --cpu-type)      CPU_TYPE="${2:?--cpu-type requires a value}";  shift 2 ;; 
        --select)        SELECT_EXPR="${2:?--select requires a value}"; shift 2 ;;
        --pbs-script)    PBS_SCRIPT="${2:?--pbs-script requires a value}";shift 2 ;;
        --script-dir)    SCRIPT_DIR="${2:?--script-dir requires a value}";shift 2 ;;
        --conda-hook)    CONDA_HOOK="${2:?--conda-hook requires a value}";shift 2 ;;
        --conda-env)     CONDA_ENV="${2:?--conda-env requires a value}";shift 2 ;;
        --log-dir)       LOG_DIR="${2:?--log-dir requires a value}";    shift 2 ;;
        --extra-qsub)    EXTRA_QSUB="${2:?--extra-qsub requires a value}";shift 2 ;;
        -h|--help)       print_help; exit 0 ;;
        --)              shift; break ;;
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
if [ ! -f "${PBS_SCRIPT}" ]; then
    echo "ERROR: PBS template not found: ${PBS_SCRIPT}" >&2
    exit 1
fi

if ! command -v qsub >/dev/null 2>&1 && [ "${DRY_RUN}" -eq 0 ]; then
    echo "ERROR: qsub not on PATH; this cluster does not look like PBS." >&2
    exit 1
fi

# ── Build select expression ─────────────────────────────────────────
if [ -z "${SELECT_EXPR}" ]; then
    SELECT_EXPR="select=1:ncpus=${NCPUS}:mem=${MEM}:cpu_type=${CPU_TYPE}"
fi

# ── Species filter ───────────────────────────────────────────────────
species_match() {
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

# ── Discover YAMLs (depth ≤ 2 covers both flat and by-species) ───────
mapfile -t ALL_CFGS < <(
    find "${CONFIG_DIR}" -mindepth 1 -maxdepth 2 \
        \( -name '*.yaml' -o -name '*.yml' \) -type f \
        | sort
)

if [ "${#ALL_CFGS[@]}" -eq 0 ]; then
    echo "ERROR: No .yaml/.yml configs found under ${CONFIG_DIR}" >&2
    exit 1
fi

# ── Print plan summary ───────────────────────────────────────────────
echo "─────────────────────────────────────────────────"
echo "PBS launcher"
echo "  config_dir     : ${CONFIG_DIR}"
echo "  results_dir    : ${RESULTS_DIR}"
echo "  pbs_script     : ${PBS_SCRIPT}"
echo "  script_dir     : ${SCRIPT_DIR}"
echo "  conda_hook     : ${CONDA_HOOK}"
echo "  conda_env      : ${CONDA_ENV}"
echo "  -l select      : ${SELECT_EXPR}"
echo "  cpu_type       : ${CPU_TYPE}"
echo "  -l walltime    : ${WALLTIME}"
[ -n "${QUEUE}" ]      && echo "  -q queue       : ${QUEUE}"
[ -n "${LOG_DIR}" ]    && echo "  log_dir        : ${LOG_DIR}"
[ -n "${EXTRA_QSUB}" ] && echo "  extra_qsub     : ${EXTRA_QSUB}"
[ "${RESUME}" -eq 1 ]  && echo "  mode           : --resume"
[ "${DRY_RUN}" -eq 1 ] && echo "  mode           : --dry-run"
[ "${#SPECIES_FILTERS[@]}" -gt 0 ] && \
    echo "  species filter : ${SPECIES_FILTERS[*]}"
echo "─────────────────────────────────────────────────"

# ── Submit ───────────────────────────────────────────────────────────
declare -A SPECIES_COUNT=()
total=0
skipped=0

for cfg in "${ALL_CFGS[@]}"; do
    parent_dir="$(dirname "$cfg")"
    species_name="$(basename "$parent_dir")"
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

    extra_args_str=""
    if [ "${RESUME}" -eq 1 ]; then
        extra_args_str="--resume"
    fi

    # Where qsub writes .o<jobid> / .e<jobid>.  Trailing slash is the
    # PBS idiom that says "use this directory, generate the filename".
    out_dir="${LOG_DIR:-${parent_dir}}"
    mkdir -p "${out_dir}"

    # Build env-var bundle for `-v`.  Values must not contain commas;
    # paths and our --resume token never do.
    v_pairs=(
        "CONFIG=${cfg}"
        "RESULTS_DIR=${RESULTS_DIR}"
        "SCRIPT_DIR=${SCRIPT_DIR}"
        "CONDA_HOOK=${CONDA_HOOK}"
        "CONDA_ENV=${CONDA_ENV}"
        "EXTRA_ARGS=${extra_args_str}"
    )
    v_str="$(IFS=','; echo "${v_pairs[*]}")"

    # Assemble the qsub command.
    qsub_cmd=(
        qsub
        -N "${job_name}"
        -l "${SELECT_EXPR}"
        -l "walltime=${WALLTIME}"
        -o "${out_dir}/"
        -e "${out_dir}/"
        -v "${v_str}"
    )
    [ -n "${QUEUE}" ]       && qsub_cmd+=( -q "${QUEUE}" )
    if [ -n "${EXTRA_QSUB}" ]; then
        # shellcheck disable=SC2206
        qsub_cmd+=( ${EXTRA_QSUB} )
    fi
    qsub_cmd+=( "${PBS_SCRIPT}" )

    if [ "${DRY_RUN}" -eq 1 ]; then
        printf "DRY-RUN [%s]  %s\n" "${species_name}" "${cfg}"
        # Re-quote each token for human-readable output
        printf "         "
        printf '%q ' "${qsub_cmd[@]}"
        printf "\n"
    else
        echo "Submitting [${species_name}] ${job_base}"
        "${qsub_cmd[@]}"
    fi

    SPECIES_COUNT["${species_name}"]=$(( ${SPECIES_COUNT["${species_name}"]:-0} + 1 ))
    total=$((total + 1))
done

# ── Summary ──────────────────────────────────────────────────────────
echo "─────────────────────────────────────────────────"
if [ "${DRY_RUN}" -eq 1 ]; then
    echo "Dry-run: would submit ${total} jobs."
else
    echo "Submitted ${total} benchmark jobs."
fi
[ "${skipped}" -gt 0 ] && echo "  (skipped ${skipped} due to --species filter)"
for sp in "${!SPECIES_COUNT[@]}"; do
    printf "  %-35s %3d configs\n" "${sp}" "${SPECIES_COUNT[$sp]}"
done | sort
echo "Results dir: ${RESULTS_DIR}"
[ "${RESUME}" -eq 1 ] && echo "Mode: --resume (only missing combos will run)"
