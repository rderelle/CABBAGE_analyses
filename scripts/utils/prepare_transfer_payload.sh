#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# CABBAGE benchmark — prepare a transfer payload for cluster migration.
#
# Two modes:
#
#   MODE=full   (default) — pack data + caches + previous results + code.
#               Used for a fresh cluster that has none of our files.
#               Produces cabbage_payload.tar (~27 GiB, depending on
#               representations).
#
#   MODE=code             — pack only the CABBAGE_analyses repository
#               (workflow/ + scripts/ + master_file_v4.tsv.gz). Used to
#               upgrade an already-extracted cabbage_payload/ on the
#               destination without re-transferring the data.
#               Produces cabbage_code.tar (~50–250 MiB).
#
# What gets packed in MODE=full
#   1. Feature matrices, gzipped in place with -k so concurrent benchmark
#      jobs on the source cluster keep working:
#        representations/<sp>/{variants,unitigs/patterns,gene_pa,gene_cn}/...tsv.gz
#   2. Cohorts + cluster labels:
#        cohorts/                      (phenotype TSVs + index + filtering report)
#        clustering/                   (only *_clusters.csv — drops the GBs
#                                       of PopPUNK .h5/.dists/.npy/.core)
#   3. External-model caches the wrappers read at benchmark time:
#        amrrules_cache/<sp>/amrrules_predictions.tsv     (~64 MB total)
#        resfinder_cache/<sp>/resfinder_predictions.tsv   (~790 MB total)
#      Per-sample raw ResFinder outputs are NOT shipped — they only
#      feed resfinder_prerun.py, not the benchmark itself.
#   4. Existing results to extend on the destination:
#        benchmark_results/                              (~1.2 GB)
#   5. Pre-generated benchmark YAMLs:
#        configs/                      (regen on the destination anyway
#                                       so absolute paths point at the
#                                       new root — see step 4 in the
#                                       embedded README).
#   6. Code + container:
#        code/CABBAGE_analyses/                  the WHOLE repository:
#                                                workflow/, scripts/,
#                                                master_file_v4.tsv.gz
#        sif-images/kover.sif                    Kover container (if present)
#
# What gets packed in MODE=code
#   Only item (6) above. No data. No previous results. Use this to
#   upgrade an existing cabbage_payload/ tree on the destination after
#   pulling new code on the source.
#
# Output
#   $OUT_DIR/cabbage_payload.tar         (MODE=full)
#   $OUT_DIR/cabbage_code.tar            (MODE=code)
#   plus matching .sha256 and .manifest.txt
#
# Sending the tarball
#   pip install --user magic-wormhole
#   wormhole send $OUT_DIR/cabbage_payload.tar   # or cabbage_code.tar
#
# Receiving + extracting on the destination
#   pip install --user magic-wormhole
#   wormhole receive
#   sha256sum -c cabbage_payload.tar.sha256
#   tar -xf cabbage_payload.tar         # -> ./cabbage_payload/
#   cat cabbage_payload/README.txt
# ─────────────────────────────────────────────────────────────────────
#SBATCH --job-name=cabbage_xfer_prep
#SBATCH --output=cabbage_xfer_prep_%j.out
#SBATCH --error=cabbage_xfer_prep_%j.err
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=240G
#SBATCH --time=08:00:00

set -euo pipefail

# ── Knobs ────────────────────────────────────────────────────────────
MODE=${MODE:-full}                       # full | code
SRC=${SRC:-/projects/b35bt/public/mnsubuga}
CODE_PARENT=${CODE_PARENT:-/home/b35bt/mnsubuga.b35bt/scripts}
CODE_REL=${CODE_REL:-CABBAGE_analyses}   # whole repo, not just scripts/benchmark
SIF_PATH=${SIF_PATH:-/home/b35bt/mnsubuga.b35bt/sif-images/kover.sif}
OUT_DIR=${OUT_DIR:-${SRC}/transfer}

PIGZ_THREADS=${PIGZ_THREADS:-${SLURM_CPUS_PER_TASK:-16}}
PIGZ_LEVEL=${PIGZ_LEVEL:-6}     # 6 = balanced, 9 = ~5% smaller, slower

case "${MODE}" in
    full) ARCHIVE_NAME="cabbage_payload.tar" ;;
    code) ARCHIVE_NAME="cabbage_code.tar"    ;;
    *)    echo "MODE must be 'full' or 'code' (got '${MODE}')" >&2; exit 2 ;;
esac

ARCHIVE=${OUT_DIR}/${ARCHIVE_NAME}
MANIFEST=${OUT_DIR}/${ARCHIVE_NAME%.tar}.manifest.txt
README=${OUT_DIR}/_README.txt

# Excludes for the repository tar (apply in both modes). These keep the
# tarball reproducible and small — none of these are needed on the
# destination.
TAR_EXCLUDES=(
    --exclude='.git'
    --exclude='.snakemake'
    --exclude='__pycache__'
    --exclude='*.pyc'
    --exclude='workflow/logs'
    --exclude='workflow/.snakemake'
    --exclude='.DS_Store'
    --exclude='*.egg-info'
)

SPECIES=(
    Escherichia_coli
    Klebsiella_pneumoniae
    Mycobacterium_tuberculosis
    Neisseria_gonorrhoeae
    Salmonella_enterica
    Staphylococcus_aureus
    Streptococcus_pneumoniae
)

mkdir -p "${OUT_DIR}"
cd /

echo "===================================================================="
echo "[$(date)] CABBAGE benchmark — transfer-prep (MODE=${MODE})"
echo "  SRC          = ${SRC}"
echo "  CODE         = ${CODE_PARENT}/${CODE_REL}"
[ "${MODE}" = "full" ] && echo "  KOVER SIF    = ${SIF_PATH}"
echo "  OUT_DIR      = ${OUT_DIR}"
echo "  PIGZ threads = ${PIGZ_THREADS} (level ${PIGZ_LEVEL})"
echo "===================================================================="
df -h "${SRC}" | tail -1
echo

# =====================================================================
# CODE-ONLY MODE — small tar, just the repository. Skip all data phases.
# =====================================================================
if [ "${MODE}" = "code" ]; then
    echo "===================================================================="
    echo "[$(date)] Phase 1: write delta-upgrade README"
    echo "===================================================================="
    cat > "${README}" <<EOF
CABBAGE benchmark — code-only delta
===================================
Generated:    $(date -u +"%Y-%m-%dT%H:%M:%SZ")
Source host:  $(hostname -f 2>/dev/null || hostname)
Code dir:     ${CODE_PARENT}/${CODE_REL}

This archive contains ONLY the source repository
  cabbage_code/code/CABBAGE_analyses/
It carries no data, no caches, and no previous results.

Use it to upgrade an already-extracted cabbage_payload/ tree on the
destination without re-transferring the data:

  # 1. Extract:
  tar -xf cabbage_code.tar           # -> ./cabbage_code/

  # 2. Back up the old code and swap it in:
  mv cabbage_payload/code/CABBAGE_analyses{,.bak.\$(date +%Y%m%d)}
  mv cabbage_code/code/CABBAGE_analyses cabbage_payload/code/CABBAGE_analyses

  # 3. Verify the workflow sees the right paths. Edit
  #    cabbage_payload/code/CABBAGE_analyses/workflow/config/config.yaml
  #    if data_root no longer matches the destination layout, then:
  cd cabbage_payload/code/CABBAGE_analyses/workflow
  conda activate snakemake
  snakemake show_config

  # 4. Back-fill sentinels for the previously-shipped results so
  #    Snakemake recognises them as done:
  python workflow/scripts/claim_existing_results.py --preset default

  # 5. Resume / launch as documented in workflow/README.md.

If you need to swap clusters (e.g. SLURM -> PBS), also edit
  workflow/config/species_resources.yaml
to match the new site's partition names and memory caps.
EOF

    echo "===================================================================="
    echo "[$(date)] Phase 2: build ${ARCHIVE}"
    echo "===================================================================="
    rm -f "${ARCHIVE}"

    tar -cf "${ARCHIVE}" \
        "${TAR_EXCLUDES[@]}" \
        --transform 's,^,cabbage_code/code/,S' \
        -C "${CODE_PARENT}" \
        "${CODE_REL}"

    # Append the delta README at cabbage_code/README.txt.
    tar --append -f "${ARCHIVE}" \
        --transform 's,^_README.txt$,cabbage_code/README.txt,' \
        -C "$(dirname "${README}")" \
        "$(basename "${README}")"

    # Manifest (file list) for visibility.
    tar -tf "${ARCHIVE}" | sort > "${MANIFEST}"
    n_files=$(wc -l < "${MANIFEST}")
    ls -lh "${ARCHIVE}"
    echo "Files in code archive: ${n_files}"

    echo "===================================================================="
    echo "[$(date)] sha256 checksum"
    echo "===================================================================="
    ( cd "${OUT_DIR}" && sha256sum "$(basename "${ARCHIVE}")" \
        | tee "$(basename "${ARCHIVE}").sha256" )

    echo "===================================================================="
    echo "[$(date)] Done — MODE=code"
    echo "===================================================================="
    echo "Artifacts:"
    echo "  ${ARCHIVE}"
    echo "  ${ARCHIVE}.sha256"
    echo "  ${MANIFEST}"
    echo
    echo "Send via magic-wormhole (from a login node):"
    echo "  pip install --user magic-wormhole"
    echo "  wormhole send ${ARCHIVE}"
    exit 0
fi

# =====================================================================
# FULL MODE — data + caches + results + code.
# =====================================================================

# ── Phase 1: parallel-gzip in place (-k preserves originals) ─────────
echo "===================================================================="
echo "[$(date)] Phase 1: pigz the big matrix .tsv files (in place, -k)"
echo "===================================================================="

gzip_one() {
    local src="$1"
    if [ ! -f "${src}" ]; then
        return 0
    fi
    if [ -f "${src}.gz" ]; then
        local sz
        sz=$(stat -c %s "${src}.gz" 2>/dev/null | awk '{printf "%.2f GiB", $1/1024/1024/1024}')
        echo "  skip (${sz} already gzipped): ${src##${SRC}/}"
        return 0
    fi
    local sz_in
    sz_in=$(stat -c %s "${src}" | awk '{printf "%.2f GiB", $1/1024/1024/1024}')
    echo "  pigz [${sz_in}] ${src##${SRC}/}"
    /usr/bin/pigz -p "${PIGZ_THREADS}" -"${PIGZ_LEVEL}" -k "${src}"
}

for sp in "${SPECIES[@]}"; do
    d="${SRC}/representations/${sp}"
    [ -d "${d}" ] || continue
    echo "── ${sp} ──"
    gzip_one "${d}/unitigs/patterns/patterns.samples.tsv"
    gzip_one "${d}/variants/matrix/snp_matrix.raw.tsv"
    gzip_one "${d}/variants/snp_matrix.raw.tsv"
    gzip_one "${d}/gene_pa/gene_pa_matrix.tsv"
    gzip_one "${d}/gene_cn/gene_cn_matrix.tsv"
done
echo

# ── Phase 2: build manifest ──────────────────────────────────────────
echo "===================================================================="
echo "[$(date)] Phase 2: build manifest of files to ship"
echo "===================================================================="
: > "${MANIFEST}"

# Feature matrices (gzipped variants of the .tsv we just produced)
for sp in "${SPECIES[@]}"; do
    for rel in \
        "representations/${sp}/unitigs/patterns/patterns.samples.tsv.gz" \
        "representations/${sp}/variants/matrix/snp_matrix.raw.tsv.gz" \
        "representations/${sp}/variants/snp_matrix.raw.tsv.gz" \
        "representations/${sp}/gene_pa/gene_pa_matrix.tsv.gz" \
        "representations/${sp}/gene_cn/gene_cn_matrix.tsv.gz"
    do
        if [ -f "${SRC}/${rel}" ]; then
            echo "${rel}" >> "${MANIFEST}"
        fi
    done
done

# Cohorts: ~125 MB total, all needed by the loader.
( cd "${SRC}" && find cohorts -type f -print >> "${MANIFEST}" )

# Clustering: just the *_clusters.csv that data_loader actually reads.
# Drops ~176 GB of PopPUNK working data (.h5/.dists/.npy/.core).
( cd "${SRC}" && find clustering -type f -name '*_clusters.csv' -print >> "${MANIFEST}" )

# External-model caches — only the per-species prediction TSV each
# wrapper reads. AMRrules: ~64 MB total; ResFinder: ~790 MB total.
for sp in "${SPECIES[@]}"; do
    for rel in \
        "amrrules_cache/${sp}/amrrules_predictions.tsv" \
        "resfinder_cache/${sp}/resfinder_predictions.tsv"
    do
        if [ -f "${SRC}/${rel}" ]; then
            echo "${rel}" >> "${MANIFEST}"
        fi
    done
done

# Existing benchmark results — ship in full so we can extend the runs
# on the destination (`workflow/scripts/claim_existing_results.py` walks
# this tree to back-fill Snakemake sentinels).
if [ -d "${SRC}/benchmark_results" ]; then
    ( cd "${SRC}" && find benchmark_results -type f -print >> "${MANIFEST}" )
fi

# Pre-generated configs (optional; regen on the destination anyway so
# absolute paths inside the YAMLs point at the new root).
if [ -d "${SRC}/configs" ]; then
    ( cd "${SRC}" && find configs -type f -print >> "${MANIFEST}" )
fi

sort -u "${MANIFEST}" -o "${MANIFEST}"

n_files=$(wc -l < "${MANIFEST}")
echo "Manifest entries (under ${SRC}): ${n_files}"
echo "First 5:"
head -5 "${MANIFEST}" | sed 's/^/    /'
echo "Last 5:"
tail -5 "${MANIFEST}" | sed 's/^/    /'
total_bytes=$(awk -v p="${SRC}/" '{print p$0}' "${MANIFEST}" | xargs -d '\n' -r stat -c %s 2>/dev/null | awk '{s+=$1} END {print s}')
total_human=$(awk -v b="${total_bytes:-0}" 'BEGIN{printf "%.2f GiB\n", b/1024/1024/1024}')
echo "Total raw size of manifest: ${total_human}"
echo

# ── Phase 3: write README that gets embedded in the tar ──────────────
cat > "${README}" <<EOF
CABBAGE benchmark — transfer payload
====================================
Generated:    $(date -u +"%Y-%m-%dT%H:%M:%SZ")
Source host:  $(hostname -f 2>/dev/null || hostname)
Source root:  ${SRC}
Code dir:     ${CODE_PARENT}/${CODE_REL}

Layout of the extracted folder
------------------------------
cabbage_payload/
  README.txt                              (this file)
  representations/<species>/              feature matrices (.tsv.gz):
                                          variants/, unitigs/patterns/,
                                          gene_pa/, gene_cn/
  cohorts/                                phenotype TSVs + index +
                                          filtering report
  clustering/<species>/                   PopPUNK / fastlin
                                          *_clusters.csv only
  amrrules_cache/<species>/               amrrules_predictions.tsv
  resfinder_cache/<species>/              resfinder_predictions.tsv
  benchmark_results/                      previously-completed runs
                                          (master_log.tsv, run_logs/,
                                          <species>/<drug>/<rep>/...)
  configs/                                pre-generated YAMLs (regen
                                          on the destination — see
                                          step 4)
  code/CABBAGE_analyses/                  full repo:
                                          workflow/, scripts/,
                                          master_file_v4.tsv.gz
  sif-images/kover.sif                    Kover container (if shipped)

Setup on the destination
------------------------
1. Verify integrity:
     sha256sum -c cabbage_payload.tar.sha256

2. Extract:
     tar -xf cabbage_payload.tar         # creates ./cabbage_payload/

3. Recreate the snakemake env on a login node (one-off):
     conda create -n snakemake -c conda-forge -c bioconda \\
         snakemake=8 snakemake-executor-plugin-slurm \\
         snakemake-executor-plugin-cluster-generic -y
     # The amr_benchmark / panta / snippy / etc. envs are created
     # automatically by Snakemake the first time each rule fires.

4. Point the workflow at this extracted tree.

   The data lives under \$PWD/cabbage_payload/. The workflow reads
   \`workflow/config/config.yaml::data_root\`. Either symlink the
   convention path:

     ln -s \$PWD/cabbage_payload /projects/<group>/<user>      # if you have write access
     # ...or edit config.yaml directly:

     cd cabbage_payload/code/CABBAGE_analyses/workflow
     # set: data_root: "/abs/path/to/cabbage_payload"

   Also review:
     - workflow/config/species_resources.yaml  (partition names + mem caps
                                                are site-specific — see
                                                comment block at top)
     - workflow/profiles/{slurm,pbs}/config.yaml

5. Back-fill sentinels so Snakemake recognises the shipped results as
   done and only schedules missing work:

     cd cabbage_payload/code/CABBAGE_analyses/workflow
     conda activate snakemake
     python scripts/claim_existing_results.py --preset default
     snakemake -n all --config preset=default          # dry-run: should show
                                                       # only the gaps

6. Launch a real campaign (incremental fan-out with --resume baked in):

     # All seven species, all drugs, default preset:
     snakemake all --profile profiles/pbs --config preset=default

     # Just one (species, drug) pair (e.g. as a smoke test):
     snakemake bm --profile profiles/pbs \\
         --config preset=default species=Neisseria_gonorrhoeae \\
                  drug=penicillin

   Full documentation: cabbage_payload/code/CABBAGE_analyses/workflow/README.md

Notes
-----
* The loader transparently handles .tsv and .tsv.gz feature matrices.
  Phenotype TSVs and cluster CSVs are read as plain text (already small).
* Only the matrix files referenced by the YAMLs were shipped; raw PopPUNK
  databases (.h5, .dists.npy, .core) were intentionally excluded. If
  you need to re-run PopPUNK on the destination, copy those separately.
* resfinder_cache/ contains only the per-species resfinder_predictions.tsv
  that the wrapper reads at benchmark time. The per-sample raw outputs
  (only consumed by resfinder_prerun.py to rebuild that TSV) are NOT
  in the payload.
* For SLURM-to-PBS (or vice versa) moves, only the *profile* needs to
  change (--profile profiles/slurm vs profiles/pbs). The per-rule
  resources still come from species_resources.yaml.
EOF

# ── Phase 4: create the tar ──────────────────────────────────────────
echo "===================================================================="
echo "[$(date)] Phase 4: build ${ARCHIVE}"
echo "===================================================================="
rm -f "${ARCHIVE}"

# Main payload from $SRC, with everything prefixed under cabbage_payload/.
tar -cf "${ARCHIVE}" \
    --transform 's,^,cabbage_payload/,S' \
    -C "${SRC}" -T "${MANIFEST}"

# Append the WHOLE repo (workflow/ + scripts/ + master_file_v4.tsv.gz)
# under cabbage_payload/code/. Exclude Snakemake state and other noise.
echo "Appending code dir: ${CODE_PARENT}/${CODE_REL}"
tar --append -f "${ARCHIVE}" \
    "${TAR_EXCLUDES[@]}" \
    --transform 's,^,cabbage_payload/code/,S' \
    -C "${CODE_PARENT}" \
    "${CODE_REL}"

# Append the README.
echo "Appending README"
tar --append -f "${ARCHIVE}" \
    --transform 's,^_README.txt$,cabbage_payload/README.txt,' \
    -C "$(dirname "${README}")" \
    "$(basename "${README}")"

# Append Kover SIF if it exists.
if [ -f "${SIF_PATH}" ]; then
    echo "Appending Kover SIF: ${SIF_PATH}"
    tar --append -f "${ARCHIVE}" \
        --transform 's,^,cabbage_payload/sif-images/,S' \
        -C "$(dirname "${SIF_PATH}")" \
        "$(basename "${SIF_PATH}")"
else
    echo "(No Kover SIF found at ${SIF_PATH} — skipping)"
fi

ls -lh "${ARCHIVE}"
echo

# ── Phase 5: sha256 ──────────────────────────────────────────────────
echo "===================================================================="
echo "[$(date)] Phase 5: sha256 checksum"
echo "===================================================================="
( cd "${OUT_DIR}" && sha256sum "$(basename "${ARCHIVE}")" \
    | tee "$(basename "${ARCHIVE}").sha256" )
echo

# ── Phase 6: send instructions ───────────────────────────────────────
echo "===================================================================="
echo "[$(date)] Done — MODE=full"
echo "===================================================================="
echo "Artifacts:"
echo "  ${ARCHIVE}"
echo "  ${ARCHIVE}.sha256"
echo "  ${MANIFEST}"
echo
echo "To send via magic-wormhole (run on a login node, not in this job):"
echo "  pip install --user magic-wormhole"
echo "  wormhole send ${ARCHIVE}"
echo
echo "On the destination host:"
echo "  pip install --user magic-wormhole"
echo "  wormhole receive"
echo "  sha256sum -c ${ARCHIVE##*/}.sha256"
echo "  tar -xf ${ARCHIVE##*/}        # creates ./cabbage_payload/"
echo "  cat cabbage_payload/README.txt"
