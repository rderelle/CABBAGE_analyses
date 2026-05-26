#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# CABBAGE benchmark — prepare a single-file payload for cluster-to-
# cluster transfer (e.g. via magic-wormhole).
#
# What we pack
#   1. Feature matrices, gzipped in place with -k so concurrent benchmark
#      jobs on the source cluster keep working:
#        representations/<sp>/{variants,unitigs/patterns,gene_pa,gene_cn}/...tsv.gz
#   2. Cohorts + cluster labels + (optional) pre-generated YAMLs:
#        cohorts/                      (phenotype TSVs + index + filtering report)
#        clustering/                   (only *_clusters.csv — drops the GBs
#                                       of PopPUNK .h5/.dists/.npy/.core)
#        configs/                      (optional; regen on the destination
#                                       anyway so paths point at the new root)
#   3. External-model caches the wrappers read at benchmark time:
#        amrrules_cache/<sp>/amrrules_predictions.tsv     (~64 MB total)
#        resfinder_cache/<sp>/resfinder_predictions.tsv   (~790 MB total)
#      We deliberately skip the per-sample raw ResFinder outputs under
#      resfinder_cache/<sp>/<sample_id>/ — those are only the *input* to
#      resfinder_prerun.py and aren't touched by the benchmark itself.
#   4. Existing results we want to extend on the destination:
#        benchmark_results/                              (~1.2 GB)
#   5. Code + container:
#        code/CABBAGE_analyses/scripts/benchmark/        (Python + slurm)
#        sif-images/kover.sif                            (if present)
#
# Output
#   $OUT_DIR/cabbage_payload.tar
#   $OUT_DIR/cabbage_payload.tar.sha256
#   $OUT_DIR/cabbage_payload.manifest.txt
#
# Sending the tarball
#   pip install --user magic-wormhole
#   wormhole send $OUT_DIR/cabbage_payload.tar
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

# ── User-tunable paths ───────────────────────────────────────────────
SRC=${SRC:-/projects/b35bt/public/mnsubuga}
CODE_PARENT=${CODE_PARENT:-/home/b35bt/mnsubuga.b35bt/scripts}
CODE_REL=${CODE_REL:-CABBAGE_analyses/scripts/benchmark}
SIF_PATH=${SIF_PATH:-/home/b35bt/mnsubuga.b35bt/sif-images/kover.sif}
OUT_DIR=${OUT_DIR:-${SRC}/transfer}

# Override pigz threads from the env if you want; otherwise use all cores.
PIGZ_THREADS=${PIGZ_THREADS:-${SLURM_CPUS_PER_TASK:-16}}
PIGZ_LEVEL=${PIGZ_LEVEL:-6}     # 6 = balanced, 9 = ~5% smaller, slower

ARCHIVE=${OUT_DIR}/cabbage_payload.tar
MANIFEST=${OUT_DIR}/cabbage_payload.manifest.txt
README=${OUT_DIR}/_README.txt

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
echo "[$(date)] CABBAGE benchmark — transfer-prep"
echo "  SRC          = ${SRC}"
echo "  CODE         = ${CODE_PARENT}/${CODE_REL}"
echo "  KOVER SIF    = ${SIF_PATH}"
echo "  OUT_DIR      = ${OUT_DIR}"
echo "  PIGZ threads = ${PIGZ_THREADS} (level ${PIGZ_LEVEL})"
echo "===================================================================="
df -h "${SRC}" | tail -1
echo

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
# wrapper reads.  AMRrules: ~64 MB total; ResFinder: ~790 MB total.
# Skips per-sample raw ResFinder outputs (only inputs to resfinder_prerun.py,
# not the benchmark itself).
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
# on the destination (rebuild_master_log.py walks this tree).
if [ -d "${SRC}/benchmark_results" ]; then
    ( cd "${SRC}" && find benchmark_results -type f -print >> "${MANIFEST}" )
fi

# Pre-generated configs (optional; the destination should regen anyway
# so absolute paths inside the YAMLs point at the new root).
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
                                          on the destination — see step 4)
  code/${CODE_REL}/                       benchmark Python + slurm code
  sif-images/kover.sif                    Kover container (if shipped)

Setup on the destination
------------------------
1. Verify integrity:
     sha256sum -c cabbage_payload.tar.sha256

2. Extract:
     tar -xf cabbage_payload.tar          # creates ./cabbage_payload/

3. Recreate the conda env:
     conda create -n amr_benchmark python=3.10 -y
     conda activate amr_benchmark
     pip install scikit-learn xgboost lightgbm pyyaml scipy psutil

4. Regenerate YAMLs so every absolute path points at this extracted
   tree.  The flags below bake the bundled cache / SIF locations into
   each YAML so the wrappers read from inside cabbage_payload/:

     DST=\$PWD/cabbage_payload
     python \$DST/code/${CODE_REL}/slurm/generate_configs.py \\
       --index               \$DST/cohorts/index.tsv \\
       --representations-dir \$DST/representations \\
       --clustering-dir      \$DST/clustering \\
       --out                 \$DST/configs \\
       --include-externals   kover resfinder amrrules \\
       --resfinder-cache-root \$DST/resfinder_cache \\
       --amrrules-cache-root  \$DST/amrrules_cache \\
       --kover-sif           \$DST/sif-images/kover.sif \\
       --layout              by-species

5. Submit jobs against the bundled results dir so --resume can extend
   the runs we already shipped.  Recommended RAM by species (peak GiB):
     Neisseria_gonorrhoeae       ~140  ->  245 GiB partition OK
     Staphylococcus_aureus        ~70  ->  245 GiB partition OK
     Streptococcus_pneumoniae    ~190  ->  384 GiB partition needed
     Klebsiella_pneumoniae       ~250  ->  384 GiB partition needed
     Salmonella_enterica         ~750  ->  >=768 GiB / 1 TiB node
     Mycobacterium_tuberculosis ~1100  ->  >=1.5 TiB node
     Escherichia_coli           ~1300  ->  >=1.5 TiB node

   Example launch (one species, resuming the shipped results):
     bash \$DST/code/${CODE_REL}/slurm/launch_all.sh \\
          --species      Escherichia_coli \\
          --results-dir  \$DST/benchmark_results \\
          --resume \\
          \$DST/configs

Notes
-----
* The loader transparently handles .tsv and .tsv.gz feature matrices.
  Phenotype TSVs and cluster CSVs are read as plain text (already small).
* Only the matrix files referenced by the YAMLs were shipped; raw PopPUNK
  databases (.h5, .dists.npy, .core) were intentionally excluded.  If
  you need to re-run PopPUNK on the destination, copy those separately.
* resfinder_cache/ contains only the per-species resfinder_predictions.tsv
  that the wrapper reads at benchmark time.  The per-sample raw outputs
  (only consumed by resfinder_prerun.py to rebuild that TSV) are NOT
  in the payload.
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

# Append the code dir (different filesystem root).
echo "Appending code dir: ${CODE_PARENT}/${CODE_REL}"
tar --append -f "${ARCHIVE}" \
    --transform 's,^,cabbage_payload/code/,S' \
    -C "${CODE_PARENT}" \
    "${CODE_REL}"

# Append the README.
echo "Appending README"
tar --append -f "${ARCHIVE}" \
    --transform 's,^.*/_README.txt$,cabbage_payload/README.txt,' \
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
echo "[$(date)] Done"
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
