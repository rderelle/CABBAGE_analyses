import csv
import statistics
import matplotlib.pyplot as plt

MIN_COMPLETNESS = 98
MAX_CONTAMINATION = 3
MIN_N50 = 10000
MAX_GENOME_RATIO = 1.2   # genome_size must be <= 1.2 * median

master_file = "master_file_v3.tsv"
tsv_file = "aggregated_2025_05_checkm2.tsv"
output_master_v4 = "master_file_v4.tsv"
output_filtered_out = "log_filtered_out_QC.tsv"


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def save_sorted_plot(values, ylabel, title, output_png, log_y=False, hlines=None):
    if not values:
        print(f"Skipping {output_png}: no values")
        return

    values_sorted = sorted(values)
    x = list(range(1, len(values_sorted) + 1))

    plt.figure(figsize=(8, 5))
    plt.scatter(x, values_sorted, s=1)

    if hlines:
        for h in hlines:
            plt.axhline(h, linestyle="--")

    plt.xlabel("Rank (sorted genomes)")
    plt.ylabel(ylabel)
    plt.title(title)

    if log_y:
        positive_values = [v for v in values_sorted if v > 0]
        if positive_values:
            plt.yscale("log")

    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()

    print(f"Saved {output_png}")


# --------------------------------------------------
# Read master file v3
# biosample ID is assumed to be in column 1 (index 0)
# species is assumed to be in column 2 (index 1)
# --------------------------------------------------
master_rows = []
accession_to_species = {}

with open(master_file, newline="", encoding="utf-8") as csvfile:
    reader = csv.reader(csvfile, delimiter="\t", quotechar='"')
    header = next(reader)

    for row in reader:
        if not row:
            continue
        biosample = row[0]
        species = row[1].lower()
        master_rows.append(row)
        accession_to_species[biosample] = species

print(f"Rows in {master_file}: {len(master_rows)}")


# --------------------------------------------------
# First pass: collect genome sizes per species
# only for biosamples present in master_file_v3.tsv
# --------------------------------------------------
species_to_sizes = {}

with open(tsv_file, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        accession = row["sample_accession"]
        if accession not in accession_to_species:
            continue

        species = accession_to_species[accession]
        genome_size = safe_int(row["Genome_Size"])
        if genome_size is None:
            continue

        species_to_sizes.setdefault(species, []).append(genome_size)

species_to_median = {}
for species, sizes in species_to_sizes.items():
    if sizes:
        species_to_median[species] = statistics.median(sizes)

print("Median genome size per species:")
for species, med in species_to_median.items():
    print(f"{species}\t{med}")


# --------------------------------------------------
# Second pass: evaluate QC for each accession in CheckM file
# --------------------------------------------------
passed_accessions = set()
failed_qc_info = {}

all_n50 = []
all_genome_ratio = []
all_contamination = []
all_completeness = []

kept_n50 = []
kept_genome_ratio = []
kept_contamination = []
kept_completeness = []

with open(tsv_file, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")

    for row in reader:
        accession = row["sample_accession"]
        if accession not in accession_to_species:
            continue

        species = accession_to_species[accession]
        median_size = species_to_median.get(species)
        if median_size is None or median_size == 0:
            continue

        completeness = safe_float(row["Completeness_Specific"])
        contamination = safe_float(row["Contamination"])
        genome_size = safe_float(row["Genome_Size"])
        contig_n50 = safe_int(row["Contig_N50"])

        if (
            completeness is None
            or contamination is None
            or genome_size is None
            or contig_n50 is None
        ):
            failed_qc_info[accession] = {
                "species": species,
                "Completeness_Specific": completeness,
                "Contamination": contamination,
                "Genome_Size": genome_size,
                "species_median_genome_size": median_size,
                "genome_size_over_median": None,
                "Contig_N50": contig_n50,
                "failure_reason": "missing_qc_value"
            }
            continue

        genome_ratio = genome_size / median_size

        all_n50.append(contig_n50)
        all_genome_ratio.append(genome_ratio)
        all_contamination.append(contamination)
        all_completeness.append(completeness)

        reasons = []
        if completeness < MIN_COMPLETNESS:
            reasons.append("low_completeness")
        if contamination > MAX_CONTAMINATION:
            reasons.append("high_contamination")
        if genome_ratio > MAX_GENOME_RATIO:
            reasons.append("large_genome_size_ratio")
        if contig_n50 <= MIN_N50:
            reasons.append("low_contig_n50")

        if not reasons:
            passed_accessions.add(accession)

            kept_n50.append(contig_n50)
            kept_genome_ratio.append(genome_ratio)
            kept_contamination.append(contamination)
            kept_completeness.append(completeness)
        else:
            failed_qc_info[accession] = {
                "species": species,
                "Completeness_Specific": completeness,
                "Contamination": contamination,
                "Genome_Size": int(genome_size),
                "species_median_genome_size": median_size,
                "genome_size_over_median": round(genome_ratio, 4),
                "Contig_N50": contig_n50,
                "failure_reason": ";".join(reasons)
            }

print("\nNumber of biosamples in master file:", len(accession_to_species))
print("Number passing QC:", len(passed_accessions))
print("Number failing QC:", len(failed_qc_info))


# --------------------------------------------------
# Write master_file_v4.tsv
# Keep only rows whose biosample ID passed QC
# --------------------------------------------------
with open(output_master_v4, "w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out, delimiter="\t")
    writer.writerow(header)

    kept_rows = 0
    for row in master_rows:
        biosample = row[0]
        if biosample in passed_accessions:
            writer.writerow(row)
            kept_rows += 1

print(f"Wrote {output_master_v4} with {kept_rows} rows")


# --------------------------------------------------
# Write filtered-out biosamples with QC metrics
# Also includes biosamples present in master but absent from QC output
# --------------------------------------------------
biosamples_with_qc = passed_accessions.union(failed_qc_info.keys())
biosamples_missing_from_qc = set(accession_to_species.keys()) - biosamples_with_qc

for accession in biosamples_missing_from_qc:
    species = accession_to_species[accession]
    failed_qc_info[accession] = {
        "species": species,
        "Completeness_Specific": None,
        "Contamination": None,
        "Genome_Size": None,
        "species_median_genome_size": species_to_median.get(species),
        "genome_size_over_median": None,
        "Contig_N50": None,
        "failure_reason": "not_found_in_qc_file"
    }

with open(output_filtered_out, "w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out, delimiter="\t")
    writer.writerow([
        "sample_accession",
        "species",
        "Completeness_Specific",
        "Contamination",
        "Genome_Size",
        "species_median_genome_size",
        "genome_size_over_median",
        "Contig_N50",
        "failure_reason"
    ])

    for accession in sorted(failed_qc_info):
        info = failed_qc_info[accession]
        writer.writerow([
            accession,
            info["species"],
            info["Completeness_Specific"],
            info["Contamination"],
            info["Genome_Size"],
            info["species_median_genome_size"],
            info["genome_size_over_median"],
            info["Contig_N50"],
            info["failure_reason"]
        ])

print(f"Wrote {output_filtered_out} with {len(failed_qc_info)} rows")


# --------------------------------------------------
# Plots for all accession IDs contained in the master file
# and found with usable QC values
# --------------------------------------------------
save_sorted_plot(
    all_n50,
    ylabel="Contig N50",
    title="Sorted Contig N50 (all accessions)",
    output_png="sorted_contig_n50.png",
    log_y=True,
    hlines=[MIN_N50]
)

save_sorted_plot(
    all_genome_ratio,
    ylabel="Genome size / species median",
    title="Sorted genome size ratio (all accessions)",
    output_png="sorted_genome_ratio.png",
    hlines=[MAX_GENOME_RATIO]
)

save_sorted_plot(
    all_contamination,
    ylabel="Contamination (%)",
    title="Sorted contamination (all accessions)",
    output_png="sorted_contamination.png",
    hlines=[MAX_CONTAMINATION]
)

save_sorted_plot(
    all_completeness,
    ylabel="Completeness (%)",
    title="Sorted completeness (all accessions)",
    output_png="sorted_completeness.png",
    hlines=[MIN_COMPLETNESS]
)