Official (but private) repo for the AMR genotype/phenotype heritability and ML benchmarking.

------------------------------------------------------------------------
### data
Everything is stored in `/rds/general/project/cabbagedata/live/`.<br/>

Genomic data are located in:
- ATB assembly files: `ATB_assemblies`
- ATB proteome files: `ATB_proteomes`

These 2 directories contain 10 subdirectories, named 0 to 9, which correspond to the last digit of the biosample ID (eg, the assembly of `SAMD00499420` is stored in the directory `ATB_assemblies/0`).<br/>

Note: for some biosample IDs, the proteome files is not available.<br/>

The master file containing all biosample information is `master_file_vX.tsv.gz` (`X` being the versioning), located in this repo. The selection of entries was done from the PrecisionAMR database as follows:
- ignored entries added since CABBAGE
- only considered species belonging to {'Salmonella enterica','Escherichia coli','Klebsiella pneumoniae','Neisseria gonorrhoeae', 'Streptococcus pneumoniae','Staphylococcus aureus','Mycobacterium tuberculosis'}
- only considered biosample IDs with an ATB assembly
- only considered entries with either a non-conflicting CLSI/EUCAST updated phenotype or a phenotype (if both, the updated phenotype was selected)

In v1, the total number of biosample IDs is 141,415.

------------------------------------------------------------------------

### SNP calling + SNP presence/absence matrix

Requirement: snippy (bioconda install).<br/>

The SNP calling and matrix construction are performed using the script
`snps.py` via its subcommands `call` and `matrix`.

##### Option A --- input as a directory (`--indir`)

When `--indir` is used, assembly filenames (minus extensions) become
sample names in the final matrix.

``` bash
# Step 1: SNP calling
./snps.py call --indir assemblies/ -r ref.fa -o out_snippy -t 8

# Resume SNP calling (if job stopped)
./snps.py call --indir assemblies/ -r ref.fa -o out_snippy -t 8 --resume

# Step 2: Build matrix
./snps.py matrix --indir out_snippy/ -o final_matrix.tsv
```

##### Option B --- input as a 2-column TSV mapping file (`--infile`)

If `--infile` is used, the TSV file must have **no header** and
contain: - column 1: sample/isolate name - column 2: path to the input
file

For `call`, column 2 must point to an **assembly** file:

biosample1`<TAB>`/path/to/assembly1.fas.gz\
biosample2`<TAB>`/path/to/assembly2.fas.gz\
biosample3`<TAB>`/path/to/assembly3.fas.gz

``` bash
# Step 1: SNP calling (from mapping file)
./snps.py call --infile assemblies.tsv -r ref.fa -o out_snippy -t 8

# Step 2: Build matrix (from mapping file)
# Here column 2 must point to the per-isolate filtered SNP TSV files.
./snps.py matrix --infile filtered_snps.tsv -o final_matrix.tsv
```

Example `filtered_snps.tsv` (no header), produced after running `call`:

biosample1`<TAB>`out_snippy/biosample1.snps.filtered.tsv\
biosample2`<TAB>`out_snippy/biosample2.snps.filtered.tsv\
biosample3`<TAB>`out_snippy/biosample3.snps.filtered.tsv

------------------------------------------------------------------------

### Gene presence/absence matrix

Requirement: none.

``` bash
# From a directory of gzipped proteomes (default: UniRef90 classification)
./gene_matrix.py --indir proteomes_gz/ -o gene_presence_absence.tsv

# From a directory using UniRef50 instead of UniRef90
./gene_matrix.py --indir proteomes_gz/ --uniref 50 -o gene_presence_absence.tsv

# From a 2-column mapping file (isolate<TAB>path_to_gzipped_fasta)
./gene_matrix.py --infile isolates_and_paths.tsv -o gene_presence_absence.tsv
```

Same logic for sample names with `--indir` and `--infile` as in
`snps.py`.
