import sys
import csv
import re
import statistics
import operator
import os.path
import os
import random
import collections
import time
import gzip

GOOD_TAXO = {"salmonella enterica","escherichia coli","klebsiella pneumoniae","neisseria gonorrhoeae", "streptococcus pneumoniae","staphylococcus aureus","mycobacterium tuberculosis"}


cabbage_biosample = dict()
nn = 0
with open('master_file_v2.tsv', newline='', encoding='utf-8') as csvfile:
    file_content = csv.reader(csvfile, delimiter='	', quotechar='"')
    for line in file_content:
        nn += 1
        if nn == 1:
            continue
        biosample = line[0]
        species = line[1].lower()
        
        cabbage_biosample[biosample] = species
        


out = open('log_change_v2_to_v3.tsv', 'w+')
to_modify = dict()
to_remove = set()
nn = 0
with open('aggregated_2025_05_species_call.tsv', newline='', encoding='utf-8') as csvfile:
    file_content = csv.reader(csvfile, delimiter='	', quotechar='"')
    for line in file_content:
        nn += 1
        if nn == 1:
            continue
        biosample = line[0]
        s1 = line[-4].lower()
        s2 = line[-2].lower()
        
        # we consider column sylph_species in priority and, if unknown, the column sylph_species_pre_202505
        if s2 != 'unknown':
            species = s2
        elif s1 != 'unknown' and s1 != 'na':
            species = s1
        else:
            species = 'unknown'
        
        # save modifications to apply
        if biosample in cabbage_biosample:
            if species == 'unknown':
                continue
            elif species != cabbage_biosample[biosample]:
                if species in GOOD_TAXO:
                    to_modify[biosample] = species
                    out.write(biosample + '	' + cabbage_biosample[biosample] + '	' + species + '	to rename\n')
                else:
                    to_remove.add(biosample)
                    out.write(biosample + '	' + cabbage_biosample[biosample] + '	' + species + '	to remove\n')
out.close()


out2 = open('master_file_v3.tsv', 'w+')
with open('master_file_v2.tsv', newline='', encoding='utf-8') as csvfile:
    file_content = csv.reader(csvfile, delimiter='	', quotechar='"')
    for line in file_content:
        biosample = line[0]
        
        # ignore entries with unwanted species
        if biosample in to_remove:
            continue
        
        # change species
        if biosample in to_modify:
             print(biosample)
             out2.write(biosample + '	' + to_modify[biosample].capitalize() + '	' + '	'.join(line[2:]) + '\n')
        # or do nothing
        else:
             out2.write( '	'.join(line) + '\n')
out2.close()



