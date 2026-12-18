#!/bin/bash
# Downloads public datasets. Each file into data/raw. Untrusted data: no execution from there.
set -u
cd /scratch/users/xiangz/294Proj/data/raw
dl () { # url outname
  if [ -s "$2" ]; then echo "SKIP $2"; return; fi
  echo "GET $2 <- $1"
  curl -sSL --retry 3 --retry-delay 5 -o "$2.part" "$1" && mv "$2.part" "$2" && echo "OK $2 $(du -h $2|cut -f1)" || echo "FAIL $2"
}
B=https://cog.sanger.ac.uk/cmp/download
dl $B/Proteomics_20250211.zip procan_proteomics.zip
dl $B/rnaseq_merged_20260323.zip rnaseq_merged.zip
dl $B/model_list_20261013.csv model_list.csv
dl $B/gene_identifiers_20241212.csv gene_identifiers.csv
dl $B/growth_rate_20220907.csv growth_rate.csv
dl $B/cnv_summary_latest.csv.gz cnv_summary.csv.gz
# CCLE proteomics (Nusinow 2020, Gygi lab)
dl https://gygi.hms.harvard.edu/data/ccle/protein_quant_current_normalized.csv.gz ccle_protein_quant.csv.gz
echo "=== DONE ==="
ls -la
