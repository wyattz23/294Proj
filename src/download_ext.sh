#!/bin/bash
# External files for the overnight round: ProCan replicate runs, DepMap 24Q2 RNA, Complex Portal.
D=/scratch/users/xiangz/294Proj/data/ext
g(){ curl -sSL --fail --retry 3 -o "$2" "$1" && echo "OK $2 $(stat -c %s "$2")" || echo "FAIL $2"; }
g https://ndownloader.figshare.com/files/36155439 $D/procan_rep/README.md
g https://ndownloader.figshare.com/files/34411136 $D/procan_rep/mapping_replicates.txt
g https://ndownloader.figshare.com/files/34411235 $D/procan_rep/matrix_8498_replicates.txt
g https://ndownloader.figshare.com/files/46489732 $D/depmap24q2/Model.csv
g https://ndownloader.figshare.com/files/46500415 $D/depmap24q2/README.txt
g https://ndownloader.figshare.com/files/46490878 $D/depmap24q2/expr_logp1.csv
g https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv $D/complexportal/9606.tsv
md5sum $D/depmap24q2/*.csv
