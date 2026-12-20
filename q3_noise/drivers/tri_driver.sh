#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
run1() { n=$(echo "$1" | cut -d" " -f1); c=$(echo "$1" | cut -d" " -f2); k=$(echo "$c" | tr "," "\n" | wc -l)
  Rscript 02_resampling/21_calib.R triple "$n" "$k" "$c" > "logs/tri_$n.log" 2>&1; }
export -f run1
xargs -P 30 -I{} bash -c "run1 \"{}\"" < "drivers/tri_jobs_$1.txt"
echo DONE > "logs/tri_done_$1.txt"
