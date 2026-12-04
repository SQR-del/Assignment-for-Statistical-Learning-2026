#!/bin/bash
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
run1() { n=$(echo "$1" | cut -d" " -f1); c=$(echo "$1" | cut -d" " -f2); k=$(echo "$c" | tr "," "\n" | wc -l)
  Rscript 21_calib.R triple "$n" "$k" "$c" > "logs/tri_$n.log" 2>&1; }
export -f run1
xargs -P 30 -I{} bash -c "run1 \"{}\"" < "logs/tri_jobs_$1.txt"
echo DONE > "logs/tri_done_$1.txt"
