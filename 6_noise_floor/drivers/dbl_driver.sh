#!/bin/bash
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
rm -rf dbl
run1() { n=$(echo "$1" | cut -d" " -f1); c=$(echo "$1" | cut -d" " -f2); k=$(echo "$c" | tr "," "\n" | wc -l)
  Rscript 18_double_boot.R "$n" "$k" "$c" > "logs/dbl_$n.log" 2>&1; }
export -f run1
xargs -P 24 -I{} bash -c "run1 \"{}\"" < logs/dbl_jobs.txt
python3 19_double_boot_eval.py eval 48 > logs/dbl_eval.log 2>&1
echo DONE > logs/dbl_done.txt
