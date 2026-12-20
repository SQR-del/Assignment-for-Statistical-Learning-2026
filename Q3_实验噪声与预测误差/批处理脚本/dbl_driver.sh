#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
rm -rf dbl
run1() { n=$(echo "$1" | cut -d" " -f1); c=$(echo "$1" | cut -d" " -f2); k=$(echo "$c" | tr "," "\n" | wc -l)
  Rscript 5.1a_孔内重抽样/18_double_boot.R "$n" "$k" "$c" > "logs/dbl_$n.log" 2>&1; }
export -f run1
xargs -P 24 -I{} bash -c "run1 \"{}\"" < 批处理脚本/dbl_jobs.txt
python3 5.1a_孔内重抽样/19_double_boot_eval.py eval 48 > logs/dbl_eval.log 2>&1
echo DONE > logs/dbl_done.txt
