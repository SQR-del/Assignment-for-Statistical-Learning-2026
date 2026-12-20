#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
run1() { n=$(echo "$1" | cut -d" " -f1); c=$(echo "$1" | cut -d" " -f2); k=$(echo "$c" | tr "," "\n" | wc -l)
  Rscript 5.1a_孔内重抽样/21_calib.R calib "$n" "$k" "$c" >> "logs/cal_$n.log" 2>&1; }
export -f run1
xargs -P 10 -I{} bash -c "run1 \"{}\"" < 批处理脚本/cal_jobs.txt
echo DONE > logs/cal_done.txt
