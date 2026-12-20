#!/bin/bash
# 跑一个伪药拟合：参数 = 细胞类型 伪药
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
t=$(echo "$1" | tr -c "[:alnum:]\n" "_")
Rscript 02_resampling/11_fit_store.R "$1" "$2" > "logs/pseudo_${t}_$2.log" 2>&1
