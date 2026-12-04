#!/bin/bash
# 跑一个伪药拟合：参数 = 细胞类型 伪药
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
t=$(echo "$1" | tr -c "[:alnum:]\n" "_")
Rscript 11_fit_store.R "$1" "$2" > "logs/pseudo_${t}_$2.log" 2>&1
