#!/bin/bash
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
while [ ! -f logs/pc_done.txt ]; do sleep 60; done
ls fit_store | grep __pcsplit_ | sed "s/\.rds$//" | xargs -P 12 -I{} sh -c "Rscript 23_var_split.R {} 4 > logs/split_{}.log 2>&1"
python3 27_pcsplit.py 32 > logs/pcsplit_eval.log 2>&1
echo DONE > logs/pc_post_done.txt
