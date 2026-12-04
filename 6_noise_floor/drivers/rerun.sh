#!/bin/bash
cd "/home/sqr/NIPS 2023 Single-Cell Perturbation Prediction/6_noise_floor"
eval "$(sed -n "/^run_ps()/,/^export/p" logs/stage1_driver.sh)"
xargs -P 32 -I{} bash -c "run_ps {}" < logs/pseudo_rerun.txt
echo DONE > logs/rerun_done.txt
