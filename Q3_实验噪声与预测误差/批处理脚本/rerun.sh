#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
eval "$(sed -n "/^run_ps()/,/^export/p" 批处理脚本/stage1_driver.sh)"
xargs -P 32 -I{} bash -c "run_ps {}" < 批处理脚本/pseudo_rerun.txt
echo DONE > logs/rerun_done.txt
