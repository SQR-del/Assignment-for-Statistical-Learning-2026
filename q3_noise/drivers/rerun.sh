#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
eval "$(sed -n "/^run_ps()/,/^export/p" drivers/stage1_driver.sh)"
xargs -P 32 -I{} bash -c "run_ps {}" < drivers/pseudo_rerun.txt
echo DONE > logs/rerun_done.txt
