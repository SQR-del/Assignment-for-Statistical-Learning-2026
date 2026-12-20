#!/bin/bash
# 阶段 1 驱动：等真实药重抽样和伪药拟合结束 -> 去偏（真实药）-> 伪药重抽样 + 去偏
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
while [ $(grep -c "^" logs/resample_real.log 2>/dev/null) -lt 6 ] || [ ! -f logs/pseudo_done.txt ]; do sleep 30; done
for t in NK_cells T_cells_CD4_ T_cells_CD8_ T_regulatory_cells B_cells Myeloid_cells; do python3 02_resampling/16_debias.py $t 48 > logs/debias_$t.log 2>&1; done
ls fit_store | grep __pseudo_ | sed "s/\.rds$//" > logs/pseudo_runs.txt
run_ps() { n="$1"; ct=$(case ${n%__pseudo_*} in NK_cells) echo "NK cells";; T_cells_CD4_) echo "T cells CD4+";; T_cells_CD8_) echo "T cells CD8+";;
  T_regulatory_cells) echo "T regulatory cells";; B_cells) echo "B cells";; Myeloid_cells) echo "Myeloid cells";; esac)
  Rscript 02_resampling/15_resample.R "$ct" 1 100 "${n##*__pseudo_}" > logs/resample_$n.log 2>&1 && python3 02_resampling/16_debias.py "$n" 1 > logs/debias_$n.log 2>&1; }
export -f run_ps
xargs -P 32 -I{} bash -c "run_ps {}" < logs/pseudo_runs.txt
echo STAGE1DONE > logs/stage1_done.txt
