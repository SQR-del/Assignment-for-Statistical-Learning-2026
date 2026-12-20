#!/bin/bash
# 阶段 2 阳性对照拆组：一个作业 = 细胞类型 + 拆组名（如 BEL_A_C）。拟合 -> 细胞级重抽样 (B=100) -> k^2 校正 (21_calib.R calib)
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
ct="$1"; ps="$2"; t=$(echo "$ct" | tr -c "[:alnum:]\n" "_"); nm="${t}__pcsplit_${ps}"; lg="logs/pc_${nm}.log"
Rscript 02_resampling/11_fit_store.R "$ct" "$ps" > "$lg" 2>&1 || exit 1
Rscript 02_resampling/15_resample.R "$ct" 1 100 "$ps" >> "$lg" 2>&1 || exit 1
ci=$(python3 -c "import pandas as pd; r=pd.read_csv('resample/$nm/rows.csv'); print(int(r.ci.iloc[0]))")
Rscript 02_resampling/21_calib.R calib "$nm" 1 "$ci" >> "$lg" 2>&1 || exit 1
echo "OK $nm" >> "$lg"
