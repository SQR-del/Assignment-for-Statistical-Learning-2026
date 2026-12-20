#!/usr/bin/env bash
# Run on Linux with a fresh checkout, the competition files and the Q2 label cache.
# Rebuild the noise inputs for Figures 7–8 and Tables 5–6 using saved model errors.
set -euo pipefail
cd "$(dirname "$0")/.."
a='5.1a_孔内重抽样'
b='5.1b_对照孔重分组'
c='5.2-5.3_预测误差与全零基线比较'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NWORK="${NWORK:-2}"

python3 "$a/10_prepare_cells.py"
for cell in 'NK cells' 'T cells CD4+' 'T cells CD8+' 'T regulatory cells' 'B cells' 'Myeloid cells'; do
    tag=$(printf '%s' "$cell" | tr -c '[:alnum:]' '_')
    Rscript "$a/11_fit_store.R" "$cell"
    if [[ "$cell" != 'B cells' && "$cell" != 'Myeloid cells' ]]; then
        Rscript "$a/13_validate_fast.R" "$cell" "$NWORK"
    fi
    Rscript "$a/15_resample.R" "$cell" "$NWORK" 100
    python3 "$a/16_debias.py" "$tag" "$NWORK"
    Rscript "$b/q3r_null.R" "$cell" 100 "$NWORK"
    # Two plate sets and eight rows per set. The job identifiers match cal_jobs.txt.
    for pseudo in {A,B}_{A..H}; do
        run="${tag}__pseudo_${pseudo}"
        Rscript "$a/11_fit_store.R" "$cell" "$pseudo"
        Rscript "$a/15_resample.R" "$cell" "$NWORK" 100 "$pseudo"
        python3 "$a/16_debias.py" "$run" "$NWORK"
        Rscript "00_实验设计/23_var_split.R" "$run" "$NWORK"
    done
done

python3 "$a/17_summarise.py"
while read -r run ids || [[ -n "$run" ]]; do
    [[ -n "$run" ]] || continue
    Rscript "$a/21_calib.R" calib "$run" "$NWORK" "$ids"
done < "批处理脚本/cal_jobs.txt"
python3 "$a/22_calib_eval.py" real "$NWORK"
python3 "$b/24_stage2_pseudo.py"
python3 "$b/q3r_floor.py"
python3 "$c/28_floor_vs_models.py"
python3 "$c/32_v2_compare.py"
python3 "$c/report.py"
