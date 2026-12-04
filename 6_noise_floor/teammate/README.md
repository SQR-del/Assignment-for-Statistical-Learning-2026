# 问题三：标签噪声与 MRRMSE 下界（精简代码）

本目录把原来 09–12 与两个 R 脚本合并为 **1 个 Python + 1 个 R**。

| 文件 | 作用 |
|---|---|
| `problem3.py` | `pseudobulk` / `norm` / `split` / `summary` / `floor` / `decomp` / `leakage` |
| `problem3_limma.R` | `core`（真实标签） / `null`（DMSO 伪药物零标签） |
| `PROBLEM3_REPORT.md` | 详细版报告（附录） |
| `outputs/` | 小 CSV/JSON/图；大 `*.bin` / `*.npz` / `*.parquet` 已忽略 |

## 运行

```bash
python data_analysis/limma/problem3.py pseudobulk   # 需要 data/adata_train.parquet
python data_analysis/limma/problem3.py split

Rscript data_analysis/limma/problem3_limma.R core \
  --counts data_analysis/limma/outputs/dmso_null/pseudobulk_counts.bin \
  --meta   data_analysis/limma/outputs/dmso_null/pseudobulk_meta.csv \
  --genes  data_analysis/limma/outputs/dmso_null/pseudobulk_genes.csv \
  --out    data_analysis/limma/outputs/dmso_null/validate_B_stats \
  --design percell --covariates "plate_name + row" --cell "B cells" --save-stats

Rscript data_analysis/limma/problem3_limma.R null \
  --cell-dir data_analysis/limma/outputs/dmso_null/cells/B_cells \
  --draws 100 --out data_analysis/limma/outputs/dmso_null/null_B --seed 1 --ncores 8

python data_analysis/limma/problem3.py summary
python data_analysis/limma/problem3.py floor
python data_analysis/limma/problem3.py decomp
python data_analysis/limma/problem3.py leakage
```

`problem3.py summary` 需要 R 产出的 `null_*_draws.csv` / `null_*_null_labels.bin`；
`decomp` / `leakage` 还需要 `results/predictions/P1__*.npz`。缺少时脚本会打印提示并跳过。

结论见根目录 `data_analysis/PROBLEM3_4_REPORT.md` §2。
