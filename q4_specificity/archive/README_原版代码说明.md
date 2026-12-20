# 问题四：细胞类型特异响应能否由靶点表达解释（精简代码）

原 `te_common.py`、`assoc.py`、`01_targets.py … 09_figures.py` 已合并为 **单文件 `problem4.py`**。

| 子命令 | 作用 |
|---|---|
| `targets` | 146 药 → 靶点基因注释 + 覆盖率 |
| `baseline` | DMSO 基线 log2(CPM+1)（读 `limma/outputs/normpseudobulk_long.parquet`） |
| `response` | 4×140 方差分解 → 强度/特异性 |
| `assoc` | 靶点表达 vs 响应（H1/H2） |
| `permutation` | N1 药–靶点 / N2 匹配基因 / N3 响应置换 |
| `pairwise` | 同靶点药对交互谱相似度 |
| `axl` | 6 细胞锚点 + AXL/髓系阳性对照 |
| `robustness` | 高置信、去极强药、留一药、top1000 等 |
| `figures` | `outputs/figures/fig1–fig8.png` |
| `all` | 依次运行以上全部 |

## 运行

```bash
# 基线：复用问题三的 norm pseudobulk，或显式生成
python data_analysis/limma/problem3.py norm

python data_analysis/target_expression/problem4.py all
# 或分步
python data_analysis/target_expression/problem4.py targets
python data_analysis/target_expression/problem4.py baseline
...
```

随机种子：`20261001`（主关联/置换）、`20261002`（同靶点药对）、`20261003`（AXL）。

产物：`outputs/target_annotation.csv`、`specificity.csv`、`assoc_table_max.csv`、
`permutation_results.csv`、`pairwise_same_target.csv`、`axl_case.json`、`robustness.csv`、
`figures/fig1–fig8.png`。大文件 `interaction_resid.npz`、`permutation_null.npz`、
`baseline_logcpm.parquet` 已由 `.gitignore` 忽略，可由脚本重建。

结论见 `data_analysis/PROBLEM3_4_REPORT.md` §3；详细版见 `PROBLEM4_REPORT.md`。
