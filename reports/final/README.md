# 期末报告 · 阅读与复算

[阅读 PDF](final.pdf) · [LaTeX 源码](final.tex) · [插图](fig/) · [复算命令](../../README.md)

| 期末报告 | 对应目录 | 旧版附录中的目录 |
|---|---|---|
| 第 1–2 节，表 1，图 1–2 | [探索](../../common/exploration/) · [验证](../../common/validation/) · [评分](../../common/scores/) | `1_data_exploration`、`3_validation`、`5_official_scores` |
| 第 3 节，表 2，图 3–5 | [模型](../../q1_prediction/models/) · [实现](../../q1_prediction/src/) | `4_models`、`src` |
| 第 4 节，表 3–4，图 6 | [标签重建](../../q2_calibration/01_labels/) · [锚点校准](../../q2_calibration/03_calibration/) | `2_label_generation`、`reports/row_se_20261216` |
| 第 5 节，表 5–6，图 7–8 | [实验噪声](../../q3_noise/) · [模型比较](../../q3_noise/05_comparison/) | `6_noise_floor` |
| 第 6 节，表 7，图 9–10 | [关联与配对](../../q4_specificity/) · [残差迁移](../../q4_specificity/03_transfer/) | `7_target_expression` |

在本目录运行两遍 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error final.tex` 即可用随附的十张 PDF 图编译。正文中的“源文件包”指随稿另附的绘图和汇总代码包。仓库中的结果核对脚本直接读取各问题目录的 CSV。
