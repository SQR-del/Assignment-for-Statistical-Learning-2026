# 问题四 · 靶点表达、作用方式与响应特异性

对应期末报告第 6 节、表 7 和图 9–10。三个步骤分别检验单个组合的关联、药物对的相似性和预测修正的实际收益。

| 步骤 | 期末报告结论 | 原始结果 |
|---|---|---|
| [01 相对表达与特异性](01_association/) | 120 种药共 480 个组合，Spearman 相关为 0.001，95% 区间为 [−0.052, 0.056]。 | [关联表](01_association/outputs/assoc_table_max.csv) · [置换检验](01_association/outputs/permutation_results.csv) |
| [02 配对与稳健性](02_checks/) | 共享靶点的 94 对药物中，作用方式相同的 28 对平均相似度为 0.191，另外 66 对为 0.044。 | [全部药物对](02_checks/out/pairs_all.csv) · [配对检验](02_checks/out/checks.txt) · [置信区间](02_checks/out/scope_ci.txt) |
| [03 残差迁移](03_transfer/) | 在 53 个组合上选择权重 0.3，再在另外 16 个组合中检验。9 个改善，平均误差从 2.237 降至 2.188。 | [选权重](03_transfer/out/e2_rows.csv) · [表 7 的逐行结果](03_transfer/out/e1_rows.csv) · [事先登记](03_transfer/registered/) |

B 组的误差从 1.714 降至 1.378，髓系组从 2.761 升至 2.997。这项修正没有加入问题一的最终融合模型。

在仓库根目录执行 `python -X utf8 q4_specificity/report.py`，可核对关联、分组相似度和表 7。重新计算的顺序见[技术细节](技术细节.md)。[补充分析](研究说明.md)与[探索图](figures/)提供案例和敏感性检验，报告图 9–10 在[期末插图](../reports/final/fig/)中。

[历史版本](archive/)保留原始结论。迁移实验的 [登记脚本](03_transfer/registered/q4t_transfer.py)按原字节保存，[运行版](03_transfer/q4t_transfer.py)适配当前目录。
