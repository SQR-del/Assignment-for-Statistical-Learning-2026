# 问题二 · 标签生成与幅度校准

对应期末报告第 4 节、表 3–4 和图 6。同一批锚点的观测不变，增加其他样本也会改变拟合的自由度与标准误。四种方案在同样的 58 个已测组合上比较。

| 步骤 | 要回答的问题 | 直接查看 |
|---|---|---|
| [01 标签重建](01_labels/) | 能否复现公开标签？ | [614 行比对](01_labels/results/verify_official.txt) · [小样本与全样本模拟](01_labels/results/sim_summary.txt) |
| [02 误差来源](02_mechanism/) | 除了自由度，权重和标准误如何变化？ | [权重干预](02_mechanism/results/weights_summary.txt) · [方差分组](02_mechanism/results/group_variance_summary.txt) |
| [03 锚点校准](03_calibration/) | 已测锚点的幅度能否更接近全样本结果？ | [表 3 标准误](03_calibration/standard_error.csv) · [表 4、图 6 配对明细](03_calibration/calibration.csv) |
| [04 预测检验](04_prediction/) | 只调整自由度能否改善未测组合预测？ | [局部 KRR 检验](04_prediction/results/krr_aligned_summary.txt) |

联合校准后，组合幅度变化率 MAE 从 12.83 降至 6.85 个百分点，逐基因幅度 MAE 从 0.1716 降至 0.1378。该结论限于已测锚点。未测组合的预测检验单独列出。

从仓库根目录执行 `python -X utf8 q2_calibration/03_calibration/reproduce/verify.py`。复算 58 个组合只需 NumPy 和 pandas。重建标签与校准过程见[运行说明](03_calibration/)，其余模拟和对照见[技术细节](技术细节.md)。
