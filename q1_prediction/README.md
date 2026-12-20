# 问题一 · 跨细胞预测模型

对应期末报告第 3 节、表 2 和图 3–5。先比较基线与经典模型，再比较结构特征、幅度分支和融合。使用 [共用验证程序](../common/validation/harness.py) 在相同留出折上计分。

| 报告中的比较 | 代码和逐行误差 |
|---|---|
| 全零基线、经典方法集成与局部核岭回归 | [00 全零](models/baselines/00_zero/) · [23 经典集成](models/classical/23_ensemble_r1/) · [05a 局部 KRR](models/anchor_transfer/05a_krr_local/) |
| 结构信息对预测的影响（图 3） | [16 编号嵌入](models/embedding/16_embedding/) · [18 SMILES-CNN](models/embedding/18_smiles_cnn/) |
| 方向、幅度与类比编码（图 4） | [11 普通 MLP](models/anchor_transfer/11_nn_v2_base/) · [13 Mag-MLP](models/anchor_transfer/13_nn_v2_base_I2/) · [14 加类比编码](models/anchor_transfer/14_nn_v2_base_I1_I2/) |
| 最终融合与模型排名（图 5） | [15 融合模型](models/anchor_transfer/15_blend_v2/) · [评分记录](../common/scores/) |

**最终模型**将 13 号和 14 号各赋权 0.4，05a 局部 KRR 赋权 0.2。综合指标为 0.925，私有榜 0.734，公开榜 0.573。18 号在协议 A 和公开榜上误差最低。10 号为早期融合版本。

### 从根目录运行

```bash
python -X utf8 q1_prediction/report.py
```

这会按正文顺序从 `rows.csv` 汇总表 2 的九个模型，再计算图 5 中 21 个学习模型及内部排名前 15 的秩相关。按有效提交筛选的模型中包括两个已归档方法。

训练和导出需先完成[数据准备](../common/)。下面两条命令分别运行内部验证和生成提交文件。内部验证会更新该方法目录的结果，建议在新副本中运行。

```bash
python q1_prediction/models/anchor_transfer/15_blend_v2/run.py
python q1_prediction/models/anchor_transfer/15_blend_v2/run.py --export
```

[全部模型及分数](models/)按方法族组织，目录内的 `run.py`、`rows.csv` 和 `scores.json` 分别是运行入口、逐行误差和汇总。共用模型实现在 [src](src/)，早期实验在 [archive](archive/)。
