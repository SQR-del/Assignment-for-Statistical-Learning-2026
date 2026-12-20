# 预测模型的共用实现

[返回表 2 对照](../README.md) · [表 2 的九个模型](../模型/) · [验证与计分](../../00_数据探索与内部验证/2_如何在训练数据中检验泛化/)

| 报告位置 | 模块 | 作用 |
|---|---|---|
| 第 1–2 节 | [common.py](common.py) | 读取训练标签与待预测组合，维护组合编号与提交行序。 |
| 第 3.1 节 | [krr.py](krr.py) · [krr_joint.py](krr_joint.py) | 局部核岭回归 v1、v2，以及联合核岭回归对照。 |
| 第 3.2 节 | [nn_emb.py](nn_emb.py) · [emb_adapter.py](emb_adapter.py) | 编号嵌入与 SMILES-CNN。 |
| 第 3.3 节 | [nn_v2.py](nn_v2.py) | 普通 MLP、Mag-MLP、类比编码和相应消融。 |
| 第 3.4 节 | [15 号融合入口](../模型/3.4_模型融合与评测结果/15_融合模型/run.py) | 按 0.4、0.4、0.2 组合 13 号、14 号与局部核岭回归 v2。 |
| 表 2 及图 5 的对照 | [classic_adapter.py](classic_adapter.py) · [models_emb.py](models_emb.py) · [common_emb.py](common_emb.py) | 经典方法与统一验证接口。 |
| 图 5 的补充模型 | [lgt.py](lgt.py) · [nn.py](nn.py) · [predict.py](predict.py) | LGT 原始实现和早期网络。`predict.py` 对应第 10 号第一版融合。 |

使用仓库根目录的 [数据准备说明](../../00_数据探索与内部验证/README.md) 和本目录的 [依赖清单](requirements.txt)。最终模型的训练和导出命令见[问题一](../README.md)。
