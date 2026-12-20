# 共享模型实现

期末报告采用 [15 号融合](../models/anchor_transfer/15_blend_v2/)，由 `nn_v2.py` 与 `krr.py` 实现。各模型通过 [harness.py](../../common/validation/harness.py) 验证。以下说明记录较早的第 10 号融合，期末结果请查阅[表 2 对照](../README.md)。

各方法共用的模块（数据读取、KRR、神经网络、组员分支代码的接口）。验证框架在 `common/validation/`，各方法的入口在 `q1_prediction/models/`。下文说明第一版融合模型 blend（`q1_prediction/models/anchor_transfer/10_blend`）的实现。

NeurIPS 2023 Kaggle "Open Problems – Single-Cell Perturbations"：由 T/NK 细胞（NK、CD4+、CD8+、Treg）的差异表达结果，预测 B 细胞和 Myeloid 细胞对 129 个化合物的 signed −log10 p（18,211 个基因，255 行）。评价指标为 MRRMSE（逐行 RMSE 的均值）。

训练数据中，B 和 Myeloid 各只有 17 行（15 个"锚点"化合物 + 2 个阳性对照）。所有模型选择只使用训练标签和我们自己的内部验证，没有使用官方测试标签，也没有按排行榜调参。

## 第一版融合模型（10 号）

```
blend = 0.4 · (底座 + I2) + 0.4 · (底座 + I1 + I2) + 0.2 · KRR v2
```

| 组成 | 文件 | 说明 |
|---|---|---|
| 底座 | `nn.py` | 参考第 4 名方案：先对可见标签做 TSVD（K=64，不中心化），用细胞类型和化合物的留一目标编码作输入；对训练编码加乘性噪声 N(1, 0.1)；8 个 MLP 同时训练（2 个隐层 × 512，dropout 0.3，AdamW，余弦学习率，400 epoch）；损失为精确的逐行 MRRMSE，包含子空间外残差 |
| I1 类比目标编码（创新 1） | `nn.py` | 对行 (c, d)：先按 d 在**其他** T/NK 细胞中与各参考化合物的相似度，做核岭回归得到权重；再用这组权重组合 c 自身的参考行（15 个锚点 + 2 个对照，不含 d）。训练行和测试行按同一方式构造 |
| I2 幅度输出头（创新 2） | `nn.py` | z = m·u，其中 ‖u‖=1，log m = MLP(h) + β_c·log‖化合物编码‖ + γ_c。方向和幅度分开建模，β、γ 按细胞类型学习 |
| KRR v2（本组框架） | `krr.py` | 以目标锚点的逐基因中位数为 null 参照，锚点间的类比关系用来源细胞谱上的线性核岭回归；c=0.4，α=3，同化合物迁移项投影到前 64 个来源主成分，输出截断到可见范围。来源为 NK/CD4+/Treg，两个阳性对照不参与 |

- 权重 0.4/0.4/0.2 是按预先声明的内部目标选出的，并在两次独立重复上确认（0.9254、0.9253；单模型"底座 + I2"为 0.936）。
- 神经网络每个组成部分都用 10 个随机种子训练，每个种子是 8 个网络的集成，最后对种子取中位数。

## 文件

| 文件 | 内容 |
|---|---|
| `common.py` | 读取数据、建索引、Kaggle 提交顺序、写提交文件并校验 |
| `krr.py` | KRR v1 / v2 |
| `nn.py` | 目标编码、I1、I2、网络训练与集成 |
| `../common/validation/validate.py` | 内部验证：底座、两项创新、KRR 和 blend 的消融，输出到 `common/validation/results/` |
| `krr_joint.py` | 联合 KRR（对照实验）：所有细胞一起拟合，输入和训练行与神经网络底座相同；不属于最终模型，见 `q1_prediction/models/anchor_transfer/05b_krr_joint` |
| `predict.py` | 用全部 614 行训练，生成 255 行预测，输出到 `results/blend_final/`（仅服务器；之前的检查记录在 `q1_prediction/archive/old_experiments/blend_final/`） |
| `nn_v2.py` | `nn.py` 的副本，改动做成开关，用于 11–15 号 |
| `emb_adapter.py`、`classic_adapter.py` | 把分支 `singlecell-perturbation-project` 的模型接入本框架（16–24 号） |
| `nn_emb.py`、`models_emb.py`、`common_emb.py` | 该分支 `code/` 下对应文件的原样副本（只做了在 GPU 上运行所需的最小改动） |

## 运行

需要一块 CUDA GPU（在 A40 上测试）。依赖见 `requirements.txt`，测试时的版本为 torch 2.10、numpy 2.2、scipy 1.15、pandas 2.3。

```bash
python q1_prediction/src/predict.py
```

约 75 秒，生成 `results/blend_final/blend_kaggle_ids.csv` 以及三个组成部分的文件。

```bash
python common/validation/validate.py
```

约 7 分钟，生成 `common/validation/results/rows.csv` 和 `summary.json`。

`predict.py` 每次都会做泄漏检查：把测试行的占位标签分别设为 0 和 1e5，要求所有组成部分的预测完全相同（实测差异为 0）。它还会与之前导出的文件比较：与已提交的 `blend_v1` 最大差异为 8.8e-8，只是 CSV 保存精度带来的舍入误差。

## 内部验证（`validate.py` 输出）

- **协议 A**：依次留出一种 T/NK 细胞，只保留它的 15 个锚点和 2 个对照，预测它的官方测试化合物。四种细胞都计入（CD8+ 只有 13 个锚点）。
- **协议 V1**：在 B/Myeloid 上逐个留出锚点。V1w 只统计在来源细胞中响应较弱的锚点，它们更像大多数测试化合物。
- **目标函数**：objective = mean(V1w / 1.1625, A / 0.9402)。分母是 KRR v1 的值，所以 KRR v1 = 1.000。2026-11-16 之前用的是不计 CD8+ 的 A15（除以 0.9894），那个目标在运行任何神经网络之前就已确定，下表模型的选择也是按它做的；按现行目标重算后排序不变。

| 模型 | A | V1 | V1w | objective |
|---|---:|---:|---:|---:|
| **blend** | 0.921 | 1.842 | 1.026 | **0.931** |
| 底座 + I2 | 0.937 | 1.903 | 1.030 | 0.942 |
| 底座 + I1 + I2 | 0.949 | 1.990 | 1.024 | 0.945 |
| 底座 + I1 | 0.937 | 2.104 | 1.050 | 0.950 |
| 底座 | 0.938 | 2.088 | 1.064 | 0.957 |
| 底座 + 第 4 名后处理（收缩） | 0.952 | 2.117 | 1.100 | 0.980 |
| KRR v2 | 0.946 | 1.731 | 1.133 | 0.990 |
| KRR v1 | 0.940 | 1.890 | 1.163 | 1.000 |

## 官方分数（赛后提交，Kaggle id 顺序）

| 提交文件 | private | public |
|---|---:|---:|
| KRR v1 | 0.830 | 0.604 |
| 底座（事后消融） | 0.813 | 0.595 |
| 底座 + I2 | 0.753 | 0.597 |
| **blend（第一版）** | **0.752** | **0.591** |

参考：private 第 1 名 0.729，金牌线 ≤ 0.745，银牌线 ≤ 0.758，中位数 0.793。blend 约排在第 23 名（共 1098 队）。

## 注意事项

- **提交顺序**：Kaggle 要求按 (cell_type, sm_name) 排序，id 0–127 为 B 细胞，128–254 为 Myeloid。`data/id_map.csv` 本身的行序与此不同，是 B/Myeloid 交错排列，不能直接使用；`common.Table.kaggle` 已经处理。
- **内部验证的局限**：内部验证能判断方向，但会低估幅度建模的作用。I2 相对底座的提升，内部 objective 是 −2.1%，官方 private 是 −7.4%。
- **标签生成研究（`q2_calibration/01_labels/`）**：按组织方公开的原始脚本重建了标签生成流程，结果与 `de_train.parquet` 逐数值一致；确认 B/Myeloid 训练标签只用训练孔拟合（自由度约 168），测试标签用全部样本拟合（按 NK 类推约 424）。旧目录 `results/label_generation_study/` 用的协变量和计数与官方不同，其中的放大倍数和校准实验结论已作废并删除。
- **旧代码**：原 LGT 代码已移到 `q1_prediction/archive/code_lgt_20260930/`。`q1_prediction/archive/old_experiments/krr_null_v1/`、`q1_prediction/archive/old_experiments/krr_v2/` 里的旧脚本依赖其中的 `experiment.py`。

## 其他方法

基线方法和各代表性方法（全零、中位数、同化合物均值、KRR、神经网络各消融变体、blend）各有一个文件夹，放在项目根目录的 `methods/` 下，用同一套验证协议评估，总表见 `q1_prediction/models/README.md`。
