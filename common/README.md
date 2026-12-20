# 共用材料 · 数据探索、内部验证与评分

对应期末报告第 1–2 节。所有问题使用同一份公开训练数据。含阳性对照共 614 行，剔除后为 602 个组合。内部比较只使用公开训练标签。

| 顺序 | 查看内容 | 主要文件 |
|---|---|---|
| 1 | [数据探索](exploration/) | [行幅度和低幅度占比](exploration/outputs/row_rms.csv) · [参考组间相关性](exploration/outputs/corr_tnk.csv) |
| 2 | [留出验证与计分](validation/) | [统一验证程序](validation/harness.py)中的 `folds`、`masked` 和 `summarize` 定义表 1 的划分及表 2 的统计口径。 |
| 3 | [赛后提交记录](scores/) | [分数明细](scores/kaggle_scores.csv)保留历次记录。复核时筛选有效提交，按模型目录匹配。 |

### 输入和环境

从 [Kaggle 竞赛数据页](https://www.kaggle.com/competitions/open-problems-single-cell-perturbations/data)按竞赛使用条款取得文件，放在仓库根目录 `data/`。模型验证和导出需要 `de_train.parquet`、`id_map.csv`。重建标签还需 `adata_train.parquet`、`adata_obs_meta.csv` 和 `adata_excluded_ids.csv`。详细预处理见[问题二](../q2_calibration/03_calibration/)。

模型训练依赖见[依赖清单](../q1_prediction/src/requirements.txt)。嵌入模型与经典方法还使用 scikit-learn，绘图需要 Matplotlib。神经网络使用支持 CUDA 的 PyTorch。根目录的四条复核命令不重新训练。

### 验证口径

- A 轮流留出一种参考细胞的非锚点响应，共 4 折、514 个组合。
- V 在两个目标组中逐一留出锚点，共 30 折。其中 V 弱锚点覆盖 12 种药、24 个组合。
- 按表 2 的定义，`S = (A / 0.9402 + V弱 / 1.1625) / 2`。早期调参记录使用三折 A15，最终汇总从逐行误差按四折重算。

[旧目录调整脚本](archive/layout_scripts/)仅保留作版本记录，复现当前结果无需运行。
