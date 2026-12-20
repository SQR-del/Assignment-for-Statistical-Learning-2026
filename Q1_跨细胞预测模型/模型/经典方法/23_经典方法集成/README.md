# 23 经典方法集成

来自组员分支 `singlecell-perturbation-project` 的第一轮提交（分支 REPORT.md §12）。模型代码原样保留在 `Q1_跨细胞预测模型/src/models_emb.py`、`Q1_跨细胞预测模型/src/nn_emb.py`，特征由 `Q1_跨细胞预测模型/src/common_emb.py` 的 `build_views` 构造，通过 `Q1_跨细胞预测模型/src/classic_adapter.py` 接入本仓库的验证框架。

**做法**：pca_ridge(α=10) + ridge(α=10) + PLS(20) + 核岭 RBF（dsig, csig，α=1） + KNN(k=5，距离加权) 的等权平均。组成按分支 REPORT.md §5 的表推断（分支现有代码里的 `ensemble` 已是 §13 调参后的另一版本）。

**特征**：SMILES 字符 n-gram 指纹的 PCA、药物签名 dsig（同药在其他 T/NK 细胞的平均响应）与细胞签名 csig（本细胞锚点药的平均响应）各自的 PCA，以及两者的幅度，共约 260 维；签名只用训练折可见行。预测截断到训练标签的逐基因范围。

本目录使用本组统一验证与赛后提交记录。表 2 中的私有榜和公开榜误差为 0.878 和 0.637。

[运行入口](run.py) · [逐行误差](rows.csv) · [验证及赛后分数](scores.json)
