# 18 SMILES-CNN

来自组员分支 `singlecell-perturbation-project` 的 `methods/09_smiles_cnn`，模型代码原样保留在 `Q1_跨细胞预测模型/src/nn_emb.py`，通过 `Q1_跨细胞预测模型/src/emb_adapter.py` 接入本仓库的验证框架。

**做法**：把药物的 SMILES 字符串逐字符编码，经一维卷积和最大池化得到分子表示，与细胞、药物的向量拼接后输出。

**共同设置**：输出为 25 维截断 SVD 表示，损失为按行的均方根误差，Adam，400 轮，学习率 3e-3，dropout 0.2；多个随机种子取中位数；预测截断到训练标签的逐基因范围。超参数沿用分支调好的值，没有在本仓库的验证上重新调整。

[运行入口](run.py) · [逐行误差](rows.csv) · [验证及赛后分数](scores.json)
