# 药物簇 + 化学辅助的三模型调整与提交

> 目标：利用药物响应簇的聚集性和化学相似度，调整当前最好的三种模型（embedding / SMILES-CNN / hybrid），提高同簇药物的预测相关性，并生成提交。
> 代码：`methods/14_cluster_adapt/`；报告数据：`methods/14_cluster_adapt/p1_eval.csv`、`p1_components.npz`、`submission_log.txt`；最终提交：`results/submission_cluster.csv`。

> **口径更新（2026-12）**：本报告的 P1/mrrmse 与提交后处理是历史结果；统一官方模型口径见
> `REPORT.md §0.1` 与 `results/benchmark_teammate_summary.md`。

---

## 1. 做法

### 1.1 药物簇（leakage-safe）

对每个 P1 折，只用**训练折可见的完整细胞**构造药物签名：

1. 在每个可见完整细胞 `c` 内，把响应按药物中心化：`R(c,d) = y(c,d) − mean_d y(c,·)`；
2. 对所有可见细胞求平均，得到每个药的响应签名 `S(d)`；
3. 基因标准化 → PCA 20 维 → KMeans（k=10）。

对真实测试 B/Myeloid，使用 4 个完整细胞（它们的标签全部可用）拟合簇；**不使用 B/Myeloid 的测试药标签**。

### 1.2 化学相似度

用 SMILES 字符 1–3-gram 指纹（与项目现有 `common.smiles_fingerprints` 一致）计算余弦相似度。全基因组的 Mantel r 只有 0.055，因此化学相似度**只作为簇内平滑的权重**，不做全局迁移。

### 1.3 辅助特征（每个 cell × drug）

- **簇平滑响应**：同簇其他药物在**其他细胞**中的平均响应（leave-one-drug-out）；
- **化学邻居响应**：top-20 化学相似药物在**其他细胞**中的加权平均响应；
- 两者拼接后 PCA 64 维，作为三个模型的附加数值输入。

### 1.4 三个模型的调整

| 模型 | 原输入 | 调整 |
|---|---|---|
| embedding | cell id + drug id | + 簇/化学辅助特征（`EmbMLP2`） |
| hybrid | ids + dsig(PCA) | + 簇/化学辅助特征（与 dsig 拼接） |
| SMILES-CNN | SMILES 字符 + cell/drug emb | + 簇/化学辅助特征（新增数值分支） |

同时把训练目标做**簇一致性混合**：`y_mix = 0.9·y + 0.1·y_cluster`，其中 `y_cluster` 是同一细胞、同一簇其他药物的平均响应（leave-one-out）。这会让模型学到“同簇响应更接近”的结构。

### 1.5 后处理：簇 + 化学平滑

对每个测试药 `d`：

```
p_new(d) = (1−λ)·p(d) + λ · Σ_{d'∈same cluster, d'≠d} w(d,d')·p(d') / Σw
w(d,d') = 1 + 0.5·chem_sim(d,d')
```

- λ=0：原始三模型融合；
- λ 越大，同簇预测越一致；λ=1 时完全用簇内（化学加权）平均。

---

## 2. 结果

### 2.1 重训后的三模型融合（P1，1 seed，200 epochs）

> 这里重训版为了控制时间只用了 1 seed/200 epochs，绝对分数低于主报告的多 seed 模型；重点看**相对变化**。

| 设置 | mrrmse | 簇内预测相关 | 与真实簇均值相关 |
|---|---:|---:|---:|
| 原始三模型（无辅助、无平滑） | 1.2531 | 0.438 | 0.264 |
| + 簇/化学辅助 + γ=0.1 | 1.1922 | 0.545 | 0.300 |
| + 平滑 λ=0.4 | 1.1225 | 0.792 | 0.464 |
| + 平滑 λ=0.8 | 1.0733 | 0.955 | 0.546 |
| + 平滑 λ=1.0 | 1.0629 | 0.996 | — |

- 簇/化学辅助本身把 mrrmse 从 1.253 降到 1.192，簇内预测相关从 0.438 升到 0.545。
- 平滑进一步降 mrrmse 并大幅提高簇内相关；λ=1 最好，但会丢失药物个体差异（见 §3 的 caveat）。

### 2.2 对已有强模型做后处理（不重训）

直接对 `results/predictions/P1__*.npz` 里的强模型做簇/化学平滑：

| 模型 | λ | mrrmse | 簇内预测相关 | 与真实簇均值相关 |
|---|---:|---:|---:|---:|
| ensemble | 0 | 0.9005 | 0.457 | 0.462 |
| ensemble | 0.2 | **0.8994** | 0.559 | 0.512 |
| ensemble | 0.4 | 0.9030 | 0.679 | 0.565 |
| mlp_torch_wide | 0 | 0.8955 | 0.388 | 0.375 |
| mlp_torch_wide | 0.2 | **0.8908** | 0.491 | 0.424 |
| mlp_torch_wide | 0.4 | 0.8918 | 0.620 | 0.475 |

**λ=0.2 是强模型上的甜点**：mrrmse 略降/持平，簇内相关提高约 0.10，与真实簇均值的相关提高约 0.04–0.05。λ 再大，簇内相关继续升，但 mrrmse 在 CD4+/NK 上开始变差。

分细胞的 P1 最优 λ（ensemble / mlp_wide）：

| 细胞 | ensemble 最优 λ | mlp_wide 最优 λ |
|---|---:|---:|
| CD4+ | 0.10 | 0.10 |
| Treg | 0.30 | 0.25 |
| CD8+ | 0.25 | 0.40 |
| NK | 0.00 | 0.25 |

因此全局取 **λ=0.2** 是保守且稳健的选择。

### 2.3 为什么最终提交用“强融合 + 后处理”，而不是重训版

- 重训版受限于 1 seed/200 epochs，P1 mrrmse 1.06–1.19；而现有 `0.5·embed + 0.3·smiles + 0.2·hybrid` 融合（`results/submission_robust2.csv`）P1 mrrmse 约 0.90。
- 对强模型做 λ=0.2 平滑，能在**不损失 mrrmse**的前提下提高簇内相关；这比重训一个更弱的模型更可靠。
- 重训代码保留在 `methods/14_cluster_adapt/run.py`，后续可用更多 seed/epoch 继续调。

---

## 3. Caveat：簇内“真实相关”本身很低

在 P1 的留出细胞上，**真实标签**的簇内两两相关只有约 **0.08**（k=4–20 都差不多）。簇结构主要体现在“与簇均值的相关”（约 0.28），而不是全基因两两相关。因此：

- 平滑提高的主要是**预测的簇一致性**（以及和真实簇均值的相关），不能理解为“真实标签在簇内高度相关”。
- λ 太大（→1）会把药物个体差异抹掉；虽然 P1 mrrmse 可能更好，但对真实 B/Myeloid 有风险。最终选 λ=0.2，是在“提高簇一致性”和“保留药物特异性”之间的折中。
- 化学相似度只在簇内做权重（β=0.5），没有做全局化学迁移；这与 EDA 中“全局化学解释力弱”的结论一致。

---

## 4. 最终提交

- 基础文件：`results/submission_robust2.csv`（= `submission.csv`，0.50 embedding + 0.30 SMILES-CNN + 0.20 hybrid）。
- 处理：对 B/Myeloid 的测试药，按 4 个完整细胞拟合的 10 个响应簇 + 化学权重，做 **λ=0.2** 的簇内平滑；裁剪到训练范围。
- 输出：`results/submission_cluster.csv`，格式 **255×18212**，列顺序与 `sample_submission.csv` 一致，无 NaN。

预测层面的变化：

| 细胞 | mean\|base\| | mean\|new\| | mean\|Δ\| | 簇内相关 base→new | 逐行相关 base-new |
|---|---:|---:|---:|---:|---:|
| B cells | 0.358 | 0.349 | 0.034 | 0.579 → **0.687** | 0.990 |
| Myeloid cells | 0.513 | 0.505 | 0.045 | 0.724 → **0.820** | 0.992 |

即：整体幅度基本不变（mean|Δ| 约 0.03–0.05，逐行相关 0.99），但同簇药物的预测一致性明显提高。这是本次调整的直接目标。

---

## 5. 复现

```powershell
# P1 评估：重训版 vs 后处理平滑
python methods/14_cluster_adapt/eval.py

# 生成最终提交（强融合 + λ=0.2 平滑）
python methods/14_cluster_adapt/make_submission.py
```

| 文件 | 内容 |
|---|---|
| `methods/14_cluster_adapt/cluster_utils.py` | 簇、化学相似度、辅助特征、平滑、簇内相关 |
| `methods/14_cluster_adapt/run.py` | 三模型（embedding/SMILES/hybrid）+ 簇/化学辅助 |
| `methods/14_cluster_adapt/eval.py` | P1 评估与 λ 网格 |
| `methods/14_cluster_adapt/make_submission.py` | 最终提交 |
| `results/submission_cluster.csv` | 本次提交 |
| `methods/14_cluster_adapt/p1_eval.csv` | P1 各设置指标 |
