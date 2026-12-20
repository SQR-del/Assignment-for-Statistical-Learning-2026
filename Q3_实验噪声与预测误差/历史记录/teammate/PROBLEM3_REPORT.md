> **2026-12-01 修订说明：** 本文件是原版的详细报告，未逐段修订。修订后的结论以 `../README.md`（问题三合并版）与 `PROBLEM3_4_REPORT_revised.md` 为准，改动见 `REVISIONS.md`。

# 问题三完整报告：标签噪声与 MRRMSE 下界

> 数据：NeurIPS 2023 Open Problems – Single-Cell Perturbations。
> 目标：估计标签本身的噪声，给出模型 MRRMSE 的可达下界，并分解模型误差。
> 代码：`data_analysis/limma/09_build_pseudobulk.py`、`run_limma_core.R`、
> `run_dmso_null.R`、`09_dmso_null_summary.py`、`10_floor_by_strength.py`、
> `11_error_decomp_exact.py`、`12_leakage_check.py`。
> 结果：`data_analysis/limma/outputs/dmso_null/`（已在 `.gitignore` 中忽略大文件）。

---

## 0. 结论摘要

1. **精确 DMSO 零标签给出的 floor 是 0.51–0.65（按细胞），远高于旧 `05_noise.py` 的 T/NK 估计（0.14–0.44），也低于旧 Myeloid 估计（0.90）。**
2. **官方测试 B/Myeloid 的弱行下界：0.70–0.73；零效应绝对下界：0.62–0.65；测试加权区间约 0.621–0.719。**
3. **误差分解必须区分两种口径：**
   - 对齐官方 MRRMSE 的 **equal-row**：ensemble 的噪声约 **65%**，方向 20%，幅度 15%；
   - 总 MSE 的 **aggregate**：噪声约 **20%**，方向 47%，幅度 33%。
   旧报告“噪声只占 1–3%”是旧噪声 floor 造成的，不能再用。
4. **没有发现测试标签泄漏。** 所有模型的 below-floor 比例都显著低于全零基线；特征构造只使用训练折；`validate.py --sanity` 全部通过。
5. **B/Myeloid 官方测试的可约空间明显小于 T/NK P1。** 以 V1w=1.015 的 fusion 为例，弱行 floor 0.72 已解释约 50% 的总 MSE（equal-row 约 71% 的 MRRMSE）；私有榜 0.734 与弱行 floor 很接近，但口径不同，不能直接相减。

---

## 1. 问题与定义

标签为 Limma 有符号 `−log10 p`：

```
y = sign(logFC) * (-log10 p)
```

我们要求的是：在官方标签生成流程下，**即使模型完美预测“真实响应”，观测标签仍然会有多大误差**。这给出 MRRMSE 的下界（等价于精度的上界）。

MRRMSE：

```
MRRMSE = mean_row sqrt( mean_gene (y - yhat)^2 )
```

因此：
- 逐行噪声方差 `V_row = mean_g Var(L_g | row)`；
- 理想模型的 MRRMSE 下界 = `mean_row sqrt(V_row)`；
- 旧的“floor 是模型 MSE 的 1–3%”必须重新检验，因为标签是非线性变换的 p 值，不是普通高斯噪声。

---

## 2. 数据与标签流程

### 2.1 Pseudobulk

按官方预处理重建：

- 每个样本 = `(plate_name, well, cell_type)` 的原始 count 之和；
- 剔除 `data/adata_excluded_ids.csv` 指定的 `(obs_id, gene)` 条目；
- 保留 18,211 个基因；
- 共 **2,558 个 well×cell-type 样本**，27.1M 个非零条目。

脚本：`09_build_pseudobulk.py`。

### 2.2 Limma 流程

每个细胞类型分别拟合：

```r
DGEList(counts) -> calcNormFactors() -> voom(design)
-> lmFit() -> contrasts.fit() -> eBayes(robust=TRUE)
```

设计：`~ 0 + sm_name + plate_name + row`（`plate` 已嵌套 donor，因此不再单列 donor）。对比：每个药物 − DMSO。

### 2.3 与官方 `de_train` 的验证

| 细胞 | rows | mean\|Δ\| | max\|Δ\| | Pearson | Spearman | slope |
|---|---:|---:|---:|---:|---:|---:|
| B | 17 | 0.333 | 74.7 | 0.971 | 0.9981 | 1.004 |
| Myeloid | 17 | 0.348 | 74.1 | 0.977 | 0.9988 | 0.999 |
| CD4+ | 146 | 0.072 | 164.9 | 0.983 | 0.9992 | 1.004 |

弱标签高度一致（Spearman≈0.999、slope≈1）；强标签的极端基因仍有差异，所以不是逐值 2e-10 一致。若使用中期报告里的官方脚本替换 `run_limma_core.R`，零标签可以进一步精确化；但当前零标签的**尺度**已足以给出 floor。

---

## 3. E3.1 精确 DMSO 伪药物零标签

### 3.1 构造

每个细胞有 **48 个 DMSO well**。每次：

1. 抽 **3 个 well（每个 donor 1 个）** 改名为 `FAKE_xxxx`；
2. 其余 45 个保留为 DMSO 参照；
3. 用 2.2 的流程重新拟合，取 `FAKE − DMSO` 的标签；
4. 重复 B 次（B/Myeloid 100 次，T/NK 10 次）。

零标签的理论基准：若 p 在 H0 下均匀，则

```
E[L^2] = 2/(ln10)^2 = 0.377  ->  rmse = 0.614
```

### 3.2 结果

| 细胞 | draws | 精确 null floor | 均值 95% CI | 旧 technical | 旧/新 |
|---|---:|---:|---|---:|---:|
| B | 100 | **0.6474** | [0.6374, 0.6585] | 0.6965 | 1.08× |
| Myeloid | 100 | **0.6117** | [0.5981, 0.6265] | 0.9016 | 1.47× |
| NK | 10 | 0.6326 | [0.5799, 0.7105] | 0.4347 | 0.69× |
| CD4+ | 10 | 0.5506 | [0.5339, 0.5732] | 0.3629 | 0.66× |
| CD8+ | 10 | 0.5614 | [0.5198, 0.6137] | 0.1378 | 0.25× |
| Treg | 10 | 0.5105 | [0.4899, 0.5354] | 0.1871 | 0.37× |
| **B/Myeloid 加权** | 100/100 | **0.6296** | **[0.6210, 0.6386]** | 0.7987 | 1.27× |

- 零标签统计：mean≈0，sd≈0.62–0.65，mean|L|≈0.35–0.45，约 90% 的 |L|<1，符合 H0 的 p 值分布。
- 旧 `05_noise.py` 的 T/NK floor 系统性偏低，Myeloid 偏高；精确 null 把所有细胞拉回 **0.51–0.65**。
- 理论 0.614 是参考；B/Myeloid 小模型略高、T/NK 大模型略低，说明 limma/eBayes 的 p 值校准在两类模型上有差异，**empirical null 才是正确参照**。

产出：`null_floor_by_cell.csv`、`null_floor_summary.json`、`pipeline_validation.csv`、`null_*_null_labels.bin`、`null_*_draws.csv`、`figures/dmso_null_floor.png`。

---

## 4. E3.2 按行强度分层的 floor

零标签只覆盖“真实效应为 0”的行。真实弱药仍有少量信号，噪声会略大。做法：

- 读取每个 anchor 行的 limma `t`、`df.total`（B≈178，Myeloid≈171）；
- 对非中心 t 模拟 `Var(L | λ, df)`；
- 用矩估计 `λ̂ = sqrt(max(t² − df/(df−2), 0))` 做偏差校正；
- 以 DMSO null 方差为基线，只叠加信号增量：

```
floor(row) = sqrt(Var_null + mean_g max(Var(L|λ̂_g) − Var(L|0), 0))
```

- 用中期报告 §2.2 的因素二弱行比值（B 1.01、Myeloid 0.96）映射到测试大模型；弱标签下因素一 <1%。

### 4.1 结果

| 细胞 | df | DMSO null | 弱 anchor floor | 强 anchor floor | 正对照 floor | 大模型 null | 大模型弱行 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 178.4 | 0.647 | **0.728** [0.708, 0.764] | 1.366 | 0.960–1.545 | 0.654 | **0.735** |
| Myeloid | 171.0 | 0.612 | **0.732** [0.683, 0.833] | 1.471 | 1.107–2.040 | 0.587 | **0.703** |

官方测试加权（B 128 + Myeloid 127）：

```
绝对下界（大模型零效应行）   0.621
现实弱行估计（大模型弱 anchor） 0.719
```

- 噪声 floor 随强度上升：0.61–0.65（零效应）→ 0.70–0.73（弱行）→ 1.37–1.47（强行）→ 最高 2.2（正对照）。
- 官方测试绝大多数是弱药，因此 **E3.3 用 0.70–0.73 作为弱行中心估计，0.62–0.65 作为绝对下界**。
- 旧 B floor 0.697 恰好接近弱行 floor；旧 Myeloid 0.902 明显偏高；旧 T/NK 0.14–0.44 明显偏低。

产出：`floor_by_strength.csv`、`floor_by_strength_summary.json`、`figures/floor_vs_strength.png`。

---

## 5. E3.3 误差分解

对 P1 的 4 个 T/NK 验证折（514 行）和 `results/predictions/` 中的 9 个模型 + 全零：

```
total = mean_g (y - yhat)^2
a = (y·yhat)/||yhat||^2
direction = mean_g (y - a*yhat)^2
magnitude = mean_g ((a-1)*yhat)^2
noise = exact DMSO null floor^2
noise_used = min(noise, direction)
```

两种汇总：

- **equal-row**：`mean_row(noise_used/total)` 等，和官方 MRRMSE 的逐行等权一致；
- **aggregate**：`mean(noise_used)/mean(total)` 等，受高误差行主导。

### 5.1 代表模型

| 模型 | MRRMSE | floor | excess [95% CI] | equal-row noise/dir/mag | aggregate noise/dir/mag | below-floor |
|---|---:|---:|---|---:|---:|---:|
| ensemble | 0.909 | 0.564 | 0.345 [0.277, 0.420] | **65.1 / 20.2 / 14.7** | **19.8 / 47.4 / 32.8** | 21.2% |
| mlp_wide | 0.910 | 0.564 | 0.346 [0.281, 0.418] | 63.5 / 20.3 / 16.3 | 21.3 / 46.6 / 32.1 | 18.7% |
| krr_rbf_sig | 0.964 | 0.564 | 0.401 [0.312, 0.503] | 66.5 / 21.4 / 12.2 | 14.3 / 43.9 / 41.8 | 24.1% |
| pca_ridge | 0.939 | 0.564 | 0.375 [0.311, 0.440] | 58.1 / 20.2 / 21.7 | 20.2 / 48.2 / 31.6 | 7.6% |
| drug_mean | 1.081 | 0.564 | 0.518 [0.423, 0.615] | 51.7 / 23.1 / 25.3 | 12.4 / 57.7 / 29.8 | 0.8% |
| 全零 | 1.007 | 0.564 | 0.443 [0.347, 0.553] | 67.8 / 32.2 / 0 | 12.8 / 87.2 / 0 | 30.7% |

### 5.2 关键修正

1. **旧“噪声只占 1–3%”不成立。**
   - equal-row：ensemble 的噪声约 **65%**，方向 20%，幅度 15%；
   - aggregate：噪声约 **20%**，方向 47%，幅度 33%。
   
   两者差别的来源：MRRMSE 每行等权，大量弱行几乎全是噪声；总 MSE 被少数强误差行主导，这些行主要是方向/幅度错误。最终报告必须写清口径。

2. **最好模型距离 floor 约 0.35 MRRMSE。**
   ensemble 0.909，floor 0.564，`excess = 0.345 [0.277, 0.420]`。equal-row 下多数行已接近噪声下界；剩余可约误差集中在高误差的强行。

3. **分细胞结论也需修正。**
   - NK：equal-row 噪声 72.9%，aggregate 幅度 44.7%、方向 39.3%；
   - CD4+：equal-row 噪声 61.5%，aggregate 方向 59.7%、幅度 18.5%；
   - CD8+：噪声最高（aggregate 30.7%，equal-row 71.4%）；
   - Treg：aggregate 方向 55.4%、幅度 27.4%。
   
   中期报告“NK 方向 73%、CD4 幅度 48%”是旧噪声 floor 的产物。用精确 null 后，**NK 的总 MSE 主要来自幅度，CD4 主要来自方向**；equal-row 下两者都由噪声主导。

4. **B/Myeloid 官方测试。** 弱行 floor 0.70–0.73；fusion V1w=1.015：
   - aggregate MSE noise share ≈ **48–50%**；
   - equal-row noise share ≈ **69–72%**。
   
   私有榜 0.734 与弱行 floor 接近，但两者口径不同（大/小模型、行集合不同），不能直接相减；结论是 B/Myeloid 的可约空间明显小于 T/NK P1。

产出：`error_decomp_rows.csv`、`error_decomp_summary.csv`、`error_decomp_by_cell.csv`、`error_decomp_summary.json`、`figures/error_decomp_exact.png`。

---

## 6. E3.4 泄漏 / 共享噪声检查

### 6.1 特征与验证的静态检查

`python code/validate.py --sanity` 全部通过：

- 锚点药数量 15；
- P1/P2 train/test disjoint；
- `dsig` 排除目标细胞类型；
- 负对照（打乱 y）R² = −0.68 ≤ 0.02；
- 完美预测 R² = 1。

代码审计：

- `code/teammate_metric.py:127–145` 的 `drug_sig`/`cell_sig` 只通过 `train_idx` 的 `lookup` 取标签；
- `y_test` 只出现在 `:175` 作为评分真值，不进入 `Xc_test`、`Dsig_test`、`Csig_test`；
- P1 的 `anchor_mask_test` 全为 False，目标测试行没有使用自身的锚点/标签。

### 6.2 动态检查

| 模型 | MRRMSE | below-floor | row-perm MRRMSE | gene-perm MRRMSE | below-floor z vs 全零 |
|---|---:|---:|---:|---:|---:|
| ensemble | 0.909 | 21.3% | 1.164 | 1.101 | −3.51 |
| krr_rbf_sig | 0.964 | 24.2% | 1.037 | 1.051 | −2.39 |
| mlp_wide | 0.909 | 18.7% | 1.213 | 1.125 | −4.54 |
| pca_ridge | 0.939 | 7.7% | 1.274 | 1.185 | −9.85 |
| ridge | 0.971 | 0.0% | 1.308 | 1.220 | −15.13 |
| drug_mean | 1.081 | 0.8% | 1.320 | 1.226 | −14.49 |
| 全零 | 1.006 | 30.8% | 1.006 | 1.006 | — |

- 所有真实模型的 below-floor 比例都**显著低于**全零；泄漏模型应当更容易低于 floor，而不是更少，因此没有泄漏证据。
- row/gene permutation 后 MRRMSE 明显上升，说明模型有真实的**药物行特异信号**和**基因方向信号**。
- 共享对照臂的方差占比：`(1/45)/(1/3+1/45)=6.25%`；即使模型完全学会共享 DMSO 对照，最多只能把 floor 降低 3.18%。这无法解释 20–30% 的 below-floor 比例。
- below-floor 是“细胞级平均 floor”与“逐行噪声波动”的结果，不是逐行硬下界；全零也有 30.8% 的行低于平均 floor，正好说明这一点。

产出：`leakage_check.csv`、`leakage_check_summary.csv`、`leakage_check_summary.json`。

---

## 7. 对建模与验证的建议

1. **不要再使用 `05_noise.py` 的 floor。** 它低估了 p 值变换的零假设方差，T/NK floor 0.14–0.44 不可能成立。统一使用 DMSO null：
   - 零效应下界：按细胞 0.51–0.65；
   - 弱行中心：B/Myeloid 0.70–0.73；
   - 大模型测试区间：0.621–0.719。
2. **报告 floor-adjusted 指标。** 除 MRRMSE 外，报告 `excess MRRMSE = MRRMSE − noise_rmse` 和 aggregate MSE 的 noise/direction/magnitude shares；不要把原始 MRRMSE 与 floor 相差很小的模型排序当成真实差异。
3. **两种分解口径都要写。**
   - equal-row 对齐官方 MRRMSE：噪声约 65%，方向 20%，幅度 15%；
   - aggregate 对齐总 MSE：噪声约 20%，方向 47%，幅度 33%。
4. **优先改进高误差的强药物行。** equal-row 下多数弱行已接近 floor；绝对 MSE 的下降空间主要在方向/幅度错误的高误差行。全局幅度校准的收益有限。
5. **B/Myeloid 的结论要更保守。** 弱行 floor 0.70–0.73，fusion V1w=1.015 已接近；私有榜 0.734 与 floor 接近，但口径不同，不宜宣称“还能大幅提升”。
6. **最终报告需要修正的三处旧结论：**
   - “噪声只占 1–3%” → equal-row 65% / aggregate 20%；
   - “NK 方向 73%、CD4 幅度 48%” → 精确 null 下 NK aggregate 幅度最大、CD4 aggregate 方向最大；
   - “距离噪声下限还很远” → 在 equal-row 口径下，最好模型距 floor 约 0.35 MRRMSE，已经相当接近。

---

## 8. 局限与后续

1. **B/Myeloid 测试标签来自大模型（含隐藏 public_test）。** 我们的 null 是 15 药 + 对照的小模型；用中期报告 §2.2 的因素二比值（B 1.01、Myeloid 0.96）做弱行映射。大模型下的真实 floor 不能直接测量，报告的是区间。
2. **T/NK 的 null 只有 10 次抽样；T/NK 逐行非中心 floor 尚未生成。** E3.3 使用 cell-level exact null（零效应下界）；用 B/Myeloid 的弱行/null 比例 ×1.15 做敏感性，ensemble aggregate noise 20%→23%，结论不变。后续可用正确引号的后台命令补 `run_limma_core.R --save-stats`。
3. **P1 预测只包含 `results/predictions/` 的 9 个模型。** fusion / embedding / SMILES-CNN 的 P1 向量没有保存；若要分解最终模型，需要重跑并保存 P1 预测。
4. **流程复现是“高度一致”而非逐值 2e-10。** 弱标签 Spearman≈0.999、slope≈1；强标签极端基因仍有差异。若有官方脚本，替换 `run_limma_core.R` 并重跑 `run_dmso_null.R` 即可。
5. **floor 是 cell-level 平均。** 逐行噪声有波动，below-floor 比例不能直接当作泄漏证据；应结合全零基线、permutation 和特征审计一起看。
6. **标签生成流程变化会改变 floor。** 本报告的 floor 只对当前 `signed −log10 p` 的官方流程成立；若改为 adjusted p、clipped label 或不同设计，需要重新校准。

---

## 9. 复现与文件

### 9.1 命令

```bash
# 1. pseudobulk（约 2,558 样本 x 18,211 基因）
python data_analysis/limma/09_build_pseudobulk.py

# 2. 真实标签验证 / 统计量（B、Myeloid、T/NK）
Rscript data_analysis/limma/run_limma_core.R \
  --counts data_analysis/limma/outputs/dmso_null/pseudobulk_counts.bin \
  --meta   data_analysis/limma/outputs/dmso_null/pseudobulk_meta.csv \
  --genes  data_analysis/limma/outputs/dmso_null/pseudobulk_genes.csv \
  --out    data_analysis/limma/outputs/dmso_null/validate_B_stats \
  --design percell --covariates 'plate_name + row' --cell 'B cells' --save-stats

# 3. DMSO null（每细胞；B/Myeloid 100 次，T/NK 10 次）
Rscript data_analysis/limma/run_dmso_null.R \
  --cell-dir data_analysis/limma/outputs/dmso_null/cells/B_cells \
  --draws 100 --out data_analysis/limma/outputs/dmso_null/null_B --seed 1 --ncores 8

# 4. 汇总、分层、分解、泄漏检查
python data_analysis/limma/09_dmso_null_summary.py
python data_analysis/limma/10_floor_by_strength.py
python data_analysis/limma/11_error_decomp_exact.py
python data_analysis/limma/12_leakage_check.py
python code/validate.py --sanity
```

### 9.2 关键文件

| 文件 | 内容 |
|---|---|
| `null_floor_by_cell.csv` | 每细胞精确 null floor、CI、旧 floor 对比 |
| `null_floor_summary.json` | B/Myeloid 测试加权 floor、流程验证 |
| `floor_by_strength.csv` | 每个 anchor 行的弱/强 floor |
| `floor_by_strength_summary.json` | 弱/强/大模型区间 |
| `error_decomp_rows.csv` | 每行每模型的方向/幅度/噪声 |
| `error_decomp_summary.csv` | equal-row 与 aggregate 汇总 |
| `error_decomp_by_cell.csv` | 分细胞分解 |
| `leakage_check.csv` | row/gene permutation 与 below-floor |
| `leakage_check_summary.json` | 共享对照臂 6.25% 等 |
| `figures/dmso_null_floor.png` | 新旧 floor 对比 |
| `figures/floor_vs_strength.png` | floor 随行强度变化 |
| `figures/error_decomp_exact.png` | 误差分解堆叠图 |

### 9.3 最终建议的一句话

> 在当前标签流程下，B/Myeloid 官方测试的 MRRMSE 下界约为 **0.62（绝对）/ 0.70–0.73（弱行）**；T/NK P1 的下界约 **0.51–0.63**。最好模型（ensemble/mlp）已距 floor 约 0.35 MRRMSE；剩余可约误差主要在高误差行的方向与幅度，而不是继续压低全局噪声。
