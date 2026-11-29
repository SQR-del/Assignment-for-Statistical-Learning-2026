# 问题三与问题四合并报告：标签噪声上限与靶点表达解释

> 统计学习大作业 · NeurIPS 2023 Open Problems – Single-Cell Perturbations
> 数据：PBMC，144 个药物 × 6 个细胞类型，标签为 Limma 有符号 `−log10 p`。
> 本报告合并问题三（实验噪声对预测精度的上限）与问题四（细胞类型特异响应能否由靶点表达解释），
> 并给出统一的、已精简的复现代码。所有数字均由 `data_analysis/` 下的脚本生成。

> **模型评分口径（2026-12）**：本报告的噪声 floor 以 MRRMSE 为单位；模型排序统一采用 main 的
> 34 折 `objective = mean(V1w/1.1625, A/0.9402)`（A 含 CD8+），见 `REPORT.md §0.1` 与
> `results/benchmark_teammate_summary.md`。噪声 floor 与 objective 都基于逐行 RMSE，口径兼容。

---

## 0. 摘要

**问题三（噪声上限）**

1. 用 **DMSO 伪药物零标签**（每个细胞 48 个 DMSO 孔，抽 3 个改名为假药重新拟合）得到精确的噪声下界：
   按细胞 **0.51–0.65**；B/Myeloid 测试加权 **0.6296 [0.6210, 0.6386]**。旧 `05_noise.py` 的 T/NK 估计
   （0.14–0.44）系统性偏低，必须弃用。
2. 按行强度分层后，弱锚点行的 floor 升到 **B 0.728 / Myeloid 0.732**；映射到大模型后，
   官方测试区间约 **0.621（零效应绝对下界）– 0.719（弱行中心）**。
3. 误差分解（P1，9 个模型 + 全零）：
   - **equal-row**（对齐官方 MRRMSE）：ensemble 的噪声约占 **65%**、方向 20%、幅度 15%；
   - **aggregate**（对齐总 MSE）：噪声约 **20%**、方向 47%、幅度 33%。
   旧报告"噪声只占 1–3%"是旧 floor 造成的，不能再用。
4. 最好模型 ensemble 的 MRRMSE = 0.909，距 floor 0.564 仅 **0.345 [0.277, 0.420]**；
   剩余可约误差集中在高误差强药行的方向/幅度上。
5. **未发现测试标签泄漏**：所有模型的 below-floor 比例都显著低于全零基线（z = −2.4 ~ −15.1），
   row/gene permutation 后 MRRMSE 明显上升；共享对照臂最多只能把 floor 降低 3.18%。

**问题四（靶点表达）**

6. **靶点基线表达量不能普遍解释细胞类型特异响应。** T/NK 四细胞、111 个有匹配靶点的药物
   （444 个药–细胞对）：`ρ(Z, spec) = +0.001`，三种置换零模型（靶点标签、表达匹配基因集、响应置换）
   均不显著（p≈0.4–0.8）；top-1 命中率 19.8%（随机 25%，n.s.）。
7. **但靶点身份/MoA 确实决定特异性的形状。** 共享靶点的药对（94 对）比不共享靶点（7046 对）
   的 4 细胞交互谱显著更相似（余弦差 **+0.057，p=0.0085**），剔除蛋白酶体/HDAC/MEK/HSP90
   后仍为 +0.049~+0.063。
8. **表达解释只出现在谱系限制性靶点上：AXL–髓系。** AXL 髓系 logCPM = 10.51，其余细胞 2.76–4.42；
   两个 AXL 抑制剂 Foretinib、R428 是锚点药中髓系相对富集最强的前 3（富集比 3.32、2.32，
   置换 **p=0.026**）。但按绝对幅度，蛋白酶体抑制剂 MLN 2238 更髓系特异，说明 AXL 不是唯一机制。

**综合**：问题三表明标签噪声本身就占了 MRRMSE 的很大一部分；问题四表明在这个噪声水平下，
**靶点表达量不是通用的可迁移信号，靶点身份与谱系限制性才是**。两者共同解释了为什么
"跨细胞迁移"很难、以及为什么加靶点表达特征对多数药物难有稳健增益。

---

## 1. 共同数据与流程

| 对象 | 文件 | 规模 |
|---|---|---|
| 响应标签 | `data/de_train.parquet` | 602 行（去 12 个 control）× 18,211 基因 |
| 单细胞计数 | `data/adata_train.parquet` + `adata_obs_meta.csv` | 416M 行，240,090 细胞，3 donor |
| 排除条目 | `data/adata_excluded_ids.csv` | 组织者指定的 (obs_id, gene) |
| 测试映射 | `data/id_map.csv` | B 128 + Myeloid 127 = 255 行 |
| 基线（问题四） | `limma/outputs/normpseudobulk_long.parquet` | 6 细胞 × 18,211 基因，DMSO donor 级 |

标签定义：`y = sign(logFC) · (−log10 p)`，度量的是**统计显著性**而非效应大小。
评价指标 MRRMSE 先对每行跨基因求 RMSE，再对所有行等权平均。

---

## 2. 问题三：标签噪声与 MRRMSE 下界

### 2.1 方法与步骤

1. **重建标签流程**（`problem3.py pseudobulk` + `problem3_limma.R core`）：
   - 按 `(plate, well, cell_type)` 对原始 count 求和，剔除组织者排除条目，保留 18,211 基因；
   - 每个细胞类型单独 `DGEList → calcNormFactors → voom → lmFit → contrasts.fit → eBayes(robust)`；
   - 设计 `~ 0 + sm_name + plate_name + row`，对比"药物 − DMSO"。
2. **精确 DMSO 伪药物零标签**（`problem3_limma.R null`）：
   每个细胞 48 个 DMSO 孔；每次每 donor 抽 1 个（共 3 个）改名为 `FAKE_xxxx`，其余 45 个作参照，
   重新拟合取 `FAKE − DMSO`。H0 下这是纯噪声；`sqrt(mean L²)` 即零效应行的 MRRMSE floor。
   B/Myeloid 各 100 次，T/NK 各 10 次。理论基准 `sqrt(2/ln10²)=0.614`。
3. **按行强度分层**（`problem3.py floor`）：
   用 limma 的 `t`、`df.total` 做非中心 t 模拟，矩估计偏差校正 `λ̂ = sqrt(max(t² − df/(df−2), 0))`，
   以 DMSO null 方差为基线只叠加信号增量；再按中期报告因素二的小/大模型弱行比值
   （B 1.01、Myeloid 0.96）映射到测试尺度。
4. **误差分解**（`problem3.py decomp`）：
   `total = 方向 + 幅度`，`a = (y·ŷ)/||ŷ||²`，`噪声 = min(噪声方差, 方向误差)`；
   同时给 equal-row 与 aggregate 两种口径。
5. **泄漏检查**（`problem3.py leakage`）：
   below-floor 比例 vs 全零、row/gene permutation、共享对照臂方差占比、`validate.py --sanity`。

### 2.2 结果

**精确 null floor（E3.1）**

| 细胞 | draws | null floor | 95% CI | 旧 technical | 旧/新 |
|---|---:|---:|---|---:|---:|
| B | 100 | **0.6474** | [0.6374, 0.6585] | 0.6965 | 1.08× |
| Myeloid | 100 | **0.6117** | [0.5981, 0.6265] | 0.9016 | 1.47× |
| NK | 10 | 0.6326 | [0.5799, 0.7105] | 0.4347 | 0.69× |
| CD4+ | 10 | 0.5506 | [0.5339, 0.5732] | 0.3629 | 0.66× |
| CD8+ | 10 | 0.5614 | [0.5198, 0.6137] | 0.1378 | 0.25× |
| Treg | 10 | 0.5105 | [0.4899, 0.5354] | 0.1871 | 0.37× |
| **B/Myeloid 加权** | 100/100 | **0.6296** | **[0.6210, 0.6386]** | 0.7987 | 1.27× |

**按强度分层（E3.2）**

| 细胞 | df | DMSO null | 弱 anchor | 强 anchor | 大模型 null | 大模型弱行 |
|---|---:|---:|---:|---:|---:|---:|
| B | 178.4 | 0.647 | **0.728** | 1.366 | 0.654 | **0.735** |
| Myeloid | 171.0 | 0.612 | **0.732** | 1.471 | 0.587 | **0.703** |

官方测试（B 128 + Myeloid 127）加权：**绝对下界 0.621，弱行中心 0.719**。

**误差分解（E3.3，P1，514 行）**

| 模型 | MRRMSE | floor | excess [95% CI] | equal-row 噪声/方向/幅度 | aggregate 噪声/方向/幅度 | below-floor |
|---|---:|---:|---|---:|---:|---:|
| ensemble | 0.909 | 0.564 | 0.345 [0.277, 0.420] | **65.1 / 20.2 / 14.7** | **19.8 / 47.4 / 32.8** | 21.2% |
| mlp_wide | 0.910 | 0.564 | 0.346 [0.281, 0.418] | 63.5 / 20.3 / 16.3 | 21.3 / 46.6 / 32.1 | 18.7% |
| krr_rbf_sig | 0.964 | 0.564 | 0.401 [0.312, 0.503] | 66.5 / 21.4 / 12.2 | 14.3 / 43.9 / 41.8 | 24.1% |
| pca_ridge | 0.939 | 0.564 | 0.375 [0.311, 0.440] | 58.1 / 20.2 / 21.7 | 20.2 / 48.2 / 31.6 | 7.6% |
| 全零 | 1.007 | 0.564 | 0.443 [0.347, 0.553] | 67.8 / 32.2 / 0 | 12.8 / 87.2 / 0 | 30.7% |

**泄漏检查（E3.4）**：所有模型 below-floor 比例显著**低于**全零（z −2.4 ~ −15.1），
row/gene permutation 后 MRRMSE 上升；共享对照臂方差占比 6.25%，最多把 floor 降低 3.18%，
无法解释 20–30% 的 below-floor。**结论：无泄漏证据。**

### 2.3 结论与对旧结论的修正

1. 当前标签流程下，**B/Myeloid 官方测试的 MRRMSE 下界约 0.62（绝对）/ 0.70–0.73（弱行）**；
   T/NK P1 约 0.51–0.63。
2. **必须修正的三处旧结论**：
   - "噪声只占 1–3%" → equal-row 65% / aggregate 20%；
   - "NK 方向 73%、CD4 幅度 48%" → 精确 null 下 NK aggregate 幅度最大、CD4 aggregate 方向最大；
   - "距离噪声下限还很远" → equal-row 下最好模型距 floor 仅约 0.35 MRRMSE。
3. 选模应报告 **floor-adjusted 指标**（`excess MRRMSE`）与两种分解口径，避免把接近 floor 的
   MRRMSE 差异当成真实提升。

---

## 3. 问题四：细胞类型特异响应能否由靶点表达解释

### 3.1 假设

| 假设 | 陈述 | 主检验 |
|---|---|---|
| H1（强度） | 靶点在 c 中表达越高，药物响应越强 | `Spearman(Z, strength)` > 0 |
| H2（特异性） | 靶点在 c 中相对越特异表达，响应越偏离其他细胞 | `Spearman(Z, spec)` > 0，控制强度后仍成立 |
| H3（身份） | 共享靶点的药物具有相似的特异性谱 | 同靶点药对的交互谱相似度 > 异靶点 |

`Z` 为靶点集表达（max over targets）在细胞间的 z 分数；`spec` 为药物×细胞交互残差的 RMS。

### 3.2 方法

1. **靶点注释**（`problem4.py targets`）：146 个药物人工整理主要靶点 + ChEMBL 交叉核对；
   136 个有注释（93.2%），126 个靶点能匹配到 18,211 标签基因（86.3%）。
   **关键限制**：19 个受体靶点不在标签基因中（`MET, EGFR, KDR, AR, ADORA2A, ...`），
   而 AXL 恰好在表内。
2. **基线表达**（`problem4.py baseline`）：DMSO 对照的 donor 级 `log2(CPM+1)`；只用对照孔，避免循环论证。
3. **响应分解**（`problem4.py response`）：4 完整细胞 × 140 共有药的平衡矩阵，
   `y = m + a_c + b_d + r`，交互 `r` 约占总方差 60%。
4. **关联与置换**（`problem4.py assoc/permutation`）：
   主统计量 `ρ(Z, spec)`；N1 药–靶点标签置换、N2 表达均值×方差匹配基因集、N3 响应置换，各 5000 次。
5. **同靶点药对**（`problem4.py pairwise`）：不依赖表达，比较共享/不共享靶点药对的 4 细胞交互谱余弦。
6. **6 细胞锚点与 AXL**（`problem4.py axl`）：13 个 6 细胞共有锚点，11 个有匹配靶点；
   AXL/髓系作为阳性对照，用绝对交互 RMS 与相对富集比两种口径。
7. **稳健性**（`problem4.py robustness`）：高置信注释、去极强药、留一药、top-1000 交互基因、
   可靠靶点表达、按家族剔除同靶点对。

### 3.3 结果

**4 细胞主分析（H1/H2 不成立）**

| 统计量 | 观测 | N1 p（双侧） | N2 p | N3 p |
|---|---:|---:|---:|---:|
| ρ(Z, spec) | **+0.001** | 0.77 | 0.72 | 0.74 |
| ρ(Z, strength) | **+0.045** | 0.06（单侧正 p=0.97） | 0.95 | 0.05（单侧正 p=0.98） |
| 偏相关（控制强度） | −0.033 | 0.18 | 0.73 | 0.21 |
| top-1 命中率 | 0.198 | 1.00 | 1.00 | 1.00 |

观测到的 `ρ(Z, specrel) = −0.216` 看似显著（朴素 p=4.5e-6），但 **N2 匹配基因零模型均值 −0.218
（p=0.89）**：这是"高变基因通常低表达/高噪声"的伪相关，不是生物信号。**以置换为准。**

**同靶点药对（H3 成立）**

| 药对类型 | 对数 | 交互谱余弦 |
|---|---:|---:|
| 共享靶点 | 94 | 0.059 |
| 不共享靶点 | 7046 | 0.002 |
| **差** | | **+0.0575（p=0.0085）** |

典型：`CEP-18770–MLN 2238`（蛋白酶体 0.850）、`Scriptaid–Vorinostat`（HDAC 0.815）、
`AT13387–Ganetespib`（HSP90 0.719）、`Mometasone–Prednisolone`（NR3C1 0.711）。
剔除蛋白酶体/HDAC/MEK/HSP90 后差仍为 +0.049 / +0.051 / +0.063 / +0.051。

**6 细胞 + AXL/髓系（谱系限制性靶点成立）**

- 6 细胞池化 ρ(Z, spec) = +0.299，但样本小（11 药×6 细胞），靶点置换 p=0.40、匹配基因 p=0.50；
  留一药 ρ 稳定在 +0.279~+0.343。
- AXL 髓系 logCPM = 10.51，其余 2.76–4.42。
- 两个 AXL 抑制剂（Foretinib、R428）在**相对富集**口径下排第 1、第 3（3.32、2.32）；
  AXL 组 vs 其余富集差 **+1.23，p=0.026**。
- 但按**绝对交互 RMS**：MLN 2238 第 1（7.01）、R428 第 2（2.28）、Foretinib 第 8（1.19）。
  → 靶点表达"相容且部分可解释"，不是唯一/充分解释。

**稳健性（4 细胞）**

| 变体 | ρ(Z, spec) | ρ(Z, specrel) |
|---|---:|---:|
| 主分析 | +0.001 | −0.216 |
| 高置信注释 | −0.011 | −0.222 |
| 去强度最高 10% | +0.001 | −0.199 |
| 可靠靶点表达 | +0.001 | −0.216 |
| top-1000 交互基因 | +0.008 | +0.073 |
| 留一药最大改变 | 0.008 | 0.014 |

### 3.4 结论

> **不能普遍地由靶点表达解释；只在谱系限制性靶点上部分成立。**

- **普遍层面（T/NK）不成立**：ρ≈0，三种置换均不显著，top-1 不高于随机；负相关是表达匹配基因集伪影。
- **机制层面成立**：同靶点药对的特异谱显著更相似（+0.057，p=0.0085）。
- **表达解释的阳性个例**：AXL 仅在髓系高表达，两个 AXL 抑制剂髓系相对富集最强（p=0.026）；
  但蛋白酶体抑制剂在绝对幅度上更髓系特异，说明另有机制。
- **对建模的含义**：靶点表达不是通用可迁移信号；可行方向仍是"跨细胞药物签名 `dsig` + 少量锚点适配"，
  而不是寄望于靶点表达特征。

---

## 4. 其他发现与交叉结论

1. **指标几何冲突**（问题三）：R²/MSE 与 MRRMSE 排序可以相反；MRRMSE 每行等权，弱行几乎全是噪声，
   总 MSE 被少数强行主导。必须同时报告两种口径。
2. **噪声 floor 很高**：equal-row 下最好模型已把 65% 的误差归为噪声；这解释了为什么
   问题四在标签层面很难观察到微弱的靶点表达效应。
3. **靶点身份 vs 靶点表达量**：前者强（同靶点药对），后者弱（表达量）。两者不应混为一谈。
4. **B/Myeloid 与 T/NK 不同质**：响应强度 2.4–3.3×、跨细胞相关仅 0.22–0.27；
   离线 P1 的绝对分数不能直接外推。
5. **测量集限制**：19 个受体靶点（MET/EGFR/KDR/AR 等）不在 18,211 标签基因中，
   使问题四对这类药物天然"无法发现"；AXL 能被发现部分因为它在表内。
6. **无泄漏**：静态审计 + 负对照 + below-floor/permutation 一致支持无测试标签泄漏。

---

## 5. 可能的探索方向

**问题三**

- 用官方脚本替换 `problem3_limma.R core`，把 floor 从"高度一致"推进到逐值一致；
- 为所有 T/NK 细胞生成逐行非中心 floor（目前只有 cell-level null）；
- 增加 T/NK 的 DMSO 抽样次数（10 → 100），收紧 CI；
- 估计 B/Myeloid 大模型（含隐藏 public_test）的真实 null，而不是用比值映射；
- 用 Huber/分位数损失应对长尾；按基因模块（干扰素、核糖体、MHC、细胞周期）报告 floor-adjusted 指标；
- 以 `excess MRRMSE` 而非原始 MRRMSE 选模。

**问题四**

- 用 multiome 染色质可及性替代/补充 mRNA 表达，区分"表达量"与"通路活性"；
- 构建靶点下游基因集活性，检验"靶点通路状态"而非单基因表达；
- 增加锚点药数量，提升 6 细胞分析的统计功效；
- **新药泛化协议 P3**（整药留出），检验化学指纹与靶点注释在"新药"上的价值；
- 把靶点表达/靶点集活性作为特征，在固定无泄漏 pipeline 上做消融（预期大多数药物无稳健增益）；
- 用层次/双线性模型显式建模 `y(c,d) = μ + a_c + b_d + Σ_r u_{c,r} v_{d,r}`，
  新细胞用锚点估计 `a_c, u_c`，与同靶点药对的发现衔接。

---

## 6. 复现代码（已精简）

问题三、问题四的旧脚本已合并为 **3 个文件**（原 20+ 个）：

```
data_analysis/
├─ PROBLEM3_4_REPORT.md          # 本合并报告
├─ run_all.py                    # 统一入口（EDA + 问题三 Python 汇总 + 问题四）
├─ limma/
│  ├─ problem3.py                # pseudobulk / norm / split / summary / floor / decomp / leakage
│  ├─ problem3_limma.R           # core（真实标签） + null（DMSO 伪药物）
│  └─ outputs/                   # 小 CSV/JSON/图（大 bin/npz/parquet 已被 .gitignore 忽略）
└─ target_expression/
   ├─ problem4.py                # targets / baseline / response / assoc / permutation /
   │                             # pairwise / axl / robustness / figures
   └─ outputs/                   # 小 CSV/JSON/图（大 npz/parquet 已忽略）
```

### 6.1 环境

- Python：`numpy pandas scipy scikit-learn statsmodels matplotlib duckdb pyarrow`
- R：`limma`、`edgeR`（仅问题三的真实标签与 DMSO null 需要）
- 数据放在 `<project_root>/data/`：`de_train.parquet`、`adata_train.parquet`、
  `adata_obs_meta.csv`、`adata_excluded_ids.csv`、`id_map.csv`。

### 6.2 问题三

```bash
# 1) 构建 well-level pseudobulk（约 2.5k 样本 × 18,211 基因）
python data_analysis/limma/problem3.py pseudobulk
python data_analysis/limma/problem3.py split

# 2) 真实标签验证（B/Myeloid/T/NK，按需）
Rscript data_analysis/limma/problem3_limma.R core \
  --counts data_analysis/limma/outputs/dmso_null/pseudobulk_counts.bin \
  --meta   data_analysis/limma/outputs/dmso_null/pseudobulk_meta.csv \
  --genes  data_analysis/limma/outputs/dmso_null/pseudobulk_genes.csv \
  --out    data_analysis/limma/outputs/dmso_null/validate_B_stats \
  --design percell --covariates "plate_name + row" --cell "B cells" --save-stats

# 3) DMSO 伪药物 null（每细胞）
Rscript data_analysis/limma/problem3_limma.R null \
  --cell-dir data_analysis/limma/outputs/dmso_null/cells/B_cells \
  --draws 100 --out data_analysis/limma/outputs/dmso_null/null_B --seed 1 --ncores 8

# 4) 汇总 / 分层 / 分解 / 泄漏
python data_analysis/limma/problem3.py summary
python data_analysis/limma/problem3.py floor
python data_analysis/limma/problem3.py decomp
python data_analysis/limma/problem3.py leakage
```

### 6.3 问题四

```bash
# 基线（也可复用 limma 的 normpseudobulk_long.parquet）
python data_analysis/limma/problem3.py norm

# 全流程（targets→baseline→response→assoc→permutation→pairwise→axl→robustness→figures）
python data_analysis/target_expression/problem4.py all
```

`problem4.py` 的随机种子固定为 `20261001 / 20261002 / 20261003`，
`problem3.py` 为 `20251126`；重复运行得到相同数字。

### 6.4 关键产物

| 问题 | 文件 |
|---|---|
| 问题三 | `null_floor_by_cell.csv`、`null_floor_summary.json`、`floor_by_strength.csv`、`error_decomp_summary.csv`、`error_decomp_by_cell.csv`、`leakage_check_summary.csv/json`、`figures/{dmso_null_floor,floor_vs_strength,error_decomp_exact}.png` |
| 问题四 | `target_annotation.csv`、`target_coverage.json`、`specificity.csv`、`assoc_table_max.csv`、`association_results.csv`、`permutation_results.csv`、`pairwise_same_target.csv`、`axl_case.json`、`robustness.csv`、`figures/fig1–fig8.png` |

---

## 7. 局限

1. 问题三的 Limma 复现是"高度一致"（弱标签 Spearman≈0.999、slope≈1），不是逐值 2e-10；
   强标签极端基因仍有差异。
2. T/NK 的 DMSO null 只有 10 次抽样；逐行非中心 floor 尚未覆盖 T/NK。
3. B/Myeloid 测试标签来自大模型（含隐藏 public_test），其真实 floor 不能直接测量；
   报告的是小模型 null + 因素二比值映射的区间。
4. 问题四的靶点注释是人工整理的"主要靶点"，不是全活性谱；多靶点/脱靶会稀释信号。
5. 18,211 标签基因缺失 19 个受体靶点，限制了可检验的药物范围。
6. 每个 (药, 细胞) 只有一个 Limma 标签，无法区分真实交互与估计噪声；`spec` 含噪声。
7. 6 细胞锚点只有 11–13 个药，AXL 的 p=0.026 是 2 vs 11 的小样本置换，
   方向可信但精确 p 值不宜过度解读。
8. 问题四未使用 multiome 或通路数据库；"表达量"与"通路活性"尚未分离。

---

## 8. 附：与旧文档/脚本的对应

| 原文件 | 现在 |
|---|---|
| `limma/09_build_pseudobulk.py` | `problem3.py pseudobulk` |
| `limma/01_pseudobulk.py --variant norm` | `problem3.py norm` |
| `limma/run_limma_core.R` | `problem3_limma.R core` |
| `limma/run_dmso_null.R` | `problem3_limma.R null` |
| `limma/09_dmso_null_summary.py` | `problem3.py summary` |
| `limma/10_floor_by_strength.py` | `problem3.py floor` |
| `limma/11_error_decomp_exact.py` | `problem3.py decomp` |
| `limma/12_leakage_check.py` | `problem3.py leakage` |
| `target_expression/te_common.py` + `assoc.py` + `01–09_*.py` | `problem4.py` |
| `limma/PROBLEM3_REPORT.md` | 本报告 §2（详细版保留作附录） |
| `target_expression/PROBLEM4_REPORT.md` | 本报告 §3（详细版保留作附录） |

旧脚本 `limma/00_explore.py … 08_figures.py`、`_common.py` 已删除；其产物仍保留在
`limma/outputs/` 中，作为 EDA/早期分析的历史记录。
