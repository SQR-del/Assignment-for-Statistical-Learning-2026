# 问题二 · 固定锚点的标签幅度校准

将同一批锚点分别放进小样本和全样本拟合，标签会随自由度与标准误变化。这里检验仅凭小样本信息能否还原全样本的标签幅度。四个参考组共 58 个可比较组合，NK、CD4、Treg 各 15 个，CD8 有 13 个。两个真实目标组的全样本标签未公开，以下降幅只描述参考组中已测锚点的回测。

## 用随仓库表格核对结果

在项目根目录运行以下命令。只需要 Python、NumPy 和 pandas，无需原始数据、R 或 GPU。

```bash
python -m pip install numpy pandas
python -X utf8 Q2_锚点药的标签幅度变化与校准/4.3-4.4_锚点药校准与效果检验/reproduce/verify.py
```

| 误差指标 | 不校准 | 只调自由度 | 只调标准误 | 两者都调 |
|---|---:|---:|---:|---:|
| 组合幅度变化率 MAE（百分点） | 12.83 | 10.70 | 8.72 | **6.85** |
| 逐基因幅度 MAE | 0.1716 | 0.1551 | 0.1435 | **0.1378** |

相对不校准，联合校准将两项误差分别降低 **46.6% 和 19.7%**。相对只调标准误，联合校准的逐基因幅度 MAE 差为 −0.00566，按锚点配对重抽样的 95% 区间为 [−0.01935, 0.00471]。这个区间包含零，联合校准相对只调标准误的优势尚不明确。未测组合预测的对照实验见[问题二第 10 节](../技术细节.md)。

| 文件 | 核对方法 |
|---|---|
| [calibration.csv](calibration.csv) | 固定划分 `rep=0`，58 个组合 × 4 种方法。按 `method` 对 `abs_pp`、`gene_mae` 求均值得上表，另按 `cell` 分组可核对各组降幅。 |
| [row_estimates/anchor_backtest.csv](row_estimates/anchor_backtest.csv) | 组合变化率的原始回测表。编号 A01 至 A15 按 15 个锚点的 `sm_name` 排序，对所有参考组共用。此表为小数变化率，乘 100 后与上表的 `observed` 和 `calibrated` 对照。 |
| [paired.csv](paired.csv) | 3 种逐项误差、每种 5 对比较。以锚点为单位有放回抽取 15 个，保留其全部组合，重复 20,000 次，种子 20261217。另列逐一去掉一个锚点后的差值范围。 |
| [standard_error.csv](standard_error.csv) | 两个目标组的标准误五分组表。保留 48 个空白对照孔中至少 24 个有读数的位置，按平均 log₂(计数 + 0.5) 从低到高等分。先在有三个重复孔的锚点间取标准误中位数，再在组内取中位数。 |

组合幅度为一行 18,211 个标签的均方根。以小样本幅度为分母，`observed` 和 `calibrated` 分别记录全样本和校准后的百分数变化率，`abs_pp` 是两者绝对差。`gene_mae` 先对两套标签各自取绝对值，再对差的绝对值取行内平均。`signed_rmse` 和 `amplitude_rmse` 分别是原标签与绝对值标签的行内 RMSE。

`verify.py` 逐行交叉核对变化率，重算上表、分组降幅、配对区间和逐一剔除结果，并显示标准误分组表。要从单个位置重新计算误差和标准误分组，请运行下一节。

## 从公开训练数据重建

使用 Linux 或 WSL。复核环境使用 R 4.6.2、limma 3.58.1、edgeR 4.0.16、NumPy 2.2.6、pandas 2.3.3、SciPy 1.15.3 和 PyArrow 24.0.0。R 包可通过 Bioconductor 安装。版本变化可能使末位数字略有不同。

从 [Kaggle 竞赛数据页](https://www.kaggle.com/competitions/open-problems-single-cell-perturbations/data) 取得数据，遵守竞赛使用条款。将 `adata_train.parquet`、`adata_obs_meta.csv`、`adata_excluded_ids.csv`、`de_train.parquet` 和 `id_map.csv` 放在仓库根目录的 `data/` 下，CSV 压缩包先解压。排除清单也可按原始文件名 `adata_excluded_ids.csv.zip` 放进 `Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/`。标签生成依据[主办方脚本](https://github.com/openproblems-bio/neurips-2023-scripts)。

从仓库根目录开始。预处理和拟合会写入第二问的缓存目录，建议在新下载的副本运行。若已有相同版本的 `cache_official/`、`official_fit/` 和四组 `sim/*/{full,small_r00}/`，可跳过预处理和拟合，保留环境变量设置。

```bash
set -e
python3 -m pip install numpy pandas scipy pyarrow
export QROOT="$PWD/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NWORK=2
src="$PWD/Q2_锚点药的标签幅度变化与校准/4.3-4.4_锚点药校准与效果检验/reproduce"

cd "$QROOT"
python3 00_prepare_official.py
Rscript --vanilla 06_verify_official.R
python3 06_verify_official.py
for ct in 'NK cells' 'T cells CD4+' 'T cells CD8+' 'T regulatory cells'; do
    Rscript --vanilla 01_sim.R "$ct" 0 "$NWORK"
done
```

[官方标签比对记录](../4.1_标签的计算与复现/results/verify_official.txt)覆盖六组共 614 行。上面的 `0` 表示仅生成固定锚点划分。接着在同一终端将校准结果写入独立工作目录。

```bash
work=$(mktemp -d)
cd "$work"
Rscript --vanilla "$src/anchor_moments.R" fixed
python3 "$src/fixed.py"
python3 "$src/verify.py" .
```

[anchor_moments.R](reproduce/anchor_moments.R) 用可见样本外推标准误和自由度。按新增 129 组、每组 3 个观测和 1 个参数，残差自由度增加 258。联合方案用普通样本和空白对照的残差估计新增方差，更新权重并重估先验自由度。[fixed.py](reproduce/fixed.py) 固定小样本效应，分别沿用或替换标准误与自由度。全样本结果只用于评分。脚本生成工作目录内的 `calibration.csv`、`paired.csv`、`standard_error.csv`，最后一条命令将新结果和仓库表逐项比较。

## 补充实验

- [随机划分](row_estimates/anchor_metrics.csv)另有 30 轮、1,800 条记录。组合幅度变化率 MAE 从 11.81 降至 8.44 个百分点。这里的 `one_ratio` 每行只用一个标准误比，和主表中的逐项调整不同。
- [未测组合的标准误回测](row_estimates/query_metrics.csv)共 514 行，按参考组等权汇总。沿用锚点典型值、校准组内典型值、再加来源组偏移的几何均值相对误差依次为 8.10%、4.45%、4.39%。后两者之差的[配对区间](row_estimates/query_paired_intervals.csv)包含零。
- [30 行锚点](row_estimates/锚点幅度变化_30行.csv)和[255 行未测组合](row_estimates/未测标准误_255行.csv)给出目标组的外推量。未测行只有标准误估计，没有全样本标签或实测预测误差。

如需重建补充实验，在同一终端执行下列命令。它们会扩展上面的拟合缓存，另用新工作目录保存大矩阵。随机划分种子由 `01_sim.R` 固定，补充表的重抽样使用 8,000 次，与主表分开。

```bash
cd "$QROOT"
python3 -m pip install scikit-learn
for ct in 'NK cells' 'T cells CD4+' 'T cells CD8+' 'T regulatory cells'; do
    Rscript --vanilla 01_sim.R "$ct" 30 "$NWORK"
done
work=$(mktemp -d)
cd "$work"
Rscript --vanilla "$src/anchor_moments.R"
python3 "$src/anchor_check.py"
python3 "$src/transfer_audit.py"
python3 "$src/unseen.py"
python3 "$src/summarize.py" .
```

汇总脚本会核对生成的两个标准误矩阵并输出补充表。仓库保留 CSV 汇总和逐行回测，原始数据、拟合缓存及矩阵可按上述步骤重建。
