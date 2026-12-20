# 跨细胞类型的药物响应预测及其误差来源

[期末报告 PDF](final.pdf) · [LaTeX 源码](final.tex) · [项目仓库](https://github.com/SQR-del/Assignment-for-Statistical-Learning-2026) · [完整复现说明](https://github.com/SQR-del/Assignment-for-Statistical-Learning-2026/blob/main/REPRODUCE.md)

## 核对正文数字

解压整个源文件包，在含 `final.tex` 的目录中运行。以下步骤只读取随附的 `data/` 小表，无需下载竞赛数据或使用 GPU。测试环境为 Python 3.12.6。

```bash
python -m pip install -r requirements.txt
python -X utf8 verify_results.py
python -X utf8 verify_extra.py
```

| 报告位置 | 数据文件（均在 data/ 下） | 核对重点 |
|---|---|---|
| 图 1–2，表 1 | [标签分箱](data/label_histogram.json)、[组合统计](data/eda.csv)、[相关矩阵](data/corr.csv) | 602 个非对照组合，18,211 个位置。表 1 的 A、V 留出方案见报告第 2 节。 |
| 图 3–5，表 2 | [模型表](data/models.csv) | 前两张是结构图。图 5 使用 21 个学习模型，表 2 另含全零基线，按报告顺序展示九种方法。 |
| 图 6，表 3–4 | [分组标准误](data/standard_error.csv)、[校准明细](data/calibration.csv)、[配对区间](data/paired.csv) | 58 个组合 × 4 种校准方法。15 种锚点整体配对重抽 20,000 次。 |
| 图 7–8，表 5–6 | [对照重分组](data/placebo.csv)、[逐行误差](data/noise.csv)、[模型分组](data/errors_by_strength.csv)、[弱锚点](data/weak24.csv) | 451 个组合可估计孔内抽样误差。表 5–6 和图 8 使用完整的 514 个留出组合。 |
| 图 9 | [响应特异性](data/specificity.csv)、[置换检验](data/expression_test.csv)、[药物对](data/pairs.csv) | 120 种药物、480 个组合和 7,140 对。补充案例见 [case_expression](data/case_expression.csv) 和 [paircheck](data/paircheck.csv)。 |
| 图 10，表 7 | [权重网格](data/weights.csv)、[目标组检验](data/transfer.csv) | 53 个组合选择权重，另在 16 个组合检验。表中同时保留 0.2、0.3 和 0.5。 |

**图 10 和表 7 的口径**　选权时，每折均从两项强度的来源集合中剔除留出组。按未舍入的 53 行平均误差选择 0.2。0.3 是原实现选出的权重，0.5 是敏感性对照。每根柱的长度和方向由 `base - corrected` 决定，正值表示误差下降。D1、D2 是作用方式相同的一对。不同数据文件的匿名编号只在明确配对的表之间共用。

## 重画十张图

```bash
python -X utf8 figures.py
python -X utf8 architectures.py
python -X utf8 figures_extra.py
```

三条命令依次生成图 1、2、5、6，图 3、4 和图 7–10。输出到 [fig/](fig/)，包含 PDF、可编辑 SVG 与 PNG。绘图字体优先使用华文中宋与 Times New Roman，也支持 Noto Serif CJK SC、思源宋体或宋体。更换字体可能改变文字宽度。建议在副本中重画。

## 编译报告

已附十张 PDF 插图，可跳过绘图直接编译。测试环境为 Windows、TeX Live 2024、ctex 和 XeLaTeX。参考文献已写入正文，运行两遍即可得到 12 页的 `final.pdf`。

```bash
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error final.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error final.tex
```

## 可选 · 从完整仓库刷新数据

随稿包可独立核对和绘图。只有希望从项目各目录的逐行输出重新生成随稿数据时，才需要完整仓库。下载并解压当前仓库后，在源文件包中把下列两行的路径替换为包含四个研究问题的仓库根目录。如果已经在仓库的 `报告/期末报告/` 下，直接省略路径参数。

```bash
python -X utf8 collect.py "项目根目录"
python -X utf8 collect_extra.py "项目根目录"
```

第一条读取当前模型、标签重建和固定锚点校准结果。没有原始训练表时保留图 1 的分箱计数。第二条重建噪声、选权、迁移和配对分析的汇总表。汇总完成后再运行两条核对命令。原始大文件、神经网络权重与隐藏测试标签均不在此包中。
