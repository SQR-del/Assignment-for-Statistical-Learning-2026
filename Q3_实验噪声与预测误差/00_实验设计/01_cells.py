"""01_cells.py  问题三第二步：每个样本（孔 x 细胞类型）的细胞数与总计数，按组比较。
组: DMSO / PC（阳性对照）/ anchor（B、髓系也有的 15 种药）/ drug（其余药）。
另外：library 与板、行的关系；药物强弱（来自官方标签的行 RMS）与细胞数的关系。
输出: Q3_实验噪声与预测误差/00_实验设计/results/cells_summary.txt, Q3_实验噪声与预测误差/00_实验设计/results/cells_by_group.csv, Q3_实验噪声与预测误差/00_实验设计/results/cells_per_drug.csv
"""
import os
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q2, Q3 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", P + "/Q3_实验噪声与预测误差"; OUT = Q3 + "/00_实验设计/results"
DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]
log = open(OUT + "/cells_summary.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")


S = pd.read_csv(Q2 + "/cache_official/samples.csv")
S["col"] = S.well.str.extract(r"(\d+)$")[0].astype(int)
anchors = set(l for l in open(Q2 + "/cache_official/anchors.txt").read().split("\n") if l)
S["group"] = np.select([S.sm_name == DMSO, S.sm_name.isin(PC), S.sm_name.isin(anchors)], ["DMSO", "PC", "anchor"], "drug")
S.loc[S.sm_name.isin(PC), "group"] = "PC_" + S.sm_name.str[:4]

say("== 0. library 与板、行 ==")
W = S.drop_duplicates(["plate_name", "well"])
g = W.groupby("library_id").agg(n_plate=("plate_name", "nunique"), n_row=("row", "nunique"), n=("well", "size"))
say("每个 library 跨几块板:", g.n_plate.value_counts().to_dict(), "| 跨几行:", g.n_row.value_counts().to_dict(), "| 孔数:", g.n.value_counts().to_dict())
say("library 数:", len(g), "| 板 x 行 组合数:", W.groupby(["plate_name", "row"]).ngroups)

say("\n== 1. 每个样本的细胞数（中位数 [10%, 90%]），按细胞类型 x 组 ==")
q = lambda x: "%d [%d, %d]" % (np.median(x), np.quantile(x, .1), np.quantile(x, .9))
t1 = S.groupby(["cell_type", "group"]).n_cells.agg(q).unstack()
say(t1.to_string())
say("\n每个样本的总计数（千），中位数:")
say((S.groupby(["cell_type", "group"]).lib_size.median().unstack() / 1e3).round(0).to_string())
say("\n每个细胞的计数（总计数 / 细胞数），中位数:")
say((S.assign(cpc=S.lib_size / S.n_cells).groupby(["cell_type", "group"]).cpc.median().unstack()).round(0).to_string())
S.groupby(["cell_type", "group"]).agg(n=("n_cells", "size"), cells_med=("n_cells", "median"), lib_med=("lib_size", "median")).to_csv(OUT + "/cells_by_group.csv")

say("\n== 2. 细胞很少的样本 ==")
for k in [1, 5, 10]:
    say("细胞数 <= %d 的样本数:" % k, S[S.n_cells <= k].groupby(["cell_type", "group"]).size().unstack(fill_value=0).to_dict("index"))

say("\n== 3. DMSO 孔的细胞数：按供体、板、行 ==")
dm = S[S.group == "DMSO"]
say("按供体（中位数）:"); say(dm.groupby(["cell_type", "donor_id"]).n_cells.median().unstack().to_string())
say("按行（中位数，跨 6 块板）:"); say(dm.groupby(["cell_type", "row"]).n_cells.median().unstack().to_string())
# 普通药按列: 列位置是否影响细胞数（边缘效应）
dr = S[S.group.isin(["drug", "anchor"])]
say("普通药按列（细胞数中位数）:"); say(dr.groupby(["cell_type", "col"]).n_cells.median().unstack().to_string())
say("普通药按行（细胞数中位数）:"); say(dr.groupby(["cell_type", "row"]).n_cells.median().unstack().to_string())

say("\n== 4. 药物强弱与细胞数 ==")
de = pd.read_parquet(P + "/data/de_train.parquet")
genes = [c for c in de.columns if c not in ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
de["rms"] = np.sqrt((de[genes].to_numpy(np.float64) ** 2).mean(1))
# 每个（细胞类型, 药）：相对 DMSO 的细胞数比（3 个孔的中位数 / 同一供体板 DMSO 的中位数）
ref = dm.groupby(["cell_type", "plate_name"]).n_cells.median().rename("dmso_med")
x = S.merge(ref, on=["cell_type", "plate_name"])
x["ratio"] = x.n_cells / x.dmso_med
per = x[x.group.isin(["drug", "anchor"])].groupby(["cell_type", "sm_name"]).agg(ratio=("ratio", "median"), n_cells=("n_cells", "median"), wells=("well", "size")).reset_index()
per = per.merge(de[["cell_type", "sm_name", "rms"]], on=["cell_type", "sm_name"], how="left")
per.to_csv(OUT + "/cells_per_drug.csv", index=False)
from scipy.stats import spearmanr
for ct, g in per.dropna().groupby("cell_type"):
    r = spearmanr(g.ratio, g.rms)[0]
    weak = g[g.rms < g.rms.quantile(.5)]
    say("%-20s 药数 %3d | 细胞数比(药/DMSO) 中位数 %.2f, 弱的一半 %.2f | 细胞数比 与 行RMS 的 Spearman %.2f | 细胞数比<0.5 的药 %d"
        % (ct, len(g), g.ratio.median(), weak.ratio.median(), r, (g.ratio < .5).sum()))
say("\n行 RMS 分位（官方训练标签，不含对照）:")
say(per.dropna().groupby("cell_type").rms.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())
log.close()
