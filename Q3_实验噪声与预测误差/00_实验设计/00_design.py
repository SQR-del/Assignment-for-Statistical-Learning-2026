"""00_design.py  问题三第一步：实验设计（孔、供体、板、行列、DMSO 的位置）。
只读 Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/cache_official/samples.csv（按主办方流程得到的伪 bulk 样本表，每行 = 孔 x 细胞类型）。
输出: Q3_实验噪声与预测误差/out/design_*.csv 与 Q3_实验噪声与预测误差/00_实验设计/results/design_summary.txt
用法: python3 00_design.py
"""
import os, re, sys
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q2, Q3 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", P + "/Q3_实验噪声与预测误差"
OUT = Q3 + "/00_实验设计/results"; os.makedirs(OUT, exist_ok=True)
DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]
log = open(OUT + "/design_summary.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")


S = pd.read_csv(Q2 + "/cache_official/samples.csv")
S["col"] = S.well.str.extract(r"(\d+)$")[0].astype(int)
S["group"] = np.where(S.sm_name == DMSO, "DMSO", np.where(S.sm_name.isin(PC), "PC", "drug"))
anchors = set(open(Q2 + "/cache_official/anchors.txt").read().split("\n")) - {""}
S.loc[(S.group == "drug") & S.sm_name.isin(anchors), "group"] = "anchor"
W = S.drop_duplicates(["plate_name", "well"])[["plate_name", "well", "row", "col", "donor_id", "sm_name", "group", "library_id"]]

say("== 1. 板与孔 ==")
say("板数", W.plate_name.nunique(), "| 孔数", len(W), "| 行", "".join(sorted(W.row.unique())), "| 列", sorted(W.col.unique()))
say("每块板的孔数:", W.groupby("plate_name").size().to_dict())
say("供体与板:", W.groupby("donor_id").plate_name.unique().apply(lambda x: sorted(x)).to_dict())
say("每块板的 library 数:", W.groupby("plate_name").library_id.nunique().to_dict(), "| 每个 library 的孔数中位数:", int(W.groupby("library_id").size().median()))
say("孔按组计数（全部板）:", W.group.value_counts().to_dict())

say("\n== 2. 每块板上 DMSO 和阳性对照的位置 ==")
for g in ["DMSO", "PC"]:
    x = W[W.group == g]
    say(g, "每块板的孔数:", x.groupby("plate_name").size().to_dict())
    say(g, "所在列:", sorted(x.col.unique()), "| 所在行:", "".join(sorted(x.row.unique())))
lay = W.pivot_table(index=["plate_name", "row"], columns="col", values="group", aggfunc="first")
lay.to_csv(OUT + "/design_layout.csv")
say("板 0 布局（D=DMSO, P=阳性对照, a=锚点, .=其他药）:")
code = {"DMSO": "D", "PC": "P", "anchor": "a", "drug": "."}
for r, row in lay.loc["plate_0"].iterrows():
    say("  ", r, "".join(code.get(v, " ") for v in row.values))

say("\n== 3. 每种药的孔怎样分布 ==")
D = W[W.group.isin(["drug", "anchor"])]
per = D.groupby("sm_name").agg(n_wells=("well", "size"), n_donors=("donor_id", "nunique"), n_plates=("plate_name", "nunique"),
                               n_rows=("row", "nunique"), n_cols=("col", "nunique"), rows=("row", lambda x: "".join(sorted(set(x)))),
                               cols=("col", lambda x: ",".join(map(str, sorted(set(x))))), plates=("plate_name", lambda x: ",".join(sorted(x))))
per.to_csv(OUT + "/design_drug_wells.csv")
say("每种药的孔数:", per.n_wells.value_counts().to_dict(), "| 供体数:", per.n_donors.value_counts().to_dict())
say("每种药跨几行:", per.n_rows.value_counts().to_dict(), "| 跨几列:", per.n_cols.value_counts().to_dict())
say("同一种药的 3 个孔所在板的组合（前 8 种）:", per.plates.value_counts().head(8).to_dict())
# 每块板上有哪些药：同一块板的 2 个供体板是否放同一批药
pl = D.groupby("plate_name").sm_name.apply(frozenset)
say("各板放的药的个数:", {k: len(v) for k, v in pl.items()})
say("两两板之间共有的药数:")
names = sorted(pl.index)
for a in names:
    say("  ", a, [len(pl[a] & pl[b]) for b in names])

say("\n== 4. 每个细胞类型的样本（孔 x 细胞类型）==")
CT = sorted(S.cell_type.unique())
tab = S.groupby(["cell_type", "group"]).size().unstack(fill_value=0)
say(tab.to_string())
say("每个细胞类型缺了多少孔（该孔没有这类细胞）:", {c: int(len(W) - (S.cell_type == c).sum()) for c in CT})
# 每种药每个细胞类型的孔数（少于 3 的情况）
k = S[S.group.isin(["drug", "anchor"])].groupby(["cell_type", "sm_name"]).size()
say("每种药在每个细胞类型中的孔数（计数）:")
say(k.groupby(level=0).value_counts().unstack(fill_value=0).to_string())

say("\n== 5. DMSO 孔按供体 x 板 x 行 ==")
dm = W[W.group == "DMSO"]
say(dm.groupby(["donor_id", "plate_name"]).size().to_string())
say("DMSO 按行:", dm.groupby("row").size().to_dict())
say("每块板每行的 DMSO 孔数:")
say(dm.groupby(["plate_name", "row"]).size().unstack(fill_value=0).to_string())
log.close()
