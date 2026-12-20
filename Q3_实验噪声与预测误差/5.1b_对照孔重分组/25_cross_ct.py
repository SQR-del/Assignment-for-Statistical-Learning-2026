"""25_cross_ct.py  阶段 2 第 2–3 步：DMSO 伪药 t 的深度趋势，以及去趋势后的跨细胞类型噪声相关（t 尺度，跨基因的 Pearson 相关）。
（2026-11-30 修订：原版只算未去趋势的相关；README 报告的去趋势结果和 Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pseudo_trend.csv 当时是在命令行里临时算的。
 现两者都由本脚本生成，未去趋势的结果保留作对照。需先运行 25a_pseudo_depth.R。）

第 2 步 深度趋势：每个伪药，把基因按该细胞类型的平均 log-CPM 分 50 档，档内 t 均值即趋势；
  R2 = 1 - Var(t - 趋势) / Var(t)；slope = t 对平均 log-CPM 的线性斜率；与伪药 3 孔相对 DMSO 的文库/细胞数对数差（dlib、dcells）求相关。
第 3 步 跨细胞类型相关：同一个伪药在两种细胞类型中用的是同样的 3 个孔、同样的参照孔，但细胞不同；细胞抽样噪声在两者之间独立，
  所以相关只能来自孔一级 / library 一级的技术效应（以及参照孔的共享）。按两个伪药的位置关系分组：
  same 同一个伪药（同孔）；same_row 同一行、另一组板；same_set 同组板、不同行；other 不同行、不同组板。
  主结果用去趋势后的 t（趋势由孔深度决定，会在深度相近的孔之间造成与位置无关的相关）。
输出: Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pseudo_trend.csv, Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_cross_ct.txt, Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_cross_ct_pairs.csv
"""
import os, glob, itertools
import numpy as np, pandas as pd

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
TAGS = ["NK_cells", "T_cells_CD4_", "T_cells_CD8_", "T_regulatory_cells", "B_cells", "Myeloid_cells"]
G = 18211; T = {}; AM = {}
genes0 = None
for d in sorted(glob.glob(os.path.join(Q3, "resample", "*__pseudo_*"))):
    run = os.path.basename(d); tg, ps = run.split("__pseudo_")
    comps = [c for c in open(os.path.join(d, "compounds.txt")).read().splitlines() if c]
    genes = [g for g in open(os.path.join(d, "genes.txt")).read().splitlines() if g]
    if genes0 is None: genes0 = genes
    assert genes == genes0
    T[(tg, ps)] = np.fromfile(os.path.join(d, "obs_t.f32"), "<f4").astype(float).reshape(len(comps), G)[comps.index("PSEUDO_DMSO_" + ps)]
    AM[tg] = np.fromfile(os.path.join(d, "amean.f64"))
PS = sorted({p for _, p in T})


def trend(t, a, nb=50):
    q = np.minimum((pd.Series(a).rank().to_numpy() - 1) * nb // len(a), nb - 1).astype(int)
    return (np.bincount(q, t) / np.bincount(q))[q]


# ---- 第 2 步：深度趋势 ----
dep = pd.read_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo_depth.csv"))
R, DT = [], {}
for tg in TAGS:
    for p in PS:
        t = T[(tg, p)]; tr = trend(t, AM[tg]); DT[(tg, p)] = t - tr
        l = dep[(dep.tag == tg) & (dep.ps == p)].iloc[0]
        R.append(dict(tag=tg, ps=p, R2=1 - np.var(t - tr) / np.var(t), slope=np.polyfit(AM[tg], t, 1)[0], dlib=l.dlib, dcells=l.dcells))
R = pd.DataFrame(R); R.to_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo_trend.csv"), index=False)
lines = ["== 深度趋势：伪药 t 中由 50 个表达量分档均值解释的方差（R2），及趋势斜率与孔深度的相关 =="]
for tg, d in R.groupby("tag", sort=False):
    lines.append("%-20s R2 平均 %.3f 最大 %.3f | corr(斜率, dlog 文库) %+.2f  corr(斜率, dlog 细胞数) %+.2f" % (
        tg, d.R2.mean(), d.R2.max(), np.corrcoef(d.slope, d.dlib)[0, 1], np.corrcoef(d.slope, d.dcells)[0, 1]))


# ---- 第 3 步：跨细胞类型相关 ----
def rel(p, q):
    if p == q: return "same"
    if p[2] == q[2]: return "same_row"
    if p[0] == q[0]: return "same_set"
    return "other"


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0); return np.corrcoef(x[ok], y[ok])[0, 1]


rows = []
for a, b in itertools.combinations(TAGS, 2):
    for p in PS:
        for q in PS:
            rows.append(dict(ct1=a, ct2=b, p=p, q=q, rel=rel(p, q), r_raw=corr(T[(a, p)], T[(b, q)]), r=corr(DT[(a, p)], DT[(b, q)])))
D = pd.DataFrame(rows); D.to_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_cross_ct_pairs.csv"), index=False)
for col, title in (("r", "去趋势后（主结果）"), ("r_raw", "未去趋势（对照；被深度趋势主导，CD8+ 会出现不同孔比同孔更相关的假象）")):
    M = D.groupby(["ct1", "ct2", "rel"])[col].mean().unstack()[["same", "same_row", "same_set", "other"]]
    M["same-other"] = M["same"] - M["other"]
    lines += ["", "== DMSO 伪药 t 的跨细胞类型相关，%s；same 为 16 对，其余为对应关系的全部对 ==" % title, M.round(3).to_string()]

W = []
for tg in TAGS:
    for p, q in itertools.combinations(PS, 2):
        W.append(dict(ct=tg, rel=rel(p, q), r=corr(DT[(tg, p)], DT[(tg, q)])))
W = pd.DataFrame(W).groupby(["ct", "rel"]).r.mean().unstack()
lines += ["", "== 参照：同一细胞类型内两个不同伪药的相关（去趋势后）==", W.round(3).to_string()]
s = "\n".join(lines); print(s); open(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_cross_ct.txt"), "w").write(s + "\n")
