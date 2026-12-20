"""04_design_corr.py  问题三第五步：只用设计矩阵，推算两种药的"药 - DMSO"对比之间的相关。
主办方的模型: 表达 ~ 0 + 药 + 供体 + 板 + 行（每种细胞类型单独拟合）。
每种药的 3 个孔都在同一行、同一组板，所以药的系数会吸收行效应和板效应；行和板的系数只能靠对照孔
（48 个 DMSO + 96 个阳性对照，它们分布在所有行和板上）来估计。这些估计误差会加到同一行 / 同一组板的所有药上。
若各孔噪声独立同方差，对比 c_d = b_d - b_DMSO 的协方差 = sigma^2 * L (X'X)^-1 L'，可直接算出。
这里不考虑 voom 权重和基因间差异，只看设计本身带来的相关；与 02 中实测的标签相关对比。
另外给出每种药对比方差中"与其他药共享"的比例。
输出: Q3_实验噪声与预测误差/00_实验设计/results/design_corr.txt, Q3_实验噪声与预测误差/00_实验设计/results/design_corr_pairs.csv
"""
import os, itertools
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q2, Q3 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", P + "/Q3_实验噪声与预测误差"; OUT = Q3 + "/00_实验设计/results"
DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]
SETS = {"plate_0": "A", "plate_4": "A", "plate_5": "A", "plate_1": "B", "plate_2": "B", "plate_3": "B"}
tag = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s)
log = open(OUT + "/design_corr.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


wells = pd.read_csv(OUT + "/design_drug_wells.csv").set_index("sm_name")
wells["set"] = wells.plates.str.split(",").str[0].map(SETS)
PRobs = pd.read_csv(OUT + "/null_pairs.csv")


def rel(a, b):
    A, B = wells.loc[a], wells.loc[b]
    if A.set == B.set and A.rows == B.rows: return "same_row_same_set"
    if A.rows == B.rows: return "same_row_other_set"
    if A.set == B.set: return "same_set_other_row"
    return "other"


def design(S):
    """与 fitlib.R 相同：~0 + 药 + 供体 + 板 + 行，去掉全零列和共线列（按列顺序贪心保留）。"""
    drugs = [DMSO] + sorted(set(S.sm_name) - {DMSO})
    cols = [(S.sm_name == d).astype(float).to_numpy() for d in drugs]; names = list(drugs)
    for f in ["donor_id", "plate_name", "row"]:
        for lv in sorted(S[f].unique()):
            cols.append((S[f] == lv).astype(float).to_numpy()); names.append(f + ":" + lv)
    X = np.stack(cols, 1); keep = []; Q = np.zeros((len(S), 0))
    for j in range(X.shape[1]):
        v = X[:, j] - Q @ (Q.T @ X[:, j]) if Q.shape[1] else X[:, j].copy()
        if np.linalg.norm(v) > 1e-8:
            keep.append(j); Q = np.column_stack([Q, v / np.linalg.norm(v)])
    return X[:, keep], [names[j] for j in keep], drugs


for ct in ["NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells", "B cells"]:
    S = pd.read_csv(Q2 + "/cache_official/" + tag(ct) + "_samples.csv")
    X, names, drugs = design(S)
    V = np.linalg.inv(X.T @ X)                                      # Cov(b) / sigma^2
    di = {d: names.index(d) for d in drugs if d in names}
    ds = [d for d in di if d not in (DMSO, *PC)]
    Lm = np.zeros((len(ds), len(names)))
    for k, d in enumerate(ds): Lm[k, di[d]] = 1; Lm[k, di[DMSO]] = -1
    C = Lm @ V @ Lm.T; sd = np.sqrt(np.diag(C)); R = C / np.outer(sd, sd)
    # 若 3 个孔只与 DMSO 比较、没有任何协变量: Var = 1/3 + 1/48
    say("%-20s 样本 %d, 设计列 %d | 对比方差/sigma^2 中位数 %.3f（只有药和 DMSO 时为 %.3f）"
        % (ct, len(S), X.shape[1], np.median(np.diag(C)), 1 / 3 + 1 / 48))
    rows = []
    for a, b in itertools.combinations(range(len(ds)), 2):
        rows.append(dict(cell_type=ct, a=ds[a], b=ds[b], rel=rel(ds[a], ds[b]), r_design=R[a, b]))
    D = pd.DataFrame(rows)
    D.to_csv(OUT + "/design_corr_pairs_%s.csv" % tag(ct), index=False)
    t = D.groupby("rel").r_design.agg(["size", "mean", "min", "max"])
    # 实测：02 的弱药对（若有）
    o = PRobs[PRobs.cell_type == ct].copy()
    if len(o):
        o["rel"] = [rel(a, b) for a, b in zip(o.a, o.b)]
        t["observed_weak_mean"] = o.groupby("rel").r.mean()
    say(t.round(3).to_string())
    # 每种药对比方差中"共享"部分：用对其余全部药的平均相关近似不了，直接按来源分解：
    # 共享 = 与同一行 17 种药 / 同组 71 种 / 全部药共有的成分。这里给出：方差中可以被"同一行另外 17 种药的平均"线性解释的比例
    sh = []
    for k, d in enumerate(ds):
        same = [j for j, e in enumerate(ds) if j != k and wells.loc[e, "rows"] == wells.loc[d, "rows"]]
        if not same: continue
        w = np.zeros(len(ds)); w[same] = 1 / len(same)
        cov = (C[k] @ w); var_m = w @ C @ w
        sh.append(cov ** 2 / (C[k, k] * var_m))
    say("  单个药的对比方差中，可由同一行其余药的平均对比线性解释的比例（中位数）: %.3f" % np.median(sh))
log.close()
