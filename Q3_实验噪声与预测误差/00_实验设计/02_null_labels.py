"""02_null_labels.py  问题三第三步：官方训练标签离"纯噪声"有多远，噪声是否在药物之间共享。
标签 y = sign * (-log10 p)。若某行（细胞类型 x 药）完全没有作用且 p 值校准正确，则 p ~ U(0,1)：
  E|y| = 1/ln10 = 0.434, 行 RMS = sqrt(2)/ln10 = 0.614, P(|y|>2) = 1%。
本脚本：
  1. 逐行统计 p 值分布（π0、上半段斜率、|y|>2 的比例），与均匀分布比较；
  2. 每个细胞类型中"全部孔计数为 0"的基因块（标签在一行内取同一个值），单独统计；
  3. 按 DMSO 中的表达量把基因分 10 档，看弱行在每档上的校准；
  4. 弱药之间的标签相关，按两种药在板上的相对位置分组（同一行同一组板 = 共用 3 个 library）。
输出: Q3_实验噪声与预测误差/00_实验设计/results/null_rows.csv, Q3_实验噪声与预测误差/00_实验设计/results/null_expr_bins.csv, Q3_实验噪声与预测误差/00_实验设计/results/null_pairs.csv, Q3_实验噪声与预测误差/00_实验设计/results/null_summary.txt
"""
import os, itertools
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
Q2, Q3 = P + "/Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现", P + "/Q3_实验噪声与预测误差"; OUT = Q3 + "/00_实验设计/results"
DMSO = "Dimethyl Sulfoxide"; PC = ["Belinostat", "Dabrafenib"]
LN10 = np.log(10)
log = open(OUT + "/null_summary.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


tag = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s)
de = pd.read_parquet(P + "/data/de_train.parquet")
genes = [c for c in de.columns if c not in ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")]
de = de[~de.sm_name.isin(PC)].reset_index(drop=True)
Y = de[genes].to_numpy(np.float64); G = len(genes)
gen_off = open(Q2 + "/cache_official/genes.txt").read().split("\n")[:-1]
gpos = pd.Index(gen_off).get_indexer(genes); assert (gpos >= 0).all()
wells = pd.read_csv(OUT + "/design_drug_wells.csv").set_index("sm_name")
CT = sorted(de.cell_type.unique())

# ---------- 每个细胞类型：零计数基因、DMSO 表达量 ----------
info = {}
for ct in CT:
    S = pd.read_csv(Q2 + "/cache_official/" + tag(ct) + "_samples.csv")
    M = np.fromfile(Q2 + "/cache_official/" + tag(ct) + ".i32", "<i4").reshape(len(S), len(gen_off))[:, gpos]
    tot = M.sum(0)
    dm = (S.sm_name == DMSO).to_numpy()
    cpm = M[dm] / M[dm].sum(1, keepdims=True) * 1e6
    info[ct] = dict(zero=tot == 0, lcpm=np.log2(cpm.mean(0) + 0.5))
    say("%-20s 样本 %d | 全部孔计数为 0 的基因 %d | DMSO 平均 log2CPM 中位数 %.2f" % (ct, len(S), (tot == 0).sum(), np.median(info[ct]["lcpm"])))

# ---------- 1-2. 逐行统计 ----------
def rowstats(y):
    p = 10.0 ** (-np.abs(y)); n = len(y)
    return dict(rms=np.sqrt((y ** 2).mean()), mabs=np.abs(y).mean(),
                pi0=(p > .5).mean() / .5,                      # Storey, lambda = 0.5
                up_slope=((p > .75).mean() - ((p > .5) & (p <= .75)).mean()) / .25 * 4,   # >0: p 偏向 1（保守）
                f2=(np.abs(y) > 2).mean(), fpos=(y > 0).mean(), n=n)

rows = []
for i, r in de.iterrows():
    z = info[r.cell_type]["zero"]; y = Y[i]
    a = rowstats(y[~z]); a.update(cell_type=r.cell_type, sm_name=r.sm_name, rms_all=np.sqrt((y ** 2).mean()),
                                  n_zero=int(z.sum()), zero_val=float(np.median(y[z])) if z.any() else np.nan,
                                  zero_unique=int(len(np.unique(np.round(y[z], 8)))) if z.any() else 0)
    rows.append(a)
R = pd.DataFrame(rows)
R["rank"] = R.groupby("cell_type").rms.rank(pct=True)
R.to_csv(OUT + "/null_rows.csv", index=False)

say("\n== 1. 零计数基因块 ==")
say("每行零计数基因取几个不同的值（应为 1）:", R.groupby("cell_type").zero_unique.max().to_dict())
say("零计数基因块的值 |y|，按细胞类型（中位数 / 90% / 最大）:")
for ct, g in R.groupby("cell_type"):
    v = g.zero_val.abs()
    say("  %-20s %.3f / %.3f / %.2f   | 对行 RMS 的影响：去掉前后中位数 %.3f -> %.3f" % (ct, v.median(), v.quantile(.9), v.max(), g.rms_all.median(), g.rms.median()))

say("\n== 2. 逐行与均匀分布比较（去掉零计数基因；纯噪声时 RMS 0.614, E|y| 0.434, π0 1, 斜率 0, |y|>2 1%）==")
say("按细胞类型，各行指标的中位数，以及最弱 25% 行的中位数:")
for ct, g in R.groupby("cell_type"):
    w = g[g["rank"] <= .25]
    say("  %-20s 行 %3d | 全部: RMS %.3f E|y| %.3f π0 %.3f 斜率 %+.3f |y|>2 %.2f%% | 最弱25%%: RMS %.3f π0 %.3f 斜率 %+.3f |y|>2 %.2f%% 正号 %.3f"
        % (ct, len(g), g.rms.median(), g.mabs.median(), g.pi0.median(), g.up_slope.median(), 100 * g.f2.median(),
           w.rms.median(), w.pi0.median(), w.up_slope.median(), 100 * w.f2.median(), w.fpos.median()))
say("RMS 低于纯噪声值 0.614 的行的比例:", R.assign(b=R.rms < np.sqrt(2) / LN10).groupby("cell_type").b.mean().round(2).to_dict())
say("π0 > 1（p 值整体偏大、偏保守）的行的比例:", R.assign(b=R.pi0 > 1).groupby("cell_type").b.mean().round(2).to_dict())

# ---------- 3. 按表达量分档 ----------
say("\n== 3. 弱行（各细胞类型 RMS 最低的 25%）按基因表达量分 10 档 ==")
eb = []
for ct in CT:
    idx = R.index[(R.cell_type == ct) & (R["rank"] <= .25)]
    z = info[ct]["zero"]; l = info[ct]["lcpm"]
    nz = np.flatnonzero(~z); qs = np.quantile(l[nz], np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(qs, l[nz], side="right") - 1, 0, 9)
    for k in range(10):
        gg = nz[b == k]; y = Y[np.asarray(idx)][:, gg].ravel(); p = 10.0 ** (-np.abs(y))
        eb.append(dict(cell_type=ct, bin=k, lcpm_lo=qs[k], lcpm_hi=qs[k + 1], n_genes=len(gg), rms=np.sqrt((y ** 2).mean()),
                       pi0=(p > .5).mean() / .5, f2=(np.abs(y) > 2).mean()))
EB = pd.DataFrame(eb); EB.to_csv(OUT + "/null_expr_bins.csv", index=False)
say("RMS（行：细胞类型；列：表达量从低到高 10 档）:")
say(EB.pivot(index="cell_type", columns="bin", values="rms").round(3).to_string())
say("π0:")
say(EB.pivot(index="cell_type", columns="bin", values="pi0").round(3).to_string())
say("各档 log2CPM 上界（NK）:", EB[EB.cell_type == "NK cells"].lcpm_hi.round(1).tolist())

# ---------- 4. 弱药之间的标签相关，按板上位置 ----------
say("\n== 4. 弱药两两之间的标签相关（去掉零计数基因），按位置关系 ==")
say("位置关系：same_row = 同一组板、同一行（3 个孔在同样的 3 个 library 中）；same_set = 同一组板、不同行；"
    "same_col_other_set = 不同组板、同一列；other = 其余。")
say("纯粹由共用同一组 DMSO 参照带来的相关，粗略估计约 (1/48)/(1/3+1/48) = 0.06。")
pairs = []
for ct in CT:
    g = R[(R.cell_type == ct)]
    if len(g) < 50: continue                                     # B / 髓系只有 15 种药，不做
    for weak_q in (.5,):
        sel = g[g["rank"] <= weak_q]
        z = info[ct]["zero"]; X = Y[sel.index][:, ~z]
        X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True); C = X @ X.T / X.shape[1]
        names = sel.sm_name.tolist()
        for a, b in itertools.combinations(range(len(names)), 2):
            A, B = wells.loc[names[a]], wells.loc[names[b]]
            same_set = A.plates == B.plates; same_row = A.rows == B.rows; same_col = A.cols == B.cols
            rel = "same_row" if (same_set and same_row) else "same_set" if same_set else "same_col_other_set" if same_col else "other"
            pairs.append(dict(cell_type=ct, a=names[a], b=names[b], rel=rel, r=C[a, b]))
PR = pd.DataFrame(pairs); PR.to_csv(OUT + "/null_pairs.csv", index=False)
t = PR.groupby(["cell_type", "rel"]).r.agg(["size", "mean", "median"]).round(3)
say(t.to_string())
# 自助法：同一行 vs 其余，差的 95% 区间（按药重抽样较复杂，这里按对重抽样，只作粗略参考）
rng = np.random.default_rng(0)
for ct, g in PR.groupby("cell_type"):
    a = g[g.rel == "same_row"].r.to_numpy(); b = g[g.rel == "other"].r.to_numpy()
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]
    say("  %-20s same_row - other = %+.3f  [%+.3f, %+.3f]" % (ct, a.mean() - b.mean(), *np.quantile(d, [.025, .975])))
log.close()
