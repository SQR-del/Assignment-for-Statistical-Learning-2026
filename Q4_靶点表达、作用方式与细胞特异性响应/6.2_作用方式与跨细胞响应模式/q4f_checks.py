"""q4f_checks.py  问题四的两个补充检查（2026-12-04 写定后运行；只读已有数据，不训练模型）。

检查 1：相似的是"作用方式"，还是"共享一个靶点基因"？
  数据：T/NK 四种细胞的交互残差（../outputs/interaction_resid.npz，与问题四同靶点分析相同）；药对相似度 = 余弦。
  三组药对：作用方式相同 / 共享至少一个靶点基因但作用方式不同 / 两者都不是。
  事先写明的判断：若"作用方式相同"组比"只共享靶点"组更像（置换检验单侧 p < 0.05），
  并且"只共享靶点"组与"无关"组的差别不显著（双侧 p ≥ 0.05），
  就把问题四的结论改为"相似的是作用方式，只共享一个靶点基因不够"。

检查 2：两种 AXL 抑制剂（Foretinib、R428）在髓系里的特殊反应像不像？
  数据：6 种细胞都有标签的锚点药（13 种）。每种药的髓系特殊反应 = 髓系标签 − 该药在其余 5 种细胞的平均，
  再减去 13 种药的中位数（去掉所有药共有的髓系偏移；用中位数是为了不被 MLN 2238 这种极强的药主导）。
  事先写明的判断：若 AXL 这一对的相似度不在 78 个药对的前 10%（第 1–8 名）之内，
  就判定"没有证据表明两者有共同的、由 AXL 引起的髓系特殊反应"。
  B 细胞做同样的计算，作对照（AXL 在 B 细胞不表达）。另报告用均值做两向分解的结果，作敏感性分析。

输出：out/checks.txt、out/moa_pairs.csv、out/anchor_specific_cos.csv
"""
import os, sys
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src")); os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
from common import Table, rms  # noqa: E402

LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(str(s))
rng = np.random.default_rng(20261204)
NPERM = 10000
O4 = os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs")

# ===================== 检查 1 =====================
say("== 检查 1：作用方式相同 vs 只共享靶点基因 vs 无关（T/NK 交互残差的余弦相似度）==")
Z = np.load(os.path.join(O4, "interaction_resid.npz")); drugs = [str(x) for x in Z["drugs"]]
X = np.transpose(Z["R"], (1, 0, 2)).reshape(len(drugs), -1).astype(np.float64)
X /= np.linalg.norm(X, axis=1, keepdims=True)
ann = pd.read_csv(os.path.join(O4, "target_annotation.csv")).set_index("sm_name")
keep, moa, targ = [], [], []
for i, d in enumerate(drugs):
    if d not in ann.index:
        continue
    m, t = ann.loc[d, "moa"], ann.loc[d, "matched_symbols"]
    if not isinstance(m, str) or m == "unannotated" or not isinstance(t, str):
        continue
    keep.append(i); moa.append(m); targ.append({x for x in t.split(";") if x})
n = len(keep); names = [drugs[i] for i in keep]
C = X[keep] @ X[keep].T
MM = np.array([[moa[a] == moa[b] for b in range(n)] for a in range(n)])
MT = np.array([[bool(targ[a] & targ[b]) for b in range(n)] for a in range(n)])
iu = np.triu_indices(n, 1); cv = C[iu]


def group_means(mm, mt):
    sm, st = mm[iu], mt[iu]
    g1, g2, g3 = sm, st & ~sm, ~st & ~sm
    return cv[g1].mean(), cv[g2].mean(), cv[g3].mean(), (g1, g2, g3)


m1, m2, m3, (g1, g2, g3) = group_means(MM, MT)
obs = np.array([m1 - m2, m2 - m3, m1 - m3])
null = np.empty((NPERM, 3))
for k in range(NPERM):
    p = rng.permutation(n)
    a, b, c, _ = group_means(MM[np.ix_(p, p)], MT[np.ix_(p, p)])
    null[k] = (a - b, b - c, a - c)
p12 = (1 + (null[:, 0] >= obs[0]).sum()) / (NPERM + 1)
p23 = min(1.0, 2 * min((1 + (null[:, 1] >= obs[1]).sum()) / (NPERM + 1), (1 + (null[:, 1] <= obs[1]).sum()) / (NPERM + 1)))
p13 = (1 + (null[:, 2] >= obs[2]).sum()) / (NPERM + 1)
say("药 %d 种（有作用方式和靶点注释）；药对：作用方式相同 %d，只共享靶点 %d，无关 %d" % (n, g1.sum(), g2.sum(), g3.sum()))
say("平均相似度：作用方式相同 %.3f；只共享靶点 %.3f；无关 %.3f" % (m1, m2, m3))
say("差：相同 − 只共享 = %+.3f（单侧 p = %.4f）；只共享 − 无关 = %+.3f（双侧 p = %.4f）；相同 − 无关 = %+.3f（单侧 p = %.4f）" % (
    obs[0], p12, obs[1], p23, obs[2], p13))
ok = p12 < 0.05 and p23 >= 0.05
say("事先写明的判断：%s" % ("成立——相似的是作用方式，只共享一个靶点基因不够" if ok else "不成立——结论保持'靶点相同的药更像'"))
rows = [dict(drug_a=names[a], drug_b=names[b], moa_a=moa[a], moa_b=moa[b],
             shared_targets=";".join(sorted(targ[a] & targ[b])), same_moa=bool(MM[a, b]), cos=float(C[a, b]))
        for a, b in zip(*iu) if MM[a, b] or MT[a, b]]
Pairs = pd.DataFrame(rows).sort_values("cos", ascending=False); Pairs.to_csv(os.path.join(OUT, "moa_pairs.csv"), index=False)
say("作用方式相同的药对（按相似度）：")
say(Pairs[Pairs.same_moa][["drug_a", "drug_b", "moa_a", "cos"]].round(3).to_string(index=False))
say("只共享靶点、作用方式不同的药对（相似度最高的 10 对）：")
say(Pairs[~Pairs.same_moa][["drug_a", "drug_b", "moa_a", "moa_b", "shared_targets", "cos"]].head(10).round(3).to_string(index=False))
say("稳健性：去掉某一个作用方式类别的全部药，再算'相同 − 只共享'与'相同 − 无关'：")
cls = pd.Series(moa).value_counts(); cls = cls[cls >= 2]
for c in cls.index:
    sel = np.array([m != c for m in moa]); idx = np.flatnonzero(sel); sub = np.ix_(idx, idx)
    iu_s = np.triu_indices(len(idx), 1); cs = C[sub][iu_s]; sm = MM[sub][iu_s]; st = MT[sub][iu_s]
    a, b, cc = cs[sm].mean(), cs[st & ~sm].mean(), cs[~st & ~sm].mean()
    say("  去掉 %-28s（%d 种药）：相同 − 只共享 %+.3f；相同 − 无关 %+.3f" % (c, (~sel).sum(), a - b, a - cc))
say()

# ===================== 检查 2 =====================
say("== 检查 2：两种 AXL 抑制剂在髓系里的特殊反应像不像 ==")
tab = Table(); Y = tab.Y
cells = list(range(len(tab.cells)))
anc = [d for d in tab.ANC if all((c, d) in tab.row_of for c in cells)]
an = [tab.comps[d] for d in anc]
Y6 = np.stack([np.stack([Y[tab.row_of[(c, d)]] for d in anc]) for c in cells])  # 6 x n x G
say("6 种细胞都有标签的锚点药 %d 种：%s" % (len(anc), "、".join(an)))


def specific(ci, how):
    if how == "median":
        s = Y6[ci] - np.delete(Y6, ci, axis=0).mean(0)
        return s - np.median(s, axis=0, keepdims=True)
    r = Y6 - Y6.mean(0, keepdims=True) - Y6.mean(1, keepdims=True) + Y6.mean((0, 1), keepdims=True)
    return r[ci]


def cosm(V):
    V = V / np.linalg.norm(V, axis=1, keepdims=True); return V @ V.T


recs = []
iu2 = np.triu_indices(len(anc), 1)
fi, ri = an.index("Foretinib"), an.index("R428")
for how, label in (("median", "主分析：髓系减其余细胞，再减中位数"), ("twoway", "敏感性：均值两向分解")):
    for cname in ("Myeloid cells", "B cells"):
        S = specific(tab.CI[cname], how); Cs = cosm(S); vals = Cs[iu2]
        c_axl = Cs[fi, ri]; rank = 1 + int((vals > c_axl).sum())
        say("[%s] %s：AXL 对相似度 %.3f，在 %d 对中排第 %d；所有药对中位数 %.3f，第 90 百分位 %.3f" % (
            label, "髓系" if cname.startswith("M") else "B 细胞", c_axl, len(vals), rank, np.median(vals), np.quantile(vals, 0.9)))
        for a, b in zip(*iu2):
            recs.append(dict(analysis=how, cell=cname, drug_a=an[a], drug_b=an[b], cos=float(Cs[a, b])))
        if how == "median" and cname == "Myeloid cells":
            mye_rank = rank
            strength = pd.Series(rms(S), index=an).sort_values(ascending=False)
            say("  各药髓系特殊反应的强度（均方根）：" + "，".join("%s %.2f" % (k, v) for k, v in strength.items()))
            top = pd.DataFrame(dict(drug_a=[an[a] for a in iu2[0]], drug_b=[an[b] for b in iu2[1]], cos=vals)).sort_values("cos", ascending=False)
            say("  相似度最高的 8 对：" + "；".join("%s–%s %.2f" % (r.drug_a, r.drug_b, r.cos) for r in top.head(8).itertuples()))
            genes = np.array(tab.genes)
            for k in (fi, ri):
                o = np.argsort(-np.abs(S[k]))[:15]
                say("  %s 髓系特殊反应最大的 15 个基因：%s" % (an[k], "、".join("%s(%+.1f)" % (genes[j], S[k, j]) for j in o)))
            of, orr = set(np.argsort(-np.abs(S[fi]))[:100]), set(np.argsort(-np.abs(S[ri]))[:100])
            say("  两者前 100 个基因的重合：%d 个" % len(of & orr))
pd.DataFrame(recs).to_csv(os.path.join(OUT, "anchor_specific_cos.csv"), index=False)
say("事先写明的判断（主分析、髓系）：%s" % (
    "AXL 对排在前 10%%（第 %d 名），支持两者有共同的髓系特殊反应" % mye_rank if mye_rank <= 8 else
    "AXL 对排第 %d 名，不在前 10%%——没有证据表明两者有共同的、由 AXL 引起的髓系特殊反应" % mye_rank))
open(os.path.join(OUT, "checks.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
