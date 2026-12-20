"""q4f_ne_sensitivity.py  q4f_checks.py 的敏感性分析：去掉"从不表达"基因块后，两个检查的结论变不变（2026-12-04）。

起因：检查 2 中 Foretinib 髓系特殊反应最大的基因是一批几乎不表达的基因（TRAV12-1、KIR3DX1、非编码 RNA 等），数值都在 +10 左右。
每种细胞里，所有孔计数都为 0 的基因，在同一行里标签取同一个值（毒性强的药这个值很大），会主导相似度。
做法：从标签中找出每种细胞的这批基因（每一行里取值完全相同的那一大批），6 种细胞取并集后去掉，重算两个检查。
这是发现数据假象后补的敏感性分析；q4f_checks.py 的事先判断保持不变，两者都报告。
输出：out/ne_sensitivity.txt
"""
import os, sys
import numpy as np, pandas as pd

from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src")); os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
from common import Table  # noqa: E402

LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(str(s))
rng = np.random.default_rng(20261204)
tab = Table(); Y = tab.Y; genes = np.array(tab.genes)

say("== 找出每种细胞的'从不表达'基因块（同一行里取值完全相同的一大批基因）==")
NE = set()
for c, cname in enumerate(tab.cells):
    cand = None
    for r in Y[np.flatnonzero(tab.c_row == c)][:30]:
        vals, cnt = np.unique(r, return_counts=True)
        if cnt.max() < 10:
            continue
        g = set(np.flatnonzero(r == vals[np.argmax(cnt)]).tolist())
        cand = g if cand is None else cand & g
    cand = cand or set()
    say("  %-20s %d 个基因" % (cname, len(cand)))
    NE |= cand
say("  并集 %d 个基因（共 %d 个），下面都去掉" % (len(NE), len(genes)))
keepg = np.array(sorted(set(range(len(genes))) - NE))

# ---------- 检查 1（去掉 NE 基因）
O4 = os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs")
Z = np.load(os.path.join(O4, "interaction_resid.npz")); drugs = [str(x) for x in Z["drugs"]]
gpos = {g: i for i, g in enumerate(str(x) for x in Z["genes"])}
gk = np.array([gpos[g] for g in genes[keepg] if g in gpos])
X = np.transpose(Z["R"][:, :, gk], (1, 0, 2)).reshape(len(drugs), -1).astype(np.float64)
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
n = len(keep); C = X[keep] @ X[keep].T
MM = np.array([[moa[a] == moa[b] for b in range(n)] for a in range(n)])
MT = np.array([[bool(targ[a] & targ[b]) for b in range(n)] for a in range(n)])
iu = np.triu_indices(n, 1); cv = C[iu]
def gm(mm, mt):
    sm, st = mm[iu], mt[iu]
    return cv[sm].mean(), cv[st & ~sm].mean(), cv[~st & ~sm].mean()
m1, m2, m3 = gm(MM, MT); obs = (m1 - m2, m2 - m3)
null = np.array([(lambda a, b, c: (a - b, b - c))(*gm(MM[np.ix_(p, p)], MT[np.ix_(p, p)]))
                 for p in (rng.permutation(n) for _ in range(5000))])
p12 = (1 + (null[:, 0] >= obs[0]).sum()) / 5001
p23 = min(1.0, 2 * min((1 + (null[:, 1] >= obs[1]).sum()) / 5001, (1 + (null[:, 1] <= obs[1]).sum()) / 5001))
say()
say("== 检查 1（去掉'从不表达'基因后）==")
say("平均相似度：作用方式相同 %.3f；只共享靶点 %.3f；无关 %.3f" % (m1, m2, m3))
say("相同 − 只共享 = %+.3f（单侧 p = %.4f）；只共享 − 无关 = %+.3f（双侧 p = %.4f）" % (obs[0], p12, obs[1], p23))
pairs = sorted(((C[a, b], names) for a, b in zip(*iu) if MM[a, b]
                for names in [(drugs[keep[a]], drugs[keep[b]])]), reverse=True)
say("作用方式相同、相似度最高的 6 对：" + "；".join("%s–%s %.2f" % (x[0], x[1], c) for c, x in pairs[:6]))

# ---------- 检查 2（去掉 NE 基因）
say()
say("== 检查 2（去掉'从不表达'基因后）==")
cells = list(range(len(tab.cells)))
anc = [d for d in tab.ANC if all((c, d) in tab.row_of for c in cells)]
an = [tab.comps[d] for d in anc]
Y6 = np.stack([np.stack([Y[tab.row_of[(c, d)]][keepg] for d in anc]) for c in cells])
fi, ri = an.index("Foretinib"), an.index("R428")
iu2 = np.triu_indices(len(anc), 1)
for cname in ("Myeloid cells", "B cells"):
    ci = tab.CI[cname]
    S = Y6[ci] - np.delete(Y6, ci, axis=0).mean(0); S = S - np.median(S, axis=0, keepdims=True)
    V = S / np.linalg.norm(S, axis=1, keepdims=True); Cs = V @ V.T; vals = Cs[iu2]
    c_axl = Cs[fi, ri]; rank = 1 + int((vals > c_axl).sum())
    say("%s：AXL 对相似度 %.3f，在 %d 对中排第 %d；所有药对中位数 %.3f，第 90 百分位 %.3f" % (
        "髓系" if cname.startswith("M") else "B 细胞", c_axl, len(vals), rank, np.median(vals), np.quantile(vals, 0.9)))
    if cname.startswith("M"):
        top = sorted(zip(vals, iu2[0], iu2[1]), reverse=True)[:8]
        say("  相似度最高的 8 对：" + "；".join("%s–%s %.2f" % (an[a], an[b], v) for v, a, b in top))
        for k in (fi, ri):
            o = np.argsort(-np.abs(S[k]))[:12]
            say("  %s 髓系特殊反应最大的 12 个基因：%s" % (an[k], "、".join("%s(%+.1f)" % (genes[keepg][j], S[k, j]) for j in o)))
        say("  判断（同 q4f_checks.py 的标准，前 10%% 即前 8 名）：AXL 对排第 %d 名，%s" % (
            rank, "在前 10% 内" if rank <= 8 else "不在前 10% 内，结论不变"))
open(os.path.join(OUT, "ne_sensitivity.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
