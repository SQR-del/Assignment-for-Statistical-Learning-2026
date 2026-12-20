"""q4f_expressed_only.py  检查 2 的第二个敏感性分析：只用在目标细胞里正常表达的基因（DMSO 基线 log2(CPM+1) ≥ 阈值）。
起因：去掉"从不表达"基因块后，Foretinib 髓系特殊反应最大的基因仍是一批低表达基因（TRAV12-1、KIR3DX1、非编码 RNA 等，约 +10），
疑似低表达基因受测序深度影响的假象（问题三）。它们可能掩盖两种 AXL 抑制剂在正常表达基因上的相似。输出：out/expressed_only.txt
"""
import os, sys
import numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src")); os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
from common import Table, rms  # noqa: E402
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(str(s))
tab = Table(); Y = tab.Y; genes = np.array(tab.genes)
BL = pd.read_parquet(os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs", "baseline_logcpm.parquet"))
E = BL.pivot(index="gene", columns="cell_type", values="logcpm").reindex(genes)
cells = list(range(len(tab.cells)))
anc = [d for d in tab.ANC if all((c, d) in tab.row_of for c in cells)]
an = [tab.comps[d] for d in anc]; fi, ri = an.index("Foretinib"), an.index("R428")
iu = np.triu_indices(len(anc), 1)
for cname in ("Myeloid cells", "B cells"):
    ci = tab.CI[cname]
    for thr in (1.0, 2.0, 3.0):
        g = np.flatnonzero((E[cname] >= thr).to_numpy())
        Y6 = np.stack([np.stack([Y[tab.row_of[(c, d)]][g] for d in anc]) for c in cells])
        S = Y6[ci] - np.delete(Y6, ci, axis=0).mean(0); S = S - np.median(S, axis=0, keepdims=True)
        V = S / np.linalg.norm(S, axis=1, keepdims=True); Cs = V @ V.T; vals = Cs[iu]
        c = Cs[fi, ri]; rank = 1 + int((vals > c).sum())
        say("%s，基线 ≥ %.0f 的基因 %d 个：AXL 对相似度 %.3f，78 对中排第 %d；中位数 %.3f，第 90 百分位 %.3f" % (
            "髓系" if cname.startswith("M") else "B 细胞", thr, len(g), c, rank, np.median(vals), np.quantile(vals, 0.9)))
        if cname.startswith("M") and thr == 2.0:
            top = sorted(zip(vals, iu[0], iu[1]), reverse=True)[:6]
            say("  相似度最高的 6 对：" + "；".join("%s–%s %.2f" % (an[a], an[b], v) for v, a, b in top))
            for k in (fi, ri):
                o = np.argsort(-np.abs(S[k]))[:12]
                say("  %s 最大的 12 个基因：%s" % (an[k], "、".join("%s(%+.1f)" % (genes[g][j], S[k, j]) for j in o)))
open(os.path.join(OUT, "expressed_only.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
