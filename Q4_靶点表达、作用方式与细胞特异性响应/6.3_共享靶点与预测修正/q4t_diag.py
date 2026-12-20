"""q4t_diag.py  第 2 步实验的事后检查（只读，不重新训练模型）：用 out/cache/ 里每一折的预测，检查失败的原因。
诊断使用本次 53 个组合选出的权重。用法：python3 q4t_diag.py > out/diag.txt
第一部分：每一行的诊断（两种药的误差像不像、理想借法、大小比例、噪声占比、不重复借用的版本）。
第二部分：目标细胞里两种药的大小比例（真实 vs 模型预测 vs T/NK），以及与锚点作用方式相同的测试药。
"""
import os, sys, numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(P, "Q1_跨细胞预测模型/src")); os.chdir(os.path.join(P, "Q1_跨细胞预测模型/src"))
from common import Table, rms
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
tab = Table(); Y = tab.Y
C = os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.3_共享靶点与预测修正", "out", "cache")
grid = pd.read_csv(Path(__file__).resolve().parent / "out/e2_rows.csv").filter(regex=r"^w[0-9]")
wstar = float(grid.mean().idxmin()[1:])
print("selected w =", wstar)
ann = pd.read_csv(os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs", "target_annotation.csv")).set_index("sm_name")
S1 = pd.read_csv(os.path.join(P, "Q3_实验噪声与预测误差", "5.1a_孔内重抽样/results", "stage1b_rows.csv"))
FLOOR = {(r.cell_type, r.sm_name): r.floor_bc_shape for r in S1.itertuples()}
IR = np.load(os.path.join(P, "Q4_靶点表达、作用方式与细胞特异性响应", "6.1_靶点相对表达与响应特异性", "outputs", "interaction_resid.npz")); IRd = {d: i for i, d in enumerate(IR["drugs"])}
PAIRS = [("Alvocidib", "Palbociclib"), ("Dactolisib", "Idelalisib"), ("Foretinib", "R428"), ("MLN 2238", "Oprozomib (ONX 0912)")]
row = lambda t, d: tab.row_of[(t, d)]
STR = lambda d: rms(Y[[row(c, d) for c in tab.SRC]].mean(0))
TNKmean = lambda d: Y[[row(c, d) for c in tab.SRC]].mean(0)
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
def irvec(name):
    return IR["R"][:, IRd[name], :].ravel() if name in IRd else None

print("== mechanism annotation of the four pairs ==")
for a, b in PAIRS:
    print("  %-22s %-35s | %-22s %s" % (a, ann.loc[a, "moa"], b, ann.loc[b, "moa"]))
print()
out = []
for model in ["blend", "krr"]:
    for t in tab.SPARSE:
        cell = tab.cells[t]
        for an, bn in PAIRS:
            a, b = tab.DI[an], tab.DI[bn]; lo, hi = sorted((a, b))
            pair = np.load(os.path.join(C, "%s__V1pair_t%d_d%d_d%d.npy" % (model, t, lo, hi)))
            for d, p in ((a, b), (b, a)):
                i, ip = row(t, d), row(t, p)
                single = np.load(os.path.join(C, "%s__V1_t%d_d%d.npy" % (model, t, d)))[0]
                pdp = pair[0 if d == lo else 1]; ppp = pair[0 if p == lo else 1]
                e_s = Y[i] - single; e_p = Y[i] - pdp; r_p = Y[ip] - ppp
                k = min(1.0, STR(d) / STR(p))
                ia, ib = irvec(tab.comps[d]), irvec(tab.comps[p])
                fl = FLOOR.get((cell, tab.comps[p]))
                out.append(dict(
                    model=model, cell=cell.split()[0], drug=tab.comps[d][:12], partner=tab.comps[p][:12],
                    err_with_p=rms(e_s), err_without_p=rms(e_p),
                    cos_miss=cos(e_s, r_p),
                    borrow_opt=float(e_s @ r_p / (r_p @ r_p)), borrow_used=wstar * k,
                    size_ratio_target=rms(Y[i]) / rms(Y[ip]), size_ratio_TNK=STR(d) / STR(p),
                    cos_TNK_resp=cos(TNKmean(d), TNKmean(p)),
                    cos_TNK_inter=(cos(ia, ib) if ia is not None and ib is not None else np.nan),
                    noise_share_rp=(fl / float(np.mean(r_p ** 2)) if fl is not None else np.nan),
                    consistent_selected=rms(Y[i] - (pdp + wstar * k * r_p)),
                    used_selected=rms(Y[i] - (single + wstar * k * r_p)),
                ))
D = pd.DataFrame(out)
for model in ["blend", "krr"]:
    M = D[D.model == model].drop(columns="model")
    print("== model: %s ==" % model)
    print(M.round(3).to_string(index=False))
    print("  mean err: with p visible %.3f | p hidden %.3f | used rule %.3f | consistent variant %.3f" % (
        M.err_with_p.mean(), M.err_without_p.mean(), M.used_selected.mean(), M.consistent_selected.mean()))
    print("  corr(cos_TNK_resp, cos_miss) = %.2f ; corr(cos_TNK_inter, cos_miss) = %.2f" % (
        M[["cos_TNK_resp", "cos_miss"]].corr().iloc[0, 1], M[["cos_TNK_inter", "cos_miss"]].corr().iloc[0, 1]))
    print()

print("== (a) size ratio d/p in the target cell: truth vs what the final model predicts (each from its own single fold) ==")
for t in tab.SPARSE:
    for an, bn in PAIRS:
        for dn, pn in ((an, bn), (bn, an)):
            d, p = tab.DI[dn], tab.DI[pn]
            yd = np.load(os.path.join(C, "blend__V1_t%d_d%d.npy" % (t, d)))[0]
            yp = np.load(os.path.join(C, "blend__V1_t%d_d%d.npy" % (t, p)))[0]
            true = rms(Y[tab.row_of[(t, d)]]) / rms(Y[tab.row_of[(t, p)]])
            tnk = rms(Y[[tab.row_of[(c, d)] for c in tab.SRC]].mean(0)) / rms(Y[[tab.row_of[(c, p)] for c in tab.SRC]].mean(0))
            print("  %-8s %-12s / %-12s  true %.2f | model-predicted %.2f | T/NK %.2f" % (
                tab.cells[t].split()[0], dn[:12], pn[:12], true, rms(yd) / rms(yp), tnk))
print()
print("== (b) test compounds whose mechanism class (moa) equals an anchor's ==")
anchors = [tab.comps[a] for a in tab.ANC]
amoa = {}
for a in anchors:
    if a in ann.index and isinstance(ann.loc[a, "moa"], str): amoa.setdefault(ann.loc[a, "moa"], []).append(a)
test = sorted({tab.comps[d] for d in tab.QOFF} - set(anchors))
hits = [(t, ann.loc[t, "moa"], amoa[ann.loc[t, "moa"]]) for t in test if t in ann.index and ann.loc[t, "moa"] in amoa]
for h in hits: print("  ", h)
print("  -> %d of %d test compounds" % (len(hits), len(test)))
print("  anchor moa classes:", {k: v for k, v in amoa.items()})
