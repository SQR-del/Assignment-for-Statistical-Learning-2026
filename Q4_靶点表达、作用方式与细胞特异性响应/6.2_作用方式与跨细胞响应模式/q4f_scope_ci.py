"""q4f_scope_ci.py  问题四主分析的置信区间与适用范围（2026-12-04；事后的描述性分析，不检验新假设）。

这是 12-04 上午跑过的一次性诊断（当时没有存进项目），这里原样存入：随机种子和计算顺序不变，数字可以逐位复现。
只在开头加了这段说明，并让输出同时写入 out/scope_ci.txt。
  D1  4 种 T/NK 细胞之间，每种药"差别最大的靶点"的表达差有多大（适用范围）
  D2  rho(Z, spec)、rho(Z, strength) 的 95% 置信区间：按药重抽样 2000 次；另算靶点表达差 >= 2 倍的 46 种药
  D4  与官方测试药的关系：哪些测试药与锚点药共享靶点，哪些靶点在髓系或 B 细胞里特别高
      （只用 de_train 里的药名和基线表达，不用任何测试标签）
  D5  同靶点药之间，T/NK 交互谱能不能互相"抄"（借误差实验 ../transfer/ 的起因）
输出：out/scope_ci.txt（同时打印到屏幕）
"""
import os as _os
_OUTDIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "out"); _os.makedirs(_OUTDIR, exist_ok=True)
_LOG = open(_os.path.join(_OUTDIR, "scope_ci.txt"), "w", encoding="utf-8")
_builtin_print = print


def print(*args, **kw):  # noqa: A001  打印到屏幕，同时写入 out/scope_ci.txt
    _builtin_print(*args, **kw)
    kw.pop("file", None); kw.pop("flush", None)
    _builtin_print(*args, file=_LOG, flush=True, **kw)


import numpy as np, pandas as pd
from scipy.stats import spearmanr
pd.set_option('display.width', 220)
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); O = P + "/Q4_靶点表达、作用方式与细胞特异性响应/6.1_靶点相对表达与响应特异性/outputs"
rng = np.random.default_rng(0)
A = pd.read_csv(O + "/assoc_table_max.csv")
T = pd.read_csv(O + "/target_annotation.csv")
BL = pd.read_parquet(O + "/baseline_logcpm.parquet")
E6 = BL.pivot(index="gene", columns="cell_type", values="logcpm")
SD6 = BL.pivot(index="gene", columns="cell_type", values="donor_sd")
TNK = ["NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells"]
OTH = {"Myeloid cells": [c for c in E6.columns if c != "Myeloid cells"], "B cells": [c for c in E6.columns if c != "B cells"]}
tmap = {r.sm_name: [g for g in str(r.matched_symbols).split(";") if g in E6.index]
        for r in T.itertuples() if isinstance(r.matched_symbols, str)}
tmap = {k: v for k, v in tmap.items() if v}

print("== D1 target expression differences across the 4 T/NK cells (log2 CPM units) ==")
drugs = sorted(A.sm_name.unique())
best = []
for d in drugs:
    gs = tmap[d]
    rg = (E6.loc[gs, TNK].max(1) - E6.loc[gs, TNK].min(1))
    g = rg.idxmax()
    se = float(np.sqrt((SD6.loc[g, TNK] ** 2).mean() / 3))   # SE of a cell-type mean over 3 donors
    best.append(dict(sm_name=d, gene=g, range=float(rg.max()), mean_expr=float(E6.loc[g, TNK].mean()), se=se))
best = pd.DataFrame(best)
print("drugs:", len(best))
print("best-target range: quantiles", best.range.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
for cut in [0.5, 1, 2]:
    print("  range >= %.1f (>= %.1f-fold): %d drugs" % (cut, 2 ** cut, (best.range >= cut).sum()))
print("  range > 4 x SE of a cell-type mean: %d drugs" % (best.range > 4 * best.se).sum())
allg = E6[TNK]; ex = allg.mean(1) > 1
print("for comparison, all expressed genes (mean > 1): median range %.2f, share >= 1: %.2f" % (
    (allg.max(1) - allg.min(1))[ex].median(), ((allg.max(1) - allg.min(1))[ex] >= 1).mean()))
print("drugs with range >= 1:", best[best.range >= 1].sort_values("range", ascending=False)[["sm_name", "gene", "range", "mean_expr"]].round(2).to_string(index=False))

print("\n== D2 how sure is 'no association'? Spearman rho(Z, spec), 95% CI by resampling drugs ==")
W = A.set_index(["sm_name", "cell_type"])
ZA = np.array([[W.loc[(d, c), "Z"] for c in TNK] for d in drugs])
CA = {col: np.array([[W.loc[(d, c), col] for c in TNK] for d in drugs]) for col in ["spec", "strength"]}
didx = {d: i for i, d in enumerate(drugs)}
def boot(dlist, col="spec", B=2000):
    ii = np.array([didx[d] for d in dlist])
    obs = spearmanr(ZA[ii].ravel(), CA[col][ii].ravel()).correlation
    bs = [spearmanr(ZA[s].ravel(), CA[col][s].ravel()).correlation for s in (rng.choice(ii, len(ii), replace=True) for _ in range(B))]
    return obs, np.percentile(bs, [2.5, 97.5])
for name, dl in [("all 120 drugs", drugs), ("best-target range >= 1", list(best[best.range >= 1].sm_name))]:
    for col in ["spec", "strength"]:
        o, ci = boot(dl, col)
        print("  %-24s rho(Z, %-8s) = %+.3f  95%% CI [%+.3f, %+.3f]  (%d pairs)" % (name, col, o, ci[0], ci[1], 4 * len(dl)))

print("\n== D4 relevance to the official test compounds ==")
de = pd.read_parquet(P + "/data/de_train.parquet", columns=["cell_type", "sm_name", "control"])
nonctl = de[~de.control.astype(bool)]
anchors = sorted(set(nonctl[nonctl.cell_type == "B cells"].sm_name)); test = sorted(set(nonctl.sm_name) - set(anchors))
print("anchors %d, test compounds %d, test compounds with matched targets %d" % (len(anchors), len(test), sum(t in tmap for t in test)))
for ct in ["Myeloid cells", "B cells"]:
    rows = []
    for d in anchors + test:
        for gg in tmap.get(d, []):
            gap = E6.loc[gg, ct] - E6.loc[gg, OTH[ct]].max()
            if gap >= 1.5 and E6.loc[gg, ct] >= 2:
                rows.append((d, "anchor" if d in anchors else "test", gg, round(float(E6.loc[gg, ct]), 2), round(float(gap), 2)))
    print("targets expressed >= 2.8-fold more in %s than in every other cell type:" % ct, rows if rows else "none")
at = {}
for a in anchors:
    for gg in tmap.get(a, []): at.setdefault(gg, []).append(a)
share = [(t, gg, at[gg]) for t in test for gg in tmap.get(t, []) if gg in at]
print("test compounds sharing a target with an anchor (%d pairs, %d test compounds):" % (len(share), len({s[0] for s in share})))
for s in share: print("   ", s)

print("\n== D5 does target identity transfer cell-type-specific responses? (T/NK interaction residuals) ==")
z = np.load(O + "/interaction_resid.npz"); R = z["R"]; dr = list(z["drugs"]); ix = {d: i for i, d in enumerate(dr)}
ann = [d for d in dr if d in tmap]
def score(d, partners):
    Y = R[:, ix[d], :]; M = R[:, [ix[e] for e in partners], :].mean(1)
    return float(1 - np.mean((Y - M) ** 2) / np.mean(Y ** 2))
same, rand = [], []
for d in ann:
    ps = [e for e in ann if e != d and set(tmap[d]) & set(tmap[e])]
    if not ps: continue
    same.append(score(d, ps))
    others = [e for e in ann if e != d and not (set(tmap[d]) & set(tmap[e]))]
    rand.append(np.mean([score(d, list(rng.choice(others, len(ps), replace=False))) for _ in range(20)]))
same, rand = np.array(same), np.array(rand)
print("drugs with >= 1 same-target partner: %d" % len(same))
print("variance of the cell-specific part explained (1 - MSE/MSE_zero): same-target median %+.3f mean %+.3f | random partners median %+.3f mean %+.3f" % (
    np.median(same), same.mean(), np.median(rand), rand.mean()))
print("same-target > 0 for %d of %d drugs; > random for %d" % ((same > 0).sum(), len(same), (same > rand).sum()))
print("top 8 same-target drugs:", sorted(zip(np.round(same, 3), [d for d in ann if any(set(tmap[d]) & set(tmap[e]) for e in ann if e != d)]), reverse=True)[:8])
