"""27_pcsplit.py  阶段 2 第 5 步：阳性对照拆组 —— 真实强药的重复。
每种对照（Belinostat、Dabrafenib）、每种细胞类型：16 组三孔（同组板、同一行、每个供体一孔），每组单独拟合一次，得到 16 个"重复标签"。
16 组用同样的 3 个供体、同一种药，信号相同；DMSO 参照在 16 次拟合中相同，在组间方差中抵消；行/板系数的误差随组而变，留在组间方差里。
逐基因（每隔 3 个基因取 1 个，与 23 相同）：
  V_rep    = 16 组标签 f(t_g) 的组间方差（无偏），对基因平均 —— 强药标签的重复噪声（不含 DMSO 参照部分）
  floor    = 各组的细胞抽样下限（阶段 1b 的 bc_shape：k^2 迭代校正 + 经验形状 + NPMLE），16 组平均
  t 尺度    var_g(t) 与 k^2_bc 的平均；以及按设计拆分（23_var_split.R），组间方差中自身 3 孔的份额 ≈ s_own / (s_own + s_pc)
  近零变化基因（16 组平均 |t| < 1）：组间 t 方差 / 零信号下的预期（= (s_own + s_pc) x 同细胞类型 DMSO 伪药的 E t^2），
            大于 1 的部分即毒性带来的额外孔一级噪声（避开 药 x 供体 交互：16 组供体相同，交互不进入组间方差）
用法: python3 27_pcsplit.py [核数]     输出: Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pcsplit.csv, Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pcsplit.txt
"""
import os, sys, glob, importlib.util
import numpy as np, pandas as pd
from multiprocessing import Pool

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("ce", os.path.join(Q3, "5.1a_孔内重抽样/22_calib_eval.py")); ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce); deb = ce.deb
CT = {"NK_cells": "NK cells", "T_cells_CD4_": "T cells CD4+", "T_cells_CD8_": "T cells CD8+",
      "T_regulatory_cells": "T regulatory cells", "B_cells": "B cells", "Myeloid_cells": "Myeloid cells"}
G = 18211


def one(run):
    rd = os.path.join(Q3, "resample", run); cd = os.path.join(Q3, "cal", run)
    r = pd.read_csv(os.path.join(rd, "rows.csv")).iloc[0]; ci = int(r.ci)
    if r.skipped or not os.path.exists(os.path.join(cd, "r%d_m2_k2hat.f64" % ci)): return None   # 某孔只有 1 个细胞，无法重抽
    comps = [c for c in open(os.path.join(rd, "compounds.txt")).read().splitlines() if c]
    t = np.fromfile(os.path.join(rd, "obs_t.f32"), "<f4").astype(float).reshape(len(comps), G)[ci - 1]
    df = np.fromfile(os.path.join(rd, "df_total.f64")); am = np.fromfile(os.path.join(rd, "amean.f64"))
    Tb = np.fromfile(os.path.join(rd, "r%d_t.f32" % ci), "<f4").astype(float).reshape(-1, G); k2h = Tb.var(0, ddof=1)
    k2P = np.fromfile(os.path.join(cd, "r%d_k2P.f64" % ci)); km = [np.fromfile(os.path.join(cd, "r%d_m%d_k2hat.f64" % (ci, m))) for m in (1, 2)]
    k2bc = k2h / ce.rho(k2h, k2P, km, am)
    V = ce.deconv(t, np.sqrt(k2bc), df, am, Tb)
    sp = pd.read_csv(os.path.join(Q3, "split", run + ".csv"))
    tg, ps = run.split("__pcsplit_")
    return dict(run=run, tag=tg, pc=ps[:3], group=ps[4:], ci=ci, min_cells=int(r.min_cells), t=t, y=deb.f(t, df), k2bc=k2bc, V=V,
                s_own=(sp.own / sp.total).to_numpy(), s_pc=(sp.pc / sp.total).to_numpy(), gidx=sp.gene_idx.to_numpy() - 1)


if __name__ == "__main__":
    nc = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(Q3, "resample", "*__pcsplit_*")))
    with Pool(nc) as p: R = [x for x in p.map(one, runs) if x is not None]
    PT2 = pd.read_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo.csv")).groupby("cell_type").t2.mean().to_dict()
    rows, lines = [], []
    def say(x=""): print(x); lines.append(x)
    for (tg, pc) in sorted({(x["tag"], x["pc"]) for x in R}):
        X = [x for x in R if x["tag"] == tg and x["pc"] == pc]
        if len(X) < 12: say("%s %s: 只有 %d 组可用（其余组缺孔或某孔只有 1 个细胞），跳过" % (tg, pc, len(X))); continue
        g = X[0]["gidx"]
        Y = np.array([x["y"][g] for x in X]); T = np.array([x["t"][g] for x in X])
        Kb = np.array([x["k2bc"][g] for x in X]); Vf = np.array([x["V"][g] for x in X])
        so = np.nanmean([x["s_own"] for x in X], 0); spc = np.nanmean([x["s_pc"] for x in X], 0); own_frac = so / (so + spc)
        ok = np.isfinite(own_frac) & (Kb.mean(0) > 1e-6)
        vrep_y = Y.var(0, ddof=1)[ok]; vrep_t = T.var(0, ddof=1)[ok]
        rec = dict(cell_type=CT[tg], pc=pc, groups=len(X), min_cells_med=np.median([x["min_cells"] for x in X]),
                   label_ms=float((Y[:, ok] ** 2).mean()), V_rep=vrep_y.mean(), floor=Vf[:, ok].mean(), floor_of_rep=Vf[:, ok].mean() / vrep_y.mean(),
                   vrep_t=vrep_t.mean(), own_t=(own_frac[ok] * vrep_t).mean(), cells_t=Kb[:, ok].mean())
        rec["cells_of_own_t"] = rec["cells_t"] / rec["own_t"]
        n0 = ok & (np.abs(T.mean(0)) < 1)
        rec["near0_genes"] = int(n0.sum()); rec["near0_vrep_t"] = T.var(0, ddof=1)[n0].mean()
        rec["near0_expect"] = (so + spc)[n0].mean() * PT2[CT[tg]]; rec["near0_ratio"] = rec["near0_vrep_t"] / rec["near0_expect"]
        rows.append(rec)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pcsplit.csv"), index=False)
    say("阳性对照拆组：16 组三孔的重复。标签尺度：V_rep = 组间方差，floor = 细胞抽样下限（bc_shape），floor_of_rep = floor / V_rep；")
    say("t 尺度：vrep_t = 组间方差，own_t = 其中自身 3 孔部分（按设计拆分），cells_t = k^2_bc，cells_of_own_t = cells_t / own_t")
    say(D.round(3).to_string(index=False))
    open(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pcsplit.txt"), "w").write("\n".join(lines) + "\n")
