"""24_stage2_pseudo.py  阶段 2 第 2 步：DMSO 伪药上，细胞抽样噪声占"自身 3 孔噪声"的多少（t 尺度）。
伪药信号为 0，t_g 全是噪声。逐基因：
  E[t_g^2]            = 总噪声（自身 3 孔 + DMSO 参照 + 行/板系数的误差）
  s_own,g * t_g^2      = 自身 3 孔的部分，s_own 来自 23_var_split.R（设计矩阵 + voom 权重，假设各孔噪声独立、方差 ∝ 1/w）
  k2_bc,g             = 细胞抽样部分（阶段 1b 校正后的 k^2；校正后仍约偏低 8%，见阶段 1b）
  孔一级技术噪声       = 自身部分 - 细胞抽样部分
对基因取平均（每隔 3 个基因取 1 个，与 23 相同），按表达量五分位也给出。另给标签尺度：bc_shape 下限 / 伪药标签均方。
这里没有通过/不通过的标准，16 个伪药全部列出（Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pseudo.csv）。
"""
import os, glob, importlib.util
import numpy as np, pandas as pd
from multiprocessing import Pool

from pathlib import Path
Q3 = str(Path(__file__).resolve().parents[1])
spec = importlib.util.spec_from_file_location("ce", os.path.join(Q3, "5.1a_孔内重抽样/22_calib_eval.py")); ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)
CT = {"NK_cells": "NK cells", "T_cells_CD4_": "T cells CD4+", "T_cells_CD8_": "T cells CD8+",
      "T_regulatory_cells": "T regulatory cells", "B_cells": "B cells", "Myeloid_cells": "Myeloid cells"}
G = 18211


def k2bc_of(run, ci):
    rd = os.path.join(Q3, "resample", run); cd = os.path.join(Q3, "cal", run)
    am = np.fromfile(os.path.join(rd, "amean.f64"))
    Tb = np.fromfile(os.path.join(rd, "r%d_t.f32" % ci), "<f4").astype(float).reshape(-1, G); k2h = Tb.var(0, ddof=1)
    k2P = np.fromfile(os.path.join(cd, "r%d_k2P.f64" % ci)); km = [np.fromfile(os.path.join(cd, "r%d_m%d_k2hat.f64" % (ci, m))) for m in (1, 2)]
    return k2h, k2h / ce.rho(k2h, k2P, km, am), am


def one(run):
    rd = os.path.join(Q3, "resample", run)
    fl = pd.read_csv(os.path.join(rd, "floors_bc.csv")).iloc[0]; ci = int(fl.ci)
    comps = [c for c in open(os.path.join(rd, "compounds.txt")).read().splitlines() if c]
    t = np.fromfile(os.path.join(rd, "obs_t.f32"), "<f4").astype(float).reshape(len(comps), G)[ci - 1]
    k2h, k2bc, am = k2bc_of(run, ci)
    sp = pd.read_csv(os.path.join(Q3, "split", run + ".csv")); g = sp.gene_idx.to_numpy() - 1
    s = {p: (sp[p] / sp.total).to_numpy() for p in ("own", "dmso", "pc")}
    ok = np.isfinite(s["own"]) & (k2h[g] > 1e-6); g = g[ok]; s = {p: v[ok] for p, v in s.items()}
    t2 = t[g] ** 2
    rec = dict(run=run, cell_type=CT[run.split("__pseudo_")[0]], pseudo=run.split("__pseudo_")[1], n_genes=len(g),
               t2=t2.mean(), own=(s["own"] * t2).mean(), dmso=(s["dmso"] * t2).mean(), pc=(s["pc"] * t2).mean(),
               own_share=s["own"].mean(), cells_raw=k2h[g].mean(), cells_bc=k2bc[g].mean(),
               label_ms=fl.label_ms, floor_bc=fl.floor_bc_shape, floor_np=fl.floor_npmle)
    q = np.minimum((pd.Series(am[g]).rank().to_numpy() - 1) * 5 // len(g), 4).astype(int)
    for i in range(5):
        m = q == i; rec["own_q%d" % (i + 1)] = (s["own"][m] * t2[m]).mean(); rec["cells_q%d" % (i + 1)] = k2bc[g][m].mean()
    return rec


if __name__ == "__main__":
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(Q3, "resample", "*__pseudo_*")))
    with Pool(int(os.environ.get("NWORK", "32"))) as p: D = pd.DataFrame(p.map(one, runs))
    D["cells_of_own"] = D.cells_bc / D.own; D["cells_of_total"] = D.cells_bc / D.t2; D["tech_of_own"] = 1 - D.cells_of_own
    D["floor_of_label"] = D.floor_bc / D.label_ms
    D.to_csv(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo.csv"), index=False)
    out = []
    def say(x=""): print(x); out.append(x)
    say("DMSO 伪药（t 尺度，基因平均）：总噪声 E t^2、其中自身 3 孔部分、DMSO 参照部分、阳性对照（行/板系数）部分，以及细胞抽样（k^2_bc）")
    g = D.groupby("cell_type")
    T = g.agg(n=("run", "size"), t2=("t2", "mean"), own=("own", "mean"), dmso=("dmso", "mean"), pc=("pc", "mean"),
              cells=("cells_bc", "mean"), cells_of_own=("cells_of_own", "mean"), sd=("cells_of_own", "std"),
              lo=("cells_of_own", "min"), hi=("cells_of_own", "max"), cells_of_total=("cells_of_total", "mean"),
              floor_of_label=("floor_of_label", "mean"))
    say(T.round(3).to_string())
    say()
    say("按表达量五分位：细胞抽样 / 自身 3 孔部分（16 个伪药的平均）")
    Q = pd.DataFrame({ct: [(d["cells_q%d" % i] / d["own_q%d" % i]).mean() for i in range(1, 6)] for ct, d in g}, index=["q1(低)", "q2", "q3", "q4", "q5(高)"]).T
    say(Q.round(3).to_string())
    open(os.path.join(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo.txt"), "w").write("\n".join(out) + "\n")
