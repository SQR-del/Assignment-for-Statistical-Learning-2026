"""q3r_floor.py  修订版 E3.2：按行强度的"零信号噪声水平 + 信号放大"（审计第三节第 3 条）。
原做法（problem3.py floor_by_strength / _row_floors）：
  floor = sqrt(null_ms + mean_g [Var f(nct(lam_hat_g)) - Var f(nct(0))])，lam_hat_g = sqrt(max(t_g^2 - df/(df-2), 0))
  两个问题：(1) lam_hat 来自单次观测，标签方差对 lam 是凸的，插入估计偏高；
           (2) 非中心 t 的方差含 sigma-hat 估计误差项（约 lam^2 / 2df），对强基因可达约 10。
修订：保留原来"null + 信号带来的额外方差"的结构，但信号部分改为
  V_g = E_post Var_Z f(c_g + Z)，Z ~ N(0, 1)（t 尺度的单位噪声，与原做法的 null 对应），
  c_g 的后验由分档 NPMLE 反卷积得到（Q3_实验噪声与预测误差/22_calib_eval.py 的 deconv，在阶段 1/1b 中验证过），
  floor_rev = sqrt(null_ms + mean_g (V_g - V0_g))，V0_g = Var f(Z)。不再含 lam^2/2df 项。
null_ms = 修订版 E3.1 的零标签均方（q3r_null.R，官方流程，100 次）。原公式也按同样输入重算一遍，作对照。
行：B/髓系训练拟合中的全部行（15 个锚点 + 2 个阳性对照），协议 A 的 514 个 T/NK 查询行（全部样本拟合）。
强度分组与原版相同：锚点按 mean|label| 的中位数分弱 / 强；阳性对照单列。
官方测试区间与原版定义相同：下端 = null x 因素二，上端 = 弱锚点平均 x 因素二（B 1.01，髓系 0.96；问题二）。
输出: outputs/dmso_null_revised/floor_by_row.csv, floor_by_strength_summary.json
"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool

from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); Q3 = P + "/Q3_实验噪声与预测误差"
OUTD = P + "/Q3_实验噪声与预测误差/5.1b_对照孔重分组/results"
spec = importlib.util.spec_from_file_location("ce", Q3 + "/5.1a_孔内重抽样/22_calib_eval.py"); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
deb = ce.deb; G = ce.G
sys.path.insert(0, P + "/Q1_跨细胞预测模型/src"); os.chdir(P + "/Q1_跨细胞预测模型/src")
from common import Table
tab = Table()
TAG = {"B cells": "B_cells", "Myeloid cells": "Myeloid_cells", "NK cells": "NK_cells", "T cells CD4+": "T_cells_CD4_",
       "T cells CD8+": "T_cells_CD8_", "T regulatory cells": "T_regulatory_cells"}
FACTOR2 = {"B cells": 1.01, "Myeloid cells": 0.96}; TEST_ROWS = {"B cells": 128, "Myeloid cells": 127}
PC = ["Belinostat", "Dabrafenib"]
null_ms = {c: float((pd.read_csv(OUTD + "/null_%s_draws.csv" % t).rmse_to_zero ** 2).mean()) for c, t in TAG.items()}
null_rms = {c: float(pd.read_csv(OUTD + "/null_%s_draws.csv" % t).rmse_to_zero.mean()) for c, t in TAG.items()}


def run_data(c):
    d = os.path.join(Q3, "resample", TAG[c]); comps = [x for x in open(d + "/compounds.txt").read().splitlines() if x]
    return comps, np.fromfile(d + "/obs_t.f32", "<f4").astype(float).reshape(len(comps), G), np.fromfile(d + "/df_total.f64"), np.fromfile(d + "/amean.f64")


LAM = np.linspace(0, 60, 241)
def plugin_grid(df_med, seed=20251126):        # 原做法：非中心 t 模拟（与 problem3.py _sim_var_grid 相同）
    rng = np.random.default_rng(seed); v = np.empty(len(LAM))
    for i, lam in enumerate(LAM):
        tt = stats.nct.rvs(df=df_med, nc=lam, size=15000, random_state=rng); pp = 2 * stats.t.sf(np.abs(tt), df_med)
        v[i] = np.var(-np.log10(np.maximum(pp, 1e-300)) * np.sign(tt))
    return v


DATA = {c: run_data(c) for c in TAG}
GRID = {c: plugin_grid(float(np.median(DATA[c][2]))) for c in TAG}
jobs = []
for c in ("B cells", "Myeloid cells"):
    for j, nm in enumerate(DATA[c][0]): jobs.append((c, nm, "anchor_or_pc"))
qoff = set(tab.comps[d] for d in tab.QOFF); anc = set(tab.comps[d] for d in tab.ANC)
for c in ("NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells"):
    for nm in DATA[c][0]:
        if nm in qoff and nm not in anc and nm not in PC: jobs.append((c, nm, "P1"))


def one(job):
    c, nm, grp = job; comps, T, df, am = DATA[c]; t = T[comps.index(nm)]
    V = ce.deconv(t, np.ones(G), df, am); V0 = ce.gauss_var(np.zeros(G), np.ones(G), df)
    dfm = float(np.median(df)); lam = np.sqrt(np.maximum(t ** 2 - dfm / (dfm - 2), 0)); g = GRID[c]
    inc_plug = np.maximum(np.interp(lam, LAM, g) - g[0], 0).mean(); inc_dec = np.maximum(V - V0, 0).mean()
    y = deb.f(t, df)
    return dict(cell_type=c, sm_name=nm, group=grp, mean_abs_label=float(np.abs(y).mean()), rms_label=float(np.sqrt((y ** 2).mean())),
                null_floor=null_rms[c], floor_plugin=float(np.sqrt(null_ms[c] + inc_plug)), floor_revised=float(np.sqrt(null_ms[c] + inc_dec)),
                inc_plugin=float(inc_plug), inc_revised=float(inc_dec))


with Pool(int(os.environ.get("NWORK", "32"))) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=1))
for c in ("B cells", "Myeloid cells"):
    m = (R.cell_type == c) & (R.group == "anchor_or_pc"); a = m & ~R.sm_name.isin(PC); med = R.loc[a, "mean_abs_label"].median()
    R.loc[m & R.sm_name.isin(PC), "group"] = "positive_control"
    R.loc[a & (R.mean_abs_label <= med), "group"] = "weak"; R.loc[a & (R.mean_abs_label > med), "group"] = "strong"
R.to_csv(OUTD + "/floor_by_row.csv", index=False)
summ = {}
for c in ("B cells", "Myeloid cells"):
    d = R[R.cell_type == c]; w, s = d[d.group == "weak"], d[d.group == "strong"]
    summ[c] = dict(null_floor=null_rms[c], weak_plugin=w.floor_plugin.mean(), weak_revised=w.floor_revised.mean(),
                   strong_plugin=s.floor_plugin.mean(), strong_revised=s.floor_revised.mean(),
                   large_model_null=null_rms[c] * FACTOR2[c], large_model_weak_plugin=w.floor_plugin.mean() * FACTOR2[c],
                   large_model_weak_revised=w.floor_revised.mean() * FACTOR2[c])
W = sum(TEST_ROWS.values())
summ["test_weighted"] = {k: sum(TEST_ROWS[c] * summ[c][k] for c in TEST_ROWS) / W for k in ("large_model_null", "large_model_weak_plugin", "large_model_weak_revised")}
P1 = R[R.group == "P1"]
summ["P1"] = {c: dict(rows=int((P1.cell_type == c).sum()), null=null_rms[c], plugin=float(P1[P1.cell_type == c].floor_plugin.mean()),
                      revised=float(P1[P1.cell_type == c].floor_revised.mean())) for c in ("NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells")}
json.dump(summ, open(OUTD + "/floor_by_strength_summary.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(summ, indent=2, ensure_ascii=False))
