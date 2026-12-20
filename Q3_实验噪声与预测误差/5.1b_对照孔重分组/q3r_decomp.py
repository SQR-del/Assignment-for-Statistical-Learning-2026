"""q3r_decomp.py  修订版 E3.3 / E3.4：误差分解与"低于 floor"的比较（审计第三节第 1、2、5 条）。
三种噪声定义并列：
  D1 原版        每种细胞类型一个常数 = 原 null floor（原 outputs/dmso_null/null_floor_by_cell.csv，T/NK 10 次）
  D2 修订零信号  逐行 = q3r_floor.py 的 floor_revised（官方流程 null 100 次 + 反卷积的信号放大）。情景估计，不是下界。
  D3 严格下限    逐行 = Q3_实验噪声与预测误差 阶段 1b 的细胞抽样下限（bc_shape；只有 451 个 in_scope 行）。是下界（偏保守）。
行：协议 A（原报告的 P1）514 行；三种定义都在 451 个 in_scope 行上比较，D1/D2 另报全部 514 行。
模型：
  有逐行预测范数的（可做方向 / 幅度分解）：全零、blend v1（validate.py）、blend v2 及其两个网络分量（当前最好的提交）；
  队友的 13 个方法（methods/*/rows.csv）只有逐行误差：只报 MRRMSE、excess 与低于 floor 的比例。
分解与原版相同：a = <y, ŷ>/||ŷ||^2，方向 = ||y - aŷ||^2/G，幅度 = (a-1)^2 ||ŷ||^2/G，噪声 = min(噪声方差, 方向)。
另：共享噪声的正确份额（替换原版只算 DMSO 参照的 6.25%）。
输出: outputs/dmso_null_revised/decomp_summary.csv, decomp_rows.csv, below_floor.csv, decomp_report.txt
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); Q3 = P + "/Q3_实验噪声与预测误差"
OUTD = P + "/Q3_实验噪声与预测误差/5.1b_对照孔重分组/results"
sys.path.insert(0, P + "/Q1_跨细胞预测模型/src"); os.chdir(P + "/Q1_跨细胞预测模型/src")
from common import Table
tab = Table(); OUT = []
def say(s=""): print(s, flush=True); OUT.append(s)

# ---- 行与噪声定义 ----
A1 = pd.read_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage4_protoA_preds.csv"); A2 = pd.read_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage4_protoA_preds_v2.csv")
base = A1[A1.variant == "blend"][["name", "row", "ms_y"]].copy(); base["sm_name"] = [tab.comps[tab.d_row[i]] for i in base.row]
assert len(base) == 514
D1 = pd.read_csv(Q3 + "/历史记录/teammate/outputs/dmso_null/null_floor_by_cell.csv").set_index("cell_type").null_floor
base["noise_D1"] = base.name.map(D1) ** 2
FR = pd.read_csv(OUTD + "/floor_by_row.csv"); FR = FR[FR.group == "P1"][["cell_type", "sm_name", "floor_revised", "floor_plugin"]]
base = base.merge(FR, left_on=["name", "sm_name"], right_on=["cell_type", "sm_name"], how="left").drop(columns="cell_type")
assert base.floor_revised.notna().all()
base["noise_D2"] = base.floor_revised ** 2; base["noise_plugin"] = base.floor_plugin ** 2
S3 = pd.read_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_rows.csv")[["cell_type", "row", "floor", "strength_bin"]].rename(columns={"floor": "noise_D3"})
base = base.merge(S3, left_on=["name", "row"], right_on=["cell_type", "row"], how="left").drop(columns="cell_type")
base["in_scope"] = base.noise_D3.notna(); assert base.in_scope.sum() == 451

# ---- 模型 ----
MS = {"zero": None}
for v, df_ in (("blend_v1", A1[A1.variant == "blend"]), ("blend_v2", A2[A2.variant == "blend_v2"]),
               ("v2_base_I2", A2[A2.variant == "v2_base_I2"]), ("v2_base_I1_I2", A2[A2.variant == "v2_base_I1_I2"])):
    MS[v] = df_.set_index(["name", "row"])[["ms_pred", "ip"]]
key = list(zip(base.name, base.row)); rows = []
for m, d in MS.items():
    ms_p = np.zeros(len(base)) if d is None else d.loc[key].ms_pred.to_numpy(); ip = np.zeros(len(base)) if d is None else d.loc[key].ip.to_numpy()
    tot = base.ms_y - 2 * ip + ms_p; a = np.where(ms_p > 0, ip / np.where(ms_p > 0, ms_p, 1), 0)
    dirn = base.ms_y - np.where(ms_p > 0, ip ** 2 / np.where(ms_p > 0, ms_p, 1), 0); mag = (a - 1) ** 2 * ms_p
    rows.append(pd.DataFrame(dict(model=m, name=base.name, row=base.row, in_scope=base.in_scope, total=tot, direction=dirn, magnitude=mag,
                                  noise_D1=base.noise_D1, noise_D2=base.noise_D2, noise_D3=base.noise_D3, noise_plugin=base.noise_plugin)))
TMR = []
# Optional historical comparators are stored in the independent research branch.
extra = os.environ.get("SCP_TEAM_METHODS")
for f in sorted(glob.glob(os.path.join(extra, "*", "rows.csv"))) if extra else []:
    h = pd.read_csv(f)
    if not {"proto", "name", "row", "err"} <= set(h.columns): continue
    h = h[h.proto == "A"]
    if len(h) != 514: continue
    m = "tm_" + os.path.basename(os.path.dirname(f)); h = h.merge(base, on=["name", "row"], how="inner")
    assert len(h) == 514, f
    TMR.append(pd.DataFrame(dict(model=m, name=h.name, row=h.row, in_scope=h.in_scope, total=h.err ** 2, direction=np.nan, magnitude=np.nan,
                                 noise_D1=h.noise_D1, noise_D2=h.noise_D2, noise_D3=h.noise_D3, noise_plugin=h.noise_plugin)))
E = pd.concat(rows + TMR, ignore_index=True); E.to_csv(OUTD + "/decomp_rows.csv", index=False)

# ---- 汇总 ----
def summ(d, nk):
    n = d[nk]; ok = n.notna(); d, n = d[ok], n[ok]; r = {"rows": len(d), "mrrmse": np.sqrt(d.total).mean(), "floor": np.sqrt(n).mean()}
    r["excess"] = r["mrrmse"] - r["floor"]; r["below_floor_%"] = 100 * (d.total < n).mean()
    if d.direction.notna().all():
        nu = np.minimum(n, d.direction)
        r.update({"eq_noise_%": 100 * (nu / d.total).mean(), "eq_dir_%": 100 * ((d.direction - nu) / d.total).mean(), "eq_mag_%": 100 * (d.magnitude / d.total).mean(),
                  "agg_noise_%": 100 * nu.sum() / d.total.sum(), "agg_dir_%": 100 * (d.direction - nu).sum() / d.total.sum(), "agg_mag_%": 100 * d.magnitude.sum() / d.total.sum()})
    return r
out = []
for scope, sel in (("in_scope 451", E.in_scope), ("全部 514", np.ones(len(E), bool))):
    for nk, lab in (("noise_D1", "D1 原版常数"), ("noise_D2", "D2 修订零信号"), ("noise_D3", "D3 严格下限")):
        if nk == "noise_D3" and scope == "全部 514": continue
        for m, d in E[sel].groupby("model", sort=False): out.append(dict(scope=scope, noise=lab, model=m, **summ(d, nk)))
S = pd.DataFrame(out); S.to_csv(OUTD + "/decomp_summary.csv", index=False)
pd.set_option("display.width", 250)
show = ["zero", "blend_v1", "blend_v2", "tm_12_ensemble", "tm_13_final_blend"]
for scope in ("in_scope 451", "全部 514"):
    say("== %s ==" % scope)
    T = S[(S.scope == scope) & S.model.isin(show)].drop(columns="scope")
    say(T.round(3).to_string(index=False)); say()
B = S[S.scope == "in_scope 451"].pivot(index="model", columns="noise", values="below_floor_%").round(1)
B.to_csv(OUTD + "/below_floor.csv"); say("== 低于 floor 的行（%），451 个 in_scope 行，全部模型 =="); say(B.to_string()); say()

# ---- 共享噪声份额（替换原版的 6.25%）----
P2 = pd.read_csv(Q3 + "/补充_噪声来源/results/stage2_pseudo.csv"); own = P2.groupby("cell_type").own_share.mean()
say("== 共享噪声（DMSO 参照 + 行 + 板）占对比方差的份额 ==")
say("设计推算（等方差、真实药结构）：共享 = 1 - 48/59 = %.1f%%；原版只算 DMSO 参照：(1/45)/(1/3+1/45) = %.2f%%" % (100 * (1 - 48 / 59), 100 * (1 / 45) / (1 / 3 + 1 / 45)))
say("加权拟合、伪药（阶段 2）：" + "；".join("%s %.1f%%" % (c, 100 * (1 - v)) for c, v in own.items()))
for s in (1 - 48 / 59, (1 - own).max()):
    say("若共享部分被完全学到，floor 最多下降 1 - sqrt(1 - %.3f) = %.1f%%" % (s, 100 * (1 - np.sqrt(1 - s))))
open(OUTD + "/decomp_report.txt", "w").write("\n".join(OUT) + "\n")
