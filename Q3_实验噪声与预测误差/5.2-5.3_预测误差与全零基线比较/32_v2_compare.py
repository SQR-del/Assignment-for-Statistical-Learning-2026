"""32_v2_compare.py  阶段 3 对当前最好的模型重做（2026-12-01）。阶段 3 用的是 validate.py 的 v1 设置（blend v1，私榜 0.752）；
当前最好的提交是 v2_blend（nn_v2 设置，私榜 0.734），它在协议 A 上的逐行误差在 Q1_跨细胞预测模型/模型/3.4_模型融合与评测结果/15_融合模型/rows.csv
（00_数据探索与内部验证/2_如何在训练数据中检验泛化/harness.py 生成；同一协议 A：harness 的 10_第一版融合 与 validate.py 的 blend 逐行误差差 < 1e-5）。
比较方式与 28 号脚本相同，事先定好：
  行与下限   沿用 Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_rows.csv（451 个 in_scope 行；下限 = 阶段 1b bc_shape；强度分档、kappa、floor_ext 都不变）
  模型       zero、blend v1（参照）、blend_v2、v2_base_I2、v2_base_I1_I2
  报告       (1) MRRMSE 单位与均方尺度的下限占比，按强度分档；MSE 低于下限的行数
            (2) 全部 514 / in_scope 451 / 被排除 63 行上的误差，以及相对全零的改进中被排除行所占比例
            (3) blend_v2 - blend v1 的配对差，按化合物聚类的标准误（同一化合物在最多 4 种细胞类型中出现）
            (4) 方向与幅度（需 30b 的输出）：cos、逐行最优缩放比例、最优缩放后的误差
            (5) 官方测试集：两个 blend 的测试预测的行 RMS（Kaggle 顺序），看 v2 的预测幅度是否不同
输出: Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_v2_summary.txt, Q3_实验噪声与预测误差/5.2-5.3_预测误差与全零基线比较/results/stage3_v2_rows.csv
"""
import os, sys
import numpy as np, pandas as pd
from pathlib import Path
P = str(Path(__file__).resolve().parents[2]); Q3 = P + "/Q3_实验噪声与预测误差"
sys.path.insert(0, P + "/Q1_跨细胞预测模型/src"); os.chdir(P + "/Q1_跨细胞预测模型/src")
from common import Table
tab = Table(); OUT = []
def say(s=""): print(s, flush=True); OUT.append(s)

MOD = {"blend_v2": "3.4_模型融合与评测结果/15_融合模型", "v2_base_I2": "3.3_Mag-MLP/13_Mag-MLP", "v2_base_I1_I2": "3.3_Mag-MLP/14_Mag-MLP加类比编码"}
old = pd.read_csv(Path(P) / "00_数据探索与内部验证/2_如何在训练数据中检验泛化/results/补充模型逐行误差.csv")
W = old.loc[old.proto == "A", ["name", "row", "10_第一版融合"]].rename(columns={"10_第一版融合": "blend_v1"})
for k, f in MOD.items():
    H = pd.read_csv(os.path.join(P, "Q1_跨细胞预测模型/模型", f, "rows.csv")); H = H[H.proto == "A"][["name", "row", "err"]].rename(columns={"err": k})
    W = W.merge(H, on=["name", "row"], validate="one_to_one")
W["zero"] = [np.sqrt(np.mean(tab.Y[i] ** 2)) for i in W.row]
W["cmp"] = [tab.comps[tab.d_row[i]] for i in W.row]
S = pd.read_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_rows.csv")
E = S[["cell_type", "row", "floor", "floor_ext", "kappa", "strength_bin", "blend"]].merge(W, left_on=["cell_type", "row"], right_on=["name", "row"])
assert len(E) == len(S) == 451 and np.abs(E.blend - E.blend_v1).max() < 1e-4
M = ["zero", "blend_v1", "blend_v2", "v2_base_I2", "v2_base_I1_I2"]
for m in M: E["mse_" + m] = E[m] ** 2
E["D_floor"] = np.sqrt(E.floor) * E.kappa; E["D_ext"] = np.sqrt(E.floor_ext) * E.kappa
E.to_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_v2_rows.csv", index=False)

say("== (1) MRRMSE 单位（in_scope 451 行；下限与 floor_ext 同阶段 3）==")
def mr(d):
    r = {"行": len(d), "下限": d.D_floor.mean(), "floor_ext": d.D_ext.mean()}
    for m in M: r[m] = d[m].mean()
    return pd.Series(r)
T = pd.concat([E.groupby("strength_bin").apply(mr, include_groups=False).loc[["weak", "mid", "strong"]], mr(E).to_frame("全部").T])
say(T.round(3).to_string())
say(); say("均方尺度：下限 / 模型 MSE（括号内为 floor_ext）")
def sh(d): return pd.Series({m: "%.0f%% (%.0f%%)" % (100 * d.floor.sum() / d["mse_" + m].sum(), 100 * d.floor_ext.sum() / d["mse_" + m].sum()) for m in M})
T = pd.concat([E.groupby("strength_bin").apply(sh, include_groups=False).loc[["weak", "mid", "strong"]], sh(E).to_frame("全部").T])
say(T.to_string())
say("MSE < 下限 的行数：" + "，".join("%s %d" % (m, (E["mse_" + m] < E.floor).sum()) for m in M))

say(); say("== (2) 全部 514 / in_scope 451 / 被排除 63 行 ==")
W["grp"] = np.where(W.set_index(["name", "row"]).index.isin(list(zip(S.cell_type, S.row))), "in_scope", "excluded")
T = W.groupby("grp")[M].mean(); T.loc["全部"] = W[M].mean(); say(T.round(3).to_string())
for m in M[1:]:
    g = W.zero - W[m]; say("%-14s 相对全零的改进中，被排除行所占比例 %.0f%%" % (m, 100 * g[W.grp == "excluded"].sum() / g.sum()))

say(); say("== (3) blend_v2 - blend_v1 的配对差（按化合物聚类的标准误）==")
def pdiff(d, a, b):
    x = d[a] - d[b]; g = x.groupby(d.cmp).sum(); n = len(x); k = len(g)
    return x.mean(), np.sqrt(k / (k - 1) * ((g - x.mean() * x.groupby(d.cmp).size()) ** 2).sum()) / n
for nm, d in [("in_scope 弱", E[E.strength_bin == "weak"]), ("in_scope 中", E[E.strength_bin == "mid"]), ("in_scope 强", E[E.strength_bin == "strong"]),
              ("in_scope 全部", E), ("被排除 63", W[W.grp == "excluded"]), ("全部 514", W)]:
    d = d.copy()
    if "cmp" not in d: d["cmp"] = [tab.comps[tab.d_row[i]] for i in d.row]
    m_, s_ = pdiff(d, "blend_v2", "blend_v1"); say("%-14s %+.4f  SE %.4f  (%d 行)" % (nm, m_, s_, len(d)))

f2 = Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage4_protoA_preds_v2.csv"
if os.path.exists(f2):
    say(); say("== (4) 方向与幅度（in_scope；最优缩放 = 用真实标签逐行选比例，不可实现的上限）==")
    A = pd.concat([pd.read_csv(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage4_protoA_preds.csv").query("variant == 'blend'").assign(variant="blend_v1"),
                   pd.read_csv(f2).query("variant == 'blend_v2'")])
    A = A.merge(S[["cell_type", "row", "strength_bin", "floor"]], left_on=["name", "row"], right_on=["cell_type", "row"])
    A["cos"] = A.ip / np.sqrt(A.ms_pred * A.ms_y); A["opt"] = A.ip / A.ms_pred; A["err_opt"] = np.sqrt(A.ms_y - A.ip ** 2 / A.ms_pred)
    T = A.groupby(["variant", "strength_bin"]).agg(rows=("row", "size"), cos=("cos", "median"), opt_scale=("opt", "median"),
                                                   rms_pred=("ms_pred", lambda x: np.sqrt(x).mean()), err=("err", "mean"), err_opt=("err_opt", "mean"))
    say(T.round(3).to_string())

say(); say("== (5) 官方测试集：测试预测的行 RMS（Kaggle 顺序，按 cell_type, sm_name 排序）==")
k = tab.kaggle.reset_index(drop=True)
for nm, f in (("blend_v1", "results/blend_final/blend_kaggle_ids.csv"), ("blend_v2", "results/methods/15_融合模型/15_融合模型_kaggle_ids.csv")):
    if not os.path.isfile(os.path.join(P, f)):
        say("未导出 %s，跳过该模型的测试预测幅度统计" % nm)
        continue
    p = pd.read_csv(os.path.join(P, f)).sort_values("id"); r = np.sqrt((p.drop(columns="id").to_numpy() ** 2).mean(1))
    say("%-9s 平均 %.3f（B %.3f，髓系 %.3f）；中位数 %.3f；90%% 分位 %.3f" % (nm, r.mean(), r[k.cell_type.values == "B cells"].mean(),
        r[k.cell_type.values == "Myeloid cells"].mean(), np.median(r), np.quantile(r, .9)))
open(Q3 + "/5.2-5.3_预测误差与全零基线比较/results/stage3_v2_summary.txt", "w").write("\n".join(OUT) + "\n")
